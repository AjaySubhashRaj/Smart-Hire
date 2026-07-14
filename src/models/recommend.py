import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple
from rank_bm25 import BM25Okapi
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from src.features.build_features import clean_text
from src.features.skill_extractor import SkillExtractor, compute_weighted_skill_overlap

class SmartRecommender:
    def __init__(self, num_clusters: int = 5):
        self.num_clusters = num_clusters
        self.jobs_df = None
        
        # Retrieval models
        self.bm25 = None
        self.tfidf_vectorizer = None
        self.svd = None
        
        # Clustering & Topics
        self.kmeans = None
        self.lda = None
        self.lda_vectorizer = None
        
        # Extractors
        self.skill_extractor = SkillExtractor()
        self.idf_weights = {}

    def fit(self, jobs_df: pd.DataFrame):
        """
        Fits retrieval, clustering, and topic modeling algorithms on the jobs corpus.
        jobs_df: columns [job_id, title, company, location, skills, description, min_experience, required_education]
        """
        self.jobs_df = jobs_df.copy()
        
        # Extract list of skills for each job to precompute IDF weights
        all_job_skills = []
        for s in self.jobs_df['skills']:
            if isinstance(s, str):
                all_job_skills.append([x.strip() for x in s.split(",") if x.strip()])
            else:
                all_job_skills.append(list(s) if s else [])
        
        self.jobs_df['skills_list'] = all_job_skills
        
        # Compute IDF weights for skills
        from src.features.skill_extractor import compute_idf_weights
        self.idf_weights = compute_idf_weights(self.jobs_df['skills_list'])

        # 1. Fit BM25 retrieval index
        cleaned_descs = [clean_text(desc) for desc in self.jobs_df['description'].values]
        tokenized_corpus = [desc.split() for desc in cleaned_descs]
        self.bm25 = BM25Okapi(tokenized_corpus)

        # 2. Fit TF-IDF and SVD (LSA) for clustering and dense retrieval
        self.tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=5000, sublinear_tf=True)
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(cleaned_descs)
        
        # Cap components dynamically based on job count to avoid SVD errors
        n_comp = min(50, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
        if n_comp <= 0:
            n_comp = 1
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        lsa_matrix = self.svd.fit_transform(tfidf_matrix)

        # 3. Fit K-Means Clustering on SVD space
        k_clusters = min(self.num_clusters, lsa_matrix.shape[0])
        if k_clusters <= 0:
            k_clusters = 1
        self.kmeans = KMeans(n_clusters=k_clusters, random_state=42, n_init='auto')
        self.jobs_df['cluster_id'] = self.kmeans.fit_predict(lsa_matrix)

        # 4. Run LDA Topic Modeling per cluster to extract localized disciplines
        # Let's save a global LDA model for the entire corpus to extract overall topics
        self.lda_vectorizer = TfidfVectorizer(max_features=2000, stop_words='english')
        lda_tfidf = self.lda_vectorizer.fit_transform(cleaned_descs)
        
        n_topics = min(5, lda_tfidf.shape[0])
        if n_topics <= 0:
            n_topics = 1
        self.lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=10)
        self.lda.fit(lda_tfidf)

    def recommend(self, cv_text: str, cv_experience: float, cv_location: str, 
                  top_n: int = 5, w_bm25: float = 0.4, w_skills: float = 0.4, 
                  w_lsa: float = 0.2) -> pd.DataFrame:
        """
        Performs hybrid retrieval ranking based on:
        - BM25 text match
        - IDF-weighted skills overlap
        - SVD text similarity
        - Hard penalty constraints (geographic mismatch, experience deficit)
        """
        if self.jobs_df is None or len(self.jobs_df) == 0:
            return pd.DataFrame()

        # Extract CV skills
        cv_skills = self.skill_extractor.extract_skills(cv_text)
        cleaned_cv = clean_text(cv_text)

        # 1. Calculate BM25 scores
        query_tokens = cleaned_cv.split()
        bm25_scores = self.bm25.get_scores(query_tokens)
        # Normalize BM25 to [0, 1] range
        if np.max(bm25_scores) > 0:
            bm25_scores = bm25_scores / np.max(bm25_scores)
        else:
            bm25_scores = np.zeros(len(bm25_scores))

        # 2. Calculate IDF-weighted skill overlap scores for each job
        skill_scores = []
        for job_skills in self.jobs_df['skills_list']:
            score = compute_weighted_skill_overlap(cv_skills, job_skills, self.idf_weights)
            skill_scores.append(score)
        skill_scores = np.array(skill_scores)

        # 3. Calculate LSA Similarity (Cosine similarity in TruncatedSVD space)
        cv_tfidf = self.tfidf_vectorizer.transform([cleaned_cv])
        cv_lsa = self.svd.transform(cv_tfidf)[0]
        
        # Project all jobs in SVD space
        job_descs_cleaned = [clean_text(d) for d in self.jobs_df['description']]
        job_tfidfs = self.tfidf_vectorizer.transform(job_descs_cleaned)
        job_lsas = self.svd.transform(job_tfidfs)
        
        cv_norm = np.linalg.norm(cv_lsa)
        lsa_scores = []
        for job_lsa in job_lsas:
            job_norm = np.linalg.norm(job_lsa)
            if cv_norm > 0 and job_norm > 0:
                sim = np.dot(cv_lsa, job_lsa) / (cv_norm * job_norm)
                lsa_scores.append(max(0.0, float(sim)))
            else:
                lsa_scores.append(0.0)
        lsa_scores = np.array(lsa_scores)

        # 4. Combine Scores
        hybrid_scores = (w_bm25 * bm25_scores) + (w_skills * skill_scores) + (w_lsa * lsa_scores)

        # 5. Apply Penalty Gates (Experience deficit, Location mismatch)
        final_scores = []
        for idx, row in self.jobs_df.iterrows():
            score = hybrid_scores[idx]
            
            # Experience Penalty: If job requires min_exp and CV has less, apply exponential penalty
            min_exp = row['min_experience']
            if min_exp > cv_experience:
                deficit = min_exp - cv_experience
                penalty = np.exp(-0.25 * deficit)  # e.g., 2 years deficit = e^-0.5 ~ 0.6x multiplier
                score *= penalty

            # Location Penalty: If location doesn't match and job is not remote
            job_loc = str(row['location']).lower()
            cv_loc = str(cv_location).lower()
            if "remote" not in job_loc and cv_loc not in job_loc:
                # Apply 0.7x location penalty multiplier
                score *= 0.7
                
            final_scores.append(score)

        # Build recommendation output
        rec_df = self.jobs_df.copy()
        rec_df['match_score'] = final_scores
        
        # Sort and return top-N
        rec_df = rec_df.sort_values(by='match_score', ascending=False)
        return rec_df.head(top_n)

    def extract_skill_gap_report(self, cv_text: str, target_cluster_id: int) -> Dict[str, Any]:
        """
        Performs Centroid-Contrast analysis for a candidate relative to their target job cluster.
        Categorizes cluster centroid skills into Must-Have, Nice-to-Have, and Emerging.
        """
        # Extract skills present in CV
        cv_skills = set(self.skill_extractor.extract_skills(cv_text))
        
        # Get all jobs belonging to the target cluster
        cluster_jobs = self.jobs_df[self.jobs_df['cluster_id'] == target_cluster_id]
        if len(cluster_jobs) == 0:
            return {"must_have": [], "nice_to_have": [], "emerging": [], "fit_confidence": 0.0}

        # Calculate frequency of each skill in the cluster
        total_cluster_jobs = len(cluster_jobs)
        skill_frequencies = {}
        for job_skills in cluster_jobs['skills_list']:
            for s in job_skills:
                skill_frequencies[s] = skill_frequencies.get(s, 0) + 1

        # Calculate cluster weights based on IDF
        cluster_skill_weights = {}
        for s, count in skill_frequencies.items():
            freq = count / total_cluster_jobs
            # Weight = frequency * IDF weight (importance)
            cluster_skill_weights[s] = freq * self.idf_weights.get(s, 1.0)

        # Sort skills by cluster weight
        sorted_skills = sorted(cluster_skill_weights.items(), key=lambda x: x[1], reverse=True)
        
        # Segment into tiers:
        # Must-Have: skills appearing in >60% of cluster jobs
        # Nice-to-Have: skills appearing in 20%-60% of cluster jobs
        # Emerging: skills appearing in <20% of cluster jobs but having high IDF importance (weight > 0.5)
        must_have = []
        nice_to_have = []
        emerging = []

        for skill, weight in sorted_skills:
            freq = skill_frequencies[skill] / total_cluster_jobs
            if freq > 0.6:
                must_have.append(skill)
            elif freq > 0.2:
                nice_to_have.append(skill)
            elif weight > 0.5:
                emerging.append(skill)

        # Identify missing skills in each tier
        missing_must_have = [s for s in must_have if s not in cv_skills]
        missing_nice_to_have = [s for s in nice_to_have if s not in cv_skills]
        missing_emerging = [s for s in emerging if s not in cv_skills]

        # Compute Fit Confidence: distance from CV TF-IDF representation to K-Means cluster centroid
        cleaned_cv = clean_text(cv_text)
        cv_tfidf = self.tfidf_vectorizer.transform([cleaned_cv])
        cv_lsa = self.svd.transform(cv_tfidf)[0]

        centroid = self.kmeans.cluster_centers_[target_cluster_id]
        
        # Euclidean distance
        distance = np.linalg.norm(cv_lsa - centroid)
        
        # Normalize distance (since SVD components are scaled, we apply soft conversion to [0,1])
        # Higher distance = lower confidence. Distance of 0 = 100% confidence.
        fit_confidence = max(0.0, 1.0 - (distance / (np.linalg.norm(centroid) + 1e-6)))

        return {
            "must_have": must_have,
            "nice_to_have": nice_to_have,
            "emerging": emerging,
            "missing_must_have": missing_must_have,
            "missing_nice_to_have": missing_nice_to_have,
            "missing_emerging": missing_emerging,
            "fit_confidence": float(fit_confidence)
        }
        
    def get_cluster_topic_words(self, top_n: int = 5) -> Dict[int, List[str]]:
        """
        Returns the top representative keywords for each LDA topic.
        """
        topic_words = {}
        feature_names = self.lda_vectorizer.get_feature_names_out()
        for topic_idx, topic in enumerate(self.lda.components_):
            top_words_idx = topic.argsort()[:-top_n - 1:-1]
            topic_words[topic_idx] = [feature_names[i] for i in top_words_idx]
        return topic_words
