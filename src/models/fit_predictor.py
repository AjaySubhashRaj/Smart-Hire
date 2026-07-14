import os
import joblib
import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple
import xgboost as xgb
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from src.features.build_features import clean_text
from src.features.skill_extractor import SkillExtractor, compute_weighted_skill_overlap

class FitPredictor:
    def __init__(self, num_svd_components: int = 50):
        self.model = None
        self.tfidf_vectorizer = None
        self.svd = None
        self.skill_extractor = SkillExtractor()
        self.num_svd_components = num_svd_components
        self.idf_weights = {}

    def fit_lsa_space(self, job_descriptions: List[str]):
        """
        Fits TF-IDF and SVD (LSA) on the job corpus to create the shared semantic space.
        """
        cleaned_jobs = [clean_text(desc) for desc in job_descriptions]
        self.tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=10000, sublinear_tf=True)
        tfidf_matrix = self.tfidf_vectorizer.fit_transform(cleaned_jobs)

        # TruncatedSVD for semantic space
        # Cap SVD dimensions at dataset size if less than 50
        n_components = min(self.num_svd_components, tfidf_matrix.shape[0] - 1, tfidf_matrix.shape[1] - 1)
        if n_components <= 0:
            n_components = 1
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.svd.fit(tfidf_matrix)

    def extract_features(self, cv_text: str, cv_experience: float, cv_education: int,
                         job_desc: str, job_min_exp: float, job_required_edu: int,
                         job_skills_list: List[str]) -> np.ndarray:
        """
        Extracts engineered features for a single resume-job pair.
        """
        # 1. Extract CV Skills
        cv_skills = self.skill_extractor.extract_skills(cv_text)

        # 2. IDF-Weighted Skill Overlap
        skill_overlap = compute_weighted_skill_overlap(cv_skills, job_skills_list, self.idf_weights)

        # 3. Experience Difference Features
        # Delta: job_min_exp - cv_experience
        exp_gap = float(job_min_exp - cv_experience)
        exp_gap_capped = max(0.0, exp_gap)  # >0 if CV lacks required experience

        # 4. Education Level Mismatch
        # 0=None, 1=Bachelors, 2=Masters, 3=PhD
        # Negative means underqualified
        edu_gap = float(cv_education - job_required_edu)
        edu_met = 1.0 if edu_gap >= 0 else 0.0

        # 5. LSA Semantic Similarity
        cleaned_cv = clean_text(cv_text)
        cleaned_job = clean_text(job_desc)

        cv_tfidf = self.tfidf_vectorizer.transform([cleaned_cv])
        job_tfidf = self.tfidf_vectorizer.transform([cleaned_job])

        cv_lsa = self.svd.transform(cv_tfidf)
        job_lsa = self.svd.transform(job_tfidf)

        # Cosine Similarity in SVD space
        cv_norm = np.linalg.norm(cv_lsa)
        job_norm = np.linalg.norm(job_lsa)

        if cv_norm > 0 and job_norm > 0:
            lsa_similarity = float(np.dot(cv_lsa, job_lsa.T)[0, 0] / (cv_norm * job_norm))
        else:
            lsa_similarity = 0.0

        # Compile feature vector
        # Feature names mapping:
        # [skill_overlap, exp_gap, exp_gap_capped, edu_gap, edu_met, lsa_similarity]
        features = np.array([
            skill_overlap,
            exp_gap,
            exp_gap_capped,
            edu_gap,
            edu_met,
            lsa_similarity
        ])

        return features

    def prepare_dataset(self, resumes_df: pd.DataFrame, jobs_df: pd.DataFrame, 
                        pair_labels_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepares high-fidelity engineered training matrices from pairs.
        resumes_df: columns [resume_id, raw_text, experience_years, education_level]
        jobs_df: columns [job_id, description, min_experience, required_education, skills_list]
        pair_labels_df: columns [resume_id, job_id, shortlisted]
        """
        X = []
        y = []

        # Convert mappings to dicts for fast lookup
        resumes_dict = resumes_df.set_index('resume_id').to_dict(orient='index')
        jobs_dict = jobs_df.set_index('job_id').to_dict(orient='index')

        for _, row in pair_labels_df.iterrows():
            res_id = row['resume_id']
            job_id = row['job_id']
            label = row['shortlisted']

            if res_id not in resumes_dict or job_id not in jobs_dict:
                continue

            res = resumes_dict[res_id]
            job = jobs_dict[job_id]

            # Parse job skills (if stored as string, convert to list)
            job_skills = job['skills']
            if isinstance(job_skills, str):
                job_skills_list = [s.strip() for s in job_skills.split(',') if s.strip()]
            else:
                job_skills_list = list(job_skills)

            features = self.extract_features(
                cv_text=res['raw_text'],
                cv_experience=res['experience_years'],
                cv_education=res['education_level'],
                job_desc=job['description'],
                job_min_exp=job['min_experience'],
                job_required_edu=job['required_education'],
                job_skills_list=job_skills_list
            )
            X.append(features)
            y.append(label)

        return np.array(X), np.array(y)

    def train(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        Trains the XGBoost fit classifier with optimized hyper-parameters.
        """
        # Determine positive class ratio for class imbalance weighting
        neg_count = np.sum(y == 0)
        pos_count = np.sum(y == 1)
        scale_pos_weight = float(neg_count / pos_count) if pos_count > 0 else 1.0

        # Initialize XGBoost Classifier
        self.model = xgb.XGBClassifier(
            max_depth=4,
            learning_rate=0.05,
            n_estimators=100,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            eval_metric="logloss"
        )

        self.model.fit(X, y)

        # Training evaluations
        train_preds = self.model.predict_proba(X)[:, 1]
        auc_score = roc_auc_score(y, train_preds)
        
        precision, recall, _ = precision_recall_curve(y, train_preds)
        pr_auc = auc(recall, precision)

        return {
            "roc_auc": float(auc_score),
            "pr_auc": float(pr_auc)
        }

    def predict_fit_score(self, cv_text: str, cv_experience: float, cv_education: int,
                          job_desc: str, job_min_exp: float, job_required_edu: int,
                          job_skills_list: List[str]) -> float:
        """
        Returns a calibrated shortlisting probability (0.0 to 1.0) for a CV-job pairing.
        """
        features = self.extract_features(
            cv_text=cv_text,
            cv_experience=cv_experience,
            cv_education=cv_education,
            job_desc=job_desc,
            job_min_exp=job_min_exp,
            job_required_edu=job_required_edu,
            job_skills_list=job_skills_list
        )
        
        # XGBoost predict_proba requires 2D array
        prob = self.model.predict_proba(features.reshape(1, -1))[0, 1]
        return float(prob)

    def get_shap_explanations(self, cv_text: str, cv_experience: float, cv_education: int,
                              job_desc: str, job_min_exp: float, job_required_edu: int,
                              job_skills_list: List[str]) -> Dict[str, float]:
        """
        Computes SHAP feature importance contributions for a specific prediction.
        """
        features = self.extract_features(
            cv_text=cv_text,
            cv_experience=cv_experience,
            cv_education=cv_education,
            job_desc=job_desc,
            job_min_exp=job_min_exp,
            job_required_edu=job_required_edu,
            job_skills_list=job_skills_list
        ).reshape(1, -1)

        import shap
        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(features)

        # Feature Names List
        feature_names = [
            "Skill Overlap Score",
            "Experience Gap (raw)",
            "Required Experience Deficit",
            "Education Gap (raw)",
            "Education Gate Met",
            "Semantic Text Similarity"
        ]

        # Extract SHAP values for the single row
        # shap_values shape can be different depending on binary class representation in XGBoost version
        if isinstance(shap_values, list):
            # Version dependent
            row_shap = shap_values[1][0] if len(shap_values) > 1 else shap_values[0][0]
        elif len(shap_values.shape) == 3:
            row_shap = shap_values[0, :, 1] # shape [n_samples, n_features, n_classes]
        else:
            row_shap = shap_values[0] # shape [n_samples, n_features]

        # Return feature to shap mapping
        explanation = {name: float(val) for name, val in zip(feature_names, row_shap)}
        return explanation

    def save(self, filepath: str):
        joblib.dump({
            'model': self.model,
            'tfidf_vectorizer': self.tfidf_vectorizer,
            'svd': self.svd,
            'num_svd_components': self.num_svd_components,
            'idf_weights': self.idf_weights
        }, filepath)

    @classmethod
    def load(cls, filepath: str) -> 'FitPredictor':
        data = joblib.load(filepath)
        obj = cls(num_svd_components=data['num_svd_components'])
        obj.model = data['model']
        obj.tfidf_vectorizer = data['tfidf_vectorizer']
        obj.svd = data['svd']
        obj.idf_weights = data['idf_weights']
        return obj
