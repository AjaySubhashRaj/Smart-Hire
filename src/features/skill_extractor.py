import re
import numpy as np
import pandas as pd
from typing import List, Set, Dict

# Standard list of skills we look for, normalized.
# We map variations to a canonical name.
SKILL_DICTIONARY = {
    'python': 'python',
    'java': 'java',
    'cplusplus': 'c++',
    'c++': 'c++',
    'csharp': 'c#',
    'c#': 'c#',
    'javascript': 'javascript',
    'js': 'javascript',
    'typescript': 'typescript',
    'ts': 'typescript',
    'golang': 'go',
    'go lang': 'go',
    'go': 'go',
    'rust': 'rust',
    'ruby': 'ruby',
    'php': 'php',
    'html': 'html',
    'css': 'css',
    'sql': 'sql',
    'nosql': 'nosql',
    'mongodb': 'mongodb',
    'mongo': 'mongodb',
    'postgresql': 'postgresql',
    'postgres': 'postgresql',
    'mysql': 'mysql',
    'redis': 'redis',
    'oracle': 'oracle',
    'react': 'react',
    'reactjs': 'react',
    'angular': 'angular',
    'angularjs': 'angular',
    'vue': 'vue',
    'vuejs': 'vue',
    'node': 'node.js',
    'nodejs': 'node.js',
    'node.js': 'node.js',
    'django': 'django',
    'flask': 'flask',
    'fastapi': 'fastapi',
    'spring': 'spring',
    'springboot': 'spring boot',
    'spring boot': 'spring boot',
    'docker': 'docker',
    'kubernetes': 'kubernetes',
    'k8s': 'kubernetes',
    'aws': 'aws',
    'amazon web services': 'aws',
    'gcp': 'gcp',
    'google cloud': 'gcp',
    'azure': 'azure',
    'git': 'git',
    'github': 'git',
    'jenkins': 'jenkins',
    'terraform': 'terraform',
    'ansible': 'ansible',
    'machine learning': 'machine learning',
    'ml': 'machine learning',
    'deep learning': 'deep learning',
    'dl': 'deep learning',
    'nlp': 'nlp',
    'natural language processing': 'nlp',
    'computer vision': 'computer vision',
    'cv': 'computer vision',
    'pytorch': 'pytorch',
    'tensorflow': 'tensorflow',
    'keras': 'keras',
    'pandas': 'pandas',
    'numpy': 'numpy',
    'scikit-learn': 'scikit-learn',
    'scikit learn': 'scikit-learn',
    'sklearn': 'scikit-learn',
    'spark': 'spark',
    'hadoop': 'hadoop',
    'tableau': 'tableau',
    'powerbi': 'power bi',
    'power bi': 'power bi',
    'excel': 'excel',
    'shap': 'shap',
    'faiss': 'faiss',
    'annoy': 'annoy'
}

class SkillExtractor:
    def __init__(self, skill_dict: Dict[str, str] = SKILL_DICTIONARY):
        self.skill_dict = skill_dict
        # Precompute regexes for multi-word skills to match them in raw text
        self.multi_word_skills = [k for k in skill_dict.keys() if ' ' in k or '+' in k or '#' in k or '.' in k]
        
    def extract_skills(self, text: str) -> List[str]:
        """
        Extract normalized skills from raw text by matching against SKILL_DICTIONARY.
        """
        if not text:
            return []
        
        text_lower = text.lower()
        extracted = set()

        # 1. Match multi-word skills first (e.g. "machine learning", "spring boot") using regex
        for skill_key in self.multi_word_skills:
            pattern = r'\b' + re.escape(skill_key) + r'\b'
            if re.search(pattern, text_lower):
                extracted.add(self.skill_dict[skill_key])

        # 2. Tokenize text to check for single-word skills
        # Split on non-alphanumeric except + and # and . (to support c++, c#, node.js)
        tokens = re.findall(r'[a-zA-Z0-9+#.]+', text_lower)
        for token in tokens:
            if token in self.skill_dict:
                extracted.add(self.skill_dict[token])

        return sorted(list(extracted))

def compute_idf_weights(job_skills_series: pd.Series) -> Dict[str, float]:
    """
    Compute Inverse Document Frequency (IDF) weights for each skill based on job listings.
    job_skills_series: A Series where each entry is a list of skills or a comma-separated string of skills.
    """
    total_docs = len(job_skills_series)
    if total_docs == 0:
        return {}

    skill_counts = {}
    for doc in job_skills_series:
        if isinstance(doc, str):
            doc_skills = [s.strip() for s in doc.split(",") if s.strip()]
        elif isinstance(doc, list):
            doc_skills = doc
        else:
            continue
            
        for s in set(doc_skills):
            skill_counts[s] = skill_counts.get(s, 0) + 1

    idf_weights = {}
    for skill, count in skill_counts.items():
        # Standard smoothing: log(1 + N / n)
        idf_weights[skill] = np.log(1 + total_docs / count)
        
    return idf_weights

def compute_weighted_skill_overlap(cv_skills: List[str], job_skills: List[str], idf_weights: Dict[str, float]) -> float:
    """
    Compute the IDF-weighted skill overlap score between a resume and a job description.
    """
    if not job_skills:
        return 0.0
        
    intersection = set(cv_skills).intersection(set(job_skills))
    if not intersection:
        return 0.0
        
    # Sum the IDF weights of matching skills
    # If a skill has no IDF precalculated, default to 1.0 (average importance)
    numerator = sum(idf_weights.get(s, 1.0) for s in intersection)
    denominator = sum(idf_weights.get(s, 1.0) for s in job_skills)
    
    if denominator == 0:
        return 0.0
        
    return numerator / denominator
