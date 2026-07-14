import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pandas as pd
from src.features.skill_extractor import SkillExtractor, compute_weighted_skill_overlap
from src.models.recommend import SmartRecommender

def test_skill_extraction():
    extractor = SkillExtractor()
    raw_text = "Highly experienced in Python, ReactJS, Machine Learning, and Spring Boot."
    extracted = extractor.extract_skills(raw_text)
    
    # Check that skills are extracted and normalized properly
    assert "python" in extracted
    assert "react" in extracted
    assert "machine learning" in extracted
    assert "spring boot" in extracted

def test_idf_weighted_skill_overlap():
    cv_skills = ["python", "pandas", "scikit-learn"]
    job_skills = ["python", "java", "sql"]
    
    # Rare skill gets higher weight
    idf_weights = {
        "python": 0.5,
        "pandas": 1.2,
        "scikit-learn": 1.5,
        "java": 1.0,
        "sql": 0.8
    }
    
    overlap = compute_weighted_skill_overlap(cv_skills, job_skills, idf_weights)
    
    # Expected overlap = idf("python") / (idf("python") + idf("java") + idf("sql"))
    expected = 0.5 / (0.5 + 1.0 + 0.8)
    assert abs(overlap - expected) < 1e-6

def test_recommender_integration():
    # Mock data setup
    jobs = pd.DataFrame([
        {
            "job_id": "JOB_001",
            "title": "Data Scientist",
            "company": "TechCorp",
            "location": "San Francisco",
            "skills": "python, machine learning, sql",
            "description": "Building machine learning models with python.",
            "min_experience": 2.0,
            "required_education": 2
        },
        {
            "job_id": "JOB_002",
            "title": "Java Backend Developer",
            "company": "JavaSoft",
            "location": "Remote",
            "skills": "java, spring, mysql",
            "description": "Backend services using Java and Spring boot.",
            "min_experience": 4.0,
            "required_education": 1
        }
    ])
    
    recommender = SmartRecommender(num_clusters=2)
    recommender.fit(jobs)
    
    # Python-centric CV
    cv_text = "I am a Data Scientist experienced in Python, machine learning, and writing sql queries."
    recs = recommender.recommend(cv_text, cv_experience=3.0, cv_location="San Francisco", top_n=2)
    
    assert len(recs) == 2
    # The first recommended job must be Data Scientist due to high textual matching & skill overlap
    assert recs.iloc[0]['title'] == "Data Scientist"
