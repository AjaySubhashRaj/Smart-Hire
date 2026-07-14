import os
import random
import pandas as pd
import numpy as np

# Ensure target directories exist
os.makedirs("data/raw", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Seed for reproducibility
random.seed(42)
np.random.seed(42)

# Categories
CATEGORIES = ["Data Science", "Software Engineering", "HR", "Finance", "Marketing"]

# Sample skills per category
SKILLS_BY_CAT = {
    "Data Science": ["python", "pandas", "numpy", "scikit-learn", "pytorch", "tensorflow", "sql", "machine learning", "nlp", "tableau"],
    "Software Engineering": ["java", "c#", "c++", "javascript", "typescript", "node.js", "react", "docker", "kubernetes", "git", "aws"],
    "HR": ["excel", "communication", "recruiting", "sourcing", "screening", "talent acquisition", "hris", "payroll"],
    "Finance": ["excel", "accounting", "financial analysis", "forecasting", "sap", "valuation", "taxation", "auditing"],
    "Marketing": ["seo", "sem", "google analytics", "copywriting", "social media", "content strategy", "excel", "branding"]
}

# Template text paragraphs for generation
JOB_TEMPLATES = {
    "Data Science": "We are seeking a senior Data Scientist to build predictive models and analyze large datasets. The ideal candidate will have extensive experience with Python, SQL, and machine learning toolkits. Responsibilities include building NLP pipelines, training neural networks, and deploying models using Docker.",
    "Software Engineering": "Join our engineering team as a Software Engineer. You will design, develop, and maintain robust web applications. Experience with Java, Javascript, Node.js, and modern frontend frameworks like React is required. Familiarity with AWS and CI/CD pipelines is a plus.",
    "HR": "We are looking for an HR Generalist to manage recruitment, sourcing, and employee onboarding. The role involves screening resumes, coordinating interviews, maintaining HRIS systems, and administering payroll.",
    "Finance": "Our finance team is hiring a Financial Analyst to perform budgeting, forecasting, and financial modeling. Strong knowledge of corporate finance, Excel, valuation techniques, and general accounting principles is mandatory.",
    "Marketing": "Seeking a digital Marketing Specialist to lead SEO, SEM, and social media campaigns. Responsibilities include managing google analytics, crafting content strategy, managing social media channels, and driving brand awareness."
}

RESUME_TEMPLATES = {
    "Data Science": "Dedicated Data Scientist with {exp} years of experience. Expert in Python coding, data analysis with Pandas, and training Machine Learning algorithms in Scikit-Learn. Passionate about natural language processing and computer vision. Strong background in SQL databases.",
    "Software Engineering": "Full Stack Software Developer with {exp} years of hands-on experience building web applications. Highly proficient in Java, Javascript, React, and Node.js. Experienced with Docker containers and Git version control on AWS cloud environments.",
    "HR": "Experienced HR Professional with {exp} years in recruiting and talent management. Skilled in screening resumes, employee onboarding, sourcing candidates, and handling employee relations. Proficient in MS Excel and HRIS tools.",
    "Finance": "Corporate Finance Professional with {exp} years of experience in budgeting, forecasting, and financial statement analysis. Strong understanding of GAAP auditing, tax regulations, and investment modeling using advanced Excel.",
    "Marketing": "Digital Marketing Manager with {exp} years of experience leading marketing campaigns. Proficient in SEO, SEM, Google Analytics, and content optimization. Strong copywriter and brand strategist."
}

def generate_data():
    print("Generating mock dataset...")

    # 1. Generate Job Corpus (approx. 100 jobs)
    jobs = []
    for i in range(100):
        cat = random.choice(CATEGORIES)
        job_id = f"JOB_{i:03d}"
        title = f"{cat} Specialist"
        company = f"Company_{random.randint(1, 15)}"
        location = random.choice(["San Francisco", "New York", "Remote", "Chicago", "Seattle"])
        
        # Pick 4-6 skills
        skills_pool = SKILLS_BY_CAT[cat] + ["excel", "git", "communication"] # mixed general skills
        job_skills = list(set(random.sample(skills_pool, k=random.randint(4, 7))))
        
        min_exp = float(random.randint(1, 8))
        max_exp = min_exp + float(random.randint(2, 6))
        
        salary_low = min_exp * 15000 + random.randint(-5000, 5000)
        salary_high = max_exp * 20000 + random.randint(-5000, 5000)
        
        req_edu = random.choices([1, 2, 3], weights=[0.6, 0.3, 0.1])[0] # 1=Bachelors, 2=Masters, 3=PhD
        
        desc = JOB_TEMPLATES[cat] + " Keywords: " + ", ".join(job_skills)

        jobs.append({
            "job_id": job_id,
            "title": title,
            "company": company,
            "location": location,
            "skills": ", ".join(job_skills),
            "description": desc,
            "min_experience": min_exp,
            "max_experience": max_exp,
            "salary_low": salary_low,
            "salary_high": salary_high,
            "required_education": req_edu
        })
    
    jobs_df = pd.DataFrame(jobs)
    jobs_df.to_csv("data/raw/jobs.csv", index=False)
    print(f"Jobs CSV written. Shape: {jobs_df.shape}")

    # 2. Generate Resumes (approx. 200 resumes)
    resumes = []
    for i in range(200):
        cat = random.choice(CATEGORIES)
        res_id = f"RES_{i:03d}"
        exp = random.randint(0, 10)
        edu = random.choices([1, 2, 3], weights=[0.5, 0.4, 0.1])[0]
        
        skills_pool = SKILLS_BY_CAT[cat] + ["excel", "communication"]
        res_skills = list(set(random.sample(skills_pool, k=random.randint(3, 6))))

        # Embed PII elements to test scrubber
        name = f"Candidate_{i}"
        email = f"candidate_{i}@gmail.com"
        phone = f"+1-{random.randint(100,999)}-{random.randint(100,999)}-{random.randint(1000,9999)}"
        
        raw_text = f"Name: {name}\nEmail: {email}\nPhone: {phone}\nAddress: 123 Main St, USA\n\n"
        raw_text += RESUME_TEMPLATES[cat].format(exp=exp) + " Technical Skills: " + ", ".join(res_skills) + "."
        
        resumes.append({
            "resume_id": res_id,
            "category": cat,
            "raw_text": raw_text,
            "skills": ", ".join(res_skills),
            "experience_years": float(exp),
            "education_level": edu
        })
        
    resumes_df = pd.DataFrame(resumes)
    resumes_df.to_csv("data/raw/resumes.csv", index=False)
    print(f"Resumes CSV written. Shape: {resumes_df.shape}")

    # 3. Generate Training Pair Labels (Model B)
    # We pair resumes with jobs and create labels based on overlapping criteria:
    # shortlisted if matching category, experience gap is small, and skill overlap is high.
    pairs = []
    for i in range(len(resumes)):
        res_row = resumes[i]
        
        # Pick 5 random jobs to pair with
        sampled_jobs = random.sample(jobs, k=5)
        for job_row in sampled_jobs:
            res_skills = set(res_row['skills'].split(", "))
            job_skills = set(job_row['skills'].split(", "))
            
            # Simple calculations for deterministic likelihood
            same_cat = 1 if res_row['category'] in job_row['title'] else 0
            skill_overlap = len(res_skills.intersection(job_skills)) / len(job_skills)
            exp_met = 1 if res_row['experience_years'] >= job_row['min_experience'] else 0
            edu_met = 1 if res_row['education_level'] >= job_row['required_education'] else 0
            
            # Formulate score
            match_score = (same_cat * 0.4) + (skill_overlap * 0.3) + (exp_met * 0.15) + (edu_met * 0.15)
            
            # Label
            shortlisted = 1 if match_score > 0.55 else 0
            
            pairs.append({
                "resume_id": res_row['resume_id'],
                "job_id": job_row['job_id'],
                "shortlisted": shortlisted
            })
            
    pairs_df = pd.DataFrame(pairs)
    pairs_df.to_csv("data/raw/pair_labels.csv", index=False)
    print(f"Pairs CSV written. Shape: {pairs_df.shape}")

if __name__ == "__main__":
    generate_data()
