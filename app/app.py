import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pdfplumber
import docx2txt

# Set workspace root path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.features.pii_scrubber import PIIScrubber
from src.features.build_features import clean_text
from src.models.calibration import CalibratedResumeClassifier
from src.models.fit_predictor import FitPredictor
from src.models.recommend import SmartRecommender
from utils.error_handling import validate_uploaded_file, validate_extracted_text
from utils.visualization import render_category_probabilities_chart, render_shap_explanation_chart

# Page config
st.set_page_config(
    page_title="SmartHire Engine",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling
st.markdown("""
<style>
    .main {
        background-color: #f8fafc;
    }
    .stAlert {
        border-radius: 8px;
    }
    .metric-card {
        background-color: white;
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px -1px rgba(0,0,0,0.05), 0 2px 4px -1px rgba(0,0,0,0.03);
        border: 1px solid #e2e8f0;
        text-align: center;
    }
    .metric-value {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1e3a8a;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #64748b;
        margin-top: 5px;
    }
    .section-title {
        color: #1e293b;
        font-size: 1.5rem;
        font-weight: 600;
        border-bottom: 2px solid #e2e8f0;
        padding-bottom: 8px;
        margin-top: 25px;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)

# Cache load models for responsiveness
@st.cache_resource
def load_models():
    """
    Loads serialized models. Returns None if training was not executed.
    """
    try:
        classifier = CalibratedResumeClassifier.load("models/classifier.pkl")
        recommender = joblib.load("models/recommender.pkl")
        fit_predictor = FitPredictor.load("models/fit_predictor.pkl")
        return classifier, recommender, fit_predictor
    except Exception as e:
        st.error(f"Error loading model files: {e}. Make sure to run the training pipeline first.")
        return None, None, None

def extract_text_from_file(uploaded_file) -> str:
    """
    Extracts text from PDF, DOCX, or TXT uploads.
    """
    ext = os.path.splitext(uploaded_file.name)[1].lower()
    text = ""
    try:
        if ext == ".txt":
            text = str(uploaded_file.read(), 'utf-8', errors='ignore')
        elif ext == ".pdf":
            with pdfplumber.open(uploaded_file) as pdf:
                pages_text = [page.extract_text() for page in pdf.pages if page.extract_text()]
                text = "\n".join(pages_text)
        elif ext == ".docx":
            # Saves temporarily to extract
            temp_path = f"temp_upload_{uploaded_file.name}"
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            text = docx2txt.process(temp_path)
            if os.path.exists(temp_path):
                os.remove(temp_path)
    except Exception as e:
        st.error(f"Failed to read file contents: {e}")
    return text

def main():
    # Sidebar
    st.sidebar.image("https://img.icons8.com/clouds/200/manager.png", width=120)
    st.sidebar.title("SmartHire Portal")
    st.sidebar.markdown("---")
    
    st.sidebar.subheader("Candidate Information")
    cv_loc = st.sidebar.text_input("Preferred Location", value="San Francisco")
    cv_exp = st.sidebar.slider("Years of Experience", min_value=0.0, max_value=25.0, value=3.0, step=0.5)
    cv_edu = st.sidebar.selectbox(
        "Highest Education Level",
        options=[(1, "Bachelors"), (2, "Masters"), (3, "PhD")],
        format_func=lambda x: x[1]
    )[0] # extracts value (1, 2, or 3)

    # Title
    st.title("💼 SmartHire Engine")
    st.markdown("##### Production-Grade Resume-to-Job Classifier, Recommender, and Career Guidance Engine")
    st.markdown("---")

    # Load trained models
    classifier, recommender, fit_predictor = load_models()
    
    if not classifier:
        st.info("💡 To initialize the application, please run the training pipeline first using python standard commands in your workspace.")
        return

    # File Uploader
    uploaded_file = st.file_uploader("Upload Resume (PDF, DOCX, TXT)", type=["pdf", "docx", "txt"])

    if uploaded_file is not None:
        # Validate file size & extension
        is_valid, err_msg = validate_uploaded_file(uploaded_file.name, uploaded_file.size)
        if not is_valid:
            st.error(err_msg)
            return

        # Extract & validate text
        with st.spinner("Extracting resume contents..."):
            raw_text = extract_text_from_file(uploaded_file)
            
        is_text_valid, text_err = validate_extracted_text(raw_text)
        if not is_text_valid:
            st.error(text_err)
            return

        # Initialize PII Scrubber
        scrubber = PIIScrubber(use_spacy=False)
        with st.spinner("Redacting Personally Identifiable Information (PII)..."):
            scrubbed_text = scrubber.scrub(raw_text)

        # Main Layout split in two columns
        col1, col2 = st.columns([1, 1.2])

        with col1:
            st.markdown('<div class="section-title">Anonymization & Classification</div>', unsafe_allow_html=True)
            
            # Show sanitized text sample (collapsible)
            with st.expander("View PII Sanitized Resume (Ethics Audit Log)"):
                st.text_area("PII Redacted Text", value=scrubbed_text[:1000] + "\n\n[Truncated for view...]", height=200, disabled=True)
            
            # Classify Resume Category
            probs = classifier.predict_probabilities(scrubbed_text)
            top_cat, top_prob = probs[0]
            
            # Display primary category card
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{top_cat}</div>
                <div class="metric-label">Predicted Role Domain Profile (Calibrated Confidence: {top_prob*100:.1f}%)</div>
            </div>
            """, unsafe_allow_html=True)
            
            # Sub-category probabilities chart
            chart_bytes = render_category_probabilities_chart(probs)
            st.image(chart_bytes, use_column_width=True)

            # Core supporting keywords
            st.markdown("##### Dominant Keywords Driving Domain Matching")
            keywords = classifier.get_explaining_keywords(scrubbed_text, top_cat, top_n=5)
            if keywords:
                for word, weight in keywords:
                    st.markdown(f"- **{word}** *(feature weight: {weight:+.3f})*")
            else:
                st.markdown("*No dominant keywords found (uniform matching).*")

        with col2:
            st.markdown('<div class="section-title">Hybrid Match Job Recommendations</div>', unsafe_allow_html=True)
            
            # Retrieve recommendations using hybrid engine
            top_recommendations = recommender.recommend(
                cv_text=scrubbed_text,
                cv_experience=cv_exp,
                cv_location=cv_loc,
                top_n=5
            )
            
            if top_recommendations.empty:
                st.info("No matching jobs found in database.")
                return
            
            # Clean dataframe for display
            display_df = top_recommendations[['title', 'company', 'location', 'min_experience', 'match_score']].copy()
            display_df['match_score'] = display_df['match_score'].apply(lambda x: f"{x*100:.1f}%")
            display_df.rename(columns={
                'title': 'Job Title',
                'company': 'Company',
                'location': 'Location',
                'min_experience': 'Req. Experience',
                'match_score': 'Score'
            }, inplace=True)
            
            st.dataframe(display_df, use_column_width=True, hide_index=True)

            # Active Job detail selector
            st.markdown('<div class="section-title">Detailed Fit Analysis & Career Guidance</div>', unsafe_allow_html=True)
            selected_job_title = st.selectbox(
                "Select a recommended job to run deep fit analysis:",
                options=top_recommendations['title'].tolist()
            )
            
            # Get selected job record
            job_row = top_recommendations[top_recommendations['title'] == selected_job_title].iloc[0]
            
            # Run Model B Fit Predictor
            skills_list = [s.strip() for s in job_row['skills'].split(",") if s.strip()]
            fit_score = fit_predictor.predict_fit_score(
                cv_text=scrubbed_text,
                cv_experience=cv_exp,
                cv_education=cv_edu,
                job_desc=job_row['description'],
                job_min_exp=job_row['min_experience'],
                job_required_edu=job_row['required_education'],
                job_skills_list=skills_list
            )
            
            # Metric Card for Shortlist Likelihood
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{fit_score*100:.1f}%</div>
                <div class="metric-label">Recruiter Shortlisting Likelihood (Calibrated Classifier Prediction)</div>
            </div>
            """, unsafe_allow_html=True)
            
            # SHAP Explanations
            shap_vals = fit_predictor.get_shap_explanations(
                cv_text=scrubbed_text,
                cv_experience=cv_exp,
                cv_education=cv_edu,
                job_desc=job_row['description'],
                job_min_exp=job_row['min_experience'],
                job_required_edu=job_row['required_education'],
                job_skills_list=skills_list
            )
            shap_bytes = render_shap_explanation_chart(shap_vals)
            st.image(shap_bytes, use_column_width=True)

            # Skill Gap Report
            st.markdown("#### Centroid-Contrast Skill-Gap Analysis")
            report = recommender.extract_skill_gap_report(scrubbed_text, int(job_row['cluster_id']))
            
            st.markdown(f"**Target Market Cluster Fit Confidence**: `{report['fit_confidence']*100:.1f}%`")
            
            col_gap1, col_gap2 = st.columns(2)
            
            with col_gap1:
                st.markdown("##### 🚨 Missing Must-Haves (Priority 1)")
                if report['missing_must_have']:
                    for skill in report['missing_must_have']:
                        st.markdown(f"- <span style='color:#e74c3c; font-weight:bold;'>{skill}</span>", unsafe_allow_html=True)
                else:
                    st.success("✅ All core skills met!")

                st.markdown("##### 💡 Missing Nice-to-Haves (Priority 2)")
                if report['missing_nice_to_have']:
                    for skill in report['missing_nice_to_have']:
                        st.markdown(f"- {skill}")
                else:
                    st.success("✅ Match on all differentiator skills!")

            with col_gap2:
                st.markdown("##### 🚀 Emerging & Niche Technologies")
                if report['missing_emerging']:
                    for skill in report['missing_emerging']:
                        st.markdown(f"- <span style='color:#3498db; font-style:italic;'>{skill}</span>", unsafe_allow_html=True)
                else:
                    st.markdown("*None identified/already matching.*")

if __name__ == "__main__":
    main()
