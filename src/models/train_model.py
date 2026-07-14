import os
import pandas as pd
import numpy as np
import joblib
import logging

from src.data.schemas import JobCorpusSchema, ResumeCorpusSchema
from src.features.pii_scrubber import PIIScrubber
from src.models.calibration import CalibratedResumeClassifier
from src.models.fit_predictor import FitPredictor
from src.models.recommend import SmartRecommender

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    logger.info("Initializing SmartHire model training pipeline...")
    
    # 1. Load raw data
    if not (os.path.exists("data/raw/jobs.csv") and os.path.exists("data/raw/resumes.csv")):
        logger.error("Raw data files not found. Run generate_mock_data.py first.")
        return

    jobs_df = pd.read_csv("data/raw/jobs.csv")
    resumes_df = pd.read_csv("data/raw/resumes.csv")
    pair_labels_df = pd.read_csv("data/raw/pair_labels.csv")

    # 2. Schema Validation using Pandera
    logger.info("Validating schemas...")
    try:
        JobCorpusSchema.validate(jobs_df)
        ResumeCorpusSchema.validate(resumes_df)
        logger.info("Schema validation successful.")
    except Exception as e:
        logger.error(f"Schema validation failed: {e}")
        raise e

    # 3. PII Scrubbing (for demo training data, although mock data has it, we run it to test pipelines)
    logger.info("Scrubbing PII from resumes...")
    # Initialize PII Scrubber without SpaCy for speed/compatibility in terminal runs
    scrubber = PIIScrubber(use_spacy=False)
    resumes_df['cleaned_text'] = resumes_df['raw_text'].apply(lambda x: scrubber.scrub(x))

    # 4. Train Model A: Resume Category Classifier
    logger.info("Training Model A: Resume Category Classifier...")
    classifier = CalibratedResumeClassifier()
    clf_metrics = classifier.train(
        texts=resumes_df['cleaned_text'].tolist(),
        labels=resumes_df['category'].tolist()
    )
    logger.info(f"Model A trained successfully. Metrics: {clf_metrics}")
    
    os.makedirs("models", exist_ok=True)
    classifier.save("models/classifier.pkl")
    logger.info("Saved Model A classifier to models/classifier.pkl")

    # 5. Fit Retrieval / Recommendation Engine
    logger.info("Fitting SmartRecommender...")
    recommender = SmartRecommender(num_clusters=5)
    recommender.fit(jobs_df)
    
    # Save the recommender state
    joblib.dump(recommender, "models/recommender.pkl")
    logger.info("Saved SmartRecommender state to models/recommender.pkl")

    # 6. Train Model B: Fit Predictor
    logger.info("Training Model B: Fit Predictor...")
    fit_pred = FitPredictor(num_svd_components=30)
    
    # Pass fit_predictor the IDF weights calculated by the recommender
    fit_pred.idf_weights = recommender.idf_weights
    
    # Fit the LSA space
    fit_pred.fit_lsa_space(jobs_df['description'].tolist())
    
    # Prepare pairwise dataset
    X, y = fit_pred.prepare_dataset(resumes_df, jobs_df, pair_labels_df)
    logger.info(f"Dataset prepared. Features shape: {X.shape}, labels shape: {y.shape}")
    
    fit_metrics = fit_pred.train(X, y)
    logger.info(f"Model B trained successfully. Metrics: {fit_metrics}")
    
    fit_pred.save("models/fit_predictor.pkl")
    logger.info("Saved Model B FitPredictor to models/fit_predictor.pkl")
    
    logger.info("Model training pipeline completed successfully!")

if __name__ == "__main__":
    main()
