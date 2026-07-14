import os
import joblib
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from src.features.build_features import clean_text

class CalibratedResumeClassifier:
    def __init__(self):
        # We use a Pipeline combining vectorizer and calibrated classifier
        self.pipeline = None
        self.vectorizer = None
        self.classifier = None
        self.classes_ = None

    def train(self, texts: List[str], labels: List[str]) -> Dict[str, Any]:
        """
        Trains and calibrates a LinearSVC classifier on TF-IDF representation of resume texts.
        """
        # 1. Clean texts
        cleaned_texts = [clean_text(t) for t in texts]

        # 2. Vectorize using TF-IDF (1-3 ngrams, capped at 5000 features for small dataset)
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 3),
            max_features=5000,
            sublinear_tf=True
        )

        # 3. Base classifier - Linear Support Vector Classifier with balanced class weights
        base_clf = LinearSVC(
            C=1.0,
            class_weight='balanced',
            random_state=42,
            max_iter=5000
        )

        # 4. Platt Scaling Calibration: fits a logistic regression over SVM decision values
        # We use cv=3 (stratified) to calibrate without overfitting
        self.classifier = CalibratedClassifierCV(
            estimator=base_clf,
            method='sigmoid',
            cv=3
        )

        # 5. Build pipeline
        self.pipeline = Pipeline([
            ('vectorizer', self.vectorizer),
            ('classifier', self.classifier)
        ])

        # 6. Fit pipeline
        self.pipeline.fit(cleaned_texts, labels)
        self.classes_ = self.classifier.classes_

        # Calculate train performance
        predictions = self.pipeline.predict(cleaned_texts)
        accuracy = np.mean(predictions == np.array(labels))

        return {
            "train_accuracy": float(accuracy),
            "classes": list(self.classes_)
        }

    def predict_probabilities(self, text: str) -> List[Tuple[str, float]]:
        """
        Returns calibrated probabilities for all classes, sorted in descending order.
        """
        cleaned = clean_text(text)
        # Predict probability distribution
        probs = self.pipeline.predict_proba([cleaned])[0]
        
        # Zip classes with probabilities and sort
        results = sorted(
            zip(self.classes_, probs),
            key=lambda x: x[1],
            reverse=True
        )
        return [(str(cls), float(prob)) for cls, prob in results]

    def get_explaining_keywords(self, text: str, category: str, top_n: int = 5) -> List[Tuple[str, float]]:
        """
        Retrieves the top features driving the classification towards a target category.
        """
        cleaned = clean_text(text)
        
        # Transform document text to vector space
        x_vec = self.vectorizer.transform([cleaned])
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Find features present in the text (non-zero TF-IDF values)
        non_zero_indices = x_vec.nonzero()[1]
        if len(non_zero_indices) == 0:
            return []

        # Find the base LinearSVC coefficients for the target class
        # CalibratedClassifierCV has calib_estimators_
        # Each calibrated estimator has its own base estimator
        # We'll average the coefficients across the folded estimators
        base_coefficients = np.zeros(len(feature_names))
        estimators = getattr(self.classifier, 'calibrated_classifiers_', None) or getattr(self.classifier, 'calibrated_estimators_')
        for calib_est in estimators:
            # base_estimator contains the fitted LinearSVC
            svc = calib_est.estimator
            class_idx = list(self.classes_).index(category)
            
            # LinearSVC coef_ shape depends on whether it's binary or multi-class
            if len(self.classes_) == 2:
                # Binary classification has coef_ of shape (1, n_features)
                coef = svc.coef_[0] if class_idx == 1 else -svc.coef_[0]
            else:
                coef = svc.coef_[class_idx]
            base_coefficients += coef

        base_coefficients /= len(estimators)

        # Calculate term contributions: TF-IDF value * model weight
        contributions = []
        for idx in non_zero_indices:
            word = feature_names[idx]
            tfidf_val = x_vec[0, idx]
            weight = base_coefficients[idx]
            contrib = tfidf_val * weight
            contributions.append((word, float(contrib)))

        # Sort by contribution (positive drives towards the class)
        contributions = sorted(contributions, key=lambda x: x[1], reverse=True)
        return contributions[:top_n]

    def save(self, filepath: str):
        joblib.dump({
            'pipeline': self.pipeline,
            'classes': self.classes_
        }, filepath)

    @classmethod
    def load(cls, filepath: str) -> 'CalibratedResumeClassifier':
        data = joblib.load(filepath)
        obj = cls()
        obj.pipeline = data['pipeline']
        obj.vectorizer = obj.pipeline.named_steps['vectorizer']
        obj.classifier = obj.pipeline.named_steps['classifier']
        obj.classes_ = data['classes']
        return obj
