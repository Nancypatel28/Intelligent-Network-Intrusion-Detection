"""
ensemble_models.py - Ensemble & Boosting Models for NIDS
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import logging
import joblib
import os
import numpy as np
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
from src.utils.config import MODEL_PARAMS, MODELS_DIR, CV_FOLDS

logger = logging.getLogger(__name__)


class EnsembleModels:
    """
    XGBoost, AdaBoost, and Gradient Boosting classifiers.
    """

    MODEL_MAP = {
        "xgboost":           XGBClassifier,
        "adaboost":          AdaBoostClassifier,
        "gradient_boosting": GradientBoostingClassifier
    }

    def __init__(self):
        self.models  = {}
        self.trained = {}

    def build_all(self) -> dict:
        for name, cls in self.MODEL_MAP.items():
            params = MODEL_PARAMS.get(name, {})
            # XGBoost: remove unsupported params for newer versions
            if name == "xgboost":
                params.pop("use_label_encoder", None)
            self.models[name] = cls(**params)
            logger.info(f"Built ensemble model: {name}")
        return self.models

    def train(self, name: str, X_train, y_train) -> object:
        if name not in self.models:
            self.build_all()
        logger.info(f"Training {name}...")
        self.models[name].fit(X_train, y_train)
        self.trained[name] = True
        logger.info(f"Training complete: {name}")
        return self.models[name]

    def train_all(self, X_train, y_train) -> dict:
        self.build_all()
        for name in self.models:
            self.train(name, X_train, y_train)
        return self.models

    def predict(self, name: str, X) -> np.ndarray:
        return self.models[name].predict(X)

    def cross_validate(self, name: str, X, y) -> dict:
        model = self.models.get(name)
        if model is None:
            self.build_all()
            model = self.models[name]
        scores = cross_val_score(model, X, y,
                                  cv=CV_FOLDS,
                                  scoring="f1_weighted",
                                  n_jobs=-1)
        result = {
            "model":   name,
            "cv_mean": round(scores.mean(), 4),
            "cv_std":  round(scores.std(), 4)
        }
        logger.info(f"CV [{name}]: mean={result['cv_mean']:.4f} ± {result['cv_std']:.4f}")
        return result

    def get_feature_importance(self, name: str, feature_names: list) -> dict:
        """Get feature importances (XGBoost / GradientBoosting)."""
        model = self.models.get(name)
        if model is None:
            raise ValueError(f"Model '{name}' not trained yet.")
        if hasattr(model, "feature_importances_"):
            importances = dict(zip(feature_names, model.feature_importances_))
            return dict(sorted(importances.items(), key=lambda x: x[1], reverse=True))
        raise AttributeError(f"Model '{name}' has no feature_importances_ attribute.")

    def save_model(self, name: str, path: str = None):
        path = path or os.path.join(MODELS_DIR, f"{name}.pkl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.models[name], path)
        logger.info(f"Saved: {path}")

    def load_model(self, name: str, path: str = None):
        path = path or os.path.join(MODELS_DIR, f"{name}.pkl")
        self.models[name] = joblib.load(path)
        return self.models[name]

    def save_all(self):
        for name in self.trained:
            self.save_model(name)
