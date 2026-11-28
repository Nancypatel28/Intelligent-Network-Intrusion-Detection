"""
classical_models.py - Classical Machine Learning Models for NIDS
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import logging
import joblib
import os
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, GridSearchCV, RandomizedSearchCV
from src.utils.config import MODEL_PARAMS, MODELS_DIR, RANDOM_STATE, CV_FOLDS

logger = logging.getLogger(__name__)


class ClassicalModels:
    """
    Train, evaluate, save, and load classical ML classifiers.

    Available models:
        - Logistic Regression
        - Decision Tree
        - Random Forest
        - Support Vector Machine (SVM)
        - K-Nearest Neighbors (KNN)
    """

    MODEL_MAP = {
        "logistic_regression": LogisticRegression,
        "decision_tree":       DecisionTreeClassifier,
        "random_forest":       RandomForestClassifier,
        "svm":                 SVC,
        "knn":                 KNeighborsClassifier
    }

    def __init__(self):
        self.models   = {}
        self.trained  = {}

    def build_all(self) -> dict:
        """Instantiate all classical models with config parameters."""
        for name, cls in self.MODEL_MAP.items():
            params = MODEL_PARAMS.get(name, {})
            self.models[name] = cls(**params)
            logger.info(f"Built model: {name}")
        return self.models

    def build_model(self, name: str):
        """Instantiate a single model by name."""
        if name not in self.MODEL_MAP:
            raise ValueError(f"Unknown model: {name}. Choose from {list(self.MODEL_MAP.keys())}")
        params = MODEL_PARAMS.get(name, {})
        self.models[name] = self.MODEL_MAP[name](**params)
        return self.models[name]

    def train(self, name: str, X_train, y_train) -> object:
        """
        Train a model.

        Args:
            name:    Model name key.
            X_train: Training features.
            y_train: Training labels.

        Returns:
            Fitted model object.
        """
        if name not in self.models:
            self.build_model(name)

        logger.info(f"Training {name}...")
        self.models[name].fit(X_train, y_train)
        self.trained[name] = True
        logger.info(f"Training complete: {name}")
        return self.models[name]

    def train_all(self, X_train, y_train) -> dict:
        """Train all built models."""
        self.build_all()
        for name in self.models:
            self.train(name, X_train, y_train)
        return self.models

    def predict(self, name: str, X) -> np.ndarray:
        """Return predictions for model by name."""
        return self.models[name].predict(X)

    def cross_validate(self, name: str, X, y) -> dict:
        """
        Run k-fold cross-validation.

        Returns:
            dict with mean, std of CV scores.
        """
        model = self.models.get(name) or self.build_model(name)
        scores = cross_val_score(model, X, y,
                                  cv=CV_FOLDS,
                                  scoring="f1_weighted",
                                  n_jobs=-1)
        result = {
            "model":   name,
            "cv_mean": round(scores.mean(), 4),
            "cv_std":  round(scores.std(), 4),
            "scores":  scores
        }
        logger.info(f"CV [{name}]: mean={result['cv_mean']:.4f} ± {result['cv_std']:.4f}")
        return result

    def hyperparameter_tune(self, name: str, X_train, y_train, param_grid: dict) -> object:
        """
        GridSearchCV hyperparameter tuning.

        Args:
            name:       Model name.
            param_grid: Grid of hyperparameters to search.

        Returns:
            Best estimator.
        """
        model = self.MODEL_MAP[name]()
        gs = GridSearchCV(model, param_grid,
                           cv=CV_FOLDS,
                           scoring="f1_weighted",
                           n_jobs=-1,
                           verbose=1)
        gs.fit(X_train, y_train)
        logger.info(f"Best params for {name}: {gs.best_params_}")
        logger.info(f"Best CV score: {gs.best_score_:.4f}")
        self.models[name] = gs.best_estimator_
        return gs.best_estimator_

    def randomized_search_tune(self, name: str, X_train, y_train,
                               param_distributions: dict, n_iter: int = 8) -> dict:
        """
        RandomizedSearchCV hyperparameter tuning.

        Returns:
            dict with best_estimator, best_params, best_score.
        """
        model = self.MODEL_MAP[name]()
        rs = RandomizedSearchCV(
            model, param_distributions,
            n_iter=n_iter, cv=3, scoring="f1_weighted",
            n_jobs=-1, random_state=RANDOM_STATE,
        )
        rs.fit(X_train, y_train)
        self.models[name] = rs.best_estimator_
        self.trained[name] = True
        return {
            "best_estimator": rs.best_estimator_,
            "best_params": rs.best_params_,
            "best_score": round(float(rs.best_score_), 4),
        }

    def save_model(self, name: str, path: str = None):
        """Serialize model to disk using joblib."""
        path = path or os.path.join(MODELS_DIR, f"{name}.pkl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.models[name], path)
        logger.info(f"Model saved: {path}")

    def load_model(self, name: str, path: str = None):
        """Load a serialized model from disk."""
        path = path or os.path.join(MODELS_DIR, f"{name}.pkl")
        self.models[name] = joblib.load(path)
        logger.info(f"Model loaded: {path}")
        return self.models[name]

    def save_all(self):
        """Save all trained models."""
        for name in self.trained:
            self.save_model(name)

    def get_model(self, name: str):
        """Return model object."""
        return self.models.get(name)
