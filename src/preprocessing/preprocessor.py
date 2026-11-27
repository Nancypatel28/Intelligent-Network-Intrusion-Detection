"""
preprocessor.py - Data Cleaning, Encoding, Scaling & Train/Test Split
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import (
    LabelEncoder, StandardScaler, MinMaxScaler, OrdinalEncoder
)
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler

from src.utils.config import (
    CATEGORICAL_FEATURES, TARGET_COLUMN,
    TEST_SIZE, RANDOM_STATE
)

logger = logging.getLogger(__name__)


class NIDSPreprocessor:
    """
    Full preprocessing pipeline for the NSL-KDD NIDS dataset.

    Usage:
        prep = NIDSPreprocessor()
        X_train, X_test, y_train, y_test = prep.fit_transform(df_train, df_test)
    """

    def __init__(self, scaler_type: str = "standard"):
        self.scaler_type    = scaler_type
        self.label_encoders = {}
        self.target_encoder = LabelEncoder()
        self.scaler         = None
        self.feature_names  = None
        self.is_fitted      = False

    # ─── Public API ───────────────────────────────────────────────────────────

    def fit_transform(self, df_train: pd.DataFrame, df_test: pd.DataFrame = None,
                      handle_imbalance: str = None) -> tuple:
        """
        Preprocess training (and optionally test) data end-to-end.

        Args:
            df_train:         Training DataFrame.
            df_test:          Test DataFrame (optional).
            handle_imbalance: 'smote', 'undersample', or None.

        Returns:
            If df_test provided: (X_train, X_test, y_train, y_test)
            Else:               (X_train, y_train)
        """
        df_train = self._clean(df_train)

        # Separate features & target
        X_train = df_train.drop(columns=[TARGET_COLUMN])
        y_train = df_train[TARGET_COLUMN]

        # Encode categoricals
        X_train = self._encode_categorical(X_train, fit=True)

        # Encode target labels
        y_train = self.target_encoder.fit_transform(y_train)

        # Scale numerics
        X_train = self._scale(X_train, fit=True)
        self.feature_names = X_train.columns.tolist()
        self.is_fitted = True

        logger.info(f"Train features shape: {X_train.shape}")
        logger.info(f"Classes: {list(self.target_encoder.classes_)}")

        # Handle class imbalance
        if handle_imbalance:
            X_train, y_train = self._handle_imbalance(X_train, y_train, handle_imbalance)

        if df_test is not None:
            df_test  = self._clean(df_test)
            X_test   = df_test.drop(columns=[TARGET_COLUMN])
            y_test   = df_test[TARGET_COLUMN]
            X_test   = self._encode_categorical(X_test, fit=False)
            y_test   = self.target_encoder.transform(y_test)
            X_test   = self._scale(X_test, fit=False)
            logger.info(f"Test features shape: {X_test.shape}")
            return X_train, X_test, y_train, y_test

        return X_train, y_train

    def transform(self, df: pd.DataFrame) -> tuple:
        """Transform new data using fitted preprocessor."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor is not fitted yet. Call fit_transform() first.")
        df    = self._clean(df)
        X     = df.drop(columns=[TARGET_COLUMN], errors="ignore")
        X     = self._encode_categorical(X, fit=False)
        X     = self._scale(X, fit=False)
        return X

    def get_class_names(self) -> list:
        """Return decoded class names."""
        return list(self.target_encoder.classes_)

    # ─── Private Helpers ──────────────────────────────────────────────────────

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove duplicates, infinities, and handle missing values."""
        orig_len = len(df)
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.drop_duplicates()
        df = df.dropna()
        logger.info(f"Cleaned: {orig_len} → {len(df)} rows")
        return df.copy()

    def _encode_categorical(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Label-encode categorical features."""
        X = X.copy()
        for col in CATEGORICAL_FEATURES:
            if col not in X.columns:
                continue
            if fit:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders.get(col)
                if le is None:
                    raise RuntimeError(f"LabelEncoder for '{col}' not found.")
                # Handle unseen categories
                X[col] = X[col].astype(str).apply(
                    lambda v: le.transform([v])[0] if v in le.classes_ else -1
                )
        return X

    def _scale(self, X: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """Standardize or normalize numeric features."""
        if fit:
            if self.scaler_type == "minmax":
                self.scaler = MinMaxScaler()
            else:
                self.scaler = StandardScaler()
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        return pd.DataFrame(X_scaled, columns=X.columns)

    def _handle_imbalance(self, X, y, method: str):
        """Apply SMOTE oversampling or random undersampling."""
        logger.info(f"Handling class imbalance using: {method}")
        if method == "smote":
            sampler = SMOTE(random_state=RANDOM_STATE)
        elif method == "undersample":
            sampler = RandomUnderSampler(random_state=RANDOM_STATE)
        else:
            raise ValueError(f"Unknown imbalance method: {method}")

        X_res, y_res = sampler.fit_resample(X, y)
        logger.info(f"After resampling: {X_res.shape}")
        return X_res, y_res
