"""
feature_engineering.py - Feature Selection & Importance Analysis
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import logging
import numpy as np
import pandas as pd
from sklearn.feature_selection import (
    SelectKBest, chi2, mutual_info_classif,
    RFE, SelectFromModel
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA

logger = logging.getLogger(__name__)


class FeatureSelector:
    """
    Feature selection methods for NIDS.

    Methods:
      - select_k_best: Univariate statistical test
      - mutual_info:   Mutual information-based selection
      - rfe:           Recursive Feature Elimination
      - random_forest: Feature importance from RF
      - pca:           Principal Component Analysis
    """

    def __init__(self):
        self.selected_features = None
        self.selector = None

    def select_k_best(self, X: pd.DataFrame, y, k: int = 20) -> pd.DataFrame:
        """Select top-k features using chi2 (requires non-negative values)."""
        from sklearn.preprocessing import MinMaxScaler
        X_pos = MinMaxScaler().fit_transform(X)
        self.selector = SelectKBest(score_func=chi2, k=k)
        X_new = self.selector.fit_transform(X_pos, y)
        mask  = self.selector.get_support()
        self.selected_features = X.columns[mask].tolist()
        logger.info(f"SelectKBest selected {k} features: {self.selected_features}")
        return pd.DataFrame(X_new, columns=self.selected_features)

    def mutual_info_select(self, X: pd.DataFrame, y, k: int = 20) -> pd.DataFrame:
        """Select features using mutual information."""
        self.selector = SelectKBest(score_func=mutual_info_classif, k=k)
        X_new = self.selector.fit_transform(X, y)
        mask  = self.selector.get_support()
        self.selected_features = X.columns[mask].tolist()
        logger.info(f"MutualInfo selected {k} features: {self.selected_features}")
        return pd.DataFrame(X_new, columns=self.selected_features)

    def random_forest_importance(self, X: pd.DataFrame, y,
                                  threshold: float = 0.01) -> pd.DataFrame:
        """Select features based on Random Forest importance."""
        rf = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        importances = pd.Series(rf.feature_importances_, index=X.columns)
        importances.sort_values(ascending=False, inplace=True)

        selected = importances[importances >= threshold].index.tolist()
        self.selected_features = selected
        logger.info(f"RF Importance selected {len(selected)} features")
        logger.info(f"Top 10 features:\n{importances.head(10)}")
        return X[selected], importances

    def pca_reduction(self, X: pd.DataFrame, n_components: float = 0.95) -> np.ndarray:
        """
        Reduce dimensionality using PCA.

        Args:
            n_components: If float, retain this fraction of variance.
                          If int, use that many components.
        """
        self.selector = PCA(n_components=n_components, random_state=42)
        X_pca = self.selector.fit_transform(X)
        explained = self.selector.explained_variance_ratio_.sum()
        logger.info(f"PCA: {X_pca.shape[1]} components explain {explained:.2%} variance")
        return X_pca

    def get_feature_importance_df(self, X: pd.DataFrame, y) -> pd.DataFrame:
        """Return full feature importance table."""
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        importance_df = pd.DataFrame({
            "Feature":    X.columns,
            "Importance": rf.feature_importances_
        }).sort_values("Importance", ascending=False).reset_index(drop=True)
        importance_df["Rank"] = importance_df.index + 1
        return importance_df
