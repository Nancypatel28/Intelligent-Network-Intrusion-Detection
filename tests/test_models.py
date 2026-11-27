"""
test_models.py - Unit Tests for ML Models
"""

import pytest
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sklearn.datasets import make_classification
from src.models.classical_models import ClassicalModels
from src.models.ensemble_models import EnsembleModels


def get_dummy_data():
    """Generate synthetic classification data."""
    X, y = make_classification(
        n_samples=500, n_features=20, n_classes=4,
        n_informative=10, random_state=42
    )
    split = 400
    return X[:split], X[split:], y[:split], y[split:]


class TestClassicalModels:

    def test_build_all(self):
        cm = ClassicalModels()
        models = cm.build_all()
        assert len(models) == 5

    def test_train_predict_rf(self):
        X_tr, X_te, y_tr, y_te = get_dummy_data()
        cm = ClassicalModels()
        cm.build_model("random_forest")
        cm.train("random_forest", X_tr, y_tr)
        preds = cm.predict("random_forest", X_te)
        assert len(preds) == len(y_te)
        assert all(p in [0, 1, 2, 3] for p in preds)

    def test_train_predict_dt(self):
        X_tr, X_te, y_tr, y_te = get_dummy_data()
        cm = ClassicalModels()
        cm.build_model("decision_tree")
        cm.train("decision_tree", X_tr, y_tr)
        preds = cm.predict("decision_tree", X_te)
        assert len(preds) == len(y_te)

    def test_save_load(self, tmp_path):
        X_tr, X_te, y_tr, y_te = get_dummy_data()
        cm = ClassicalModels()
        cm.build_model("decision_tree")
        cm.train("decision_tree", X_tr, y_tr)
        path = str(tmp_path / "dt.pkl")
        cm.save_model("decision_tree", path)
        cm2 = ClassicalModels()
        cm2.load_model("decision_tree", path)
        preds = cm2.predict("decision_tree", X_te)
        assert len(preds) == len(y_te)


class TestEnsembleModels:

    def test_xgboost_train(self):
        X_tr, X_te, y_tr, y_te = get_dummy_data()
        em = EnsembleModels()
        em.build_all()
        em.train("xgboost", X_tr, y_tr)
        preds = em.predict("xgboost", X_te)
        assert len(preds) == len(y_te)

    def test_adaboost_train(self):
        X_tr, X_te, y_tr, y_te = get_dummy_data()
        em = EnsembleModels()
        em.build_all()
        em.train("adaboost", X_tr, y_tr)
        preds = em.predict("adaboost", X_te)
        assert len(preds) == len(y_te)
