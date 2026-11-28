"""
test_api.py - Unit Tests for Flask REST API (deployment/api/app.py)
"""

import os
import sys
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import deployment.api.app as api_module


class DummyTargetEncoder:
    classes_ = np.array(["Normal", "DoS"])

    def inverse_transform(self, arr):
        return np.array([self.classes_[int(i)] for i in arr])


class DummyPreprocessor:
    target_encoder = DummyTargetEncoder()

    def get_class_names(self):
        return ["Normal", "DoS"]

    def transform(self, df):
        return np.zeros((len(df), 41))


class DummyModel:
    def predict(self, X):
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X):
        return np.tile([0.92, 0.08], (len(X), 1))


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(api_module, "model", DummyModel())
    monkeypatch.setattr(api_module, "prep", DummyPreprocessor())
    api_module.app.config["TESTING"] = True
    return api_module.app.test_client()


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "ok"


def test_predict_single(client):
    payload = {
        "duration": 0,
        "protocol_type": "tcp",
        "service": "http",
        "flag": "SF",
        "src_bytes": 215,
        "dst_bytes": 45076,
    }
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["prediction"] == "Normal"
    assert "confidence" in data
    assert data["probabilities"]["Normal"] == 0.92


def test_predict_batch(client):
    payload = {
        "records": [
            {"protocol_type": "tcp", "service": "http", "flag": "SF", "src_bytes": 215},
            {"protocol_type": "icmp", "service": "eco_i", "flag": "SF", "src_bytes": 1032},
        ]
    }
    resp = client.post("/predict/batch", json=payload)
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["count"] == 2
    assert len(data["predictions"]) == 2
