"""
app.py - REST API for NIDS Prediction Service
Project: Intelligent Network Intrusion Detection Using Machine Learning

Run:  python deployment/api/app.py
Test: POST http://localhost:5000/predict
"""

import os
import sys
import joblib
import logging
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
from datetime import datetime

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from src.utils.config import MODELS_DIR, FEATURE_NAMES, CATEGORICAL_FEATURES
from src.preprocessing.preprocessor import NIDSPreprocessor

app = Flask(__name__)
logger = logging.getLogger(__name__)

# ─── Load model at startup ────────────────────────────────────────────────────
MODEL_PATH = os.path.join(MODELS_DIR, "random_forest.pkl")
PREP_PATH  = os.path.join(MODELS_DIR, "preprocessor.pkl")

model = None
prep  = None

def load_artifacts():
    global model, prep
    try:
        model = joblib.load(MODEL_PATH)
        prep  = joblib.load(PREP_PATH)
        logger.info("Model & preprocessor loaded successfully.")
    except FileNotFoundError as e:
        logger.error(f"Model files not found: {e}. Train models first with main.py")

load_artifacts()


# ─── Health Check ─────────────────────────────────────────────────────────────
@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":    "ok",
        "model":     "Random Forest NIDS",
        "timestamp": datetime.utcnow().isoformat()
    })


# ─── Single Prediction ────────────────────────────────────────────────────────
@app.route("/predict", methods=["POST"])
def predict():
    """
    Predict attack type for a single network flow.

    Request body (JSON):
    {
        "duration": 0,
        "protocol_type": "tcp",
        "service": "http",
        "flag": "SF",
        "src_bytes": 215,
        "dst_bytes": 45076,
        ... (all 41 NSL-KDD features)
    }

    Response:
    {
        "prediction": "Normal",
        "confidence": 0.98,
        "probabilities": {"Normal": 0.98, "DoS": 0.01, ...}
    }
    """
    if model is None or prep is None:
        return jsonify({"error": "Model not loaded. Run training first."}), 503

    try:
        data = request.get_json(force=True)
        df   = pd.DataFrame([data])

        # Align columns
        feature_cols = [f for f in FEATURE_NAMES if f not in ["label", "difficulty_level"]]
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0

        X = prep.transform(df)
        pred_encoded = model.predict(X)[0]
        pred_label   = prep.target_encoder.inverse_transform([pred_encoded])[0]

        result = {
            "prediction": pred_label,
            "timestamp":  datetime.utcnow().isoformat()
        }

        # Confidence (if available)
        if hasattr(model, "predict_proba"):
            proba  = model.predict_proba(X)[0]
            result["confidence"]    = round(float(proba.max()), 4)
            result["probabilities"] = {
                cls: round(float(p), 4)
                for cls, p in zip(prep.get_class_names(), proba)
            }

        return jsonify(result)

    except Exception as e:
        logger.exception("Prediction error")
        return jsonify({"error": str(e)}), 400


# ─── Batch Prediction ─────────────────────────────────────────────────────────
@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """
    Predict for multiple flows. Request: { "records": [ {...}, {...} ] }
    """
    if model is None:
        return jsonify({"error": "Model not loaded."}), 503
    try:
        data    = request.get_json(force=True)
        records = data.get("records", [])
        df      = pd.DataFrame(records)

        feature_cols = [f for f in FEATURE_NAMES if f not in ["label", "difficulty_level"]]
        for col in feature_cols:
            if col not in df.columns:
                df[col] = 0

        X     = prep.transform(df)
        preds = model.predict(X)
        labels = prep.target_encoder.inverse_transform(preds).tolist()

        return jsonify({
            "count":       len(labels),
            "predictions": labels
        })
    except Exception as e:
        logger.exception("Batch prediction error")
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    app.run(host="0.0.0.0", port=5000, debug=True)
