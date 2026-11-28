"""
explainer.py - Explainable AI (XAI) using SHAP for NIDS Predictions
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def explain_prediction(model, X_row: pd.DataFrame, pred_class_idx: int,
                       top_n: int = 8) -> pd.DataFrame:
    """
    Compute feature contributions explaining why `model` predicted `pred_class_idx`
    for a single flow `X_row`.

    Uses SHAP TreeExplainer for tree-based models, falling back to
    feature-importance * |scaled_value| when SHAP is unavailable or unsupported.

    Returns:
        DataFrame with columns ['Feature', 'Value', 'Contribution', 'Direction']
        sorted by absolute contribution descending.
    """
    feature_names = list(X_row.columns) if hasattr(X_row, "columns") else [
        f"f_{i}" for i in range(X_row.shape[1])
    ]
    vals = X_row.iloc[0].values if hasattr(X_row, "iloc") else X_row[0]
    shap_vals = None

    try:
        import shap
        explainer = shap.TreeExplainer(model)
        sv = explainer.shap_values(X_row)

        if isinstance(sv, list):
            shap_vals = np.asarray(sv[pred_class_idx])[0]
        else:
            arr = np.asarray(sv)
            if arr.ndim == 3:
                shap_vals = arr[0, :, pred_class_idx]
            elif arr.ndim == 2:
                shap_vals = arr[0]
    except Exception as e:
        logger.debug(f"SHAP TreeExplainer fallback ({e})")

    if shap_vals is None:
        if hasattr(model, "feature_importances_"):
            imp = np.asarray(model.feature_importances_)
            shap_vals = imp * np.sign(vals) * (np.abs(vals) + 0.1)
        elif hasattr(model, "coef_"):
            coef = np.asarray(model.coef_)
            c_row = coef[pred_class_idx] if coef.ndim > 1 and pred_class_idx < coef.shape[0] else coef[0]
            shap_vals = c_row * vals
        else:
            shap_vals = np.abs(vals) * 0.01

    df_exp = pd.DataFrame({
        "Feature": feature_names,
        "Value": np.round(vals, 3),
        "Contribution": np.round(shap_vals, 4),
    })
    df_exp["Abs"] = df_exp["Contribution"].abs()
    df_exp["Direction"] = np.where(df_exp["Contribution"] >= 0, "Supports", "Opposes")
    df_exp = df_exp.sort_values("Abs", ascending=False).head(top_n).drop(columns=["Abs"])
    return df_exp.reset_index(drop=True)
