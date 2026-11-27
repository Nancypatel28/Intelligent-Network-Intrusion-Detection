"""
evaluator.py - Model Evaluation Metrics & Reports
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, classification_report,
    confusion_matrix, roc_curve, auc
)
from sklearn.preprocessing import label_binarize
from itertools import cycle
from src.utils.config import FIGURES_DIR, RESULTS_DIR

logger = logging.getLogger(__name__)
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


class ModelEvaluator:
    """
    Compute and report all evaluation metrics for NIDS classifiers.
    """

    def __init__(self, class_names: list):
        self.class_names = class_names
        self.results     = {}

    def evaluate(self, model_name: str, y_true, y_pred, y_proba=None) -> dict:
        """
        Full evaluation for one model.

        Args:
            model_name: Display name of the model.
            y_true:     Ground truth labels (integer-encoded).
            y_pred:     Predicted labels.
            y_proba:    Predicted probabilities (n_samples × n_classes) for ROC-AUC.

        Returns:
            dict of metrics.
        """
        acc  = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)

        # Detection Rate & False Alarm Rate (binary friendly)
        # For multi-class: macro DR = mean recall, FAR computed per class
        dr  = rec
        far = 1.0 - precision_score(y_true, y_pred, average="macro", zero_division=0)

        metrics = {
            "Model":           model_name,
            "Accuracy":        round(acc, 4),
            "Precision":       round(prec, 4),
            "Recall (DR)":     round(rec, 4),
            "F1-Score":        round(f1, 4),
            "FAR":             round(far, 4)
        }

        if y_proba is not None:
            try:
                roc_auc = roc_auc_score(
                    y_true, y_proba,
                    multi_class="ovr", average="weighted"
                )
                metrics["ROC-AUC"] = round(roc_auc, 4)
            except Exception as e:
                logger.warning(f"ROC-AUC computation failed: {e}")

        self.results[model_name] = metrics
        logger.info(f"[{model_name}] Acc={acc:.4f} | P={prec:.4f} | R={rec:.4f} | F1={f1:.4f}")
        return metrics

    def print_classification_report(self, model_name: str, y_true, y_pred):
        """Print and return sklearn classification report."""
        report = classification_report(
            y_true, y_pred,
            target_names=self.class_names,
            zero_division=0
        )
        print(f"\n{'='*60}")
        print(f"Classification Report — {model_name}")
        print('='*60)
        print(report)
        return report

    def plot_confusion_matrix(self, model_name: str, y_true, y_pred,
                               normalize: bool = True, save: bool = True):
        """Plot and optionally save confusion matrix heatmap."""
        cm = confusion_matrix(y_true, y_pred)
        if normalize:
            cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
            fmt = ".2f"
        else:
            fmt = "d"

        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm, annot=True, fmt=fmt,
            xticklabels=self.class_names,
            yticklabels=self.class_names,
            cmap="Blues"
        )
        plt.title(f"Confusion Matrix — {model_name}")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
        plt.tight_layout()

        if save:
            path = os.path.join(FIGURES_DIR, f"cm_{model_name.replace(' ', '_')}.png")
            plt.savefig(path, dpi=150)
            logger.info(f"Confusion matrix saved: {path}")
        plt.show()

    def plot_roc_curves(self, model_name: str, y_true, y_proba, save: bool = True):
        """Plot multi-class ROC curves (One-vs-Rest)."""
        n_classes = len(self.class_names)
        y_bin     = label_binarize(y_true, classes=list(range(n_classes)))

        fpr, tpr, roc_auc_vals = {}, {}, {}
        for i in range(n_classes):
            fpr[i], tpr[i], _ = roc_curve(y_bin[:, i], y_proba[:, i])
            roc_auc_vals[i]   = auc(fpr[i], tpr[i])

        plt.figure(figsize=(10, 7))
        colors = cycle(["navy", "red", "darkorange", "green", "purple"])
        for i, color in zip(range(n_classes), colors):
            plt.plot(fpr[i], tpr[i], color=color, lw=2,
                     label=f"{self.class_names[i]} (AUC = {roc_auc_vals[i]:.3f})")

        plt.plot([0, 1], [0, 1], "k--", lw=1)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title(f"ROC Curves — {model_name}")
        plt.legend(loc="lower right")
        plt.tight_layout()

        if save:
            path = os.path.join(FIGURES_DIR, f"roc_{model_name.replace(' ', '_')}.png")
            plt.savefig(path, dpi=150)
            logger.info(f"ROC curves saved: {path}")
        plt.show()

    def compare_models(self, save: bool = True) -> pd.DataFrame:
        """
        Generate a comparison table of all evaluated models.
        """
        if not self.results:
            raise RuntimeError("No models evaluated yet. Call evaluate() first.")

        df = pd.DataFrame(self.results.values())
        df.sort_values("F1-Score", ascending=False, inplace=True)
        df.reset_index(drop=True, inplace=True)

        print("\n" + "="*70)
        print("MODEL COMPARISON TABLE")
        print("="*70)
        print(df.to_string(index=False))

        if save:
            path = os.path.join(RESULTS_DIR, "model_comparison.csv")
            df.to_csv(path, index=False)
            logger.info(f"Comparison table saved: {path}")
        return df

    def plot_model_comparison(self, save: bool = True):
        """Bar chart comparing model F1 scores."""
        df = pd.DataFrame(self.results.values())
        df.sort_values("F1-Score", ascending=False, inplace=True)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))

        # Accuracy & F1 comparison
        x = range(len(df))
        axes[0].bar(x, df["Accuracy"], label="Accuracy", alpha=0.7)
        axes[0].bar(x, df["F1-Score"], label="F1-Score", alpha=0.7)
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(df["Model"], rotation=45, ha="right")
        axes[0].set_title("Accuracy & F1 Score Comparison")
        axes[0].set_ylim([0, 1])
        axes[0].legend()

        # Precision / Recall
        axes[1].bar(x, df["Precision"],   label="Precision", alpha=0.7)
        axes[1].bar(x, df["Recall (DR)"], label="Recall",    alpha=0.7)
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(df["Model"], rotation=45, ha="right")
        axes[1].set_title("Precision & Recall Comparison")
        axes[1].set_ylim([0, 1])
        axes[1].legend()

        plt.tight_layout()
        if save:
            path = os.path.join(FIGURES_DIR, "model_comparison_bar.png")
            plt.savefig(path, dpi=150)
            logger.info(f"Comparison chart saved: {path}")
        plt.show()
