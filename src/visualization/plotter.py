"""
plotter.py - Visualization Functions for NIDS Project
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from src.utils.config import FIGURES_DIR, TARGET_COLUMN

logger = logging.getLogger(__name__)
os.makedirs(FIGURES_DIR, exist_ok=True)

# Set consistent style
plt.rcParams.update({
    "figure.dpi":    120,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.facecolor": "white"
})


def plot_class_distribution(df: pd.DataFrame, title: str = "Class Distribution",
                              save: bool = True):
    """Bar chart of attack category distribution."""
    counts = df[TARGET_COLUMN].value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Count plot
    axes[0].bar(counts.index, counts.values, color=sns.color_palette("Set2"))
    axes[0].set_title(title)
    axes[0].set_xlabel("Class")
    axes[0].set_ylabel("Count")
    axes[0].tick_params(axis="x", rotation=30)
    for i, v in enumerate(counts.values):
        axes[0].text(i, v + 0.5, str(v), ha="center", fontsize=9)

    # Pie chart
    axes[1].pie(counts.values, labels=counts.index,
                autopct="%1.1f%%", startangle=90,
                colors=sns.color_palette("Set2"))
    axes[1].set_title("Class Proportion")

    plt.tight_layout()
    _save(fig, "class_distribution.png", save)


def plot_correlation_heatmap(df: pd.DataFrame, save: bool = True):
    """Heatmap of numeric feature correlations."""
    numeric_df = df.select_dtypes(include=np.number).drop(columns=[TARGET_COLUMN], errors="ignore")
    corr = numeric_df.corr()

    plt.figure(figsize=(18, 14))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="coolwarm",
                center=0, annot=False, linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    _save(plt.gcf(), "correlation_heatmap.png", save)


def plot_feature_importance(importance_df: pd.DataFrame,
                             top_n: int = 20, save: bool = True):
    """Horizontal bar chart of top-N most important features."""
    top = importance_df.head(top_n)
    plt.figure(figsize=(10, 6))
    sns.barplot(x="Importance", y="Feature", data=top,
                palette="viridis_r")
    plt.title(f"Top {top_n} Feature Importances (Random Forest)")
    plt.xlabel("Importance Score")
    plt.tight_layout()
    _save(plt.gcf(), "feature_importance.png", save)


def plot_training_history(history, model_name: str = "Model", save: bool = True):
    """Plot training/validation accuracy and loss curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history.history["accuracy"],     label="Train Accuracy")
    axes[0].plot(history.history.get("val_accuracy", []), label="Val Accuracy")
    axes[0].set_title(f"{model_name} — Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()

    axes[1].plot(history.history["loss"],     label="Train Loss")
    axes[1].plot(history.history.get("val_loss", []), label="Val Loss")
    axes[1].set_title(f"{model_name} — Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()

    plt.tight_layout()
    _save(fig, f"training_history_{model_name}.png", save)


def plot_attack_per_protocol(df: pd.DataFrame, save: bool = True):
    """Stacked bar of attack types grouped by protocol."""
    ct = pd.crosstab(df["protocol_type"], df[TARGET_COLUMN])
    ct.plot(kind="bar", stacked=True, figsize=(10, 5),
            colormap="tab10")
    plt.title("Attack Types by Protocol")
    plt.xlabel("Protocol Type")
    plt.ylabel("Count")
    plt.legend(title="Class", bbox_to_anchor=(1.05, 1))
    plt.tight_layout()
    _save(plt.gcf(), "attack_by_protocol.png", save)


def plot_boxplot_features(df: pd.DataFrame, features: list,
                           save: bool = True):
    """Box plots for selected features grouped by class."""
    n = len(features)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]
    for ax, feat in zip(axes, features):
        df.boxplot(column=feat, by=TARGET_COLUMN, ax=ax)
        ax.set_title(feat)
        ax.set_xlabel("")
    plt.suptitle("Feature Distributions by Class")
    plt.tight_layout()
    _save(fig, "boxplots.png", save)


def _save(fig, filename: str, save: bool):
    """Helper to save figure."""
    if save:
        path = os.path.join(FIGURES_DIR, filename)
        fig.savefig(path, dpi=150, bbox_inches="tight")
        logger.info(f"Figure saved: {path}")
    plt.close(fig) if save else plt.show()
