"""
main.py - Full ML Pipeline Runner
Project: Intelligent Network Intrusion Detection Using Machine Learning

Usage:
    python main.py                          # Run full pipeline (multiclass)
    python main.py --mode binary            # Binary classification
    python main.py --models rf xgboost      # Specific models only
    python main.py --no-dl                  # Skip deep learning
"""

import os
import sys
import argparse
import logging
import warnings
warnings.filterwarnings("ignore")

# ─── Ensure src is on path ───────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils.helpers import setup_logging, print_banner, save_results_to_json
from src.utils.config import CLASSIFICATION_MODE, MODELS_DIR
from src.preprocessing.data_loader import load_nsl_kdd, load_cicids2017, map_labels
from src.preprocessing.preprocessor import NIDSPreprocessor
from src.preprocessing.feature_engineering import FeatureSelector
from src.models.classical_models import ClassicalModels
from src.models.ensemble_models import EnsembleModels
from src.evaluation.evaluator import ModelEvaluator
from src.visualization.plotter import (
    plot_class_distribution, plot_feature_importance, plot_training_history
)

logger = setup_logging()
os.makedirs(MODELS_DIR, exist_ok=True)


def parse_args():
    p = argparse.ArgumentParser(description="NIDS ML Pipeline")
    p.add_argument("--dataset", default="nsl_kdd", choices=["nsl_kdd", "cicids2017"],
                   help="Dataset to use: nsl_kdd or cicids2017")
    p.add_argument("--sample-frac", type=float, default=None,
                   help="Optional stratified sample fraction for CICIDS-2017 (e.g. 0.1)")
    p.add_argument("--mode",    default="multiclass", choices=["binary", "multiclass"])
    p.add_argument("--models",  nargs="+",
                   default=["logistic_regression", "decision_tree",
                            "random_forest", "svm", "knn",
                            "xgboost", "adaboost", "gradient_boosting"])
    p.add_argument("--no-dl",   action="store_true", help="Skip deep learning models")
    p.add_argument("--balance", default=None, choices=["smote", "undersample"],
                   help="Handle class imbalance")
    return p.parse_args()


def main():
    args = parse_args()

    print_banner("🛡️  Intelligent Network Intrusion Detection Using Machine Learning")
    logger.info(f"Dataset: {args.dataset} | Classification mode: {args.mode}")

    # ─── 1. Load Data ─────────────────────────────────────────────────────────
    logger.info("Step 1: Loading dataset...")
    if args.dataset == "cicids2017":
        df_train, df_test = load_cicids2017(sample_frac=args.sample_frac)
    else:
        df_train, df_test = load_nsl_kdd()
    df_train = map_labels(df_train, mode=args.mode, dataset=args.dataset)
    df_test  = map_labels(df_test,  mode=args.mode, dataset=args.dataset)

    # ─── 2. EDA Quick Stats ───────────────────────────────────────────────────
    logger.info("Step 2: Exploratory Data Analysis...")
    plot_class_distribution(df_train, title="Training Set — Class Distribution")

    # ─── 3. Preprocessing ─────────────────────────────────────────────────────
    logger.info("Step 3: Preprocessing...")
    prep = NIDSPreprocessor(scaler_type="standard")
    X_train, X_test, y_train, y_test = prep.fit_transform(
        df_train, df_test, handle_imbalance=args.balance
    )
    class_names = prep.get_class_names()
    n_features  = X_train.shape[1]
    n_classes   = len(class_names)
    logger.info(f"Classes: {class_names}")

    # ─── 4. Feature Importance ────────────────────────────────────────────────
    logger.info("Step 4: Feature importance analysis...")
    fs = FeatureSelector()
    importance_df = fs.get_feature_importance_df(X_train, y_train)
    plot_feature_importance(importance_df, top_n=15)

    # ─── 5. Train Classical Models ────────────────────────────────────────────
    logger.info("Step 5: Training classical models...")
    classical = ClassicalModels()
    evaluator = ModelEvaluator(class_names=class_names)
    all_results = {}

    CLASSICAL = ["logistic_regression", "decision_tree", "random_forest", "svm", "knn"]
    ENSEMBLE  = ["xgboost", "adaboost", "gradient_boosting"]

    classical_names = [m for m in args.models if m in CLASSICAL]
    ensemble_names  = [m for m in args.models if m in ENSEMBLE]

    for name in classical_names:
        classical.build_model(name)
        classical.train(name, X_train, y_train)
        y_pred = classical.predict(name, X_test)
        metrics = evaluator.evaluate(name, y_test, y_pred)
        evaluator.print_classification_report(name, y_test, y_pred)
        evaluator.plot_confusion_matrix(name, y_test, y_pred)
        classical.save_model(name)
        all_results[name] = metrics

    # ─── 6. Train Ensemble Models ─────────────────────────────────────────────
    if ensemble_names:
        logger.info("Step 6: Training ensemble models...")
        ensemble = EnsembleModels()
        for name in ensemble_names:
            ensemble.build_all()
            ensemble.train(name, X_train, y_train)
            y_pred = ensemble.predict(name, X_test)
            metrics = evaluator.evaluate(name, y_test, y_pred)
            evaluator.print_classification_report(name, y_test, y_pred)
            evaluator.plot_confusion_matrix(name, y_test, y_pred)
            ensemble.save_model(name)
            all_results[name] = metrics

    # ─── 7. Deep Learning ─────────────────────────────────────────────────────
    if not args.no_dl:
        logger.info("Step 7: Training deep learning models...")
        from src.models.deep_learning import LSTMModel, MLPModel
        import numpy as np
        X_tr = X_train.values if hasattr(X_train, "values") else X_train
        X_te = X_test.values  if hasattr(X_test,  "values") else X_test

        # MLP
        try:
            mlp = MLPModel(n_features=n_features, n_classes=n_classes)
            mlp.build()
            mlp.train(X_tr, y_train, X_val=X_te, y_val=y_test)
            y_pred_mlp = mlp.predict(X_te)
            metrics    = evaluator.evaluate("MLP", y_test, y_pred_mlp)
            evaluator.print_classification_report("MLP", y_test, y_pred_mlp)
            evaluator.plot_confusion_matrix("MLP", y_test, y_pred_mlp)
            plot_training_history(mlp.history, model_name="MLP")
            mlp.save()
            all_results["MLP"] = metrics
        except Exception as e:
            logger.error(f"MLP training failed: {e}")

        # LSTM
        try:
            lstm = LSTMModel(n_features=n_features, n_classes=n_classes)
            lstm.build()
            lstm.train(X_tr, y_train, X_val=X_te, y_val=y_test)
            y_pred_lstm = lstm.predict(X_te)
            metrics     = evaluator.evaluate("LSTM", y_test, y_pred_lstm)
            evaluator.print_classification_report("LSTM", y_test, y_pred_lstm)
            evaluator.plot_confusion_matrix("LSTM", y_test, y_pred_lstm)
            plot_training_history(lstm.history, model_name="LSTM")
            lstm.save()
            all_results["LSTM"] = metrics
        except Exception as e:
            logger.error(f"LSTM training failed: {e}")

    # ─── 8. Final Comparison ──────────────────────────────────────────────────
    logger.info("Step 8: Generating model comparison report...")
    comparison_df = evaluator.compare_models()
    evaluator.plot_model_comparison()
    save_results_to_json(all_results)

    print_banner("✅  Pipeline Complete! Check reports/ and models/saved/ for outputs.")


if __name__ == "__main__":
    main()
