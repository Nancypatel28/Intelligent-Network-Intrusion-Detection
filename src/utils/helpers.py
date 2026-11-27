"""
helpers.py - Utility Functions
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import os
import time
import logging
import json
import numpy as np
import pandas as pd
from datetime import datetime
from src.utils.config import LOG_FORMAT, LOG_LEVEL, RESULTS_DIR

logger = logging.getLogger(__name__)


def setup_logging(level: str = None) -> logging.Logger:
    """Configure root logger with console + optional file handler."""
    level = level or LOG_LEVEL
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format=LOG_FORMAT
    )
    return logging.getLogger("NIDS")


def timer(func):
    """Decorator: logs execution time of a function."""
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        logger.info(f"⏱ {func.__name__} completed in {elapsed:.2f}s")
        return result
    return wrapper


def save_results_to_csv(results: dict, filename: str = None):
    """
    Save evaluation results dict to CSV.

    Args:
        results:  Dict of model_name → metrics_dict.
        filename: Output filename (auto-timestamped if None).
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)
    filename = filename or f"results_{_timestamp()}.csv"
    path = os.path.join(RESULTS_DIR, filename)
    df = pd.DataFrame(results).T
    df.to_csv(path)
    logger.info(f"Results saved: {path}")
    return path


def save_results_to_json(results: dict, filename: str = None):
    """Save evaluation results to JSON."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    filename = filename or f"results_{_timestamp()}.json"
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "w") as f:
        json.dump(results, f, indent=4, default=_json_serializer)
    logger.info(f"Results JSON saved: {path}")
    return path


def print_banner(title: str):
    """Print a formatted banner in the console."""
    line = "=" * 65
    print(f"\n{line}")
    print(f"  {title}")
    print(f"{line}\n")


def numpy_to_python(obj):
    """Convert numpy types to native Python for JSON serialization."""
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


def _timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _json_serializer(obj):
    return numpy_to_python(obj)
