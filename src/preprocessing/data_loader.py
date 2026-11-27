"""
data_loader.py - Dataset Loading & Parsing
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import os
import glob
import logging
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from src.utils.config import (
    TRAIN_FILE, TEST_FILE, CICIDS_DIR, CICIDS_DROP_COLS,
    FEATURE_NAMES, TARGET_COLUMN,
    BINARY_MAP, MULTICLASS_MAP, CICIDS_MULTICLASS_MAP,
    CLASSIFICATION_MODE, TEST_SIZE, RANDOM_STATE
)

logger = logging.getLogger(__name__)


def load_nsl_kdd(train_path: str = None, test_path: str = None) -> tuple:
    """
    Load the NSL-KDD dataset.

    Args:
        train_path: Path to training file. Defaults to config value.
        test_path:  Path to test file. Defaults to config value.

    Returns:
        (df_train, df_test): Raw DataFrames with named columns.
    """
    train_path = train_path or TRAIN_FILE
    test_path  = test_path  or TEST_FILE

    _check_file(train_path)
    _check_file(test_path)

    logger.info(f"Loading training data from: {train_path}")
    df_train = pd.read_csv(train_path, header=None, names=FEATURE_NAMES)

    logger.info(f"Loading test data from: {test_path}")
    df_test  = pd.read_csv(test_path,  header=None, names=FEATURE_NAMES)

    # Drop difficulty level column (not needed for classification)
    df_train.drop(columns=["difficulty_level"], inplace=True, errors="ignore")
    df_test.drop(columns=["difficulty_level"],  inplace=True, errors="ignore")

    logger.info(f"Train shape: {df_train.shape} | Test shape: {df_test.shape}")
    return df_train, df_test


def load_cicids2017(data_dir: str = None, sample_frac: float = None,
                     test_size: float = None) -> tuple:
    """
    Load and combine all CICIDS-2017 CSV files from data/raw/cicids2017/.
    Supports both Kaggle releases (chethuhn/network-intrusion-dataset and
    bertvankeulen/cicids-2017).

    Args:
        data_dir:    Folder containing CICIDS-2017 CSV files. Defaults to config.CICIDS_DIR.
        sample_frac: Optional fraction (0 < f <= 1.0) for faster stratified sampling.
        test_size:   Test split ratio. Defaults to config.TEST_SIZE.

    Returns:
        (df_train, df_test): Cleaned DataFrames with 'label' target column.
    """
    data_dir  = data_dir or CICIDS_DIR
    test_size = test_size or TEST_SIZE

    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(
            f"No CICIDS-2017 CSV files found in: {data_dir}\n"
            "Download from Kaggle (chethuhn/network-intrusion-dataset or "
            "bertvankeulen/cicids-2017) and place the CSV files in data/raw/cicids2017/"
        )

    frames = []
    for path in csv_files:
        logger.info(f"Loading CICIDS-2017 file: {os.path.basename(path)}")
        df_part = pd.read_csv(path, low_memory=False)
        df_part.columns = df_part.columns.str.strip()
        frames.append(df_part)

    df = pd.concat(frames, ignore_index=True)

    if "Label" in df.columns and TARGET_COLUMN not in df.columns:
        df.rename(columns={"Label": TARGET_COLUMN}, inplace=True)

    df.drop(columns=CICIDS_DROP_COLS, inplace=True, errors="ignore")
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(str).str.strip()

    if sample_frac is not None and 0 < sample_frac < 1.0:
        df, _ = train_test_split(
            df, train_size=sample_frac,
            stratify=df[TARGET_COLUMN], random_state=RANDOM_STATE
        )
        logger.info(f"Sampled {sample_frac:.0%} of CICIDS-2017 -> {len(df)} rows")

    df_train, df_test = train_test_split(
        df, test_size=test_size,
        stratify=df[TARGET_COLUMN], random_state=RANDOM_STATE
    )
    logger.info(f"CICIDS-2017 Train shape: {df_train.shape} | Test shape: {df_test.shape}")
    return df_train.reset_index(drop=True), df_test.reset_index(drop=True)


def map_labels(df: pd.DataFrame, mode: str = None, dataset: str = "nsl_kdd") -> pd.DataFrame:
    """
    Map raw attack labels to binary (normal/attack) or multi-class categories.

    Args:
        df:      DataFrame with 'label' column.
        mode:    'binary' or 'multiclass'. Defaults to config.
        dataset: 'nsl_kdd' or 'cicids2017'.

    Returns:
        DataFrame with remapped 'label' column.
    """
    mode = mode or CLASSIFICATION_MODE
    df = df.copy()

    if dataset == "cicids2017":
        if mode == "binary":
            df[TARGET_COLUMN] = df[TARGET_COLUMN].apply(
                lambda x: "normal" if str(x).strip().upper() == "BENIGN" else "attack"
            )
        else:
            df[TARGET_COLUMN] = df[TARGET_COLUMN].map(
                lambda x: CICIDS_MULTICLASS_MAP.get(str(x).strip(), "Web Attack" if "Web Attack" in str(x) else "Unknown")
            )
    else:
        mapping = BINARY_MAP if mode == "binary" else MULTICLASS_MAP
        df[TARGET_COLUMN] = df[TARGET_COLUMN].map(mapping)

    # Warn about unmapped labels
    unmapped = df[TARGET_COLUMN].isna().sum()
    if unmapped > 0:
        logger.warning(f"{unmapped} rows had unmapped labels — filling as 'Unknown'")
        df[TARGET_COLUMN].fillna("Unknown", inplace=True)

    logger.info(f"Label distribution:\n{df[TARGET_COLUMN].value_counts()}")
    return df


def get_class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return class counts and percentages."""
    counts = df[TARGET_COLUMN].value_counts()
    pct    = df[TARGET_COLUMN].value_counts(normalize=True) * 100
    return pd.DataFrame({"Count": counts, "Percentage (%)": pct.round(2)})


def _check_file(path: str):
    """Raise FileNotFoundError if file doesn't exist."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset file not found: {path}\n"
            "Please download NSL-KDD from https://www.unb.ca/cic/datasets/nsl.html "
            "and place it in data/raw/"
        )


# ─── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level="INFO")
    try:
        train, test = load_nsl_kdd()
        train = map_labels(train)
        test  = map_labels(test)
        print(get_class_distribution(train))
    except FileNotFoundError as e:
        print(e)
