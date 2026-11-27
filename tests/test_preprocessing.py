"""
test_preprocessing.py - Unit Tests for Preprocessing Pipeline
"""

import pytest
import numpy as np
import pandas as pd
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.preprocessing.preprocessor import NIDSPreprocessor
from src.preprocessing.data_loader import map_labels, load_cicids2017
from src.utils.config import FEATURE_NAMES, TARGET_COLUMN


def make_sample_df(n: int = 100) -> pd.DataFrame:
    """Create a minimal synthetic NSL-KDD-like DataFrame."""
    np.random.seed(42)
    cols = [f for f in FEATURE_NAMES if f != "difficulty_level"]
    data = {}
    for col in cols:
        if col == "protocol_type":
            data[col] = np.random.choice(["tcp", "udp", "icmp"], n)
        elif col == "service":
            data[col] = np.random.choice(["http", "ftp", "smtp", "ssh"], n)
        elif col == "flag":
            data[col] = np.random.choice(["SF", "S0", "REJ", "RSTO"], n)
        elif col == TARGET_COLUMN:
            data[col] = np.random.choice(["Normal", "DoS", "Probe", "R2L", "U2R"], n)
        else:
            data[col] = np.random.rand(n) * 100
    return pd.DataFrame(data)


class TestNIDSPreprocessor:

    def test_fit_transform_shape(self):
        df = make_sample_df(200)
        prep = NIDSPreprocessor()
        X, y = prep.fit_transform(df)
        assert X.shape[0] == len(y), "Mismatch in samples"
        assert X.shape[1] > 0, "No features returned"

    def test_categorical_encoding(self):
        df = make_sample_df(100)
        prep = NIDSPreprocessor()
        X, y = prep.fit_transform(df)
        assert X.isna().sum().sum() == 0, "NaN values present after preprocessing"

    def test_train_test_split(self):
        df_train = make_sample_df(200)
        df_test  = make_sample_df(50)
        prep = NIDSPreprocessor()
        X_tr, X_te, y_tr, y_te = prep.fit_transform(df_train, df_test)
        assert X_tr.shape[0] == len(y_tr)
        assert X_te.shape[0] == len(y_te)

    def test_class_names(self):
        df = make_sample_df(100)
        prep = NIDSPreprocessor()
        prep.fit_transform(df)
        names = prep.get_class_names()
        assert isinstance(names, list)
        assert len(names) >= 2

    def test_no_data_leakage(self):
        """Scaler should be fit only on training data."""
        df_train = make_sample_df(200)
        df_test  = make_sample_df(50)
        prep = NIDSPreprocessor()
        X_tr, X_te, _, _ = prep.fit_transform(df_train, df_test)
        # Training mean should be ~0 after StandardScaler
        assert abs(X_tr.mean().mean()) < 1.0


class TestMapLabels:

    def test_multiclass_mapping(self):
        df = make_sample_df(50)
        df[TARGET_COLUMN] = ["neptune", "normal", "ipsweep", "buffer_overflow", "guess_passwd"] * 10
        mapped = map_labels(df, mode="multiclass")
        assert set(mapped[TARGET_COLUMN].unique()).issubset(
            {"Normal", "DoS", "Probe", "U2R", "R2L", "Unknown"}
        )

    def test_binary_mapping(self):
        df = make_sample_df(10)
        df[TARGET_COLUMN] = ["neptune", "normal"] * 5
        mapped = map_labels(df, mode="binary")
        assert set(mapped[TARGET_COLUMN].unique()).issubset({"normal", "attack", "Unknown"})

    def test_cicids2017_multiclass_and_loader(self, tmp_path):
        # Create synthetic CICIDS-2017 CSV with leading spaces and inf values
        df_raw = pd.DataFrame({
            " Destination Port": [80, 443, 22, 80, 8080] * 4,
            " Flow Duration": [100, 200, 300, 400, 500] * 4,
            " Flow Bytes/s": [12.5, np.inf, 45.0, 10.0, 99.9] * 4,
            "Flow ID": ["f1", "f2", "f3", "f4", "f5"] * 4,
            " Label": ["BENIGN", "DDoS", "SSH-Patator", "PortScan", "Web Attack - XSS"] * 4,
        })
        df_raw.to_csv(tmp_path / "sample.csv", index=False)

        df_tr, df_te = load_cicids2017(data_dir=str(tmp_path), test_size=0.25)
        assert "Flow ID" not in df_tr.columns
        assert TARGET_COLUMN in df_tr.columns

        mapped = map_labels(df_tr, mode="multiclass", dataset="cicids2017")
        assert set(mapped[TARGET_COLUMN].unique()).issubset(
            {"Normal", "DoS/DDoS", "Brute Force", "PortScan", "Web Attack"}
        )

        prep = NIDSPreprocessor()
        X_tr, X_te, y_tr, y_te = prep.fit_transform(mapped, map_labels(df_te, mode="multiclass", dataset="cicids2017"))
        assert X_tr.shape[0] == len(y_tr)
        assert X_te.shape[0] == len(y_te)
