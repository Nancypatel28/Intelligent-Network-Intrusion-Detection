"""
config.py - Global Configuration and Hyperparameters
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_DIR        = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR    = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR   = os.path.join(DATA_DIR, "processed")
SAMPLE_DIR      = os.path.join(DATA_DIR, "sample")

MODELS_DIR      = os.path.join(BASE_DIR, "models", "saved")
REPORTS_DIR     = os.path.join(BASE_DIR, "reports")
FIGURES_DIR     = os.path.join(REPORTS_DIR, "figures")
RESULTS_DIR     = os.path.join(REPORTS_DIR, "results")

# ─── Dataset Files ────────────────────────────────────────────────────────────
TRAIN_FILE = os.path.join(RAW_DATA_DIR, "KDDTrain+.txt")
TEST_FILE  = os.path.join(RAW_DATA_DIR, "KDDTest+.txt")
CICIDS_DIR = os.path.join(RAW_DATA_DIR, "cicids2017")

# Metadata columns in CICIDS-2017 to drop before training (prevent data leakage)
CICIDS_DROP_COLS = ["Flow ID", "Source IP", "Destination IP", "Timestamp"]

# NSL-KDD Feature Names
FEATURE_NAMES = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login",
    "count", "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty_level"
]

CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]

TARGET_COLUMN = "label"

# ─── Attack Category Mapping ───────────────────────────────────────────────────
# Binary classification mapping
BINARY_MAP = {
    "normal": "normal",
    # DoS
    "neptune": "attack", "back": "attack", "land": "attack",
    "pod": "attack", "smurf": "attack", "teardrop": "attack",
    "mailbomb": "attack", "apache2": "attack", "processtable": "attack",
    "udpstorm": "attack",
    # Probe
    "ipsweep": "attack", "nmap": "attack", "portsweep": "attack",
    "satan": "attack", "mscan": "attack", "saint": "attack",
    # R2L
    "ftp_write": "attack", "guess_passwd": "attack", "imap": "attack",
    "multihop": "attack", "phf": "attack", "spy": "attack",
    "warezclient": "attack", "warezmaster": "attack",
    "sendmail": "attack", "named": "attack", "snmpgetattack": "attack",
    "snmpguess": "attack", "worm": "attack", "xlock": "attack",
    "xsnoop": "attack", "httptunnel": "attack",
    # U2R
    "buffer_overflow": "attack", "loadmodule": "attack",
    "perl": "attack", "rootkit": "attack", "ps": "attack",
    "sqlattack": "attack", "xterm": "attack"
}

# Multi-class mapping
MULTICLASS_MAP = {
    "normal": "Normal",
    # DoS
    "neptune": "DoS", "back": "DoS", "land": "DoS",
    "pod": "DoS", "smurf": "DoS", "teardrop": "DoS",
    "mailbomb": "DoS", "apache2": "DoS", "processtable": "DoS", "udpstorm": "DoS",
    # Probe
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe",
    "satan": "Probe", "mscan": "Probe", "saint": "Probe",
    # R2L
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L",
    "multihop": "R2L", "phf": "R2L", "spy": "R2L",
    "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L",
    "snmpguess": "R2L", "worm": "R2L", "xlock": "R2L",
    "xsnoop": "R2L", "httptunnel": "R2L",
    # U2R
    "buffer_overflow": "U2R", "loadmodule": "U2R",
    "perl": "U2R", "rootkit": "U2R", "ps": "U2R",
    "sqlattack": "U2R", "xterm": "U2R"
}

# ─── CICIDS-2017 Attack Category Mapping ──────────────────────────────────────
CICIDS_MULTICLASS_MAP = {
    "BENIGN": "Normal",
    "DDoS": "DoS/DDoS",
    "DoS Hulk": "DoS/DDoS",
    "DoS GoldenEye": "DoS/DDoS",
    "DoS slowloris": "DoS/DDoS",
    "DoS Slowhttptest": "DoS/DDoS",
    "Heartbleed": "DoS/DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "Brute Force",
    "SSH-Patator": "Brute Force",
    "Bot": "Botnet",
    "Infiltration": "Infiltration",
    "Web Attack - Brute Force": "Web Attack",
    "Web Attack - XSS": "Web Attack",
    "Web Attack - Sql Injection": "Web Attack",
    # Alternate encoding variants found in some Kaggle CSVs
    "Web Attack \x96 Brute Force": "Web Attack",
    "Web Attack \x96 XSS": "Web Attack",
    "Web Attack \x96 Sql Injection": "Web Attack",
}

# ─── Model Hyperparameters ─────────────────────────────────────────────────────
MODEL_PARAMS = {
    "logistic_regression": {
        "max_iter": 1000,
        "C": 1.0,
        "random_state": 42
    },
    "decision_tree": {
        "max_depth": 10,
        "random_state": 42
    },
    "random_forest": {
        "n_estimators": 100,
        "max_depth": 15,
        "random_state": 42,
        "n_jobs": -1
    },
    "svm": {
        "kernel": "rbf",
        "C": 1.0,
        "gamma": "scale",
        "random_state": 42
    },
    "knn": {
        "n_neighbors": 5,
        "metric": "euclidean"
    },
    "xgboost": {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "random_state": 42,
        "use_label_encoder": False,
        "eval_metric": "mlogloss"
    },
    "adaboost": {
        "n_estimators": 100,
        "learning_rate": 1.0,
        "random_state": 42
    },
    "gradient_boosting": {
        "n_estimators": 100,
        "max_depth": 5,
        "learning_rate": 0.1,
        "random_state": 42
    }
}

# ─── Deep Learning Config ──────────────────────────────────────────────────────
DL_CONFIG = {
    "lstm": {
        "units": [128, 64],
        "dropout_rate": 0.3,
        "epochs": 50,
        "batch_size": 256,
        "learning_rate": 0.001
    },
    "mlp": {
        "hidden_layers": [256, 128, 64],
        "dropout_rate": 0.3,
        "epochs": 50,
        "batch_size": 256,
        "learning_rate": 0.001
    }
}

# ─── Training Config ───────────────────────────────────────────────────────────
TEST_SIZE = 0.2
RANDOM_STATE = 42
CV_FOLDS = 5

# Classification mode: "binary" or "multiclass"
CLASSIFICATION_MODE = "multiclass"

# ─── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
