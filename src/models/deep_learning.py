"""
deep_learning.py - LSTM, MLP & Unsupervised Autoencoder (Zero-Day Detection)
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import logging
import os
import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor
from src.utils.config import DL_CONFIG, MODELS_DIR

logger = logging.getLogger(__name__)


def _has_tensorflow() -> bool:
    try:
        import tensorflow  # noqa: F401
        return True
    except ImportError:
        return False


class LSTMModel:
    """LSTM-based intrusion detection model (requires TensorFlow)."""

    def __init__(self, n_features: int, n_classes: int):
        self.n_features = n_features
        self.n_classes = n_classes
        self.model = None
        self.history = None
        self.cfg = DL_CONFIG["lstm"]

    def build(self):
        import tensorflow as tf
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout, LSTM, BatchNormalization, Input
        from tensorflow.keras.optimizers import Adam

        tf.random.set_seed(42)
        units = self.cfg["units"]
        dropout_rate = self.cfg["dropout_rate"]
        lr = self.cfg["learning_rate"]

        self.model = Sequential([
            Input(shape=(1, self.n_features)),
            LSTM(units[0], return_sequences=True),
            Dropout(dropout_rate),
            BatchNormalization(),
            LSTM(units[1], return_sequences=False),
            Dropout(dropout_rate),
            BatchNormalization(),
            Dense(64, activation="relu"),
            Dropout(dropout_rate),
            Dense(self.n_classes, activation="softmax"),
        ], name="LSTM_NIDS")

        self.model.compile(
            optimizer=Adam(learning_rate=lr),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        return self.model

    def train(self, X_train, y_train, X_val=None, y_val=None):
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
        from tensorflow.keras.utils import to_categorical

        cfg = self.cfg
        X_train_r = X_train.reshape(X_train.shape[0], 1, X_train.shape[1])
        y_train_c = to_categorical(y_train, num_classes=self.n_classes)

        validation_data = None
        if X_val is not None and y_val is not None:
            X_val_r = X_val.reshape(X_val.shape[0], 1, X_val.shape[1])
            y_val_c = to_categorical(y_val, num_classes=self.n_classes)
            validation_data = (X_val_r, y_val_c)

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5, verbose=1),
            ModelCheckpoint(
                os.path.join(MODELS_DIR, "lstm_best.h5"),
                save_best_only=True, monitor="val_accuracy",
            ),
        ]

        self.history = self.model.fit(
            X_train_r, y_train_c,
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1,
        )
        return self.history

    def predict(self, X) -> np.ndarray:
        X_r = X.reshape(X.shape[0], 1, X.shape[1])
        return np.argmax(self.model.predict(X_r), axis=1)

    def predict_proba(self, X) -> np.ndarray:
        X_r = X.reshape(X.shape[0], 1, X.shape[1])
        return self.model.predict(X_r)

    def save(self, path: str = None):
        path = path or os.path.join(MODELS_DIR, "lstm_model.h5")
        self.model.save(path)
        logger.info(f"LSTM model saved: {path}")

    def load(self, path: str = None):
        from tensorflow.keras.models import load_model
        path = path or os.path.join(MODELS_DIR, "lstm_model.h5")
        self.model = load_model(path)
        return self.model


class MLPModel:
    """Multi-Layer Perceptron (MLP) for NIDS classification (requires TensorFlow)."""

    def __init__(self, n_features: int, n_classes: int):
        self.n_features = n_features
        self.n_classes = n_classes
        self.model = None
        self.history = None
        self.cfg = DL_CONFIG["mlp"]

    def build(self):
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Dense, Dropout, BatchNormalization, Input
        from tensorflow.keras.optimizers import Adam

        layers = self.cfg["hidden_layers"]
        dropout_rate = self.cfg["dropout_rate"]

        model_layers = [Input(shape=(self.n_features,))]
        for units in layers:
            model_layers.append(Dense(units, activation="relu"))
            model_layers.append(BatchNormalization())
            model_layers.append(Dropout(dropout_rate))
        model_layers.append(Dense(self.n_classes, activation="softmax"))

        self.model = Sequential(model_layers, name="MLP_NIDS")
        self.model.compile(
            optimizer=Adam(learning_rate=self.cfg["learning_rate"]),
            loss="categorical_crossentropy",
            metrics=["accuracy"],
        )
        return self.model

    def train(self, X_train, y_train, X_val=None, y_val=None):
        from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
        from tensorflow.keras.utils import to_categorical

        cfg = self.cfg
        y_cat = to_categorical(y_train, num_classes=self.n_classes)
        validation_data = (
            (X_val, to_categorical(y_val, num_classes=self.n_classes))
            if X_val is not None and y_val is not None else None
        )
        callbacks = [
            EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5),
        ]
        self.history = self.model.fit(
            X_train, y_cat,
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1,
        )
        return self.history

    def predict(self, X) -> np.ndarray:
        return np.argmax(self.model.predict(X), axis=1)

    def save(self, path: str = None):
        path = path or os.path.join(MODELS_DIR, "mlp_model.h5")
        self.model.save(path)
        logger.info(f"MLP model saved: {path}")

    def load(self, path: str = None):
        from tensorflow.keras.models import load_model
        path = path or os.path.join(MODELS_DIR, "mlp_model.h5")
        self.model = load_model(path)
        return self.model


class AutoencoderModel:
    """
    Unsupervised Autoencoder for Zero-Day / Unknown Anomaly Detection.

    Trains only on Normal traffic and flags samples whose reconstruction MSE
    exceeds the learned percentile threshold. Uses TensorFlow/Keras when
    installed, or a scikit-learn MLPRegressor bottleneck autoencoder fallback.
    """

    def __init__(self, n_features: int, percentile: float = 95.0):
        self.n_features = n_features
        self.percentile = percentile
        self.threshold = None
        self.backend = "tensorflow" if _has_tensorflow() else "sklearn"
        self.model = None

    def build(self):
        if self.backend == "tensorflow":
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import Dense, Input

            self.model = Sequential([
                Input(shape=(self.n_features,)),
                Dense(max(8, self.n_features // 2), activation="relu"),
                Dense(max(4, self.n_features // 4), activation="relu"),
                Dense(max(8, self.n_features // 2), activation="relu"),
                Dense(self.n_features, activation="linear"),
            ], name="Autoencoder_NIDS")
            self.model.compile(optimizer="adam", loss="mse")
        else:
            bottleneck = max(4, self.n_features // 4)
            hidden = (max(8, self.n_features // 2), bottleneck, max(8, self.n_features // 2))
            self.model = MLPRegressor(
                hidden_layer_sizes=hidden,
                activation="relu",
                max_iter=80,
                random_state=42,
                early_stopping=True,
            )
        return self.model

    def train(self, X_normal, epochs: int = 20, batch_size: int = 256):
        """Fit autoencoder on normal traffic only and calibrate anomaly threshold."""
        X_arr = np.asarray(X_normal, dtype=float)
        if self.model is None:
            self.build()

        if self.backend == "tensorflow":
            self.model.fit(
                X_arr, X_arr,
                epochs=epochs, batch_size=batch_size,
                validation_split=0.1, verbose=0,
            )
        else:
            self.model.fit(X_arr, X_arr)

        errors = self.reconstruction_error(X_arr)
        self.threshold = float(np.percentile(errors, self.percentile))
        logger.info(f"Autoencoder ({self.backend}) trained | threshold={self.threshold:.6f}")
        return self.threshold

    def reconstruction_error(self, X) -> np.ndarray:
        X_arr = np.asarray(X, dtype=float)
        recon = self.model.predict(X_arr)
        return np.mean(np.square(X_arr - recon), axis=1)

    def predict_anomaly(self, X) -> np.ndarray:
        """Return 1 for Zero-Day Anomaly, 0 for Normal."""
        if self.threshold is None:
            raise RuntimeError("Autoencoder must be trained before calling predict_anomaly().")
        return (self.reconstruction_error(X) > self.threshold).astype(int)

    def save(self, path: str = None):
        path = path or os.path.join(MODELS_DIR, "autoencoder_zeroday.pkl")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump({
            "n_features": self.n_features,
            "percentile": self.percentile,
            "threshold": self.threshold,
            "backend": self.backend,
            "model": self.model,
        }, path)
        logger.info(f"Autoencoder saved: {path}")

    @classmethod
    def load(cls, path: str = None):
        path = path or os.path.join(MODELS_DIR, "autoencoder_zeroday.pkl")
        data = joblib.load(path)
        obj = cls(n_features=data["n_features"], percentile=data["percentile"])
        obj.threshold = data["threshold"]
        obj.backend = data["backend"]
        obj.model = data["model"]
        return obj
