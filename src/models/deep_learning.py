"""
deep_learning.py - LSTM & MLP Neural Network Models for NIDS
Project: Intelligent Network Intrusion Detection Using Machine Learning
"""

import logging
import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import (
    Dense, Dropout, LSTM, Reshape, BatchNormalization, Input
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from tensorflow.keras.utils import to_categorical
from sklearn.preprocessing import LabelEncoder
from src.utils.config import DL_CONFIG, MODELS_DIR

logger = logging.getLogger(__name__)

tf.random.set_seed(42)


class LSTMModel:
    """
    LSTM-based intrusion detection model.

    Input shape: (samples, timesteps=1, features)
    """

    def __init__(self, n_features: int, n_classes: int):
        self.n_features = n_features
        self.n_classes  = n_classes
        self.model      = None
        self.history    = None
        self.cfg        = DL_CONFIG["lstm"]

    def build(self):
        units        = self.cfg["units"]
        dropout_rate = self.cfg["dropout_rate"]
        lr           = self.cfg["learning_rate"]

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
            Dense(self.n_classes, activation="softmax")
        ], name="LSTM_NIDS")

        self.model.compile(
            optimizer=Adam(learning_rate=lr),
            loss="categorical_crossentropy",
            metrics=["accuracy"]
        )
        logger.info(f"LSTM Model built:\n{self.model.summary()}")
        return self.model

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """Train the LSTM model."""
        cfg = self.cfg

        # Reshape for LSTM: (samples, 1, features)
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
                save_best_only=True, monitor="val_accuracy"
            )
        ]

        self.history = self.model.fit(
            X_train_r, y_train_c,
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )
        return self.history

    def predict(self, X) -> np.ndarray:
        X_r = X.reshape(X.shape[0], 1, X.shape[1])
        probs = self.model.predict(X_r)
        return np.argmax(probs, axis=1)

    def predict_proba(self, X) -> np.ndarray:
        X_r = X.reshape(X.shape[0], 1, X.shape[1])
        return self.model.predict(X_r)

    def save(self, path: str = None):
        path = path or os.path.join(MODELS_DIR, "lstm_model.h5")
        self.model.save(path)
        logger.info(f"LSTM model saved: {path}")

    def load(self, path: str = None):
        path = path or os.path.join(MODELS_DIR, "lstm_model.h5")
        self.model = load_model(path)
        logger.info(f"LSTM model loaded: {path}")
        return self.model


class MLPModel:
    """
    Multi-Layer Perceptron (MLP) for NIDS classification.
    """

    def __init__(self, n_features: int, n_classes: int):
        self.n_features = n_features
        self.n_classes  = n_classes
        self.model      = None
        self.history    = None
        self.cfg        = DL_CONFIG["mlp"]

    def build(self):
        layers       = self.cfg["hidden_layers"]
        dropout_rate = self.cfg["dropout_rate"]
        lr           = self.cfg["learning_rate"]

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
            metrics=["accuracy"]
        )
        logger.info("MLP Model built.")
        return self.model

    def train(self, X_train, y_train, X_val=None, y_val=None):
        cfg   = self.cfg
        y_cat = to_categorical(y_train, num_classes=self.n_classes)

        validation_data = None
        if X_val is not None and y_val is not None:
            validation_data = (X_val, to_categorical(y_val, num_classes=self.n_classes))

        callbacks = [
            EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
            ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=5)
        ]

        self.history = self.model.fit(
            X_train, y_cat,
            epochs=cfg["epochs"],
            batch_size=cfg["batch_size"],
            validation_data=validation_data,
            callbacks=callbacks,
            verbose=1
        )
        return self.history

    def predict(self, X) -> np.ndarray:
        probs = self.model.predict(X)
        return np.argmax(probs, axis=1)

    def save(self, path: str = None):
        path = path or os.path.join(MODELS_DIR, "mlp_model.h5")
        self.model.save(path)
        logger.info(f"MLP model saved: {path}")

    def load(self, path: str = None):
        path = path or os.path.join(MODELS_DIR, "mlp_model.h5")
        self.model = load_model(path)
        return self.model
