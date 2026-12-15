
"""
Stage 9: Autoencoder-based anomaly detection
Dataset: NASA CMAPSS FD001

Train only on healthy training observations (RUL > 75).
Anomaly score = sensor reconstruction MSE.
Threshold = 95th percentile of healthy training errors.
"""

import os
import json
import joblib
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from data_preprocessing import (
    load_subset,
    forward_fill_per_engine,
    SENSOR_COLS,
)
from rul_calculation import add_rul_train
from sklearn.preprocessing import MinMaxScaler


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
PLOT_DIR = os.path.join(BASE_DIR, "outputs", "plots")
REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")

SUBSET = "FD001"
HEALTHY_RUL = 75
BATCH_SIZE = 64
EPOCHS = 50
LEARNING_RATE = 0.001
THRESHOLD_PERCENTILE = 95
SEED = 42

np.random.seed(SEED)
tf.random.set_seed(SEED)


# --------------------------------------------------
# 2. Load and prepare healthy training data
# --------------------------------------------------

def prepare_healthy_data():

    train_df, _, _ = load_subset(SUBSET)

    train_df = forward_fill_per_engine(train_df)
    train_df = add_rul_train(train_df)

    # Select healthy observations only
    healthy_df = train_df[
        train_df["rul_raw"] > HEALTHY_RUL
    ].copy()

    # Use the 21 original sensor readings
    sensors = SENSOR_COLS

    # Fit scaler using healthy training observations only
    scaler = MinMaxScaler()
    X_healthy = scaler.fit_transform(
        healthy_df[sensors].values
    )

    print("\n--- Healthy training data ---")
    print("Total training rows:", len(train_df))
    print("Healthy rows:", len(healthy_df))
    print("Healthy engines:", healthy_df["engine_id"].nunique())
    print("Number of sensors:", len(sensors))
    print("Input shape:", X_healthy.shape)

    return X_healthy, scaler, sensors, healthy_df


# --------------------------------------------------
# 3. Build Autoencoder
# --------------------------------------------------

def build_autoencoder(n_sensors):

    inputs = keras.Input(shape=(n_sensors,), name="sensor_input")

    # Encoder
    x = layers.Dense(32, activation="relu")(inputs)
    bottleneck = layers.Dense(
        16, activation="relu", name="bottleneck"
    )(x)

    # Decoder
    x = layers.Dense(32, activation="relu")(bottleneck)
    outputs = layers.Dense(
        n_sensors, activation="linear", name="reconstruction"
    )(x)

    model = keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="sensor_autoencoder"
    )

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="mse"
    )

    return model


# --------------------------------------------------
# 4. Train Autoencoder
# --------------------------------------------------

def train_autoencoder(model, X_healthy):

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    )

    history = model.fit(
        X_healthy,
        X_healthy,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=True,
        callbacks=[early_stop],
        verbose=1
    )

    return history


# --------------------------------------------------
# 5. Calculate reconstruction errors
# --------------------------------------------------

def calculate_anomaly_scores(model, X):

    reconstructed = model.predict(X, verbose=0)

    errors = np.mean(
        np.square(X - reconstructed),
        axis=1
    )

    return errors


# --------------------------------------------------
# 6. Save model and threshold
# --------------------------------------------------

def save_artifacts(model, scaler, sensors, threshold, history):

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    model_path = os.path.join(
        MODEL_DIR, "autoencoder_FD001.keras"
    )

    scaler_path = os.path.join(
        MODEL_DIR, "autoencoder_scaler_FD001.joblib"
    )

    threshold_path = os.path.join(
        MODEL_DIR, "autoencoder_threshold_FD001.json"
    )

    model.save(model_path)
    joblib.dump(scaler, scaler_path)

    metadata = {
        "subset": SUBSET,
        "sensors": sensors,
        "healthy_rul": HEALTHY_RUL,
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "anomaly_threshold": float(threshold),
        "epochs_run": len(history.history["loss"]),
        "best_validation_loss": float(
            min(history.history["val_loss"])
        ),
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE
    }

    with open(threshold_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print("\n--- Saved artifacts ---")
    print(model_path)
    print(scaler_path)
    print(threshold_path)


# --------------------------------------------------
# 7. Plot training history
# --------------------------------------------------

def plot_training_history(history):

    plt.figure(figsize=(8, 5))

    plt.plot(
        history.history["loss"],
        label="Training loss"
    )

    plt.plot(
        history.history["val_loss"],
        label="Validation loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.title("Autoencoder Training - FD001")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    path = os.path.join(
        PLOT_DIR, "autoencoder_training_FD001.png"
    )

    plt.savefig(path, dpi=200)
    plt.close()

    print("Training plot saved:", path)


# --------------------------------------------------
# 8. Main execution
# --------------------------------------------------

if __name__ == "__main__":

    print("STAGE 9: AUTOENCODER ANOMALY DETECTION")

    X_healthy, scaler, sensors, healthy_df = (
        prepare_healthy_data()
    )

    model = build_autoencoder(
        n_sensors=X_healthy.shape[1]
    )

    model.summary()

    history = train_autoencoder(
        model,
        X_healthy
    )

    healthy_errors = calculate_anomaly_scores(
        model,
        X_healthy
    )

    threshold = np.percentile(
        healthy_errors,
        THRESHOLD_PERCENTILE
    )

    print("\n--- Anomaly threshold ---")
    print("95th percentile:", threshold)

    save_artifacts(
        model,
        scaler,
        sensors,
        threshold,
        history
    )

    plot_training_history(history)

    print("\nSTAGE 9 TRAINING COMPLETED SUCCESSFULLY!")
