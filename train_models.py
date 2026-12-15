"""
train_models.py
Stage 6: train the LSTM-attention RUL model (FD001).
Reports VALIDATION metrics only; test engines are untouched until evaluation.py.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import json
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sequence_preparation import prepare_sequences
from lstm_model import build_lstm_attention_model

SUBSET = "FD001"
SEED = 42
BATCH_SIZE = 64
MAX_EPOCHS = 100

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
PLOT_DIR = os.path.join(BASE_DIR, "outputs", "plots")
REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")


def regression_metrics(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def plot_history(history, subset):
    os.makedirs(PLOT_DIR, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    epochs = range(1, len(history["loss"]) + 1)
    axes[0].plot(epochs, history["loss"], label="Training loss")
    axes[0].plot(epochs, history["val_loss"], label="Validation loss")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("MSE loss"); axes[0].set_yscale("log")
    axes[0].set_title("Training vs validation loss (log scale)")
    axes[1].plot(epochs, history["mae"], label="Training MAE")
    axes[1].plot(epochs, history["val_mae"], label="Validation MAE")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("MAE (cycles)")
    axes[1].set_title("Training vs validation MAE")
    for ax in axes:
        ax.grid(alpha=0.3); ax.legend()
    fig.suptitle(f"LSTM-Attention training history - {subset}")
    fig.tight_layout()
    path = os.path.join(PLOT_DIR, f"training_history_{subset}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)
    keras.utils.set_random_seed(SEED)

    seq = prepare_sequences(SUBSET, save=True)      # also saves scaler, PCA, feature config
    X_tr, y_tr, _ = seq["train"]
    X_va, y_va, _ = seq["val"]
    n_features = X_tr.shape[2]
    print(f"Train windows {X_tr.shape}, validation windows {X_va.shape}")

    model = build_lstm_attention_model(n_features, learning_rate=0.001)

    model_path = os.path.join(MODEL_DIR, f"lstm_rul_{SUBSET}.keras")
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=10,
                                      restore_best_weights=True, verbose=1),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=5, verbose=1),
        keras.callbacks.ModelCheckpoint(model_path, monitor="val_loss",
                                        save_best_only=True, verbose=0),
    ]

    start = time.time()
    hist = model.fit(X_tr, y_tr, validation_data=(X_va, y_va),
                     epochs=MAX_EPOCHS, batch_size=BATCH_SIZE,
                     callbacks=callbacks, verbose=2)
    minutes = (time.time() - start) / 60
    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}

    best_epoch = int(np.argmin(history["val_loss"])) + 1
    pred = model.predict(X_va, batch_size=256, verbose=0).ravel()
    val_metrics = regression_metrics(y_va, pred)
    base = np.full_like(y_va, y_tr.mean())
    baseline_metrics = regression_metrics(y_va, base)

    print("\n=== Training finished ===")
    print(f"Epochs run: {len(history['loss'])}  (best epoch: {best_epoch})  "
          f"time: {minutes:.1f} min")
    print(f"Final learning rate: {float(model.optimizer.learning_rate.numpy()):.6f}")
    print("Validation metrics (best weights): "
          f"RMSE {val_metrics['rmse']:.2f} | MAE {val_metrics['mae']:.2f} | "
          f"R2 {val_metrics['r2']:.3f}")
    print("Baseline on validation          : "
          f"RMSE {baseline_metrics['rmse']:.2f} | MAE {baseline_metrics['mae']:.2f} | "
          f"R2 {baseline_metrics['r2']:.3f}")

    print("\n--- Self-tests ---")
    reloaded = keras.models.load_model(model_path, compile=False)
    pred_reloaded = reloaded.predict(X_va, batch_size=256, verbose=0).ravel()
    print("Saved best model reloads and matches in-memory predictions:",
          bool(np.allclose(pred, pred_reloaded, atol=1e-4)))
    print("Best validation loss equals checkpoint-selected epoch:",
          abs(min(history["val_loss"]) - float(np.mean((y_va - pred) ** 2))) < 1e-2 * max(1.0, min(history["val_loss"])) )

    metadata = {
        "subset": SUBSET, "seed": SEED, "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS, "epochs_run": len(history["loss"]),
        "best_epoch": best_epoch, "train_minutes": round(minutes, 2),
        "n_features": int(n_features), "window_size": int(X_tr.shape[1]),
        "train_windows": int(len(X_tr)), "val_windows": int(len(X_va)),
        "validation_metrics": val_metrics, "baseline_validation_metrics": baseline_metrics,
        "model_file": os.path.basename(model_path),
    }
    with open(os.path.join(MODEL_DIR, f"model_metadata_{SUBSET}.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    with open(os.path.join(REPORT_DIR, f"training_history_{SUBSET}.json"), "w") as f:
        json.dump(history, f, indent=2)

    print("\nSaved model     :", model_path)
    print("Saved metadata  :", os.path.join(MODEL_DIR, f"model_metadata_{SUBSET}.json"))
    print("Saved plot      :", plot_history(history, SUBSET))