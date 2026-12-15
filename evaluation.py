"""
evaluation.py
Stage 7: honest evaluation of the LSTM-attention model on the TEST engines.
Nothing here modifies the model.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sequence_preparation import prepare_sequences
from lstm_model import TemporalAttention          # noqa: F401 (registers the custom layer)
from data_preprocessing import load_subset
from rul_calculation import RUL_CAP

SUBSET = "FD001"
TARGETS = {"rmse": 15.0, "mae": 11.0, "r2": 0.80}

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
PLOT_DIR = os.path.join(BASE_DIR, "outputs", "plots")
REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")


def reg_metrics(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def nasa_score(y_true, y_pred):
    """CMAPSS asymmetric score: late predictions (pred > true) cost more."""
    d = y_pred - y_true
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1, np.exp(d / 10.0) - 1)))


def plot_actual_vs_predicted(y_true, y_pred, subset):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    ax = axes[0]
    ax.scatter(y_true, y_pred, s=22, alpha=0.75)
    ax.plot([0, RUL_CAP], [0, RUL_CAP], "r--", label="Perfect prediction")
    ax.set_xlabel("Actual RUL (cycles, capped at 125)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.set_title("Actual vs predicted RUL (100 test engines)")
    ax.grid(alpha=0.3); ax.legend()
    ax = axes[1]
    err = y_pred - y_true
    ax.hist(err, bins=20, edgecolor="black", alpha=0.85)
    ax.axvline(0, color="r", linestyle="--")
    ax.set_xlabel("Prediction error = predicted - actual (cycles)")
    ax.set_ylabel("Number of engines")
    ax.set_title("Error distribution (right of 0 = late prediction)")
    ax.grid(alpha=0.3)
    fig.suptitle(f"LSTM-Attention test results - {subset}")
    fig.tight_layout()
    path = os.path.join(PLOT_DIR, f"actual_vs_predicted_{subset}.png")
    fig.savefig(path, dpi=200); plt.close(fig)
    return path


def plot_five_engines(meta, y_all, pred_all, engine_ids, subset):
    fig, axes = plt.subplots(3, 2, figsize=(11, 10), sharey=True)
    axes = axes.ravel()
    for ax, eid in zip(axes, engine_ids):
        m = (meta["engine_id"] == eid).to_numpy()
        cyc = meta.loc[m, "end_cycle"].to_numpy()
        ax.plot(cyc, y_all[m], label="Actual RUL (capped)", linewidth=2)
        ax.plot(cyc, pred_all[m], label="Predicted RUL", linewidth=1.5)
        ax.set_title(f"Test engine {eid}")
        ax.set_xlabel("Operating cycle"); ax.set_ylabel("RUL (cycles)")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    for ax in axes[len(engine_ids):]:
        ax.axis("off")
    fig.suptitle(f"Actual vs predicted RUL over time - five sample test engines ({subset})")
    fig.tight_layout()
    path = os.path.join(PLOT_DIR, f"rul_prediction_five_engines_{subset}.png")
    fig.savefig(path, dpi=200); plt.close(fig)
    return path


def plot_metric_comparison(model_m, base_m, subset):
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.2))
    labels = {"rmse": "RMSE (cycles)", "mae": "MAE (cycles)", "r2": "R2 score"}
    for ax, key in zip(axes, ["rmse", "mae", "r2"]):
        vals = [model_m[key], base_m[key]]
        bars = ax.bar(["LSTM-Attention", "Mean baseline"], vals, color=["#1f77b4", "#aaaaaa"])
        ax.axhline(TARGETS[key], color="r", linestyle="--",
                   label=f"Target {'<=' if key != 'r2' else '>='} {TARGETS[key]:g}")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9)
        ax.set_title(labels[key]); ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Test-set metrics vs internship targets - {subset}")
    fig.tight_layout()
    path = os.path.join(PLOT_DIR, f"metrics_comparison_{subset}.png")
    fig.savefig(path, dpi=200); plt.close(fig)
    return path


if __name__ == "__main__":
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    seq = prepare_sequences(SUBSET, save=False)
    X_all, y_all, meta_all = seq["test_all"]
    X_last, y_last, meta_last = seq["test_last"]
    y_train = seq["train"][1]
    _, _, rul_test = load_subset(SUBSET)
    y_raw = rul_test["true_rul"].to_numpy(dtype=float)       # official, uncapped

    model = keras.models.load_model(os.path.join(MODEL_DIR, f"lstm_rul_{SUBSET}.keras"),
                                    compile=False)
    pred_last = model.predict(X_last, batch_size=256, verbose=0).ravel()
    pred_all = model.predict(X_all, batch_size=256, verbose=0).ravel()

    # ---- metrics ----
    official = reg_metrics(y_last, pred_last)                       # vs capped labels
    official_raw = reg_metrics(y_raw, pred_last)                    # vs uncapped labels
    all_windows = reg_metrics(y_all, pred_all)
    baseline = reg_metrics(y_last, np.full_like(y_last, y_train.mean()))
    err = pred_last - y_last
    late = int(np.sum(err > 0)); early = int(np.sum(err < 0))
    score = nasa_score(y_raw, pred_last)

    print(f"=== LSTM-Attention test evaluation - {SUBSET} ===")
    print(f"Official (last window, 100 engines, capped labels): "
          f"RMSE {official['rmse']:.2f} | MAE {official['mae']:.2f} | R2 {official['r2']:.3f}")
    print(f"Same predictions vs UNCAPPED official labels    : "
          f"RMSE {official_raw['rmse']:.2f} | MAE {official_raw['mae']:.2f} | R2 {official_raw['r2']:.3f}")
    print(f"All test windows ({len(y_all)} windows)           : "
          f"RMSE {all_windows['rmse']:.2f} | MAE {all_windows['mae']:.2f} | R2 {all_windows['r2']:.3f}")
    print(f"Mean-RUL baseline (last window)                 : "
          f"RMSE {baseline['rmse']:.2f} | MAE {baseline['mae']:.2f} | R2 {baseline['r2']:.3f}")
    print(f"NASA asymmetric score (uncapped labels, lower = better): {score:.1f}")
    print(f"Late predictions (pred > actual): {late} engines | early: {early} engines")
    print(f"Engines within +/-10 cycles: {int(np.sum(np.abs(err) <= 10))} / {len(err)}")
    print(f"Largest late error: {err.max():.1f} cycles (engine {int(meta_last['engine_id'][err.argmax()])}) | "
          f"largest early error: {err.min():.1f} cycles (engine {int(meta_last['engine_id'][err.argmin()])})")

    print("\n--- Targets (checked on the official last-window metrics) ---")
    checks = {
        "rmse": official["rmse"] <= TARGETS["rmse"],
        "mae": official["mae"] <= TARGETS["mae"],
        "r2": official["r2"] >= TARGETS["r2"],
    }
    print(f"RMSE <= {TARGETS['rmse']:g}: {'PASS' if checks['rmse'] else 'FAIL'} ({official['rmse']:.2f})")
    print(f"MAE  <= {TARGETS['mae']:g}: {'PASS' if checks['mae'] else 'FAIL'} ({official['mae']:.2f})")
    print(f"R2   >= {TARGETS['r2']:g}: {'PASS' if checks['r2'] else 'FAIL'} ({official['r2']:.3f})")

    # ---- self-tests ----
    print("\n--- Self-tests ---")
    saved_scaler = joblib.load(os.path.join(MODEL_DIR, f"scaler_{SUBSET}.joblib"))
    new_scaler = seq["data"]["scaler"]
    print("Rebuilt scaler matches the scaler saved at training time:",
          bool(np.allclose(saved_scaler.data_min_, new_scaler.data_min_) and
               np.allclose(saved_scaler.data_max_, new_scaler.data_max_)))
    print("100 finite predictions, one per test engine:",
          len(pred_last) == 100 and bool(np.isfinite(pred_last).all()))
    last_idx = meta_all.groupby("engine_id")["end_cycle"].idxmax().to_numpy()
    print("Last-window predictions equal the final all-windows predictions:",
          bool(np.allclose(pred_all[last_idx], pred_last, atol=1e-3)))
    print("Predicted RUL range:", f"{pred_all.min():.1f} to {pred_all.max():.1f}")

    # ---- five sample engines (fixed seed, NOT chosen by error) ----
    counts = meta_all.groupby("engine_id").size()
    eligible = counts[counts >= 100].index.to_numpy()
    rng = np.random.default_rng(7)
    chosen = sorted(int(e) for e in rng.choice(eligible, 5, replace=False))
    print("\nFive sample engines (random, seed 7):", chosen)

    # ---- save outputs ----
    per_engine = pd.DataFrame({
        "engine_id": meta_last["engine_id"].to_numpy(),
        "last_cycle": meta_last["end_cycle"].to_numpy(),
        "predicted_rul": pred_last,
        "actual_rul_capped": y_last,
        "actual_rul_official": y_raw,
        "error_cycles": err,
    })
    per_engine.to_csv(os.path.join(REPORT_DIR, f"test_predictions_{SUBSET}.csv"), index=False)
    results = {
        "subset": SUBSET, "official_last_window": official,
        "official_vs_uncapped_labels": official_raw, "all_windows": all_windows,
        "baseline_last_window": baseline, "nasa_score": score,
        "late_predictions": late, "early_predictions": early,
        "targets": TARGETS, "targets_met": {k: bool(v) for k, v in checks.items()},
        "sample_engines": chosen,
    }
    with open(os.path.join(REPORT_DIR, f"lstm_test_metrics_{SUBSET}.json"), "w") as f:
        json.dump(results, f, indent=2)

    print("\nSaved:", plot_actual_vs_predicted(y_last, pred_last, SUBSET))
    print("Saved:", plot_five_engines(meta_all, y_all, pred_all, chosen, SUBSET))
    print("Saved:", plot_metric_comparison(official, baseline, SUBSET))
    print("Saved: outputs/reports/test_predictions_FD001.csv and lstm_test_metrics_FD001.json")