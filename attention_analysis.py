"""
attention_analysis.py
Stage 8: what does the trained temporal-attention layer focus on?
Also tests whether attention matters by replacing it with uniform weights.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow import keras
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sequence_preparation import prepare_sequences
from lstm_model import TemporalAttention          # noqa: F401 (registers the custom layer)

SUBSET = "FD001"
WINDOW = 30
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
PLOT_DIR = os.path.join(BASE_DIR, "outputs", "plots")
REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")

STAGES = [("Healthy (RUL > 75)", lambda y: y > 75),
          ("Degrading (30 < RUL <= 75)", lambda y: (y > 30) & (y <= 75)),
          ("Critical (RUL <= 30)", lambda y: y <= 30)]


def metrics(y, p):
    return (float(np.sqrt(mean_squared_error(y, p))),
            float(mean_absolute_error(y, p)), float(r2_score(y, p)))


def build_uniform_attention_model(model):
    """Same trained weights, attention removed (= uniform weights of 1/30 each)."""
    x = model.input
    for name in ["lstm_1", "dropout_1", "lstm_2", "dropout_2", "dense_32", "rul"]:
        x = model.get_layer(name)(x)
    return keras.Model(model.input, x, name="uniform_attention_model")


def normalized_entropy(w):
    """1.0 = perfectly uniform attention, near 0 = all weight on one timestep."""
    w = np.clip(w, 1e-12, 1.0)
    return -(w * np.log(w)).sum(axis=1) / np.log(w.shape[1])


if __name__ == "__main__":
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    seq = prepare_sequences(SUBSET, save=False)
    X_all, y_all, meta_all = seq["test_all"]
    X_last, y_last, meta_last = seq["test_last"]

    model = keras.models.load_model(os.path.join(MODEL_DIR, f"lstm_rul_{SUBSET}.keras"),
                                    compile=False)
    attn_tensor = model.get_layer("attention").output[1]
    extractor = keras.Model(model.input, [model.output, attn_tensor])

    pred_all, w_all = extractor.predict(X_all, batch_size=256, verbose=0)
    pred_last, w_last = extractor.predict(X_last, batch_size=256, verbose=0)
    pred_all, pred_last = pred_all.ravel(), pred_last.ravel()

    # ---- 1) average attention by position and health stage ----
    print(f"=== Attention analysis - {SUBSET} (test windows: {len(w_all)}) ===")
    uniform = 1.0 / WINDOW
    stage_means = {}
    print(f"Uniform attention would be {uniform:.4f} per timestep.")
    for name, rule in STAGES:
        m = rule(y_all)
        w = w_all[m]
        stage_means[name] = w.mean(axis=0)
        ent = normalized_entropy(w).mean()
        print(f"{name:<28} n={m.sum():>5} | newest 5 steps share {w[:, -5:].sum(1).mean():.3f} "
              f"(uniform {5 / WINDOW:.3f}) | oldest 5 steps share {w[:, :5].sum(1).mean():.3f} "
              f"| max weight {w.max(1).mean():.3f} | normalized entropy {ent:.3f}")

    # ---- 3) does attention matter? ----
    uni_model = build_uniform_attention_model(model)
    pred_uni = uni_model.predict(X_last, batch_size=256, verbose=0).ravel()
    m_att, m_uni = metrics(y_last, pred_last), metrics(y_last, pred_uni)
    print("\n--- Does attention matter? (official last-window test metrics) ---")
    print(f"With learned attention   : RMSE {m_att[0]:.2f} | MAE {m_att[1]:.2f} | R2 {m_att[2]:.3f}")
    print(f"Attention set to uniform : RMSE {m_uni[0]:.2f} | MAE {m_uni[1]:.2f} | R2 {m_uni[2]:.3f}")
    print("Mean absolute change in predictions: "
          f"{np.mean(np.abs(pred_last - pred_uni)):.2f} cycles")
    print("(The model was trained WITH attention, so removing it can hurt even if attention "
          "is only mildly useful. This shows the layer is part of the computation. "
          "It does not prove the highlighted timesteps are causal.)")

    # ---- self-tests ----
    print("\n--- Self-tests ---")
    print("Attention weights shape (windows, 30):", w_all.shape == (len(X_all), WINDOW))
    print("Weights sum to 1 for every window:", bool(np.allclose(w_all.sum(axis=1), 1.0, atol=1e-4)))
    plain = model.predict(X_last, batch_size=256, verbose=0).ravel()
    print("Extractor predictions equal the original model's:", bool(np.allclose(plain, pred_last, atol=1e-5)))
    print("Learned weights are NOT uniform (max abs deviation from 1/30):",
          f"{np.abs(w_all - uniform).max():.4f}", "->", bool(np.abs(w_all - uniform).max() > 0.01))

    # ---- plots ----
    pos = np.arange(1, WINDOW + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for name, _ in STAGES:
        axes[0].plot(pos, stage_means[name], marker="o", markersize=3, label=name)
    axes[0].axhline(uniform, color="gray", linestyle="--", label="Uniform (1/30)")
    axes[0].set_xlabel("Position in window (1 = oldest cycle, 30 = newest cycle)")
    axes[0].set_ylabel("Mean attention weight")
    axes[0].set_title("Mean attention by engine health stage")
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8)
    heat = np.vstack([stage_means[n] for n, _ in STAGES])
    im = axes[1].imshow(heat, aspect="auto", cmap="viridis")
    axes[1].set_yticks(range(len(STAGES)))
    axes[1].set_yticklabels([n.split(" (")[0] for n, _ in STAGES])
    axes[1].set_xticks([0, 9, 19, 29]); axes[1].set_xticklabels([1, 10, 20, 30])
    axes[1].set_xlabel("Position in window (30 = newest)")
    axes[1].set_title("Attention heatmap")
    fig.colorbar(im, ax=axes[1], label="Mean weight")
    fig.suptitle(f"LSTM temporal attention analysis - {SUBSET} test windows")
    fig.tight_layout()
    p1 = os.path.join(PLOT_DIR, f"attention_by_stage_{SUBSET}.png")
    fig.savefig(p1, dpi=200); plt.close(fig)

    with open(os.path.join(REPORT_DIR, f"lstm_test_metrics_{SUBSET}.json")) as f:
        sample_engines = json.load(f)["sample_engines"]
    fig, axes = plt.subplots(len(sample_engines), 1, figsize=(9, 2.3 * len(sample_engines)), sharex=True)
    for ax, eid in zip(axes, sample_engines):
        i = int(np.where(meta_last["engine_id"].to_numpy() == eid)[0][0])
        ax.bar(pos, w_last[i], color="#1f77b4")
        ax.axhline(uniform, color="gray", linestyle="--", linewidth=1)
        ax.set_ylabel("Weight")
        ax.set_title(f"Engine {eid}: last window | actual RUL {y_last[i]:.0f}, predicted {pred_last[i]:.0f}",
                     fontsize=9)
    axes[-1].set_xlabel("Position in window (1 = oldest, 30 = newest)")
    fig.suptitle("Attention weights for the final window of five sample test engines")
    fig.tight_layout()
    p2 = os.path.join(PLOT_DIR, f"attention_examples_{SUBSET}.png")
    fig.savefig(p2, dpi=200); plt.close(fig)

    summary = {"stage_mean_attention": {k: v.tolist() for k, v in stage_means.items()},
               "with_attention": dict(zip(["rmse", "mae", "r2"], m_att)),
               "uniform_attention": dict(zip(["rmse", "mae", "r2"], m_uni))}
    with open(os.path.join(REPORT_DIR, f"attention_analysis_{SUBSET}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved:", p1)
    print("Saved:", p2)
    print("Saved: outputs/reports/attention_analysis_FD001.json")