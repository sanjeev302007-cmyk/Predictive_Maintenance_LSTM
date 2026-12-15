"""
feature_engineering.py
Stage 3: sensor selection, MinMax scaling (fit on training engines only),
rolling/diff features and a PCA-based health index.
Supports single-condition subsets (FD001, FD003).
"""
import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA

from data_preprocessing import (
    load_subset, forward_fill_per_engine, find_constant_columns, SENSOR_COLS,
)
from rul_calculation import add_rul_train, add_rul_test, split_engines_train_val, RUL_CAP

ROLL_WINDOW = 10
HEALTHY_RUL = 75          # rows with RUL above this are treated as "healthy"
MIN_ABS_CORR = 0.10       # sensors weaker than this vs RUL are dropped
MULTI_CONDITION = ("FD002", "FD004")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
PLOT_DIR = os.path.join(BASE_DIR, "outputs", "plots")


def select_sensors(train_df, candidates, min_abs_corr=MIN_ABS_CORR):
    """Drop constant sensors, then sensors weakly related to RUL.
    Uses TRAINING engines only."""
    constant = find_constant_columns(train_df, candidates)
    remaining = [c for c in candidates if c not in constant]
    corr = {}
    for c in remaining:
        rho, _ = spearmanr(train_df[c], train_df["rul"])
        corr[c] = 0.0 if np.isnan(rho) else abs(float(rho))
    corr = pd.Series(corr).sort_values(ascending=False)
    selected = [c for c in remaining if corr[c] >= min_abs_corr]
    return selected, constant, corr


def scale_df(df, sensors, scaler):
    out = df.copy()
    out[sensors] = scaler.transform(out[sensors])
    return out


def pca_health_index(df, sensors, pca):
    """Mean squared reconstruction error of each row under the healthy-PCA model."""
    X = df[sensors].values
    X_rec = pca.inverse_transform(pca.transform(X))
    return np.mean((X - X_rec) ** 2, axis=1)


def add_engineered_features(df, sensors, window=ROLL_WINDOW):
    """Rolling mean/std/min/max (backward-looking, per engine) + first differences."""
    df = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    grouped = df.groupby("engine_id")[sensors]

    def roll(stat):
        r = getattr(grouped.rolling(window, min_periods=1), stat)()
        r = r.reset_index(level=0, drop=True)
        r.columns = [f"{c}_roll_{stat}" for c in sensors]
        return r

    roll_mean, roll_std = roll("mean"), roll("std").fillna(0.0)  # std of 1 value = NaN -> 0
    roll_min, roll_max = roll("min"), roll("max")
    diff = grouped.diff().fillna(0.0)                             # first cycle has no previous
    diff.columns = [f"{c}_diff" for c in sensors]

    return pd.concat([df, roll_mean, roll_std, roll_min, roll_max, diff], axis=1)


def build_feature_dataset(subset="FD001", val_fraction=0.2, seed=42, save=True):
    if subset in MULTI_CONDITION:
        raise NotImplementedError(
            f"{subset} has six operating conditions and needs per-condition "
            "normalisation first. We will add that in a later stage."
        )

    train_full, test, rul_test = load_subset(subset)
    train_full = add_rul_train(forward_fill_per_engine(train_full))
    test = add_rul_test(forward_fill_per_engine(test), rul_test)

    # 1) split WHOLE engines
    train_ids, val_ids = split_engines_train_val(train_full, val_fraction, seed)
    train_df = train_full[train_full["engine_id"].isin(train_ids)].copy()
    val_df = train_full[train_full["engine_id"].isin(val_ids)].copy()

    # 2) sensor selection and scaling: decided from training engines only
    sensors, constant, corr = select_sensors(train_df, SENSOR_COLS)
    scaler = MinMaxScaler().fit(train_df[sensors])
    train_s = scale_df(train_df, sensors, scaler)
    val_s = scale_df(val_df, sensors, scaler)
    test_s = scale_df(test, sensors, scaler)

    # 3) health index: PCA fitted on healthy TRAINING rows only
    healthy = train_s[train_s["rul"] > HEALTHY_RUL]
    pca = PCA(n_components=0.90, random_state=seed).fit(healthy[sensors].values)
    for d in (train_s, val_s, test_s):
        d["health_index"] = pca_health_index(d, sensors, pca)

    # 4) engineered features
    train_f = add_engineered_features(train_s, sensors)
    val_f = add_engineered_features(val_s, sensors)
    test_f = add_engineered_features(test_s, sensors)

    feature_cols = (
        list(sensors)
        + [f"{c}_roll_mean" for c in sensors]
        + [f"{c}_roll_std" for c in sensors]
        + [f"{c}_roll_min" for c in sensors]
        + [f"{c}_roll_max" for c in sensors]
        + [f"{c}_diff" for c in sensors]
        + ["health_index"]
    )

    config = {
        "subset": subset, "sensors": sensors, "constant_removed": constant,
        "feature_cols": feature_cols, "n_features": len(feature_cols),
        "roll_window": ROLL_WINDOW, "rul_cap": RUL_CAP, "healthy_rul": HEALTHY_RUL,
        "min_abs_corr": MIN_ABS_CORR, "train_engine_ids": train_ids,
        "val_engine_ids": val_ids, "seed": seed, "pca_components": int(pca.n_components_),
    }
    if save:
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(scaler, os.path.join(MODEL_DIR, f"scaler_{subset}.joblib"))
        joblib.dump(pca, os.path.join(MODEL_DIR, f"pca_health_{subset}.joblib"))
        with open(os.path.join(MODEL_DIR, f"feature_config_{subset}.json"), "w") as f:
            json.dump(config, f, indent=2)

    return {"train": train_f, "val": val_f, "test": test_f, "sensors": sensors,
            "feature_cols": feature_cols, "config": config, "corr": corr,
            "scaler": scaler, "pca": pca}


def plot_sensor_trajectories(df, sensors, engine_id, subset):
    os.makedirs(PLOT_DIR, exist_ok=True)
    eng = df[df["engine_id"] == engine_id]
    show = sensors[:6]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), sharex=True)
    for ax, s in zip(axes.ravel(), show):
        ax.plot(eng["cycle"], eng[s], linewidth=1)
        ax.set_title(s)
        ax.grid(alpha=0.3)
    fig.supxlabel("Operating cycle")
    fig.suptitle(f"Scaled sensor trajectories - {subset}, engine {engine_id}")
    fig.tight_layout()
    path = os.path.join(PLOT_DIR, f"sensor_trajectories_{subset}.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def plot_health_index(df, engine_ids, subset):
    os.makedirs(PLOT_DIR, exist_ok=True)
    plt.figure(figsize=(8, 4.5))
    for eid in engine_ids:
        eng = df[df["engine_id"] == eid]
        plt.plot(eng["rul_raw"], eng["health_index"], label=f"Engine {eid}", linewidth=1)
    plt.gca().invert_xaxis()          # time runs left -> right, towards failure
    plt.xlabel("True remaining cycles to failure")
    plt.ylabel("PCA health index (reconstruction error)")
    plt.title(f"Health index rises towards failure - {subset}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, f"health_index_{subset}.png")
    plt.savefig(path, dpi=200)
    plt.close()
    return path


if __name__ == "__main__":
    subset = "FD001"
    data = build_feature_dataset(subset)
    train, val, test = data["train"], data["val"], data["test"]
    sensors, cfg = data["sensors"], data["config"]

    print(f"--- {subset}: sensor selection (training engines only) ---")
    print("Constant sensors removed:", [c for c in cfg["constant_removed"]])
    print("|Spearman| with RUL:\n", data["corr"].round(3).to_string())
    print(f"Selected {len(sensors)} sensors:", sensors)
    print(f"PCA components for health index: {cfg['pca_components']}")
    print(f"Total features per timestep: {cfg['n_features']}")

    print("\n--- Shapes ---")
    for name, d in [("train", train), ("val", val), ("test", test)]:
        print(f"{name:>5}: {d.shape}  engines={d['engine_id'].nunique()}")

    print("\n--- Self-tests ---")
    fc = cfg["feature_cols"]
    print("No NaN in any feature column:",
          all(not d[fc].isna().any().any() for d in (train, val, test)))
    print("Train scaled range (expected 0 to 1):",
          round(train[sensors].min().min(), 3), "to", round(train[sensors].max().max(), 3))
    print("Val / test may exceed 0-1:",
          f"val {val[sensors].min().min():.3f} to {val[sensors].max().max():.3f}",
          f"| test {test[sensors].min().min():.3f} to {test[sensors].max().max():.3f}")

    eid = cfg["train_engine_ids"][0]
    eng = train[train["engine_id"] == eid].sort_values("cycle").reset_index(drop=True)
    s = sensors[0]
    manual = eng[s].iloc[5:15].mean()          # cycles 6..15 -> window ending at cycle 15
    print("Rolling mean at cycle 15 uses only cycles 6-15:",
          bool(np.isclose(eng.loc[14, f"{s}_roll_mean"], manual)))
    print("Cycle-1 rolling std and diff are 0:",
          bool(eng.loc[0, f"{s}_roll_std"] == 0 and eng.loc[0, f"{s}_diff"] == 0))

    reloaded = joblib.load(os.path.join(MODEL_DIR, f"scaler_{subset}.joblib"))
    raw_check = load_subset(subset)[0][sensors].head(5)
    print("Saved scaler reloads and gives identical output:",
          bool(np.allclose(reloaded.transform(raw_check), data["scaler"].transform(raw_check))))

    hi_early = train[train["rul_raw"] > 100]["health_index"].mean()
    hi_late = train[train["rul_raw"] <= 10]["health_index"].mean()
    print(f"Mean health index: early life (RUL>100) = {hi_early:.5f}, "
          f"near failure (RUL<=10) = {hi_late:.5f}")

    print("\nSaved:", plot_sensor_trajectories(train, sensors, eid, subset))
    print("Saved:", plot_health_index(train, cfg["train_engine_ids"][:5], subset))
    print("Saved artifacts in models/: scaler, PCA, feature_config")