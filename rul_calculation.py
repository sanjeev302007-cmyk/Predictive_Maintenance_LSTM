"""
rul_calculation.py
Stage 2: compute Remaining Useful Life (RUL) with piecewise-linear capping,
and split the training engines into train / validation BY ENGINE ID.
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save plots to files, no pop-up windows
import matplotlib.pyplot as plt

from data_preprocessing import load_subset

RUL_CAP = 125
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PLOT_DIR = os.path.join(BASE_DIR, "outputs", "plots")


def add_rul_train(df, cap=RUL_CAP):
    """Training engines run to failure: RUL = max cycle of engine - current cycle."""
    df = df.copy()
    max_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["rul_raw"] = max_cycle - df["cycle"]
    df["rul"] = df["rul_raw"].clip(upper=cap)  # piecewise-linear cap
    return df


def add_rul_test(test_df, rul_test, cap=RUL_CAP):
    """Test engines stop before failure. The RUL file gives the true RUL after
    each engine's LAST recorded cycle (rows are in engine-id order)."""
    df = test_df.copy()
    engine_ids = sorted(df["engine_id"].unique())
    if len(engine_ids) != len(rul_test):
        raise ValueError("Number of test engines and RUL labels do not match")
    true_rul_map = dict(zip(engine_ids, rul_test["true_rul"].values))
    last_cycle = df.groupby("engine_id")["cycle"].transform("max")
    df["rul_raw"] = df["engine_id"].map(true_rul_map) + (last_cycle - df["cycle"])
    df["rul"] = df["rul_raw"].clip(upper=cap)
    return df


def split_engines_train_val(df, val_fraction=0.2, seed=42):
    """Split WHOLE engines (not rows) into train and validation sets."""
    engine_ids = np.array(sorted(df["engine_id"].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(engine_ids)
    n_val = int(round(len(engine_ids) * val_fraction))
    val_ids = sorted(engine_ids[:n_val].tolist())
    train_ids = sorted(engine_ids[n_val:].tolist())
    return train_ids, val_ids


def plot_rul_capping_example(df, engine_id, subset):
    """Save a graph showing raw vs capped RUL for one engine (for the report)."""
    os.makedirs(PLOT_DIR, exist_ok=True)
    eng = df[df["engine_id"] == engine_id]
    plt.figure(figsize=(8, 4.5))
    plt.plot(eng["cycle"], eng["rul_raw"], label="Raw RUL (max cycle - cycle)", linestyle="--")
    plt.plot(eng["cycle"], eng["rul"], label=f"Capped RUL (cap = {RUL_CAP})", linewidth=2)
    plt.xlabel("Operating cycle")
    plt.ylabel("Remaining Useful Life (cycles)")
    plt.title(f"Piecewise-linear RUL capping - {subset}, engine {engine_id}")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, f"rul_capping_example_{subset}.png")
    plt.savefig(path, dpi=200)
    plt.close()
    return path


if __name__ == "__main__":
    subset = "FD001"
    train, test, rul_test = load_subset(subset)

    train = add_rul_train(train)
    test = add_rul_test(test, rul_test)

    print(f"--- {subset}: first and last rows of engine 1 (training) ---")
    eng1 = train[train["engine_id"] == 1][["engine_id", "cycle", "rul_raw", "rul"]]
    print(eng1.head(3).to_string(index=False))
    print(eng1.tail(3).to_string(index=False))

    print("\n--- RUL checks ---")
    print("Train RUL min / max:", train["rul"].min(), "/", train["rul"].max())
    print("Last-cycle RUL is 0 for every train engine:",
          bool((train.groupby("engine_id")["rul_raw"].min() == 0).all()))

    # Test check: RUL at each engine's last cycle must equal the official label
    last_rows = test.sort_values("cycle").groupby("engine_id").tail(1).sort_values("engine_id")
    expected = np.minimum(rul_test["true_rul"].values, RUL_CAP)
    print("Test last-cycle RUL matches official labels (capped):",
          bool((last_rows["rul"].values == expected).all()))

    train_ids, val_ids = split_engines_train_val(train, val_fraction=0.2, seed=42)
    print("\n--- Engine-level split ---")
    print(f"Train engines: {len(train_ids)}   Validation engines: {len(val_ids)}   "
          f"Test engines: {test['engine_id'].nunique()}")
    print("Train/validation engine overlap:", set(train_ids) & set(val_ids) or "none")
    print("Validation engine IDs:", val_ids)

    print("\nSaved plot:", plot_rul_capping_example(train, 1, subset))