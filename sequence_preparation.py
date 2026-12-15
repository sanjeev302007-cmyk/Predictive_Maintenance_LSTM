"""
sequence_preparation.py
Stage 4: build 30-timestep sliding windows, aligned with RUL labels.
Windows are built per engine, so they never cross engine boundaries.
"""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from feature_engineering import build_feature_dataset
from data_preprocessing import load_subset
from rul_calculation import RUL_CAP

WINDOW_SIZE = 30


def create_windows(df, feature_cols, window=WINDOW_SIZE, target="rul"):
    """All sliding windows. Window ending at cycle t holds cycles t-29 .. t,
    and its label is the RUL at cycle t (the LAST row of the window)."""
    X_parts, y_parts, meta_parts = [], [], []
    for engine_id, eng in df.groupby("engine_id"):
        eng = eng.sort_values("cycle")
        if len(eng) < window:
            continue                      # too short for a full window
        feats = eng[feature_cols].to_numpy(dtype=np.float32)
        # shape (n-window+1, n_features, window) -> (n-window+1, window, n_features)
        win = sliding_window_view(feats, window, axis=0).transpose(0, 2, 1)
        X_parts.append(np.ascontiguousarray(win))
        y_parts.append(eng[target].to_numpy(dtype=np.float32)[window - 1:])
        meta_parts.append(pd.DataFrame({
            "engine_id": engine_id,
            "end_cycle": eng["cycle"].to_numpy()[window - 1:],
        }))
    return (np.concatenate(X_parts), np.concatenate(y_parts),
            pd.concat(meta_parts, ignore_index=True))


def create_last_windows(df, feature_cols, window=WINDOW_SIZE, target="rul"):
    """One window per engine: its final `window` cycles. If an engine has fewer
    than `window` cycles, repeat its first row at the front (padding)."""
    X, y, meta = [], [], []
    for engine_id, eng in df.groupby("engine_id"):
        eng = eng.sort_values("cycle")
        feats = eng[feature_cols].to_numpy(dtype=np.float32)
        if len(feats) < window:
            pad = np.repeat(feats[:1], window - len(feats), axis=0)
            feats = np.vstack([pad, feats])
        X.append(feats[-window:])
        y.append(eng[target].iloc[-1])
        meta.append({"engine_id": engine_id, "end_cycle": int(eng["cycle"].iloc[-1])})
    return np.stack(X).astype(np.float32), np.array(y, dtype=np.float32), pd.DataFrame(meta)


def prepare_sequences(subset="FD001", save=False):
    data = build_feature_dataset(subset, save=save)
    fc = data["feature_cols"]
    out = {"feature_cols": fc, "data": data}
    out["train"] = create_windows(data["train"], fc)
    out["val"] = create_windows(data["val"], fc)
    out["test_all"] = create_windows(data["test"], fc)
    out["test_last"] = create_last_windows(data["test"], fc)
    return out


if __name__ == "__main__":
    subset = "FD001"
    seq = prepare_sequences(subset)
    fc, data = seq["feature_cols"], seq["data"]

    print(f"--- {subset}: window shapes (samples, timesteps, features) ---")
    for name in ["train", "val", "test_all", "test_last"]:
        X, y, meta = seq[name]
        print(f"{name:>9}: X={X.shape}  y={y.shape}  engines={meta['engine_id'].nunique()}  "
              f"y range {y.min():.0f}-{y.max():.0f}")

    print("\n--- Self-tests ---")
    # 1) window count per engine must be (cycles - 29)
    for name, df in [("train", data["train"]), ("val", data["val"])]:
        X, y, meta = seq[name]
        expected = int((df.groupby("engine_id")["cycle"].count() - (WINDOW_SIZE - 1)).sum())
        print(f"{name}: window count = sum(cycles - 29):", len(X) == expected)

    # 2) first window of every engine ends at cycle 30
    for name in ["train", "val"]:
        meta = seq[name][2]
        print(f"{name}: first window of every engine ends at cycle 30:",
              bool((meta.groupby('engine_id')['end_cycle'].min() == WINDOW_SIZE).all()))

    # 3) spot-check 5 random train windows against the raw dataframe
    X, y, meta = seq["train"]
    rng = np.random.default_rng(0)
    ok = True
    for i in rng.choice(len(X), 5, replace=False):
        e, end = int(meta.loc[i, "engine_id"]), int(meta.loc[i, "end_cycle"])
        rows = data["train"][(data["train"]["engine_id"] == e) &
                             (data["train"]["cycle"].between(end - 29, end))].sort_values("cycle")
        ok &= bool(np.array_equal(X[i], rows[fc].to_numpy(dtype=np.float32)))
        ok &= bool(y[i] == rows["rul"].iloc[-1])
        ok &= bool(len(rows) == WINDOW_SIZE)
    print("5 random windows match raw rows and last-cycle RUL label:", ok)

    # 4) train and validation windows come from different engines
    tr_e, va_e = set(seq["train"][2]["engine_id"]), set(seq["val"][2]["engine_id"])
    print("Train/validation engines disjoint:", len(tr_e & va_e) == 0)

    # 5) official test labels (capped) equal the last-window labels
    _, _, rul_test = load_subset(subset)
    official = np.minimum(rul_test["true_rul"].values, RUL_CAP)
    print("Test last-window labels equal official RUL file (capped at 125):",
          bool(np.array_equal(seq["test_last"][1], official)))

    # 6) data quality
    print("No NaN/inf in any X:",
          all(np.isfinite(seq[k][0]).all() for k in ["train", "val", "test_all", "test_last"]))
    print("X dtype float32:", seq["train"][0].dtype == np.float32)
    print(f"Train X memory: {seq['train'][0].nbytes / 1e6:.0f} MB")