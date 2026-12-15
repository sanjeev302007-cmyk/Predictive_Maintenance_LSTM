"""
data_preprocessing.py
Stage 1: load the NASA CMAPSS files, name the columns, and inspect the data.
"""
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, "dataset", "raw")
REPORT_DIR = os.path.join(BASE_DIR, "outputs", "reports")

INDEX_COLS = ["engine_id", "cycle"]
SETTING_COLS = ["op_setting_1", "op_setting_2", "op_setting_3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]


def load_cmapss_file(path):
    """Read one space-separated CMAPSS file and give the 26 columns names."""
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df.columns = ALL_COLS
    # Sorting guarantees rows are in time order inside each engine.
    return df.sort_values(INDEX_COLS).reset_index(drop=True)


def load_subset(subset):
    """Return (train_df, test_df, rul_test) for one subset, e.g. 'FD001'."""
    train = load_cmapss_file(os.path.join(RAW_DIR, f"train_{subset}.txt"))
    test = load_cmapss_file(os.path.join(RAW_DIR, f"test_{subset}.txt"))
    rul_test = pd.read_csv(
        os.path.join(RAW_DIR, f"RUL_{subset}.txt"), header=None, names=["true_rul"]
    )
    return train, test, rul_test


def count_missing(df):
    """Total number of missing values in the dataframe."""
    return int(df.isna().sum().sum())


def forward_fill_per_engine(df):
    """Fill gaps using the previous cycle of the SAME engine only.
    (Never fill across engines: engine 2 must not inherit engine 1's values.)"""
    df = df.copy()
    cols = SETTING_COLS + SENSOR_COLS
    df[cols] = df.groupby("engine_id")[cols].ffill()
    return df


def find_constant_columns(train_df, columns, tol=1e-8):
    """Columns whose standard deviation is ~0 in the TRAINING data.
    They carry no information. We decide this from training data only."""
    stds = train_df[columns].std()
    return stds[stds <= tol].index.tolist()


def summarize_subset(subset):
    train, test, rul_test = load_subset(subset)
    train_lengths = train.groupby("engine_id")["cycle"].max()
    test_lengths = test.groupby("engine_id")["cycle"].max()
    constant = find_constant_columns(train, SETTING_COLS + SENSOR_COLS)
    return {
        "subset": subset,
        "train_rows": len(train),
        "train_engines": train["engine_id"].nunique(),
        "test_rows": len(test),
        "test_engines": test["engine_id"].nunique(),
        "rul_labels": len(rul_test),
        "train_missing": count_missing(train),
        "test_missing": count_missing(test),
        "train_min_cycles": int(train_lengths.min()),
        "train_mean_cycles": round(float(train_lengths.mean()), 1),
        "train_max_cycles": int(train_lengths.max()),
        "test_min_cycles": int(test_lengths.min()),
        "num_constant_cols": len(constant),
        "constant_cols": ", ".join(constant) if constant else "none",
    }


if __name__ == "__main__":
    os.makedirs(REPORT_DIR, exist_ok=True)
    rows = []
    for name in SUBSETS:
        info = summarize_subset(name)
        rows.append(info)
        print(f"\n===== {name} =====")
        for key, value in info.items():
            print(f"{key:>20}: {value}")

    summary = pd.DataFrame(rows)
    out_path = os.path.join(REPORT_DIR, "dataset_summary.csv")
    summary.to_csv(out_path, index=False)
    print(f"\nSaved summary table to {out_path}")