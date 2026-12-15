
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from data_preprocessing import (
    load_subset,
    forward_fill_per_engine
)

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

SUBSET = "FD001"

MODEL_PATH = "models/autoencoder_FD001.keras"
SCALER_PATH = "models/autoencoder_scaler_FD001.joblib"
THRESHOLD_PATH = "models/autoencoder_threshold_FD001.json"

OUTPUT_DIR = "outputs/anomaly_evaluation"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("outputs/plots", exist_ok=True)

# --------------------------------------------------
# 1. LOAD SAVED MODEL, SCALER AND THRESHOLD
# --------------------------------------------------

print("\nLoading saved Autoencoder model...")

model = tf.keras.models.load_model(MODEL_PATH)

scaler = joblib.load(SCALER_PATH)

with open(THRESHOLD_PATH, "r") as file:
    metadata = json.load(file)

threshold = metadata["anomaly_threshold"]
sensors = metadata["sensors"]

print("Model loaded successfully.")
print("Scaler loaded successfully.")
print(f"Anomaly threshold: {threshold:.8f}")

# --------------------------------------------------
# 2. LOAD UNSEEN TEST DATA
# --------------------------------------------------

print("\nLoading FD001 test data...")

_, test_df, rul_test = load_subset(SUBSET)

test_df = forward_fill_per_engine(test_df)

print(f"Test rows: {len(test_df)}")
print(f"Test engines: {test_df['engine_id'].nunique()}")

# --------------------------------------------------
# 3. PREPARE SENSOR DATA
# --------------------------------------------------

print("\nPreparing sensor data...")

X_test = test_df[sensors].copy()

X_scaled = scaler.transform(X_test)

print("Scaled test data shape:", X_scaled.shape)

# --------------------------------------------------
# 4. RECONSTRUCTION AND ANOMALY SCORES
# --------------------------------------------------

print("\nCalculating reconstruction errors...")

X_reconstructed = model.predict(
    X_scaled,
    verbose=0
)

reconstruction_errors = np.mean(
    np.square(X_scaled - X_reconstructed),
    axis=1
)

test_df = test_df.copy()

test_df["reconstruction_error"] = reconstruction_errors

test_df["is_anomaly"] = (
    test_df["reconstruction_error"] > threshold
)

test_df["anomaly_label"] = np.where(
    test_df["is_anomaly"],
    "Anomaly Flag",
    "Normal"
)

# --------------------------------------------------
# 5. OVERALL RESULTS
# --------------------------------------------------

total_rows = len(test_df)

flagged_rows = int(test_df["is_anomaly"].sum())

normal_rows = total_rows - flagged_rows

flagged_percentage = (
    flagged_rows / total_rows * 100
)

print("\n--------------------------------------")
print("AUTOENCODER EVALUATION RESULTS")
print("--------------------------------------")

print("Total test observations:", total_rows)
print("Flagged observations:", flagged_rows)
print("Normal observations:", normal_rows)

print(
    f"Flagged percentage: {flagged_percentage:.2f}%"
)

print(
    f"Mean reconstruction error: "
    f"{reconstruction_errors.mean():.8f}"
)

print(
    f"Maximum reconstruction error: "
    f"{reconstruction_errors.max():.8f}"
)

# --------------------------------------------------
# 6. ENGINE-WISE ANOMALY SUMMARY
# --------------------------------------------------

engine_summary = (
    test_df.groupby("engine_id")
    .agg(
        total_cycles=("cycle", "count"),
        flagged_cycles=("is_anomaly", "sum"),
        mean_error=("reconstruction_error", "mean"),
        max_error=("reconstruction_error", "max")
    )
    .reset_index()
)

engine_summary["flagged_percentage"] = (
    engine_summary["flagged_cycles"]
    / engine_summary["total_cycles"] * 100
)

engine_summary = engine_summary.sort_values(
    "flagged_cycles",
    ascending=False
)

# --------------------------------------------------
# 7. SAVE CSV RESULTS
# --------------------------------------------------

observation_path = os.path.join(
    OUTPUT_DIR,
    "FD001_anomaly_observations.csv"
)

engine_path = os.path.join(
    OUTPUT_DIR,
    "FD001_engine_anomaly_summary.csv"
)

test_df.to_csv(observation_path, index=False)

engine_summary.to_csv(engine_path, index=False)

print("\nCSV files saved:")
print(observation_path)
print(engine_path)

# --------------------------------------------------
# 8. PLOT RECONSTRUCTION ERROR HISTOGRAM
# --------------------------------------------------

plt.figure(figsize=(10, 6))

plt.hist(
    reconstruction_errors,
    bins=50,
    alpha=0.75,
    edgecolor="black"
)

plt.axvline(
    threshold,
    linestyle="--",
    linewidth=2,
    label=f"Threshold = {threshold:.5f}"
)

plt.xlabel("Reconstruction Error")
plt.ylabel("Number of Observations")
plt.title("FD001 Autoencoder Anomaly Score Distribution")
plt.legend()
plt.tight_layout()

histogram_path = (
    "outputs/plots/autoencoder_anomaly_histogram_FD001.png"
)

plt.savefig(histogram_path, dpi=300)
plt.close()

# --------------------------------------------------
# 9. PLOT ANOMALY SCORES FOR SAMPLE ENGINES
# --------------------------------------------------

sample_engines = (
    engine_summary.head(5)["engine_id"].tolist()
)

plt.figure(figsize=(12, 7))

for engine_id in sample_engines:

    engine_data = test_df[
        test_df["engine_id"] == engine_id
    ]

    plt.plot(
        engine_data["cycle"],
        engine_data["reconstruction_error"],
        label=f"Engine {engine_id}"
    )

plt.axhline(
    threshold,
    linestyle="--",
    linewidth=2,
    color="red",
    label="Anomaly Threshold"
)

plt.xlabel("Operating Cycle")
plt.ylabel("Reconstruction Error")
plt.title("FD001 Anomaly Scores for Top 5 Flagged Engines")
plt.legend()
plt.tight_layout()

engine_plot_path = (
    "outputs/plots/autoencoder_anomaly_engines_FD001.png"
)

plt.savefig(engine_plot_path, dpi=300)
plt.close()

# --------------------------------------------------
# 10. SAVE OVERALL METRICS
# --------------------------------------------------

results = {
    "subset": SUBSET,
    "total_test_observations": int(total_rows),
    "total_engines": int(test_df["engine_id"].nunique()),
    "flagged_observations": flagged_rows,
    "normal_observations": normal_rows,
    "flagged_percentage": float(flagged_percentage),
    "mean_reconstruction_error": float(
        reconstruction_errors.mean()
    ),
    "max_reconstruction_error": float(
        reconstruction_errors.max()
    ),
    "anomaly_threshold": float(threshold)
}

metrics_path = os.path.join(
    OUTPUT_DIR,
    "FD001_anomaly_metrics.json"
)

with open(metrics_path, "w") as file:
    json.dump(results, file, indent=4)

print("\n--------------------------------------")
print("STAGE 10 EVALUATION COMPLETED!")
print("--------------------------------------")

print("\nSaved files:")
print("- Observation CSV")
print("- Engine summary CSV")
print("- Metrics JSON")
print("- Anomaly histogram")
print("- Engine anomaly plot")
