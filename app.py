
from flask import Flask, render_template, request
import numpy as np
import tensorflow as tf

from sequence_preparation import prepare_sequences
from lstm_model import TemporalAttention

app = Flask(__name__)

# Load the trained LSTM model
model = tf.keras.models.load_model(
    "models/lstm_rul_FD001.keras",
    custom_objects={
        "TemporalAttention": TemporalAttention,
        "pm>TemporalAttention": TemporalAttention
    }
)

# Prepare FD001 test sequences
print("Preparing FD001 test sequences...")

sequences = prepare_sequences(subset="FD001", save=False)

X_test, y_test, test_meta = sequences["test_last"]

print("Test sequences prepared successfully.")


# Dashboard page
@app.route("/")
def home():
    return render_template("index.html")


# RUL prediction page
@app.route("/rul", methods=["GET"])
def rul_page():
    return render_template("rul.html")


# Predict remaining useful life
@app.route("/predict", methods=["POST"])
def predict():

    engine_id = request.form.get("engine_id", type=int)

    if engine_id is None or engine_id < 1 or engine_id > 100:
        return render_template(
            "rul.html",
            error="Please enter a valid engine ID between 1 and 100."
        )

    # Find the selected engine
    matching_indices = np.where(
        test_meta["engine_id"].values == engine_id
    )[0]

    if len(matching_indices) == 0:
        return render_template(
            "rul.html",
            error="Engine ID not found. Please enter an ID from 1 to 100."
        )

    index = matching_indices[0]

    # Get the engine's final sequence
    engine_sequence = X_test[index:index + 1]

    # Predict RUL
    prediction = float(
        model.predict(engine_sequence, verbose=0)[0][0]
    )

    prediction = max(0, prediction)
    prediction = round(prediction, 2)

    # Determine engine condition
    if prediction > 75:
        condition = "Healthy"
        condition_class = "healthy"

    elif prediction > 30:
        condition = "Warning"
        condition_class = "warning"

    else:
        condition = "Critical"
        condition_class = "critical"

    return render_template(
        "rul.html",
        prediction=prediction,
        engine_id=engine_id,
        condition=condition,
        condition_class=condition_class
    )


# Anomaly detection page
@app.route("/anomaly")
def anomaly_page():
    return render_template("anomaly.html")


# Run Flask application
if __name__ == "__main__":
    app.run(debug=True)
