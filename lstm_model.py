"""
lstm_model.py
Stage 5: LSTM RUL model with a genuine temporal-attention layer.
Architecture:
 Input(30, F) -> LSTM(64, seq) -> Dropout(0.3) -> TemporalAttention
 -> LSTM(32) -> Dropout(0.3) -> Dense(32, relu) -> Dense(1, linear)
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide TensorFlow info logs
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

WINDOW_SIZE = 30


@keras.utils.register_keras_serializable(package="pm")
class TemporalAttention(layers.Layer):
    """Additive (Bahdanau-style) attention over the time axis.
    Input : (batch, T, units_in)
    Output: weighted sequence (batch, T, units_in), weights (batch, T)"""

    def __init__(self, units=32, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.score_hidden = layers.Dense(units, activation="tanh", name="score_hidden")
        self.score_out = layers.Dense(1, name="score_out")

    def call(self, h):
        t = tf.cast(tf.shape(h)[1], h.dtype)
        scores = self.score_out(self.score_hidden(h))        # (batch, T, 1)
        weights = tf.nn.softmax(scores, axis=1)              # sums to 1 over time
        weighted = h * weights * t                           # re-weighted sequence
        return weighted, tf.squeeze(weights, axis=-1)        # (batch,T,u), (batch,T)

    def compute_output_shape(self, input_shape):
        return input_shape, (input_shape[0], input_shape[1])

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"units": self.units})
        return cfg


def build_lstm_attention_model(n_features, window=WINDOW_SIZE,
                               learning_rate=0.001, attention_units=32):
    inputs = keras.Input(shape=(window, n_features), name="sensor_window")
    x = layers.LSTM(64, return_sequences=True, name="lstm_1")(inputs)
    x = layers.Dropout(0.3, name="dropout_1")(x)
    x, _ = TemporalAttention(attention_units, name="attention")(x)
    x = layers.LSTM(32, name="lstm_2")(x)
    x = layers.Dropout(0.3, name="dropout_2")(x)
    x = layers.Dense(32, activation="relu", name="dense_32")(x)
    outputs = layers.Dense(1, activation="linear", name="rul")(x)

    model = keras.Model(inputs, outputs, name="lstm_rul_attention")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                  loss="mse", metrics=["mae"])
    return model


def build_attention_extractor(model):
    """Model that returns (RUL prediction, attention weights) from the SAME layers."""
    attn_weights = model.get_layer("attention").output[1]
    return keras.Model(model.input, [model.output, attn_weights],
                       name="rul_with_attention_weights")