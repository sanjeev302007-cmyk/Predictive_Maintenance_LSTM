"""test_lstm_model.py - checks the model BEFORE we spend time training it."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from tensorflow import keras

from sequence_preparation import prepare_sequences
from lstm_model import build_lstm_attention_model, build_attention_extractor

keras.utils.set_random_seed(42)
seq = prepare_sequences("FD001")
X_tr, y_tr, _ = seq["train"]
X_va, y_va, _ = seq["val"]
n_features = X_tr.shape[2]

model = build_lstm_attention_model(n_features)
model.summary()

Xb, yb = X_tr[:64], y_tr[:64]
pred = model.predict(Xb, verbose=0)
extractor = build_attention_extractor(model)
pred2, attn = extractor.predict(Xb, verbose=0)

print("\n--- Self-tests ---")
print("Prediction shape is (64, 1):", pred.shape == (64, 1))
print("Attention shape is (64, 30):", attn.shape == (64, 30))
print("Attention weights sum to 1 for every window:", bool(np.allclose(attn.sum(axis=1), 1.0, atol=1e-5)))
print("Extractor gives identical predictions:", bool(np.allclose(pred, pred2, atol=1e-6)))
print(f"Untrained attention weights are near-uniform (1/30 = 0.0333): "
      f"min {attn.min():.4f}, max {attn.max():.4f}")

with tf.GradientTape() as tape:
    out = model(Xb, training=False)
    loss = tf.reduce_mean(tf.square(out - yb[:, None]))
grads = tape.gradient(loss, model.get_layer("attention").trainable_variables)
grad_norm = float(tf.sqrt(sum(tf.reduce_sum(g ** 2) for g in grads if g is not None)))
print("Gradients reach the attention layer (it influences the loss):",
      all(g is not None for g in grads) and grad_norm > 0)

path = os.path.join("models", "_roundtrip_test.keras")
os.makedirs("models", exist_ok=True)
model.save(path)
reloaded = keras.models.load_model(path, compile=False)
print("Save -> reload gives identical predictions:",
      bool(np.allclose(pred, reloaded.predict(Xb, verbose=0), atol=1e-6)))
os.remove(path)

base = np.full_like(y_va, y_tr.mean())
print(f"\nBaseline (always predict mean train RUL = {y_tr.mean():.1f}) on validation: "
      f"RMSE {np.sqrt(np.mean((y_va - base) ** 2)):.2f}, MAE {np.mean(np.abs(y_va - base)):.2f}")
print("Trainable parameters:", model.count_params())