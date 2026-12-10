
import tensorflow as tf

MODEL_PATH = "downloads/crop_rnn_model (3).h5"

# Recreate the original model architecture
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(1, 97)),
    tf.keras.layers.SimpleRNN(128, return_sequences=True),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.SimpleRNN(64, return_sequences=False),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(1, activation="linear")
])

# Build model
model.build(input_shape=(None, 1, 97))

# Load original trained weights
model.load_weights(MODEL_PATH, by_name=True, skip_mismatch=False)

print("MODEL WEIGHTS LOADED SUCCESSFULLY")
print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)

# Test prediction with dummy input
import numpy as np

sample = np.zeros((1, 1, 97), dtype=np.float32)
prediction = model.predict(sample, verbose=0)

print("Test prediction:", prediction)
