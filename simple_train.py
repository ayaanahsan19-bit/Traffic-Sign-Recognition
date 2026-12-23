from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from PIL import Image

root = Path("data/raw/GTSRB")

def load(name):
    df = pd.read_csv(root / name)
    x = np.stack([np.array(Image.open(root / p).convert("RGB").resize((32, 32))) for p in df["Path"]])
    return x.astype("float32") / 255.0, df["ClassId"].to_numpy()

print("Loading images...")
x, y = load("Train.csv")
order = np.random.permutation(len(x))
x, y = x[order], y[order]

model = tf.keras.Sequential([
    tf.keras.Input((32, 32, 3)),
    layers.Conv2D(32, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation="relu"),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation="relu"),
    layers.Dropout(0.3),
    layers.Dense(43, activation="softmax"),
])
model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(x, y, batch_size=64, epochs=10, validation_split=0.1)

x_test, y_test = load("Test.csv")
print("TEST accuracy:", model.evaluate(x_test, y_test, verbose=0)[1])
Path("models").mkdir(exist_ok=True)
model.save("models/simple_model.h5")