from pathlib import Path
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

st.title("Traffic Sign Recognition")

model = tf.keras.models.load_model("models/simple_model.h5", compile=False)

file = st.file_uploader("Upload a sign", type=["png", "jpg", "jpeg", "ppm"])
if file:
    img = Image.open(file).convert("RGB")
    x = np.array(img.resize((32, 32)), dtype="float32") / 255.0
    probs = model.predict(x[None])[0]
    st.image(img, width=200, caption="Your image")
    for i in probs.argsort()[::-1][:3]:
        st.write(f"Class {i}: {probs[i]:.1%}")
        ref = Path(f"data/raw/GTSRB/Meta/{i}.png")
        if ref.exists():
            st.image(str(ref), width=80)