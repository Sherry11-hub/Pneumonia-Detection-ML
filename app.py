"""
Pneumonia Detection — Streamlit Web App

Run with:
    streamlit run app.py

Make sure 'pneumonia_detector.h5' (created by train_model.py)
is in the same folder as this file.
"""

import streamlit as st
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np


# ----------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------

st.set_page_config(
    page_title="Pneumonia Detector",
    page_icon="🫁",
    layout="centered"
)


# ----------------------------------------------------------------------
# LOAD MODEL (cached so it only loads once, not on every interaction)
# ----------------------------------------------------------------------

@st.cache_resource
def get_model():
    return load_model("pneumonia_detector.h5")

model = get_model()


# ----------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------

st.title("🫁 Pneumonia Detection from Chest X-Ray")
st.write(
    "Upload a chest X-ray image and this AI model will predict whether "
    "it shows signs of pneumonia."
)

st.info(
   "⚠️ **Disclaimer:** This is a student/portfolio project for educational "
   "purposes only. It is **not** a medical device and should never be used "
    "for real diagnosis. Always consult a qualified doctor.",
    icon="⚠️"
)

uploaded_file = st.file_uploader(
    "Choose a chest X-ray image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded X-Ray", width=300)

    with st.spinner("Analyzing image..."):
        # Preprocess to match training pipeline
        img = image.resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
        prediction = model.predict(img_array)[0][0]

    st.subheader("Result")

    if prediction > 0.5:
        confidence = prediction * 100
        st.error(f"⚠️ **PNEUMONIA detected** — {confidence:.1f}% confidence")
    else:
        confidence = (1 - prediction) * 100
        st.success(f"✅ **NORMAL** — {confidence:.1f}% confidence")

    st.progress(float(prediction if prediction > 0.5 else 1 - prediction))

else:
    st.write("👆 Upload an image to get started.")

st.markdown("---")
st.caption("Built with TensorFlow (MobileNetV2 transfer learning) + Streamlit")
