import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
import matplotlib.pyplot as plt

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(page_title="Brain Tumor Segmentation", layout="centered")

st.title("🧠 Brain Tumor Segmentation (U-Net)")

# -----------------------------
# Load model
# -----------------------------
@st.cache_resource
def load_unet_model():
    model = load_model("model/brain_segmentation.h5", compile=False)
    return model

model = load_unet_model()

# -----------------------------
# Preprocessing
# -----------------------------
def preprocess_image(uploaded_file, target_size=(128, 128)):
    img = Image.open(uploaded_file).convert("L")  # convert to grayscale
    img = img.resize(target_size)
    img_array = np.array(img) / 255.0  # normalize
    img_array = np.expand_dims(img_array, axis=-1)  # add channel dimension
    img_array = np.expand_dims(img_array, axis=0)   # add batch dimension
    return img_array, img

# -----------------------------
# Prediction
# -----------------------------
def predict_mask(img_array):
    pred = model.predict(img_array)[0, :, :, 0]
    mask = (pred > 0.5).astype(np.uint8)
    return mask

# -----------------------------
# UI
# -----------------------------
uploaded_file = st.file_uploader("Upload a brain MRI image", type=["png", "jpg", "jpeg", "tif"])

if uploaded_file:
    with st.spinner("Segmenting..."):
        img_array, original_img = preprocess_image(uploaded_file)
        mask = predict_mask(img_array)

        # Display results
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Original Image")
            st.image(original_img, use_column_width=True)

        with col2:
            st.subheader("Predicted Mask")
            st.image(mask * 255, use_column_width=True, caption="Segmented Tumor Region")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown("Made with ❤️ using Streamlit and U-Net")
