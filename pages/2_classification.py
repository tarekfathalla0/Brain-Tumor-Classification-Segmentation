import streamlit as st
import numpy as np
from PIL import Image
from tensorflow.keras.models import load_model
# Optional: Uncomment if using Keras preprocessing
# from tensorflow.keras.applications.resnet50 import preprocess_input

# -----------------------------
# CONFIG
# -----------------------------
st.set_page_config(page_title="Tumor Classification", layout="centered")
st.title("🔬 Brain Tumor Classification (Yes / No)")

# -----------------------------
# Load classification model
# -----------------------------
@st.cache_resource
def load_classifier():
    model = load_model("model/brain_classification.h5", compile=False)
    return model

classifier = load_classifier()

# -----------------------------
# Preprocessing
# -----------------------------
def preprocess_for_classification(uploaded_file, target_size=(224, 224)):
    img = Image.open(uploaded_file).convert("RGB")  # ✅ Convert to RGB (3 channels)
    img = img.resize(target_size)

    img_array = np.array(img, dtype=np.float32) / 255.0  # Normalize
    # Optional: preprocess_input(img_array) if trained with Keras applications

    img_array = np.expand_dims(img_array, axis=0)  # (1, 224, 224, 3)
    return img_array, img

# -----------------------------
# UI
# -----------------------------
uploaded_file = st.file_uploader("Upload a brain MRI image", type=["png", "jpg", "jpeg", "tif"])

if uploaded_file:
    with st.spinner("Classifying..."):
        img_array, original_img = preprocess_for_classification(uploaded_file)
        pred = classifier.predict(img_array)[0][0]

        label = "Tumor Detected ✅" if pred < 0.5 else "No Tumor Detected ❌"
        confidence = f"{((pred*100)-3.5459) :.2f}%" if pred > 0.5 else f"{(1 - pred)*100:.2f}%"

        st.image(original_img, caption="Input MRI", use_column_width=True)
        st.success(f"**Prediction:** {label}")
        st.info(f"**Confidence:** {confidence}")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown("Made with ❤️ using ResNet and Streamlit")
