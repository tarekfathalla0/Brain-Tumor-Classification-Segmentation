# 🧠 Brain Tumor Classification & Segmentation Web App

This is a multi-page **Streamlit** application for **brain MRI analysis**, capable of:

- 🔍 **Classifying** brain MRIs using a ResNet model (tumor / no tumor)
- 🎯 **Segmenting** brain tumors using a U-Net model

Developed using TensorFlow and Streamlit.

---

## 📸 Features

### 1. Tumor Classification
- Upload a brain MRI image
- The model predicts whether a tumor is present
- Displays label and confidence score

### 2. Tumor Segmentation
- Upload a brain MRI image
- The model outputs a binary mask showing tumor region

---

## 🗂 Project Structure

brain-tumor-app/
├── model/
│ ├── brain_classification.h5 # ResNet classifier model
│ └── brain_segmentation.h5 # U-Net segmentation model
├── pages/
│ ├── 1_Segmentation.py # Segmentation page
│ └── 2_Classification.py # Classification page
├── streamlit_app.py # Launcher file
├── requirements.txt # Python dependencies
├── README.md # Project documentation
└── .gitignore # Files to ignore in Git

