# 🍎 Fruit AI Classifier

A deep learning web application that classifies fruits and vegetables from images using **CNN + Transfer Learning**.

---

## 🚀 Demo

Upload an image of a fruit or vegetable, and the model will predict:

* 🧠 Predicted class
* 📊 Confidence score
* 🔍 Top 3 predictions

---

## 🧠 Model Overview

* Architecture: CNN + Transfer Learning
* Base Model: MobileNetV2
* Framework: TensorFlow / Keras
* Input Size: 224x224 RGB images

---

## 📊 Dataset

This project uses the **Fruits-360 Dataset**, which contains thousands of labeled images of fruits and vegetables.

📌 Dataset Link:
https://www.kaggle.com/datasets/moltean/fruits

* Images are organized into folders (each folder = class)
* Includes training and test sets
* High-quality labeled images

---

## 📂 Project Structure

fruit-ai-classifier
│
├── app.py
├── fruit_image_classifier.ipynb
├── class_names.json
├── fruit_model/
├── requirements.txt
├── README.md
├── Fruit Report.pdf

---

## ⚠️ Requirements

* Python **3.10** (Very Important ⚠️)
* TensorFlow works correctly only with Python 3.10

---

## 🖥️ How to Run

### 1️⃣ Install dependencies

py -3.10 -m pip install -r requirements.txt

---

### 2️⃣ Run the app

py -3.10 -m streamlit run app.py

---

## 📸 Features

* 🎨 Modern UI with dark mode
* 🧠 AI-based predictions
* 📊 Confidence bar
* 🔍 Top 3 predictions
* 🍌 Dynamic emojis based on fruit type

---

## 🧪 How it Works

1. Upload an image
2. Image is preprocessed (resize + normalization)
3. Model performs prediction
4. Results are displayed instantly

---

## 📊 Technologies Used

* Python
* TensorFlow
* Keras
* Streamlit
* OpenCV
* NumPy
* Pillow

---

## 💡 Key Concepts

* Convolutional Neural Networks (CNN)
* Transfer Learning
* Image Classification
* Model Evaluation
* Data Preprocessing

---

## 👨‍💻 Author

**Amir Ali Attia**

---

## 📌 Description

This project demonstrates how to build a real-world AI application using deep learning and deploy it using Streamlit.
