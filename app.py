import streamlit as st
import tensorflow as tf
import keras
import numpy as np
import cv2
from PIL import Image
import json


st.set_page_config(
    page_title="Fruit AI Classifier",
    page_icon="🍎",
    layout="wide"
)

st.markdown("""
<style>

.stApp{
background: linear-gradient(135deg,#0f172a,#1e293b);
color:white;
}

.main-title{
font-size:48px;
font-weight:700;
text-align:center;
color:#22c55e;
}

.subtitle{
text-align:center;
color:#94a3b8;
font-size:18px;
margin-bottom:20px;
}

.result{
font-size:34px;
font-weight:bold;
color:#22c55e;
}

.section-title{
font-size:22px;
font-weight:bold;
margin-top:20px;
}

.footer{
text-align:center;
margin-top:40px;
color:#64748b;
}

</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">🍎 Fruit AI Classifier</p>', unsafe_allow_html=True)

st.markdown(
'<p class="subtitle">Deep Learning Model using CNN + Transfer Learning</p>',
unsafe_allow_html=True
)

st.divider()

model = keras.layers.TFSMLayer(
    "fruit_model",
    call_endpoint="serving_default"
)

with open("class_names.json") as f:
    class_names = json.load(f)

fruit_emojis = {
    "Apple":"🍎",
    "Banana":"🍌",
    "Orange":"🍊",
    "Grape":"🍇",
    "Strawberry":"🍓",
    "Pear":"🍐",
    "Peach":"🍑",
    "Pineapple":"🍍",
    "Cherry":"🍒",
    "Lemon":"🍋",
    "Mango":"🥭",
    "Watermelon":"🍉",
    "Carrot":"🥕",
    "Broccoli":"🥦",
    "Cucumber":"🥒",
    "Tomato":"🍅"
}

uploaded_file = st.file_uploader(
    "📤 Upload a fruit image",
    type=["jpg","jpeg","png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    img = np.array(image)
    img = cv2.resize(img,(224,224))
    img = img/255.0
    img = np.expand_dims(img, axis=0)

    prediction = model(img)
    prediction = list(prediction.values())[0].numpy()[0]

    class_index = np.argmax(prediction)

    predicted_class = class_names[class_index].rsplit(" ",1)[0]

    emoji = fruit_emojis.get(predicted_class.split()[0], "🍎")

    confidence = prediction[class_index] * 100

    col1, col2, col3 = st.columns([1.3,1,1], gap="large")

    
    with col1:
        st.image(image, caption="Uploaded Image", use_container_width=True)

    
    with col2:

        st.markdown('<p class="section-title">🧠 AI Prediction</p>', unsafe_allow_html=True)

        st.markdown(
            f'<p class="result">{emoji} {predicted_class}</p>',
            unsafe_allow_html=True
        )

        st.markdown('<p class="section-title">Model Confidence</p>', unsafe_allow_html=True)

        st.progress(float(confidence/100))

        st.write(f"{confidence:.2f}%")

    
    with col3:

        st.markdown('<p class="section-title">🔍 Top Predictions</p>', unsafe_allow_html=True)

        top3 = prediction.argsort()[-3:][::-1]

        for i in top3:

            fruit = class_names[i].rsplit(" ",1)[0]

            emoji = fruit_emojis.get(fruit.split()[0], "🍎")

            score = prediction[i] * 100

            st.write(f"**{emoji} {fruit}**")

            st.progress(float(score/100))

            st.write(f"{score:.2f}%")


st.markdown(
'<p class="footer">Built with Deep Learning • CNN • Transfer Learning</p>',
unsafe_allow_html=True
)