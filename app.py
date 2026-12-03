
# =========================================================
# 👁️ EYE DISEASE AI + CHATBOT + WIKIPEDIA LINK + PDF
# =========================================================

import streamlit as st
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import datetime
import os
import wikipedia
import webbrowser

from transformers import pipeline
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet

# =========================================================
# CONFIG
# =========================================================
IMG_SIZE = 224
MODEL_PATH = "eye_disease_model.h5"
HF_TOKEN = os.getenv("HF_TOKEN")
CONFIDENCE_THRESHOLD = 40

# =========================================================
# LOAD MODEL
# =========================================================
@st.cache_resource
def load_model_fn():
    return load_model(MODEL_PATH)

model = load_model_fn()

# =========================================================
# LOAD CHATBOT
# =========================================================
@st.cache_resource
def load_chatbot():
    return pipeline(
        "text2text-generation",
        model="google/flan-t5-large",
        token=HF_TOKEN
    )

chatbot = load_chatbot()

# =========================================================
# WIKIPEDIA FUNCTIONS
# =========================================================
def wiki_search(query):
    try:
        results = wikipedia.search(query)

        if not results:
            return None, "No result found", ""

        topic = results[0]
        page = wikipedia.page(topic)

        summary = wikipedia.summary(topic, sentences=3)
        return page.url, topic, summary

    except Exception as e:
        return None, "Error", str(e)

# =========================================================
# CLASS LABELS
# =========================================================
class_names = [
    "Central Serous Chorioretinopathy",
    "Diabetic Retinopathy",
    "Disc Edema",
    "Glaucoma",
    "Healthy",
    "Macular Scar",
    "Myopia",
    "Pterygium",
    "Retinal Detachment",
    "Retinitis Pigmentosa"
]

# =========================================================
# VALIDATION
# =========================================================
def valid_image(pred):
    return np.max(pred) * 100 >= CONFIDENCE_THRESHOLD

def image_check(img):
    arr = np.array(img)
    return 30 < arr.mean() < 220

# =========================================================
# PDF
# =========================================================
def generate_pdf(name, disease, conf):
    file = "report.pdf"
    doc = SimpleDocTemplate(file)
    styles = getSampleStyleSheet()
    content = []

    content.append(Paragraph("Eye Disease Report", styles["Title"]))
    content.append(Spacer(1, 10))

    content.append(Paragraph(f"Name: {name}", styles["Normal"]))
    content.append(Paragraph(f"Disease: {disease}", styles["Normal"]))
    content.append(Paragraph(f"Confidence: {conf:.2f}%", styles["Normal"]))

    doc.build(content)
    return file

# =========================================================
# AI CHATBOT
# =========================================================
def ask_ai(question):
    prompt = f"""
    You are an eye doctor AI.

    Explain:
    - Disease
    - Causes
    - Symptoms
    - Precautions

    Question: {question}
    """

    res = chatbot(prompt, max_new_tokens=200)
    return res[0]["generated_text"]

# =========================================================
# UI
# =========================================================
st.title("👁️ Eye Disease AI System")

name = st.text_input("Enter Patient Name")

# =========================================================
# IMAGE UPLOAD
# =========================================================
file = st.file_uploader("Upload Eye Image", type=["jpg", "png", "jpeg"])

if file:
    image = Image.open(file)
    st.image(image, width="stretch")

    if not image_check(image):
        st.error("Invalid Image")
        st.stop()

    # preprocessing FIX
    img = image.resize((IMG_SIZE, IMG_SIZE))
    img = np.array(img).astype("float32")

    if len(img.shape) == 2:
        img = np.stack((img,) * 3, axis=-1)

    if img.shape[-1] == 4:
        img = img[:, :, :3]

    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    pred = model.predict(img)
    idx = np.argmax(pred)
    conf = np.max(pred) * 100

    disease = class_names[idx]

    if not valid_image(pred):
        st.error("Not valid eye image")
        st.stop()

    st.success(f"Disease: {disease}")
    st.info(f"Confidence: {conf:.2f}%")

    # AI Explanation
    st.subheader("🤖 AI Explanation")
    st.write(ask_ai(disease))

    # PDF
    if st.button("Generate Report"):
        pdf = generate_pdf(name, disease, conf)
        with open(pdf, "rb") as f:
            st.download_button("Download Report", f)

# =========================================================
# CHATBOT
# =========================================================
st.markdown("---")
st.subheader("💬 AI Chatbot")

user = st.chat_input("Ask about eye diseases...")

if user:
    st.chat_message("user").write(user)
    reply = ask_ai(user)
    st.chat_message("assistant").write(reply)

# =========================================================
# 📚 WIKIPEDIA SECTION
# =========================================================
st.markdown("---")
st.subheader("📚 Wikipedia Search")

wiki_query = st.text_input("Search disease in Wikipedia")

if wiki_query:
    url, topic, summary = wiki_search(wiki_query)

    if url:
        st.success(f"🔹 {topic}")
        st.write(summary)

        # clickable link
        st.markdown(f"[🌐 Open Wikipedia Page]({url})")

        # optional auto-open
        if st.button("Open in Browser"):
            webbrowser.open(url)

    else:
        st.error(topic)

# =========================================================
# DISCLAIMER
# =========================================================
st.markdown("---")
st.warning("⚠️ AI-generated advice. Consult doctor.")
