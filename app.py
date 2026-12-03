
# =========================================================
# EYE DISEASE AI + CHATBOT + WIKIPEDIA + PDF REPORT
# =========================================================

import streamlit as st
import numpy as np
import os
import io
import datetime
import wikipedia

from tensorflow.keras.models import load_model
from PIL import Image
from transformers import pipeline

from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4


# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="AI Eye Disease Detection",
    page_icon="👁️",
    layout="wide"
)

IMG_SIZE = 224
MODEL_PATH = "eye_disease_model.h5"
CONFIDENCE_THRESHOLD = 40

HF_TOKEN = os.getenv("HF_TOKEN")

# =========================================================
# CLASS LABELS
# IMPORTANT: Must match training class order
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
# DISEASE RECOMMENDATIONS
# =========================================================

recommendations = {
    "Central Serous Chorioretinopathy":
        "Consult a retina specialist and attend regular eye examinations.",

    "Diabetic Retinopathy":
        "Monitor blood sugar and blood pressure. Consult an eye specialist regularly.",

    "Disc Edema":
        "Seek prompt medical evaluation by an ophthalmologist.",

    "Glaucoma":
        "Check eye pressure regularly and follow your doctor's treatment plan.",

    "Healthy":
        "Maintain healthy eye habits and attend regular eye examinations.",

    "Macular Scar":
        "Consult a retina specialist and monitor changes in central vision.",

    "Myopia":
        "Get regular eye examinations and use prescribed corrective lenses.",

    "Pterygium":
        "Protect your eyes from UV light, dust and wind. Consult an ophthalmologist.",

    "Retinal Detachment":
        "Seek emergency eye care immediately. Do not delay medical evaluation.",

    "Retinitis Pigmentosa":
        "Consult a retina specialist for regular monitoring and vision support."
}


# =========================================================
# LOAD TRAINED MODEL
# =========================================================

@st.cache_resource
def load_model_fn():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return load_model(MODEL_PATH, compile=False)


try:
    model = load_model_fn()

except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


# =========================================================
# LOAD AI CHATBOT
# =========================================================

@st.cache_resource
def load_chatbot():

    return pipeline(
        task="text2text-generation",
        model="google/flan-t5-small",
        tokenizer="google/flan-t5-small",
        token=HF_TOKEN if HF_TOKEN else None,
        device=-1
    )


def ask_ai(question):

    try:
        chatbot = load_chatbot()

        prompt = (
            "You are an educational eye health assistant. "
            "Give a simple and clear answer. "
            "Explain the condition, possible causes, symptoms "
            "and precautions when relevant. "
            "Do not claim to diagnose or prescribe medicine. "
            "Recommend an eye specialist for medical concerns. "
            "Question: " + question
        )

        result = chatbot(
            prompt,
            max_new_tokens=150,
            do_sample=False
        )

        return result[0]["generated_text"]

    except Exception as e:
        return (
            "Chatbot is temporarily unavailable. "
            f"Error: {str(e)}"
        )


# =========================================================
# WIKIPEDIA SEARCH
# =========================================================

def wiki_search(query):

    try:
        results = wikipedia.search(query)

        if not results:
            return None, "No result found", ""

        topic = results[0]

        page = wikipedia.page(
            topic,
            auto_suggest=False
        )

        summary = wikipedia.summary(
            topic,
            sentences=3,
            auto_suggest=False
        )

        return page.url, topic, summary

    except Exception as e:
        return None, "Search error", str(e)


# =========================================================
# IMAGE VALIDATION
# =========================================================

def image_check(img):

    if img.width < 50 or img.height < 50:
        return False

    arr = np.array(img.convert("RGB"))

    if arr.std() < 5:
        return False

    return True


# =========================================================
# IMAGE PREPROCESSING
# =========================================================

def preprocess_image(image):

    image = image.convert("RGB")

    image = image.resize(
        (IMG_SIZE, IMG_SIZE)
    )

    img_array = np.array(
        image,
        dtype=np.float32
    )

    img_array = img_array / 255.0

    img_array = np.expand_dims(
        img_array,
        axis=0
    )

    return img_array


# =========================================================
# PDF REPORT GENERATION
# =========================================================

def generate_pdf(name, disease, confidence):

    buffer = io.BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4
    )

    styles = getSampleStyleSheet()

    content = []

    content.append(
        Paragraph(
            "AI RETINAL DISEASE DETECTION REPORT",
            styles["Title"]
        )
    )

    content.append(Spacer(1, 20))

    content.append(
        Paragraph(
            f"Patient Name: {name}",
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 10))

    content.append(
        Paragraph(
            f"Date: {datetime.datetime.now().strftime('%d-%m-%Y %H:%M')}",
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            f"Predicted Condition: {disease}",
            styles["Heading2"]
        )
    )

    content.append(Spacer(1, 10))

    content.append(
        Paragraph(
            f"Model Confidence: {confidence:.2f}%",
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 15))

    content.append(
        Paragraph(
            "General Recommendation:",
            styles["Heading2"]
        )
    )

    content.append(
        Paragraph(
            recommendations.get(disease, "Consult an eye specialist."),
            styles["Normal"]
        )
    )

    content.append(Spacer(1, 20))

    content.append(
        Paragraph(
            "Disclaimer: This is an AI-generated prediction "
            "for educational purposes only. It is not a medical "
            "diagnosis. Please consult a qualified ophthalmologist.",
            styles["Italic"]
        )
    )

    doc.build(content)

    buffer.seek(0)

    return buffer.getvalue()


# =========================================================
# MAIN APPLICATION UI
# =========================================================

st.title("👁️ AI-Based Retinal Disease Detection")

st.write(
    "Upload a retinal image to get an AI-based "
    "disease classification prediction."
)

st.info(
    "This system is an educational project and does not "
    "replace professional medical diagnosis."
)


# =========================================================
# PATIENT DETAILS
# =========================================================

name = st.text_input(
    "Enter Patient Name"
)


# =========================================================
# IMAGE UPLOAD
# =========================================================

st.subheader("📤 Upload Retinal Image")

file = st.file_uploader(
    "Upload Eye Image",
    type=["jpg", "jpeg", "png"]
)


if file is not None:

    try:

        image = Image.open(file).convert("RGB")

        st.image(
            image,
            caption="Uploaded Retinal Image",
            width=350
        )

        if not image_check(image):

            st.error("Invalid or unclear image.")
            st.stop()

        if st.button(
            "🔍 Detect Eye Disease",
            type="primary"
        ):

            with st.spinner("Analyzing retinal image..."):

                img = preprocess_image(image)

                pred = model.predict(
                    img,
                    verbose=0
                )

                pred = np.asarray(pred)

                if pred.ndim != 2 or pred.shape[1] != len(class_names):
                    st.error(
                        "Model output does not match the "
                        "10 configured disease classes. "
                        "Check your training class order."
                    )
                    st.stop()

                probabilities = pred[0]

                idx = int(np.argmax(probabilities))

                conf = float(probabilities[idx]) * 100

                disease = class_names[idx]

            # Save prediction in session state

            st.session_state["disease"] = disease
            st.session_state["confidence"] = conf
            st.session_state["patient"] = name.strip() or "Not Provided"

        # Display saved prediction

        if "disease" in st.session_state:

            disease = st.session_state["disease"]
            conf = st.session_state["confidence"]

            st.markdown("---")

            st.subheader("📊 Prediction Result")

            if conf < CONFIDENCE_THRESHOLD:

                st.error(
                    "Low-confidence prediction. "
                    "The result is inconclusive. "
                    "Please consult an eye specialist."
                )

            else:

                st.success(
                    f"Predicted Condition: {disease}"
                )

                st.metric(
                    "Prediction Confidence",
                    f"{conf:.2f}%"
                )

                st.subheader("💡 General Recommendations")

                st.write(
                    recommendations.get(
                        disease,
                        "Consult an eye specialist."
                    )
                )

                # AI explanation

                st.subheader("🤖 AI Explanation")

                if st.button("Generate AI Explanation"):

                    with st.spinner("Generating explanation..."):

                        explanation = ask_ai(
                            "Explain " + disease +
                            " in simple English. Include causes, "
                            "symptoms and precautions."
                        )

                    st.write(explanation)

                # PDF report

                st.subheader("📄 Download PDF Report")

                pdf_data = generate_pdf(
                    st.session_state["patient"],
                    disease,
                    conf
                )

                st.download_button(
                    label="📥 Download Report",
                    data=pdf_data,
                    file_name="eye_disease_report.pdf",
                    mime="application/pdf"
                )

    except Exception as e:

        st.error(
            f"Image processing error: {str(e)}"
        )


# =========================================================
# AI CHATBOT
# =========================================================

st.markdown("---")

st.subheader("💬 AI Eye Health Chatbot")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

for message in st.session_state.chat_history:

    with st.chat_message(message["role"]):
        st.write(message["content"])


user_question = st.chat_input(
    "Ask questions about eye diseases..."
)

if user_question:

    st.session_state.chat_history.append(
        {
            "role": "user",
            "content": user_question
        }
    )

    with st.chat_message("user"):
        st.write(user_question)

    with st.chat_message("assistant"):

        with st.spinner("AI is generating an answer..."):

            answer = ask_ai(user_question)

        st.write(answer)

    st.session_state.chat_history.append(
        {
            "role": "assistant",
            "content": answer
        }
    )


# =========================================================
# WIKIPEDIA SECTION
# =========================================================

st.markdown("---")

st.subheader("📚 Wikipedia Disease Information")

wiki_query = st.text_input(
    "Search an eye disease in Wikipedia"
)

if st.button("Search Wikipedia"):

    if wiki_query.strip():

        with st.spinner("Searching Wikipedia..."):

            url, topic, summary = wiki_search(
                wiki_query.strip()
            )

        if url:

            st.success(topic)

            st.write(summary)

            st.markdown(
                f"[🌐 Open Wikipedia Page]({url})"
            )

        else:

            st.error(
                f"{topic}: {summary}"
            )

    else:

        st.warning("Please enter a search topic.")


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.warning(
    "⚠️ Medical Disclaimer: AI predictions and chatbot "
    "responses are for educational purposes only. "
    "They are not a substitute for professional medical "
    "advice, diagnosis or treatment. Seek urgent eye care "
    "for sudden vision loss, flashes, floaters or a "
    "curtain-like shadow."
)

st.caption(
    "AI-Based Retinal Disease Detection | Deep Learning Project"
)
