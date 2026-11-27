from pathlib import Path
import joblib
import streamlit as st

from src.preprocessing import clean_text, add_language_marker, LANGUAGE_NAMES
from src.language_detection import detect_language

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "multilingual_classifier.joblib"

st.set_page_config(
    page_title="Multilingual Text Classifier",
    page_icon="🌐",
    layout="centered"
)

st.title("🌐 Multilingual Text Classification")
st.caption("Classify news text in English, Hindi, Bengali and Tamil.")

if not MODEL_PATH.exists():
    st.error(
        "The trained model was not found. First prepare the dataset and run "
        "`python train.py`."
    )
    st.stop()

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

bundle = load_model()
vectorizer = bundle["vectorizer"]
model = bundle["model"]

language_choice = st.selectbox(
    "Choose language",
    ["Auto-detect", "English", "Hindi", "Bengali", "Tamil"]
)
text = st.text_area(
    "Enter a sentence or news paragraph",
    height=180,
    placeholder="Example: भारत ने क्रिकेट मैच में शानदार जीत हासिल की।"
)

if st.button("Classify Text", type="primary", use_container_width=True):
    if not text.strip():
        st.warning("Please enter some text before classification.")
    else:
        cleaned = clean_text(text)
        if not cleaned:
            st.warning("No usable text remains after cleaning.")
        else:
            if language_choice == "Auto-detect":
                lang_code, lang_name = detect_language(cleaned)
            else:
                lang_code = {
                    "English": "en", "Hindi": "hi",
                    "Bengali": "bn", "Tamil": "ta"
                }[language_choice]
                lang_name = language_choice

            if lang_code is None:
                st.error("Language detection was uncertain. Please select the language manually.")
            else:
                model_input = add_language_marker([cleaned], [lang_code])
                features = vectorizer.transform(model_input)
                prediction = model.predict(features)[0]

                st.success("Classification complete")
                col1, col2 = st.columns(2)
                col1.metric("Detected / selected language", lang_name)
                col2.metric("Predicted category", prediction.title())

                if hasattr(model, "predict_proba"):
                    probabilities = model.predict_proba(features)[0]
                    confidence = float(probabilities.max())
                    st.metric("Model confidence", f"{confidence * 100:.1f}%")
                    st.caption(
                        "Confidence is the model's estimated probability, not a guarantee "
                        "that the prediction is correct."
                    )
                    st.subheader("Category scores")
                    scores = {
                        label: float(score)
                        for label, score in zip(model.classes_, probabilities)
                    }
                    st.bar_chart(scores)

                with st.expander("View cleaned text"):
                    st.write(cleaned)

st.divider()
st.caption("Academic prototype. Predictions depend on the coverage and quality of the training dataset.")
