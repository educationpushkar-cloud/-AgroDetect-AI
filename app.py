"""Streamlit interface for tomato leaf classification."""

from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from agrodetect.config import CLASS_NAMES_FILENAME, MODEL_FILENAME
from agrodetect.inference import load_classifier, predict_image
from agrodetect.labels import format_tomato_condition

MODEL_DIR = Path(__file__).resolve().parent / "models"


@st.cache_resource(max_entries=1)
def cached_classifier(model_dir: Path, file_versions: tuple[int, int]):
    """Reload the shared model when either saved file changes."""
    return load_classifier(model_dir)


st.set_page_config(page_title="AgroDetect AI", page_icon="🌿", layout="centered")
st.title("AgroDetect AI")
st.caption("Tomato leaf health classification")
st.write("Upload a clear photo of a tomato leaf to check the supported conditions.")

model_path = MODEL_DIR / MODEL_FILENAME
labels_path = MODEL_DIR / CLASS_NAMES_FILENAME
if not model_path.is_file() or not labels_path.is_file():
    st.info("The tomato model is not ready. Follow the training steps in README.md.")
    st.stop()

with st.form("tomato_analysis"):
    uploaded = st.file_uploader("Tomato leaf photo", type=["jpg", "jpeg", "png", "webp"], key="leaf")
    is_tomato = st.checkbox("I confirm this photo shows a tomato leaf", key="confirm_tomato")
    threshold = st.slider("Minimum model confidence", 0.30, 0.90, 0.60, 0.05, key="threshold")
    submitted = st.form_submit_button("Analyze tomato leaf", key="analyze")

if submitted:
    if uploaded is None or not is_tomato:
        st.warning("Choose a photo and confirm that it shows a tomato leaf.")
        st.stop()

    try:
        with Image.open(uploaded) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError):
        st.error("This file could not be opened as an image.")
        st.stop()

    st.image(image, caption="Uploaded leaf", alt="Leaf photo submitted for analysis", width="stretch")
    try:
        versions = (model_path.stat().st_mtime_ns, labels_path.stat().st_mtime_ns)
        with st.spinner("Analyzing tomato leaf…"):
            model, class_names = cached_classifier(MODEL_DIR, versions)
            predictions = predict_image(model, class_names, image)
    except (OSError, ValueError, RuntimeError) as error:
        st.error("The tomato model could not be loaded or used.")
        st.caption(str(error))
        st.stop()

    best = predictions[0]
    if best.confidence < threshold:
        st.warning("The model is uncertain. Try a clearer photo in natural light.")
        st.stop()

    st.subheader(f"Tomato: {format_tomato_condition(best.label)}")
    st.metric("Model confidence", f"{best.confidence:.1%}")
    with st.expander("Other tomato predictions"):
        for prediction in predictions[1:]:
            st.write(f"{format_tomato_condition(prediction.label)} · {prediction.confidence:.1%}")
    st.info("Use this result for preliminary screening. Confirm important decisions with an agricultural expert.")

st.caption("The model cannot verify that a photo shows a tomato. Confidence scores are not a diagnosis.")
