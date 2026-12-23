"""Streamlit interface for tomato leaf classification."""

from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

from agrodetect.config import CLASS_NAMES_FILENAME, LEAF_GATE_FILENAME, MODEL_FILENAME
from agrodetect.labels import format_tomato_condition
from agrodetect.leaf_gate import load_analyzer

MODEL_DIR = Path(__file__).resolve().parent / "models"
MIN_CONDITION_CONFIDENCE = 0.60


@st.cache_resource(max_entries=1)
def cached_analyzer(model_dir: Path, file_versions: tuple[int, int, int]):
    """Reload when the condition model, labels, or leaf check changes."""
    return load_analyzer(model_dir)


st.set_page_config(page_title="AgroDetect AI", page_icon="🌿", layout="centered")
st.title("AgroDetect AI")
st.caption("Tomato leaf health classification")
st.write("Upload a clear photo of one tomato leaf. The app checks the leaf before classifying its condition.")

model_path = MODEL_DIR / MODEL_FILENAME
labels_path = MODEL_DIR / CLASS_NAMES_FILENAME
gate_path = MODEL_DIR / LEAF_GATE_FILENAME
if not model_path.is_file() or not labels_path.is_file():
    st.info("The tomato condition model is not ready. Follow the training steps in README.md.")
    st.stop()
if not gate_path.is_file():
    st.info("The tomato-leaf check is not ready. Follow the leaf-check setup in README.md.")
    st.stop()

with st.form("tomato_analysis"):
    uploaded = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png", "webp"], key="leaf")
    submitted = st.form_submit_button("Analyze photo", key="analyze")

if submitted:
    if uploaded is None:
        st.warning("Choose a photo first.")
        st.stop()

    try:
        with Image.open(uploaded) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("This file could not be opened as an image.")
        st.stop()

    st.image(image, caption="Uploaded photo", alt="Photo submitted for tomato leaf analysis", width="stretch")
    try:
        versions = (
            model_path.stat().st_mtime_ns,
            labels_path.stat().st_mtime_ns,
            gate_path.stat().st_mtime_ns,
        )
        with st.spinner("Checking the photo…"):
            analyzer = cached_analyzer(MODEL_DIR, versions)
            predictions = analyzer.analyze(image)
    except (OSError, ValueError, RuntimeError, KeyError, EOFError) as error:
        st.error("The tomato models could not be loaded or used. Check the setup in README.md.")
        st.caption(str(error))
        st.stop()

    if predictions is None:
        st.warning("This photo does not look like a tomato leaf, or the leaf check is unsure. Upload a clear tomato leaf photo.")
        st.stop()

    best = predictions[0]
    if best.confidence < MIN_CONDITION_CONFIDENCE:
        st.warning("The leaf looks plausible, but the condition model is unsure. Try a clearer photo in natural light.")
        st.stop()

    st.subheader(f"Tomato: {format_tomato_condition(best.label)}")
    st.metric("Condition model confidence", f"{best.confidence:.1%}")
    with st.expander("Other tomato predictions"):
        for prediction in predictions[1:]:
            st.write(f"{format_tomato_condition(prediction.label)} · {prediction.confidence:.1%}")
    st.info("This is preliminary screening. Confirm important decisions with an agricultural expert.")

st.caption("The leaf check can still make mistakes, especially with similar leaves or unfamiliar photos.")
