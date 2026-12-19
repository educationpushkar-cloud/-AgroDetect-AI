"""Streamlit interface for the AgroDetect AI leaf classifier."""

from pathlib import Path

import streamlit as st
from PIL import Image

from agrodetect.inference import display_label, load_classifier, predict_image

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"


@st.cache_resource
def load_cached_classifier(
    model_dir: str,
    model_files_version: tuple[int | None, int | None],
):
    """Reuse the model across reruns and reload it when its files change."""
    return load_classifier(Path(model_dir))


st.set_page_config(page_title="AgroDetect AI", page_icon="🌿", layout="centered")
st.title("AgroDetect AI")
st.caption("A student project prototype for classifying crop leaf images.")
st.write("Upload a clear leaf photo to see the model's top predicted classes.")

model_path = MODEL_DIR / "agrodetect_mobilenetv2.keras"
labels_path = MODEL_DIR / "class_names.json"
model_files_version = (
    model_path.stat().st_mtime_ns if model_path.is_file() else None,
    labels_path.stat().st_mtime_ns if labels_path.is_file() else None,
)

try:
    model, class_names = load_cached_classifier(str(MODEL_DIR), model_files_version)
except (OSError, ValueError, RuntimeError) as error:
    st.info("The trained model is not ready yet. Prepare the dataset and run the training steps in README.md.")
    st.caption(str(error))
    st.stop()

uploaded = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png", "webp"])
confidence_cutoff = st.slider("Low confidence warning threshold", 0.30, 0.90, 0.60, 0.05)

if uploaded is not None:
    try:
        image = Image.open(uploaded).convert("RGB")
    except OSError:
        st.error("This file could not be opened as an image.")
        st.stop()

    st.image(image, caption="Uploaded image", use_container_width=True)
    predictions = predict_image(model, class_names, image, top_k=3)
    best = predictions[0]
    crop, condition = display_label(best["label"])
    st.subheader(f"{crop}: {condition}")
    st.metric("Model confidence", f"{best['confidence']:.1%}")

    if best["confidence"] < confidence_cutoff:
        st.warning("The model is uncertain. Try a sharper photo in natural light, or ask an agricultural expert.")
    else:
        st.info("Treat this as a preliminary screening result. Confirm important decisions with a qualified local expert.")

    with st.expander("View other model predictions"):
        for prediction in predictions[1:]:
            predicted_crop, predicted_condition = display_label(prediction["label"])
            st.write(f"{predicted_crop}: {predicted_condition} — {prediction['confidence']:.1%}")

st.divider()
st.caption("This prototype does not replace field inspection or professional diagnosis. Model outputs depend on the training data and image conditions.")
