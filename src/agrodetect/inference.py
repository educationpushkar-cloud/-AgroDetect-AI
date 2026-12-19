"""Model loading and image prediction helpers used by the Streamlit interface."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

IMAGE_SIZE = (224, 224)


def load_classifier(model_dir: Path):
    model_path = model_dir / "agrodetect_mobilenetv2.keras"
    labels_path = model_dir / "class_names.json"
    if not model_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError(
            f"Model files are missing from {model_dir}. Follow the training steps in README.md first."
        )
    model = tf.keras.models.load_model(model_path, compile=False)
    class_names = json.loads(labels_path.read_text(encoding="utf-8"))
    return model, class_names


def predict_image(model, class_names: list[str], image: Image.Image, top_k: int = 3):
    resized = image.convert("RGB").resize(IMAGE_SIZE)
    batch = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)
    # Direct invocation avoids predict() setup overhead for a single image.
    probabilities = model(batch, training=False).numpy()[0]
    indices = np.argsort(probabilities)[::-1][: max(1, min(top_k, len(class_names)))]
    return [
        {"label": class_names[int(index)], "confidence": float(probabilities[index])}
        for index in indices
    ]


def display_label(class_label: str) -> tuple[str, str]:
    """Convert common PlantVillage folder labels into readable crop/status text."""
    parts = class_label.replace("___", "__").split("__", maxsplit=1)
    crop = parts[0].replace("_", " ").strip().title()
    condition = parts[1].replace("_", " ").strip().title() if len(parts) > 1 else "Unknown class"
    return crop, condition
