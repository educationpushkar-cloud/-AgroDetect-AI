"""Load a tomato classifier and rank its predictions for one image."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import CLASS_NAMES_FILENAME, IMAGE_SIZE, MODEL_FILENAME
from .labels import validate_tomato_classes


@dataclass(frozen=True, slots=True)
class Prediction:
    label: str
    confidence: float


def load_classifier(model_dir: Path) -> tuple[Any, list[str]]:
    model_path = model_dir / MODEL_FILENAME
    labels_path = model_dir / CLASS_NAMES_FILENAME
    if not model_path.is_file() or not labels_path.is_file():
        raise FileNotFoundError(f"Model files are missing from {model_dir}.")

    class_names = json.loads(labels_path.read_text(encoding="utf-8"))
    if not isinstance(class_names, list):
        raise ValueError("The class names file must contain a list.")
    validate_tomato_classes(class_names)

    # Keep Keras and TensorFlow out of the initial page load.
    import keras

    model = keras.models.load_model(model_path, compile=False)
    if model.output_shape[-1] != len(class_names):
        raise ValueError("The model output does not match the class names file.")
    return model, class_names


def predict_image(
    model: Any, class_names: list[str], image: Image.Image, top_k: int = 3
) -> list[Prediction]:
    batch = image_batch(image)
    probabilities = model(batch, training=False).numpy()[0]
    return rank_predictions(probabilities, class_names, top_k)


def image_batch(image: Image.Image) -> np.ndarray:
    """Prepare one RGB image for the saved model."""
    if image.mode != "RGB":
        image = image.convert("RGB")
    resized = image.resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
    return np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)


def rank_predictions(
    probabilities: np.ndarray, class_names: list[str], top_k: int = 3
) -> list[Prediction]:
    if top_k < 1:
        raise ValueError("top_k must be positive.")
    indices = np.argsort(probabilities)[::-1][:top_k]
    return [Prediction(class_names[int(i)], float(probabilities[i])) for i in indices]
