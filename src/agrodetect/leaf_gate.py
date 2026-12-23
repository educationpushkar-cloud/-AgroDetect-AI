"""Check whether an image resembles a tomato leaf before reporting a condition."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import LEAF_GATE_FILENAME, MODEL_FILENAME
from .inference import Prediction, image_batch, load_classifier, rank_predictions


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_layer(model: Any):
    """Find the pooled representation used by the condition classifier."""
    import keras

    layers = [layer for layer in model.layers if isinstance(layer, keras.layers.GlobalAveragePooling2D)]
    if len(layers) != 1:
        raise ValueError("The condition model must have one global average pooling layer.")
    return layers[0].output


@dataclass(frozen=True)
class LeafGate:
    mean: np.ndarray
    scale: np.ndarray
    coefficients: np.ndarray
    intercept: float
    threshold: float

    def score(self, features: np.ndarray) -> np.ndarray:
        standardized = (features - self.mean) / self.scale
        logits = standardized @ self.coefficients + self.intercept
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -60, 60)))


@dataclass(frozen=True)
class LeafAnalyzer:
    model: Any
    class_names: list[str]
    gate: LeafGate

    def analyze(self, image: Image.Image) -> list[Prediction] | None:
        features, probabilities = self.model(image_batch(image), training=False)
        score = float(self.gate.score(features.numpy())[0])
        if not np.isfinite(score) or score < self.gate.threshold:
            return None
        condition_scores = probabilities.numpy()[0]
        if not np.all(np.isfinite(condition_scores)):
            raise ValueError("The condition model returned invalid scores.")
        return rank_predictions(condition_scores, self.class_names)


def load_analyzer(model_dir: Path) -> LeafAnalyzer:
    import keras

    gate_path = model_dir / LEAF_GATE_FILENAME
    if not gate_path.is_file():
        raise FileNotFoundError(f"Tomato-leaf check is missing: {gate_path}")
    with np.load(gate_path, allow_pickle=False) as saved:
        if str(saved["classifier_sha256"].item()) != file_sha256(model_dir / MODEL_FILENAME):
            raise ValueError("The tomato-leaf check belongs to a different condition model. Retrain the check.")
        gate = LeafGate(
            mean=saved["mean"].copy(),
            scale=saved["scale"].copy(),
            coefficients=saved["coefficients"].copy(),
            intercept=float(saved["intercept"].item()),
            threshold=float(saved["threshold"].item()),
        )
    if (
        gate.mean.ndim != 1
        or gate.scale.shape != gate.mean.shape
        or gate.coefficients.shape != gate.mean.shape
        or not np.all(np.isfinite(gate.mean))
        or not np.all(np.isfinite(gate.scale))
        or not np.all(gate.scale > 0)
        or not np.all(np.isfinite(gate.coefficients))
        or not np.isfinite(gate.intercept)
        or not np.isfinite(gate.threshold)
    ):
        raise ValueError("The saved tomato-leaf check is invalid. Retrain the check.")

    classifier, class_names = load_classifier(model_dir)
    features = feature_layer(classifier)
    if features.shape[-1] != len(gate.mean):
        raise ValueError("The tomato-leaf check has an incompatible feature size.")
    combined = keras.Model(classifier.inputs[0], [features, classifier.output])
    return LeafAnalyzer(combined, class_names, gate)
