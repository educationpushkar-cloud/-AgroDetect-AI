"""Shared settings for tomato leaf classification."""

IMAGE_SIZE = (224, 224)
MODEL_FILENAME = "agrodetect_mobilenetv2.keras"
CLASS_NAMES_FILENAME = "class_names.json"
TOMATO_PREFIX = "Tomato___"
SUPPORTED_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".gif"})
