"""Validate and format PlantVillage tomato class names."""

from collections.abc import Sequence

from .config import TOMATO_PREFIX


def validate_tomato_classes(class_names: Sequence[str]) -> None:
    for name in class_names:
        if not isinstance(name, str) or not name.startswith(TOMATO_PREFIX):
            raise ValueError(f"Unsupported class {name!r}. Use Tomato___condition folders.")
        if not name.removeprefix(TOMATO_PREFIX).replace("_", " ").strip():
            raise ValueError("Tomato class names must include a condition after Tomato___.")
    if len(class_names) < 2 or len(set(class_names)) != len(class_names):
        raise ValueError("Provide at least two distinct tomato classes.")


def format_tomato_condition(class_name: str) -> str:
    return class_name.removeprefix(TOMATO_PREFIX).replace("_", " ").strip().capitalize()
