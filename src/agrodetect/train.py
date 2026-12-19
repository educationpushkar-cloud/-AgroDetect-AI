"""Train and evaluate a MobileNetV2 tomato leaf classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import keras
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

from .config import CLASS_NAMES_FILENAME, IMAGE_SIZE, MODEL_FILENAME, SUPPORTED_EXTENSIONS
from .labels import validate_tomato_classes

AUTOTUNE = tf.data.AUTOTUNE


def load_split(path: Path, batch_size: int, shuffle: bool, seed: int):
    dataset = keras.utils.image_dataset_from_directory(
        path,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
        label_mode="int",
        shuffle=shuffle,
        seed=seed if shuffle else None,
    )
    class_names = list(dataset.class_names)
    validate_tomato_classes(class_names)
    return dataset, class_names


def build_model(class_count: int, weights: str) -> keras.Model:
    augmentation = keras.Sequential(
        [
            keras.layers.RandomFlip("horizontal"),
            keras.layers.RandomRotation(0.08),
            keras.layers.RandomZoom(0.10),
        ],
        name="training_augmentation",
    )
    inputs = keras.Input(shape=(*IMAGE_SIZE, 3), name="leaf_image")
    x = augmentation(inputs)
    x = keras.layers.Rescaling(1.0 / 127.5, offset=-1, name="mobilenet_normalization")(x)
    backbone = keras.applications.MobileNetV2(
        include_top=False,
        weights=None if weights == "none" else "imagenet",
        input_shape=(*IMAGE_SIZE, 3),
    )
    backbone.trainable = weights == "none"
    x = backbone(x) if backbone.trainable else backbone(x, training=False)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.25)(x)
    outputs = keras.layers.Dense(class_count, activation="softmax", name="class_probabilities")(x)
    model = keras.Model(inputs, outputs, name="agrodetect_mobilenetv2")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def class_weights_for(train_dir: Path, class_names: list[str]) -> dict[int, float]:
    counts: dict[int, int] = {}
    for index, class_name in enumerate(class_names):
        class_dir = train_dir / class_name
        if not class_dir.is_dir():
            raise ValueError(f"Training class folder is missing: {class_dir}")
        counts[index] = sum(
            1
            for image_path in class_dir.iterdir()
            if image_path.is_file() and image_path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if counts[index] == 0:
            raise ValueError(f"Training class '{class_name}' contains no supported images.")

    total = sum(counts.values())
    class_count = len(counts)
    return {
        index: total / (class_count * count)
        for index, count in counts.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/splits"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("reports/generated"))
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--weights", choices=("imagenet", "none"), default="imagenet")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    keras.utils.set_random_seed(args.seed)
    train_ds, class_names = load_split(args.data / "train", args.batch_size, True, args.seed)
    validation_ds, validation_names = load_split(args.data / "validation", args.batch_size, False, args.seed)
    test_ds, test_names = load_split(args.data / "test", args.batch_size, False, args.seed)
    if class_names != validation_names or class_names != test_names:
        raise ValueError("Train, validation, and test folders must contain the same class directories.")

    model = build_model(len(class_names), args.weights)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.model_dir / MODEL_FILENAME
    with TemporaryDirectory(dir=args.model_dir) as checkpoint_dir:
        checkpoint = Path(checkpoint_dir) / MODEL_FILENAME
        callbacks = [
            keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
            keras.callbacks.ModelCheckpoint(str(checkpoint), monitor="val_loss", save_best_only=True),
        ]
        model.fit(
            train_ds.prefetch(AUTOTUNE),
            validation_data=validation_ds.prefetch(AUTOTUNE),
            epochs=args.epochs,
            callbacks=callbacks,
            class_weight=class_weights_for(args.data / "train", class_names),
        )
        if not checkpoint.is_file():
            raise RuntimeError("Training did not produce a checkpoint with a finite validation loss.")
        checkpoint.replace(model_path)
    (args.model_dir / CLASS_NAMES_FILENAME).write_text(json.dumps(class_names, indent=2), encoding="utf-8")

    probabilities = model.predict(test_ds, verbose=0)
    y_true = np.concatenate([labels.numpy() for _, labels in test_ds], axis=0)
    y_pred = probabilities.argmax(axis=1)
    test_loss = float(tf.reduce_mean(keras.losses.sparse_categorical_crossentropy(y_true, probabilities)).numpy())
    test_accuracy = float(np.mean(y_true == y_pred))
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "test_loss": float(test_loss),
        "test_accuracy": float(test_accuracy),
        "macro_precision": float(report["macro avg"]["precision"]),
        "macro_recall": float(report["macro avg"]["recall"]),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "class_report": report,
        "class_names": class_names,
        "evaluation_split": "test",
        "seed": args.seed,
    }
    (args.metrics_dir / "classification_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(max(10, len(class_names) * 0.42), max(8, len(class_names) * 0.34)))
    image = ax.imshow(matrix, cmap="Greens")
    ax.set(title="AgroDetect AI Test Confusion Matrix", xlabel="Predicted class", ylabel="True class")
    ax.set_xticks(range(len(class_names)), class_names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=6)
    fig.colorbar(image, ax=ax, shrink=0.75)
    fig.tight_layout()
    fig.savefig(args.metrics_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    print(f"Saved model to {model_path}")
    print(f"Held-out test accuracy: {test_accuracy:.4f}; macro F1: {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
