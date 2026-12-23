"""Train and evaluate the tomato-leaf check using frozen image features."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageOps
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .config import LEAF_GATE_FILENAME, MODEL_FILENAME, SUPPORTED_EXTENSIONS
from .leaf_gate import feature_layer, file_sha256
from .inference import load_classifier

SPLITS = ("train", "validation", "test")
POSITIVE_PER_CLASS = {"train": 300, "validation": 100, "test": 150}


def collect_examples(data: Path, negatives: Path, seed: int):
    rng = random.Random(seed)
    examples: dict[str, list[tuple[Path, int, str]]] = {}
    for split in SPLITS:
        positive_dir = data / split
        negative_dir = negatives / split
        if not positive_dir.is_dir() or not negative_dir.is_dir():
            raise FileNotFoundError(f"Missing {split} images in {data} or {negatives}.")
        items = []
        for class_dir in sorted(path for path in positive_dir.iterdir() if path.is_dir()):
            if not class_dir.name.startswith("Tomato___"):
                raise ValueError(f"Unexpected positive class {class_dir.name}.")
            files = sorted(
                path for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            if not files:
                raise ValueError(f"No images in {class_dir}.")
            rng.shuffle(files)
            items.extend((path, 1, "tomato") for path in files[:POSITIVE_PER_CLASS[split]])
        for path in sorted(negative_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
                group = path.relative_to(negative_dir).parts
                if len(group) < 3:
                    raise ValueError(f"Expected source/class/image below {negative_dir}: {path}")
                items.append((path, 0, f"{group[0]}:{group[1]}"))
        if not any(label == 1 for _, label, _ in items) or not any(label == 0 for _, label, _ in items):
            raise ValueError(f"Both tomato and non-tomato images are required in {split}.")
        examples[split] = items
    return examples


def extract_features(extractor, items, batch_size: int) -> np.ndarray:
    from .inference import image_batch

    features = []
    for start in range(0, len(items), batch_size):
        batch = []
        for path, _, _ in items[start : start + batch_size]:
            with Image.open(path) as source:
                image = ImageOps.exif_transpose(source).convert("RGB")
                batch.append(image_batch(image)[0])
        features.append(extractor(np.stack(batch), training=False).numpy())
        if start and start % (batch_size * 25) == 0:
            print(f"  Extracted {start}/{len(items)} features", flush=True)
    return np.concatenate(features, axis=0)


def feature_cache_key(items, model_hash: str) -> str:
    digest = hashlib.sha256(model_hash.encode())
    for path, label, group in items:
        stat = path.stat()
        digest.update(f"{path}|{stat.st_size}|{stat.st_mtime_ns}|{label}|{group}\n".encode())
    return digest.hexdigest()


def collect_features(examples, model_dir: Path, cache_dir: Path, model_hash: str, batch_size: int, use_cache: bool):
    extractor = None
    results = {}
    if use_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        grouped = {}
        for index, item in enumerate(examples[split]):
            source = item[2].split(":", 1)[0]
            grouped.setdefault(source, []).append((index, item))
        split_features = None
        for source, members in grouped.items():
            items = [item for _, item in members]
            key = feature_cache_key(items, model_hash)
            cache = cache_dir / f"{split}_{source}.npz"
            values = None
            if use_cache and cache.is_file():
                with np.load(cache, allow_pickle=False) as saved:
                    if str(saved["key"].item()) == key:
                        values = saved["features"].copy()
            if values is None:
                if extractor is None:
                    import keras

                    classifier, _ = load_classifier(model_dir)
                    extractor = keras.Model(classifier.inputs[0], feature_layer(classifier))
                print(f"Extracting {split} {source} features for {len(items)} images", flush=True)
                values = extract_features(extractor, items, batch_size)
                if use_cache:
                    with TemporaryDirectory(dir=cache_dir) as temporary:
                        path = Path(temporary) / cache.name
                        np.savez_compressed(path, key=key, features=values)
                        path.replace(cache)
            else:
                print(f"Using cached {split} {source} features", flush=True)
            if split_features is None:
                split_features = np.empty((len(examples[split]), values.shape[1]), dtype=values.dtype)
            split_features[[index for index, _ in members]] = values
        results[split] = split_features
    return results


def select_threshold(negative_scores: np.ndarray, target_fpr: float) -> float:
    """Select the lowest threshold meeting the validation false-accept limit."""
    if not 0 <= target_fpr < 1 or len(negative_scores) == 0:
        raise ValueError("The false-accept target must be in [0, 1), with validation negatives.")
    descending = np.sort(negative_scores)[::-1]
    allowed = int(np.floor(target_fpr * len(descending)))
    return float(np.nextafter(descending[allowed], np.inf))


def evaluate(labels, scores, groups, threshold: float) -> dict:
    accepted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, accepted, labels=[0, 1]).ravel()
    by_group = {}
    for group in sorted(set(groups)):
        mask = np.asarray(groups) == group
        by_group[group] = {"count": int(mask.sum()), "accepted": int(accepted[mask].sum())}
    return {
        "count": len(labels),
        "tomato_recall": float(tp / (tp + fn)),
        "non_tomato_false_accept_rate": float(fp / (fp + tn)),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "groups": by_group,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/splits"))
    parser.add_argument("--negatives", type=Path, default=Path("data/raw/tomato_gate"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--metrics-dir", type=Path, default=Path("reports/generated"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--target-fpr", type=float, default=0.03)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--precompute-only", action="store_true", help="Cache available features without training.")
    args = parser.parse_args()
    if args.batch_size < 1 or not 0 <= args.target_fpr < 1:
        parser.error("--batch-size must be positive and --target-fpr must be in [0, 1).")

    examples = collect_examples(args.data, args.negatives, args.seed)
    model_hash = file_sha256(args.model_dir / MODEL_FILENAME)
    features = collect_features(
        examples, args.model_dir, args.negatives / "feature_cache", model_hash, args.batch_size, not args.no_cache
    )
    if args.precompute_only:
        print("Available features cached.", flush=True)
        return

    labels = {split: np.array([item[1] for item in examples[split]]) for split in SPLITS}
    groups = {split: [item[2] for item in examples[split]] for split in SPLITS}
    scaler = StandardScaler()
    train_features = scaler.fit_transform(features["train"])
    classifier = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1500, random_state=args.seed)
    classifier.fit(train_features, labels["train"])
    scores = {
        split: classifier.predict_proba(scaler.transform(features[split]))[:, 1] for split in SPLITS
    }
    threshold = select_threshold(scores["validation"][labels["validation"] == 0], args.target_fpr)
    metrics = {
        "threshold": threshold,
        "validation_target_false_accept_rate": args.target_fpr,
        "classifier_sha256": model_hash,
        "seed": args.seed,
        "splits": {
            split: evaluate(labels[split], scores[split], groups[split], threshold) for split in SPLITS
        },
    }
    args.model_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.model_dir) as temporary:
        path = Path(temporary) / LEAF_GATE_FILENAME
        np.savez_compressed(
            path,
            mean=scaler.mean_,
            scale=scaler.scale_,
            coefficients=classifier.coef_[0],
            intercept=classifier.intercept_[0],
            threshold=threshold,
            classifier_sha256=model_hash,
        )
        path.replace(args.model_dir / LEAF_GATE_FILENAME)
    args.metrics_dir.mkdir(parents=True, exist_ok=True)
    (args.metrics_dir / "tomato_gate_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    for split in ("validation", "test"):
        result = metrics["splits"][split]
        print(
            f"{split}: tomato recall {result['tomato_recall']:.1%}, "
            f"non-tomato false accepts {result['false_positive']}/{result['false_positive'] + result['true_negative']} "
            f"({result['non_tomato_false_accept_rate']:.1%})",
            flush=True,
        )
    print(f"Saved {args.model_dir / LEAF_GATE_FILENAME}", flush=True)


if __name__ == "__main__":
    main()
