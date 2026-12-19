"""Create reproducible train, validation, and test folders from class folders."""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

from .config import SUPPORTED_EXTENSIONS
from .labels import validate_tomato_classes


def split_dataset(
    source: Path,
    output: Path,
    train_ratio: float = 0.70,
    validation_ratio: float = 0.15,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, dict[str, int]]:
    """Copy class-directory images to fixed splits and return per-class counts."""
    if not source.is_dir():
        raise FileNotFoundError(f"Dataset folder does not exist: {source}")
    if train_ratio <= 0 or validation_ratio <= 0 or train_ratio + validation_ratio >= 1:
        raise ValueError("Train and validation ratios must be positive and sum to less than 1.")
    source_path, output_path = source.resolve(), output.resolve()
    if source_path == output_path or source_path in output_path.parents or output_path in source_path.parents:
        raise ValueError("Source and output must be separate folders.")

    class_dirs = sorted(path for path in source.iterdir() if path.is_dir() and not path.name.startswith("."))
    validate_tomato_classes([path.name for path in class_dirs])

    class_images: dict[str, list[Path]] = {}
    for class_dir in class_dirs:
        images = sorted(
            path for path in class_dir.iterdir()
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        )
        if len(images) < 3:
            raise ValueError(f"Class '{class_dir.name}' has {len(images)} images; at least 3 are needed.")
        class_images[class_dir.name] = images

    if output.exists():
        if not overwrite:
            raise FileExistsError(f"Output already exists: {output}. Pass --overwrite to replace it.")
        shutil.rmtree(output)

    rng = random.Random(seed)
    counts: dict[str, dict[str, int]] = {}
    for class_name, images in class_images.items():
        rng.shuffle(images)

        train_count = max(1, int(len(images) * train_ratio))
        validation_count = max(1, int(len(images) * validation_ratio))
        if train_count + validation_count >= len(images):
            train_count, validation_count = len(images) - 2, 1
        buckets = {
            "train": images[:train_count],
            "validation": images[train_count : train_count + validation_count],
            "test": images[train_count + validation_count :],
        }
        counts[class_name] = {}
        for split, files in buckets.items():
            target_dir = output / split / class_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for image in files:
                shutil.copy2(image, target_dir / image.name)
            counts[class_name][split] = len(files)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/raw/plantvillage"))
    parser.add_argument("--output", type=Path, default=Path("data/splits"))
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--validation-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true", help="Replace the existing output folder.")
    args = parser.parse_args()
    counts = split_dataset(
        args.source, args.output, args.train_ratio, args.validation_ratio, args.seed, args.overwrite
    )
    total_images = sum(sum(splits.values()) for splits in counts.values())
    print(f"Created splits for {len(counts)} classes ({total_images} images) in {args.output}")
    for split in ("train", "validation", "test"):
        print(f"  {split}: {sum(item[split] for item in counts.values())} images")


if __name__ == "__main__":
    main()
