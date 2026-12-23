"""Prepare public negative examples for the tomato-leaf check."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import tarfile
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

PLANT_CLASSES = {
    "train": (
        "Apple___healthy",
        "Blueberry___healthy",
        "Cherry_(including_sour)___healthy",
        "Corn_(maize)___healthy",
        "Peach___healthy",
        "Pepper,_bell___healthy",
        "Potato___healthy",
        "Soybean___healthy",
    ),
    "validation": ("Grape___healthy", "Strawberry___healthy"),
    "test": ("Raspberry___healthy", "Squash___Powdery_mildew", "Orange___Haunglongbing_(Citrus_greening)"),
}
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz"
CIFAR_MD5 = "03b5dce01913d631647c71ecec9e9cb8"
SEED = 42


def open_url(url: str):
    request = urllib.request.Request(url, headers={"User-Agent": "AgroDetect-AI-student-project"})
    return urllib.request.urlopen(request, timeout=90)


def fetch_bytes(url: str) -> bytes:
    for attempt in range(4):
        try:
            with open_url(url) as response:
                return response.read()
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("Download failed.")


def prepare_plants(output: Path, per_class: int) -> None:
    jobs: list[tuple[str, Path]] = []
    rng = random.Random(SEED)
    for split, classes in PLANT_CLASSES.items():
        for name in classes:
            encoded = urllib.parse.quote(name, safe="")
            api = f"https://api.github.com/repos/spMohanty/PlantVillage-Dataset/contents/raw/color/{encoded}?ref=master"
            entries = json.loads(fetch_bytes(api))
            images = sorted(
                (item for item in entries if item["type"] == "file" and item["name"].lower().endswith((".jpg", ".jpeg", ".png"))),
                key=lambda item: item["name"],
            )
            if len(images) < per_class:
                raise ValueError(f"Not enough images in PlantVillage class {name}.")
            selected = rng.sample(images, per_class)
            destinations = [(split, selected)]
            if name == "Squash___Powdery_mildew":
                # Include this similar-looking leaf in training and reserve fresh images for testing.
                selected_names = {item["name"] for item in selected}
                remaining = [item for item in images if item["name"] not in selected_names]
                held_out = random.Random(SEED + 1).sample(remaining, per_class)
                destinations = [("train", selected), ("test", held_out)]
            for destination_split, selected_images in destinations:
                target = output / destination_split / "plant" / name
                target.mkdir(parents=True, exist_ok=True)
                for item in selected_images:
                    url = urllib.parse.quote(item["download_url"], safe=":/%")
                    jobs.append((url, target / item["name"]))

    def download(job: tuple[str, Path]) -> None:
        url, path = job
        if not path.is_file():
            content = fetch_bytes(url)
            path.write_bytes(content)

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(download, jobs))
    print(f"Prepared {len(jobs)} PlantVillage negative images.")


def prepare_cifar(output: Path, archive: Path) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.is_file():
        partial = archive.with_suffix(".part")
        with open_url(CIFAR_URL) as response, partial.open("wb") as handle:
            shutil.copyfileobj(response, handle)
        partial.replace(archive)
    digest = hashlib.md5()
    with archive.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != CIFAR_MD5:
        raise ValueError(f"CIFAR-100 archive checksum mismatch. Remove {archive} and retry.")

    with tarfile.open(archive, "r:gz") as bundle:
        names_file = bundle.extractfile("cifar-100-binary/fine_label_names.txt")
        train_file = bundle.extractfile("cifar-100-binary/train.bin")
        test_file = bundle.extractfile("cifar-100-binary/test.bin")
        if names_file is None or train_file is None or test_file is None:
            raise ValueError("CIFAR-100 archive is missing required files.")
        names = names_file.read().decode("utf-8").splitlines()
        train = np.frombuffer(train_file.read(), dtype=np.uint8).reshape(-1, 3074)
        test = np.frombuffer(test_file.read(), dtype=np.uint8).reshape(-1, 3074)

    # Hold out whole CIFAR classes, including whale, for the final check.
    classes = [index for index, name in enumerate(names) if name != "whale"]
    random.Random(SEED).shuffle(classes)
    groups = {"train": classes[:50], "validation": classes[50:70], "test": classes[70:] + [names.index("whale")]}
    rng = np.random.default_rng(SEED)
    for split, class_ids in groups.items():
        records = test if split == "test" else train
        count = 30 if split != "validation" else 20
        for class_id in class_ids:
            indices = np.flatnonzero(records[:, 1] == class_id)
            selected = rng.choice(indices, size=count, replace=False)
            target = output / split / "cifar100" / names[class_id]
            target.mkdir(parents=True, exist_ok=True)
            for number, index in enumerate(selected):
                path = target / f"{number:03d}.png"
                if not path.is_file():
                    pixels = records[index, 2:].reshape(3, 32, 32).transpose(1, 2, 0)
                    Image.fromarray(pixels).save(path)
    print("Prepared CIFAR-100 negative images.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/raw/tomato_gate"))
    parser.add_argument("--plant-images", type=int, default=75)
    args = parser.parse_args()
    if args.plant_images < 1:
        parser.error("--plant-images must be positive")
    prepare_plants(args.output, args.plant_images)
    prepare_cifar(args.output, args.output / "cifar-100-binary.tar.gz")


if __name__ == "__main__":
    main()
