# AgroDetect AI

AgroDetect AI is a student project prototype for recognizing crop and leaf-health categories from an uploaded image. It includes a Streamlit interface, a reproducible dataset split, a MobileNetV2 transfer-learning training script, and held-out evaluation output.

The repository starts without a trained model or bundled dataset. Predictions become available after the model is trained locally. No accuracy result is claimed until that training and test evaluation have been run.

## Project structure

```text
app.py
src/agrodetect/
  inference.py       # model loading and image predictions
  split_data.py      # seeded train/validation/test split
  train.py           # transfer learning and held-out evaluation
reports/
  PROJECT_REPORT.md  # editable academic report draft
data/                # local dataset files; ignored by Git
models/              # local model files; ignored by Git
```

## Setup

Use Python 3.10–3.12 for broad TensorFlow compatibility. From the project root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

## Dataset

Use a licensed copy of the PlantVillage image dataset or another labeled leaf image dataset. Organize it as one folder per class, with JPG, JPEG, PNG, BMP, or GIF images directly inside each class folder. For example:

```text
data/raw/plantvillage/
  Tomato___healthy/
    image_001.jpg
  Tomato___Early_blight/
    image_002.jpg
```

The [PlantVillage dataset repository](https://github.com/spMohanty/PlantVillage-Dataset) provides dataset access and usage information. Dataset terms may vary by source and version; review them before redistribution. Keep the images out of this Git repository.

Create a seeded 70/15/15 split:

```powershell
python -m agrodetect.split_data --source data/raw/plantvillage --output data/splits --seed 42
```

The split script copies files and refuses to replace an existing output folder. Add `--overwrite` only when you intend to regenerate `data/splits`.

## Train and evaluate

```powershell
python -m agrodetect.train --data data/splits --epochs 12 --batch-size 32
```

The first run with `--weights imagenet` may download MobileNetV2 ImageNet weights. For a fully local initialization, use `--weights none` to train the backbone from scratch. This requires more training data and compute.

The training script saves `models/agrodetect_mobilenetv2.keras` and the matching class names. It evaluates only on the held-out test split and writes detailed metrics and a confusion matrix to `reports/generated/`. Keep those files with the final project evidence if you want to report numerical results.

## Run the app

```powershell
$env:PYTHONPATH = "src"
streamlit run app.py
```

The interface displays up to three class predictions. The confidence threshold is a warning aid, not a calibrated guarantee that a diagnosis is correct. PlantVillage images were collected under controlled conditions; field photos can differ in lighting, backgrounds, angle, and co-occurring symptoms. Use results for preliminary screening and confirm consequential decisions with an agricultural expert.

## Report

See [`reports/PROJECT_REPORT.md`](reports/PROJECT_REPORT.md). It is a draft with editable student and institution fields. The results section is intentionally a template until the model has been trained and evaluated on the held-out data.
