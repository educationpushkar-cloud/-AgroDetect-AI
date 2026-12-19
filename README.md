# AgroDetect AI

AgroDetect AI is a Python and Streamlit prototype for classifying tomato leaf images. The locally trained model covers healthy tomato leaves, early blight, and late blight. It returns a ranked list of the tomato classes in its saved class file.

The model cannot verify that an uploaded photo shows a tomato leaf. Confirm the crop before analysis. The confidence score is not a diagnosis, and unfamiliar images can receive confident predictions. Confirm important decisions with an agricultural expert.

## Set up

Use Python 3.10 through 3.12. From the project folder in PowerShell run

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

## Run the app

```powershell
python -m streamlit run app.py
```

Open the local URL shown in the terminal. Choose a tomato leaf photo, confirm the crop, and select **Analyze tomato leaf**. Low confidence results are withheld at the selected threshold.

The app needs `models/agrodetect_mobilenetv2.keras` and `models/class_names.json` from the same training run. Models and datasets are kept locally and are excluded from Git.

## Train the model

Use a licensed copy of the [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset) or another labeled tomato dataset. Put images directly in class folders using the `Tomato___condition` naming convention. For example

```text
data/raw/plantvillage/
  Tomato___healthy/
  Tomato___Early_blight/
  Tomato___Late_blight/
```

Supported training formats are JPG, JPEG, PNG, BMP, and GIF. Provide at least two tomato classes with at least three images per class. The split and training scripts reject other crop labels.

Create the splits and train from the project folder

```powershell
python -m agrodetect.split_data --source data/raw/plantvillage --output data/splits --seed 42
python -m agrodetect.train --data data/splits --epochs 12 --batch-size 32
```

The split is approximately 70% training, 15% validation, and 15% testing. An existing split folder is preserved unless `--overwrite` is supplied. Training replaces the saved model after it produces a checkpoint. The default initialization downloads ImageNet weights on the first run. Use `--weights none` to train from scratch.

Evaluation files are written to `reports/generated/`. The split is at image level, so different views of the same leaf can appear in separate splits and inflate the test score. Evaluate on independent field photos before drawing conclusions about field performance.

## Project files

- `app.py` provides the Streamlit interface.
- `src/agrodetect/config.py` and `labels.py` define shared settings and tomato class handling.
- `src/agrodetect/inference.py` loads the model and ranks predictions.
- `src/agrodetect/split_data.py` prepares the data splits.
- `src/agrodetect/train.py` trains and evaluates the model.
- `reports/PROJECT_REPORT.md` contains the academic report draft.
