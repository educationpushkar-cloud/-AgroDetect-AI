# AgroDetect AI

AgroDetect AI is a Python and Streamlit prototype for classifying tomato leaf images. A separate learned check first estimates whether the photo resembles a tomato leaf. Accepted photos are classified as healthy, early blight, or late blight using the saved condition model.

The leaf check can reject unfamiliar photos and similar leaves, and can also accept some non-tomato images. The condition confidence score is not a diagnosis. Confirm important decisions with an agricultural expert.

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

Open the local URL shown in the terminal. Choose a photo and select **Analyze photo**. The app withholds the condition when the leaf check or condition model is unsure.

The app needs `models/agrodetect_mobilenetv2.keras`, `models/class_names.json`, and `models/tomato_leaf_gate.npz` from the corresponding training runs. Models and datasets are kept locally and are excluded from Git.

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

## Train the tomato-leaf check

After training the condition model, prepare the negative examples and train the separate check

```powershell
python -m agrodetect.prepare_gate_data
python -m agrodetect.train_gate
```

Preparation downloads selected non-tomato PlantVillage images and the 169 MB CIFAR-100 archive. It needs internet access and stores files under `data/raw/tomato_gate/`. The training step uses tomato images from the existing splits and reports results in `reports/generated/tomato_gate_metrics.json`. CIFAR classes and most non-tomato plant species are held out across splits. Squash images are split by file after an initial evaluation identified them as a difficult negative. The CIFAR images are low resolution, and related leaf views may cross splits. Test with independent tomato and non-tomato field photos.

Retrain the check after replacing the condition model. The app checks that the saved files match and will withhold results if they do not.

Data sources include [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) and [CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html). Review the source terms before redistributing data.

## Project files

- `app.py` provides the Streamlit interface.
- `src/agrodetect/config.py` and `labels.py` define shared settings and tomato class handling.
- `src/agrodetect/inference.py` loads the model and ranks predictions.
- `src/agrodetect/leaf_gate.py` checks whether the photo resembles a tomato leaf.
- `src/agrodetect/prepare_gate_data.py` and `train_gate.py` prepare and train the leaf check.
- `src/agrodetect/split_data.py` prepares the data splits.
- `src/agrodetect/train.py` trains and evaluates the model.
- `reports/PROJECT_REPORT.md` contains the academic report draft.
