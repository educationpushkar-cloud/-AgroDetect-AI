# AgroDetect AI: Crop Leaf Disease Classification

## Major Project Report

**Prepared:** 15 December 2026  
**Student name(s):** [Enter name(s)]  
**Department:** [Enter department]  
**Institution:** [Enter institution]  
**Supervisor:** [Enter supervisor]  
**Academic year:** [Enter academic year]

> **Report status:** This report describes the current software prototype. Dataset-specific results are intentionally pending: the project has no bundled dataset or trained model, so no AgroDetect AI accuracy or performance claim is made. Complete the marked fields after training and evaluation.

## Abstract

AgroDetect AI is a Python-based prototype for classifying crop leaf images into crop and health-condition categories. A user uploads a leaf photograph through a Streamlit web interface. A MobileNetV2 image-classification model, adapted with transfer learning, returns up to three ranked classes. The repository includes scripts for reproducible dataset splitting, model training, held-out evaluation, and prediction. The initial model accepts mutually exclusive classes supplied as labeled image folders and resizes images to 224 × 224 pixels.

The project is designed as a learning and preliminary screening tool. Its software pipeline is implemented, but its final dataset, trained weights, and measured results are not included. The report therefore gives an evaluation plan and result tables rather than invented scores. A high score on controlled leaf images would not establish field reliability. Testing on independent, representative field photographs and review of labels by agricultural specialists are needed before considering practical use.

**Keywords:** artificial intelligence, Python, plant disease classification, computer vision, convolutional neural network, transfer learning, MobileNetV2

## 1. Introduction

Plant diseases can affect crop health, quality, and yield. Identifying a disease from visible symptoms can be difficult because symptoms may resemble one another, change as a disease progresses, or vary with crop variety and growing conditions. Image classification offers a way to analyze visible patterns in a photograph and rank the categories represented in its training data.

AgroDetect AI explores this approach with a small, reproducible software workflow. The user supplies a leaf image, the model estimates which supported class is most visually similar, and the interface displays ranked results with a reminder to confirm consequential decisions. The system is an educational prototype. It does not establish a biological diagnosis or replace field inspection and expert advice.

### 1.1 Problem statement

Students and growers may not always have immediate access to plant-health expertise. This project investigates how a Python image-classification model can provide a first-pass indication of the crop and leaf-health category visible in a photograph, and how a simple web interface can present that result responsibly.

### 1.2 Aim

To design and implement a reproducible AI prototype that classifies supported crop leaf image categories and communicates its predictions and evaluation limits through a browser interface.

### 1.3 Objectives

1. Prepare a labeled image dataset with separate training, validation, and test sets.
2. Train a transfer-learning classifier based on MobileNetV2.
3. Measure performance on held-out data using overall and class-level metrics.
4. Build a Streamlit interface that accepts a leaf image and displays up to three ranked classes.
5. Document dataset provenance, model configuration, limitations, and steps needed for future field evaluation.

### 1.4 Scope

The initial implementation classifies one image into one of the mutually exclusive categories represented in the training data. It includes data splitting, training, evaluation, saved-model inference, and a browser-based upload interface. It does not locate diseased regions, measure disease severity, identify multiple simultaneous conditions, determine the cause of a symptom, or prescribe treatment. Dataset images and trained model weights are kept outside the repository.

### 1.5 Project significance

The project demonstrates a practical AI development cycle: organize labeled data, adapt a pretrained model, evaluate it on held-out examples, save the model, and connect it to an interface. It also gives students a concrete way to study how dataset quality, class balance, evaluation design, and real-world image variation affect machine-learning results.

## 2. Background and Literature Review

### 2.1 Image classification and convolutional networks

Image classification maps an image to one label from a defined set. Convolutional neural networks learn visual features from image data and combine those features to produce class scores. The model can only select among categories it was trained to recognize; it cannot reliably identify a disease or crop that is absent from its training data.

### 2.2 Transfer learning and MobileNetV2

Transfer learning starts from a network pretrained on a large image collection and adapts it to a new classification task. In feature-extraction mode, the pretrained network is frozen and a new classification head is trained for the project classes. This reduces the number of parameters that must be learned from the project dataset. TensorFlow documents both this approach and a later fine-tuning stage in which selected pretrained layers are unfrozen [2].

AgroDetect AI uses MobileNetV2 as its pretrained feature extractor. MobileNetV2 was designed as an efficient convolutional architecture for mobile and resource-constrained vision tasks [3]. The current implementation freezes the backbone and trains a new softmax classification head. It does not currently perform a second fine-tuning stage.

### 2.3 PlantVillage and the field-image gap

PlantVillage is a commonly used benchmark for plant leaf classification. Mohanty, Hughes, and Salathé evaluated 54,306 images across 38 crop-condition classes representing 14 crop species and 26 diseases or healthy conditions. Their best reported accuracy was 99.35% on a held-out test set from that dataset [1]. This is a published result from their study, not a result from AgroDetect AI.

The same study reported that performance fell to just above 31% on a small set of images captured under conditions different from the training images [1]. The authors also noted that multiple images of the same physical leaf existed and grouped known images of the same leaf into the same split in their experiments. This illustrates two important issues for AgroDetect AI: curated image performance may not transfer to field photographs, and splitting related images across training and test sets can make evaluation overly optimistic. The current project splitter uses a seeded image-level split and does not group images by physical leaf or near-duplicate identity; this limitation must be addressed or explicitly considered when interpreting its results.

### 2.4 Summary

Prior research supports transfer learning as a practical baseline for image classification while also showing that test performance depends on how data are collected and split. AgroDetect AI adopts a lightweight baseline and treats independent field evaluation as future work. Results should be reported with the dataset source and split method so readers can understand what the metrics measure.

## 3. Requirements and System Design

### 3.1 Functional requirements

- Accept JPEG, PNG, or WebP images through the Streamlit interface.
- Convert uploaded images to RGB and resize them to 224 × 224 pixels.
- Load a trained model and its ordered class-name file from the local `models/` directory.
- Display the highest-scoring class and up to two alternatives.
- Show a low-confidence warning when the top softmax score is below the selected threshold.
- Prepare reproducible train, validation, and test image folders.
- Train the classifier and save evaluation metrics and a confusion matrix.

### 3.2 Non-functional requirements

- Keep raw datasets, split images, and trained weights outside version control.
- Use a fixed random seed for the image split and training data order.
- Save model class names with the model so predictions map to the correct labels.
- Document setup and run commands for repeatable use.
- Present the output as a preliminary model prediction, not a confirmed diagnosis.

### 3.3 System architecture

```mermaid
flowchart LR
    A[Class-folder image dataset] --> B[Seeded 70/15/15 split]
    B --> C[Training images and augmentation]
    C --> D[MobileNetV2 transfer-learning model]
    B --> E[Validation and held-out test images]
    D --> F[Saved model and class names]
    E --> G[Evaluation metrics and confusion matrix]
    F --> H[Streamlit upload interface]
    I[User leaf photograph] --> H
    H --> J[Top predictions and uncertainty message]
```

### 3.4 Main data flow

1. Place images in one folder per class.
2. Run the split script to create training, validation, and test folders.
3. Train the model using the training set and monitor validation loss.
4. Evaluate the selected model on the held-out test set and save metrics.
5. Load the model in the Streamlit application.
6. Upload an image and view the ranked class scores with the interface guidance.

## 4. Methodology

### 4.1 Dataset plan

The training code expects a directory structure in which each class has its own folder and image files are directly inside that folder. PlantVillage is one possible benchmark source; another labeled dataset may be used if its classes, provenance, and terms are documented. The exact dataset source, version, class list, image counts, and applicable usage terms must be recorded before the final experiment.

The PlantVillage GitHub repository provides dataset access information [4]. The project team must review the terms that apply to the specific dataset copy and source before redistribution or other reuse. The report does not assume that the software repository grants permission to redistribute every image.

### 4.2 Dataset splitting and leakage controls

The current script creates a seeded split of approximately 70% training, 15% validation, and 15% test images within each class. Each class must have at least three supported images. The split is reproducible for the same ordered source files and seed.

The script operates at the image-file level. It does not identify duplicate images, near-duplicates, or multiple views of the same leaf. If related images are placed in different splits, the test set may not be fully independent and the reported score may overstate performance on genuinely new leaves. Before final academic evaluation, inspect the dataset for duplicate or grouped images and use a group-based split where suitable group identifiers are available. Record any changes to the split method.

### 4.3 Image preprocessing and augmentation

Images are decoded as RGB and resized to 224 × 224 pixels. The model rescales pixel values from the 0–255 range to the −1 to 1 range expected by MobileNetV2 [2]. During training, the pipeline applies random horizontal flips, small rotations, and small zooms. These transformations are intended to add modest variation to training images. Validation and test images are evaluated without random augmentation.

### 4.4 Model architecture

The baseline contains:

1. An input layer for RGB images of shape 224 × 224 × 3.
2. Training-only augmentation layers.
3. A MobileNetV2 backbone initialized with ImageNet weights by default.
4. A global average pooling layer.
5. A dropout layer with rate 0.25.
6. A dense softmax output with one unit per dataset class.

The pretrained backbone is frozen in the current training script. The model is compiled with the Adam optimizer and sparse categorical cross-entropy loss. Class weights are calculated from the training labels to reduce the influence of unequal class counts. Early stopping monitors validation loss and restores the best weights observed during training. The current default is 12 epochs, with a batch size of 32; these are configurable training settings, not evidence of an optimal configuration.

### 4.5 Training procedure

Training uses the training split to update the classification head and the validation split to monitor generalization during training. The held-out test split is reserved for final evaluation after training configuration and model selection. The saved artifacts are the Keras model file and a JSON file containing class names in output order.

The default `imagenet` initialization may require downloading pretrained weights during the first run. The optional `none` setting initializes MobileNetV2 without pretrained weights and changes the learning task substantially; the chosen setting must be stated in the final results.

### 4.6 Inference procedure

The application loads the saved model and class-name list. An uploaded image is converted to RGB, resized, transformed into a batch, and passed to the model. The interface shows up to three softmax scores in descending order. The displayed score is the model's output for a class; it has not been calibrated and should not be interpreted as a verified probability that the plant has that disease.

### 4.7 Evaluation measures

The training script calculates the following on the held-out test split:

- **Accuracy:** fraction of all test images assigned the correct class.
- **Precision:** fraction of predictions for a class that are correct.
- **Recall:** fraction of actual examples of a class that are recovered.
- **F1 score:** harmonic mean of precision and recall.
- **Macro averages:** unweighted mean of each per-class metric, giving each class equal influence.
- **Confusion matrix:** counts of actual classes against predicted classes, used to inspect which categories are confused.

Report class support alongside class-level metrics. Include the dataset source, split method, seed, class counts, training configuration, and runtime environment so the evaluation can be interpreted and repeated. The current random image-level split should be identified as a limitation when related leaf images may exist.

## 5. Implementation

### 5.1 Technology stack

| Component | Technology | Purpose |
| --- | --- | --- |
| Programming language | Python | Project implementation |
| Deep learning | TensorFlow / Keras | Model construction, training, and inference |
| Web interface | Streamlit | Image upload and prediction display |
| Metrics | scikit-learn | Classification report and confusion matrix |
| Image handling | Pillow | Image decoding and RGB conversion |
| Plotting | Matplotlib | Confusion-matrix image output |
| Numerical operations | NumPy | Prediction and metric data handling |

### 5.2 Repository components

- `app.py` — Streamlit interface for uploading an image and viewing predictions.
- `src/agrodetect/split_data.py` — seeded train, validation, and test folder creation.
- `src/agrodetect/train.py` — model construction, training, and held-out evaluation.
- `src/agrodetect/inference.py` — model loading, image preparation, and prediction helpers.
- `reports/PROJECT_REPORT.md` — this editable project report.
- `README.md` — setup, dataset layout, training, and launch instructions.

The repository does not currently include dataset images, split images, or trained weights. The application can display predictions only after the user prepares data and trains the model.

### 5.3 Installation and execution

Use Python 3.10–3.12 as documented by the repository. From the project root in PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

Arrange the licensed dataset in class folders, then create the split and train:

```powershell
python -m agrodetect.split_data --source data/raw/plantvillage --output data/splits --seed 42
python -m agrodetect.train --data data/splits --epochs 12 --batch-size 32
```

Launch the interface:

```powershell
streamlit run app.py
```

See `README.md` for the complete setup details and dataset layout. The split script refuses to replace an existing output directory unless `--overwrite` is specified.

## 6. Results and Analysis

### 6.1 Current status

No AgroDetect AI result is available yet. The repository does not contain a prepared dataset, trained model, or generated metrics. The published PlantVillage result described in the literature review is not a result of this project and must not be presented as one.

### 6.2 Results table to complete

Populate this table from the actual run and `reports/generated/classification_metrics.json` after training and held-out evaluation.

| Item | Project result |
| --- | --- |
| Dataset name, source, and version | [Complete after data selection] |
| Dataset usage terms reviewed | [Record source and terms] |
| Number of classes | [Generated from dataset] |
| Images: training / validation / test | [Record counts] |
| Split seed and grouping method | [Record exact method] |
| ImageNet weights or random initialization | [Record selected option] |
| Epochs completed and batch size | [Record from run] |
| Runtime hardware and duration | [Record actual environment] |
| Test accuracy | [Populate from evaluation] |
| Macro precision | [Populate from evaluation] |
| Macro recall | [Populate from evaluation] |
| Macro F1 score | [Populate from evaluation] |
| Strongest and weakest classes | [Discuss per-class metrics] |

Include the generated confusion matrix and discuss important class-level errors. Do not fill these fields using published benchmark values or training accuracy. If the dataset includes repeated images of the same leaf and groups cannot be identified, state that the random image-level test result may be optimistic.

### 6.3 Analysis plan

After results are available, compare overall accuracy with macro F1 and class-level recall. A large difference between accuracy and macro scores may indicate uneven performance across classes or class imbalance. Use the confusion matrix to identify frequent confusions and review representative examples. Any conclusions should be limited to the tested dataset and split. A separate set of field images is needed to assess performance under different lighting, backgrounds, cameras, and plant conditions.

## 7. Limitations, Responsible Use, and Future Work

### 7.1 Technical limitations

- The model only predicts classes represented in its labeled training data.
- Training and validation results may not transfer to field images with different lighting, backgrounds, angles, cameras, occlusion, or multiple visible symptoms.
- The current splitter works at image level and does not guard against related views of the same leaf crossing between splits.
- A softmax score and user-selected threshold do not reliably identify unsupported crops, diseases, or out-of-distribution images.
- The initial implementation performs classification only; it does not localize symptoms or assess severity.
- No trained model or measured project results are currently included.

### 7.2 Responsible-use considerations

Use predictions for demonstration or preliminary screening. A model prediction should not be the sole basis for pesticide use, crop destruction, or other consequential action. Confirm important decisions through qualified agricultural guidance and local field inspection. Document image-source permissions and avoid collecting personal or location data unless needed and appropriately handled.

### 7.3 Future work

1. Select and document a dataset suitable for the crops and region of interest.
2. Detect duplicates and group related images before splitting when leaf or plant identifiers exist.
3. Train the baseline and record held-out metrics and hardware details.
4. Evaluate the model on an independent field-image set with expert-reviewed labels.
5. Add calibration and an explicit unsupported-image handling strategy, then evaluate their behavior.
6. Compare the baseline with selected alternative architectures using the same data split and metrics.
7. Consider local-language interface text and reviewed educational guidance for supported classes.
8. Package the application for deployment only after evaluation and documentation are complete.

## 8. Conclusion

AgroDetect AI is a Python prototype for crop leaf image classification. It combines reproducible data preparation, MobileNetV2 transfer learning, held-out evaluation, and a Streamlit prediction interface. The existing software provides a foundation for the major project, while the final dataset, trained model, and evaluation evidence remain to be produced. The next technical milestone is to prepare a documented dataset, address related-image leakage where possible, train the model, and report its measured performance. Any claims about field usefulness must wait for evaluation on representative field photographs.

## References

1. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science, 7*, 1419. https://doi.org/10.3389/fpls.2016.01419
2. TensorFlow. (n.d.). *Transfer learning and fine-tuning*. https://www.tensorflow.org/tutorials/images/transfer_learning
3. Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted residuals and linear bottlenecks. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*. https://arxiv.org/abs/1801.04381
4. Mohanty, S. P. (n.d.). *PlantVillage-Dataset* [Dataset repository]. GitHub. https://github.com/spMohanty/PlantVillage-Dataset

## Appendix A: Project Commands

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
python -m agrodetect.split_data --source data/raw/plantvillage --output data/splits --seed 42
python -m agrodetect.train --data data/splits --epochs 12 --batch-size 32
streamlit run app.py
```
