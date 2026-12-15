# AgroDetect AI Crop Leaf Disease Classification

## Major Project Report Draft

**Student name(s):** [Add name(s)]  
**Department:** [Add department]  
**Institution:** [Add institution]  
**Supervisor:** [Add supervisor]  
**Academic year:** [Add year]

## Abstract

AgroDetect AI is a prototype that classifies crop leaf images into crop and health-condition categories. The system combines a Streamlit image-upload interface with a MobileNetV2 convolutional neural network adapted through transfer learning. A reproducible script creates training, validation, and held-out test folders from class-labeled images. The training pipeline reports test accuracy and class-level precision, recall, and F1 score, while the interface presents the top predicted categories and a low-confidence warning. The repository contains the software and evaluation workflow, but no model has been trained and no project accuracy is claimed in this draft. The prototype is intended for preliminary screening; reliable use in farms requires evaluation on representative field images and review by agricultural specialists.

**Keywords:** crop disease, image classification, convolutional neural network, transfer learning, MobileNetV2, precision agriculture

## 1. Introduction

Plant diseases can reduce crop quality and yield, while visual diagnosis depends on access to timely expertise. A camera-based classifier could help users narrow down possible leaf conditions from an image. AgroDetect AI explores this idea as a reproducible student project: the user supplies a leaf image, the model ranks the dataset classes, and the interface explains that predictions require confirmation.

Image classification is a limited form of decision support. A model can learn visual patterns from labeled examples, but it may also learn background, lighting, or acquisition cues. A result from a curated dataset should not be treated as proof of disease in a new field setting.

### 1.1 Problem statement

Small-scale growers and students may not have immediate access to a plant-disease specialist. The project investigates whether a trained image classifier can provide a useful first-pass indication of the crop and leaf-health category shown in a photograph, and how a simple interface can communicate uncertainty and evaluation limits.

### 1.2 Objectives

1. Build an image-classification workflow for labeled crop leaf images.
2. Apply transfer learning with a pretrained MobileNetV2 feature extractor.
3. Separate training, validation, and test images using a fixed random seed.
4. Report overall and class-level metrics on held-out test data.
5. Create a web interface that accepts leaf images and displays ranked predictions.
6. Document limitations, especially generalization from curated images to field conditions.

### 1.3 Scope

The first implementation supports mutually exclusive classes represented by folders in the supplied dataset. It performs image-level classification, not lesion localization, severity measurement, treatment prescription, or multi-disease detection. Dataset preparation, training, evaluation, and deployment are included as reproducible software steps. Model weights and images are not included in the repository.

## 2. Literature Review

Mohanty, Hughes, and Salathé studied deep learning for plant disease recognition using 54,306 PlantVillage images covering 14 crop species and 38 crop-condition classes. Their best result on that dataset was 99.35% accuracy. In the same work, performance on two small collections of images from outside the curated dataset was much lower, illustrating why a high in-dataset score does not establish field reliability [1].

Transfer learning reuses visual features learned by a model on a larger dataset and trains a task-specific classifier on top. This can reduce the amount of task-specific training needed compared with fitting every layer from random initialization [2]. AgroDetect AI uses a MobileNetV2 backbone as a compact baseline and keeps its pretrained convolutional layers frozen in the initial implementation.

## 3. System Requirements and Design

### 3.1 Functional requirements

- Accept a JPEG, PNG, or WebP image through a browser interface.
- Convert the uploaded image to RGB and resize it to 224 × 224 pixels.
- Return the highest-scoring supported class and up to two alternatives.
- Show a warning when the highest model score is below a user-visible threshold.
- Provide reproducible data splitting and held-out test evaluation.

### 3.2 Non-functional requirements

- Keep raw images and model weights outside version control.
- Use a fixed seed for dataset splitting and training order.
- Store class names alongside the trained model.
- Keep implementation and setup steps reproducible from the repository.

### 3.3 Architecture

```mermaid
flowchart LR
    A[Class-folder image dataset] --> B[Seeded 70/15/15 split]
    B --> C[Training and augmentation]
    C --> D[MobileNetV2 transfer learning]
    B --> E[Held-out test evaluation]
    D --> F[Saved model and class names]
    F --> G[Streamlit upload interface]
    H[Leaf image] --> G
    G --> I[Top predictions and confidence warning]
```

## 4. Methodology

### 4.1 Dataset preparation

The pipeline expects a folder for each class, with supported image files inside. The split script uses a fixed random seed and copies images into training (70%), validation (15%), and test (15%) folders. Each class must have at least three images so every split contains examples. The dataset used for the final submission, its source, version, class counts, and applicable terms must be recorded by the project team.

PlantVillage is a possible starting dataset. Its images are useful for a controlled benchmark, but the reference study found a substantial performance reduction on external images [1]. A final evaluation should therefore include field images collected with suitable consent and labels verified by a qualified person, where feasible.

### 4.2 Preprocessing and augmentation

Images are loaded as RGB and resized to 224 × 224 pixels. The model applies horizontal flipping, small random rotations, and small random zooms during training only. Inputs are normalized to the range expected by MobileNetV2. The held-out validation and test images do not receive random augmentation.

### 4.3 Model and training

The baseline consists of a MobileNetV2 convolutional backbone initialized with ImageNet weights, followed by global average pooling, dropout, and a softmax classifier with one output per dataset class. The backbone is frozen for the initial training stage. Adam optimization and sparse categorical cross-entropy are used. Early stopping monitors validation loss and restores the best validation checkpoint. Class weights are calculated from training counts to reduce the influence of class imbalance.

### 4.4 Inference interface

The application loads a locally trained model and its ordered class names. After upload, it returns the top three class probabilities. A configurable threshold triggers an uncertainty message. This threshold is a user-facing warning rule; the score is not calibrated and does not estimate the probability that a clinical or agricultural diagnosis is correct.

### 4.5 Evaluation measures

The held-out test split is evaluated after model selection is complete. The implementation reports accuracy, macro-averaged precision, recall, and F1 score, plus per-class precision, recall, F1, support, and a confusion matrix. Macro averages give each class equal weight and are useful alongside accuracy when classes are imbalanced. The split seed, class distribution, model configuration, and data source should accompany any reported scores.

## 5. Implementation

The project uses Python, TensorFlow/Keras, scikit-learn, Pillow, Matplotlib, and Streamlit. `split_data.py` prepares the split folders, `train.py` builds and evaluates the classifier, `inference.py` provides model loading and prediction helpers, and `app.py` implements the browser interface. Setup and run commands are documented in the repository README.

The repository does not include dataset images or trained weights. This keeps the Git history small and means a user must prepare the data and train the model before the upload interface can produce predictions.

## 6. Results

**Project results are pending model training and test evaluation.** Populate this section from `reports/generated/classification_metrics.json` after following the README instructions. Record the dataset source and version, number of classes and images in each split, training configuration, runtime hardware, test accuracy, macro precision, macro recall, macro F1, and any class-specific errors that matter.

| Measure | Result |
| --- | --- |
| Dataset and version | [Record after data preparation] |
| Number of classes | [Record after data preparation] |
| Test images | [Record after data preparation] |
| Test accuracy | [Populate from held-out evaluation] |
| Macro precision | [Populate from held-out evaluation] |
| Macro recall | [Populate from held-out evaluation] |
| Macro F1 | [Populate from held-out evaluation] |

Do not replace the placeholders with a published benchmark score. Add the generated confusion matrix and discuss the strongest and weakest class-level results once they are available.

## 7. Limitations and Future Work

The initial model is trained for the classes and image conditions represented in its dataset. A PlantVillage-trained classifier may behave differently on field images with complex backgrounds, variable lighting, different cameras, occlusion, multiple symptoms, or diseases absent from training. The confidence warning does not reliably detect images outside the model's supported classes. A classification result also does not confirm the biological cause of a symptom or recommend a treatment.

Future work should include external field testing, expert-verified labels, class-wise error analysis, probability calibration, out-of-distribution detection, and feedback from intended users. Additional crops or diseases should be added only with adequate labeled examples and a new evaluation. The interface could later add local-language support and evidence-based extension guidance reviewed by agricultural specialists.

## 8. Conclusion

AgroDetect AI provides a complete starting workflow for crop leaf image classification: reproducible dataset splitting, transfer-learning training, held-out evaluation, and a simple prediction interface. The current repository is a prototype scaffold rather than a validated diagnostic service. The next project milestone is to prepare the dataset, train the model, record test results, and assess performance on representative field images before making claims about practical reliability.

## References

1. Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using Deep Learning for Image-Based Plant Disease Detection. *Frontiers in Plant Science, 7*, 1419. https://doi.org/10.3389/fpls.2016.01419
2. TensorFlow. Transfer learning and fine-tuning. https://www.tensorflow.org/tutorials/images/transfer_learning
3. PlantVillage Dataset. https://github.com/spMohanty/PlantVillage-Dataset

## Appendix A Project Commands

```powershell
pip install -r requirements.txt
python -m agrodetect.split_data --source data/raw/plantvillage --output data/splits --seed 42
python -m agrodetect.train --data data/splits --epochs 12 --batch-size 32
$env:PYTHONPATH = "src"
streamlit run app.py
```
