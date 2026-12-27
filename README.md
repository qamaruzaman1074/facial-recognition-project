# Face Recognition System

A face recognition project developed using the **Labeled Faces in the Wild (LFW)** dataset. The system generates face embeddings, compares facial features, evaluates recognition performance, and provides a web application for image, video, and webcam-based recognition.

> **Implementation note:** The assignment specifies a Siamese Network trained with Triplet Loss. The latest trained checkpoint in this repository uses ResNet-18 with ArcFace loss. These are different training approaches. The reported results below belong to the ArcFace model and should not be presented as Triplet Loss results.

## Table of Contents

- [Project Overview](#project-overview)
- [Project Requirements](#project-requirements)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Part A - Data Exploration and Triplet Preparation](#part-a---data-exploration-and-triplet-preparation)
- [Part B - Model Architecture and Training](#part-b---model-architecture-and-training)
- [Part C - Testing and Evaluation](#part-c---testing-and-evaluation)
- [Part D - FastAPI Backend](#part-d---fastapi-backend)
- [Part E - Web Frontend](#part-e---web-frontend)
- [Part F - Integration and Demo](#part-f---integration-and-demo)
- [Installation](#installation)
- [Training](#training)
- [Testing](#testing)
- [Running the Application](#running-the-application)
- [Results](#results)
- [Limitations](#limitations)

## Project Overview

The objective of this project is to develop a face recognition system that can:

- Explore and prepare the LFW face dataset.
- Generate facial embeddings.
- Compare two faces to determine whether they belong to the same person.
- Identify known people using a face gallery.
- Label unmatched faces as **Unknown**.
- Process images, video files, and live webcam streams.
- Enrol new people into the recognition gallery.
- Display face locations, identity predictions, and recognition distances.

## Project Requirements

The project is organized according to the assignment:

| Part | Description |
|---|---|
| A | Data exploration and triplet preparation |
| B | Siamese network, Triplet Loss, and model training |
| C | Independent testing, verification, identification, and plots |
| D | FastAPI backend |
| E | Web frontend |
| F | End-to-end integration and demo readiness |
| G | GitHub repository and documentation |
| H | Viva and project demonstration |

## Dataset

This project uses the **Labeled Faces in the Wild (LFW)** dataset.

The dataset contains face images belonging to different identities and is used for training, validation, and independent evaluation.

Dataset preparation includes:

- Organizing images by identity.
- Exploring the number of people and images per person.
- Examining class imbalance and image dimensions.
- Separating identities for training and evaluation.
- Detecting and aligning faces before model processing.

**Important:** The dataset is not included in this repository. Download it separately and place it in the appropriate project directory.

## Project Structure

```text
facial-recognition-project/
│
├── data/
│   └── lfw/
│       ├── aligned/
│       └── splits/
│
├── frontend/
│   ├── index.html
│   ├── css/
│   └── js/
│
├── models/
│   ├── best_model.pth
│   ├── config.json
│   └── face_detection_yunet_2023mar.onnx
│
├── notebooks/
│   └── Part_A_Triplet_Preparation.ipynb
│
├── results/
│   ├── part_c_metrics.json
│   ├── validation_threshold_comparison.csv
│   └── plots/
│
├── src/
│   ├── app.py
│   ├── align.py
│   ├── model.py
│   ├── preprocessing.py
│   ├── train_arcface.py
│   ├── evaluation.py
│   ├── threshold_analysis.py
│   ├── checkpoint.py
│   └── backend/
│       └── recognition.py
│
├── tests/
│   └── test_api.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

*The structure above describes the main project components. Some files, folders, or optional assets may differ in your local copy.*

## Part A - Data Exploration and Triplet Preparation

The first part focuses on exploring the LFW dataset and preparing face images for model development.

The required activities include:

- Counting identities and images.
- Examining images per identity and class imbalance.
- Checking image dimensions.
- Visualizing dataset statistics.
- Separating training and testing identities.
- Creating anchor, positive, and negative triplets.
- Implementing and comparing easy, semi-hard, and hard triplet mining.

The testing identities should not appear in the training identities.

## Part B - Model Architecture and Training

The assignment requires a shared-weight Siamese embedding network and a manually implemented Triplet Loss function.

**Current repository implementation:** The latest trained model uses a custom ResNet-18 architecture with ArcFace loss. It generates 128-dimensional face embeddings and uses normalized input images of size 112 × 112.

The model was trained from scratch without pretrained weights.

Training artifacts include:

- Model weights.
- Model configuration.
- Input image size and normalization settings.
- Recognition threshold selected using validation data.

The ArcFace implementation is the current model used for the reported application and evaluation results. It is not the same as the Triplet Loss approach specified in Part B.

## Part C - Testing and Evaluation

The evaluation process loads the saved model and evaluates face pairs without performing model training.

It includes:

- Face verification: determining whether two faces belong to the same person.
- Distance-based recognition decisions.
- Validation-based threshold selection.
- Independent testing using LFW development test pairs.
- Confusion matrix.
- ROC curve and ROC-AUC.
- Distance distribution visualization.
- Embedding visualization.

A face is classified as **Recognized** when its distance is less than or equal to the configured threshold. Otherwise, it is classified as **Unknown**.

### Evaluation Results

The latest independent test evaluation produced the following results:

| Metric | Result |
|---|---:|
| Test pairs | 1,000 |
| Test identities | 963 |
| Accuracy | 72.50% |
| Balanced Accuracy | 72.50% |
| ROC-AUC | 77.62% |
| Equal Error Rate (EER) | 27.60% |
| False Accept Rate (FAR) | 28.00% |
| False Reject Rate (FRR) | 27.00% |
| Precision | 72.40% |
| Recall | 72.90% |
| F1-Score | 72.65% |
| Validation-selected threshold | 0.554582 |

### Confusion Matrix

```text
                 Predicted
               Unknown  Recognized

Actual Unknown    360       140
Actual Same       135       365
```

The threshold was selected using validation data and kept unchanged during independent testing.

### Result Plots

Evaluation plots are saved in:

```text
results/plots/
```

The results include:

- Confusion matrix.
- ROC curve.
- Distance histograms.
- Embedding visualization.

## Part D - FastAPI Backend

The backend provides API endpoints for connecting the recognition model with the frontend.

The assignment requires support for:

- Image recognition.
- Video processing.
- Live webcam streaming.
- Configurable frame skipping.
- Face bounding boxes.
- Predicted identities.
- Recognition distances or confidence values.
- Processing speed measurements.
- New-person enrolment.

The model should be loaded once when the server starts rather than reloaded for every request.

## Part E - Web Frontend

The frontend provides a user interface for interacting with the face recognition system.

The required interface features include:

- Image recognition mode.
- Video recognition mode.
- Live webcam mode.
- Face bounding boxes and identity labels.
- Person enrolment.
- Gallery management and viewing.
- Processing information.
- Clear error messages for camera permissions, missing faces, and backend connection problems.

## Part F - Integration and Demo

The complete system connects the frontend, FastAPI backend, saved model, and face gallery.

The application should be tested from a clean start on the local computer.

The final demonstration should cover:

1. Recognizing a person from an image.
2. Processing a video.
3. Recognizing faces through the webcam.
4. Enrolling a new person.
5. Recognizing the enrolled person.
6. Displaying an Unknown result for an unmatched person.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/qamaruzaman1074/facial-recognition-project.git
cd facial-recognition-project
```

### 2. Create a Virtual Environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Download the LFW dataset and place it in the expected project data directory.

The dataset should not be committed to GitHub.

### 5. Prepare the Face Detector

Place the required YuNet ONNX face detection model at:

```text
models/face_detection_yunet_2023mar.onnx
```

Ensure that the detector file is available before using the application.

## Training

The current ArcFace training script is:

```text
src/train_arcface.py
```

Run training with:

```powershell
python -m src.train_arcface --data data\lfw\aligned --val-data data\lfw\aligned --epochs 10 --batch-size 64 --lr 0.01 --margin 0.3 --min-images 2 --workers 2 --seed 42
```

The trained model and configuration are saved in the `models/` directory.

**Note:** This command trains the current ArcFace implementation, not the Siamese Triplet Loss model required by the assignment.

## Testing

Run the automated tests:

```bash
python -m pytest -v
```

The tests cover the implemented application and API functionality.

For model evaluation, use the project's separate evaluation and threshold-analysis scripts. These scripts should load the saved checkpoint and use the validation-selected threshold rather than tuning the threshold on the independent test set.

## Running the Application

Start the FastAPI backend from the project root:

```bash
uvicorn src.app:app --reload
```

Open the frontend in your browser:

```text
http://127.0.0.1:8000
```

The application provides the available image, video, webcam, and enrolment features through the web interface.

For webcam recognition, allow camera access in the browser and ensure that the backend is running.

## Results

The latest independent evaluation achieved:

- 72.50% verification accuracy.
- 77.62% ROC-AUC.
- 72.50% balanced accuracy.
- 27.60% equal error rate.

The results are based on 1,000 independent verification pairs using a threshold selected from validation data.

## Limitations

- Recognition performance depends on image quality, face alignment, and lighting conditions.
- The configured threshold affects false acceptance and false rejection rates.
- The current ArcFace training approach differs from the Triplet Loss method required by the assignment.
- Live webcam performance must be verified on the target laptop.
- The dataset and required external detector asset must be prepared separately.

## GitHub Repository

Repository:

[https://github.com/qamaruzaman1074/facial-recognition-project](https://github.com/qamaruzaman1074/facial-recognition-project)

The repository contains the project source code, model artifacts, evaluation results, tests, and documentation. The LFW dataset should remain outside the repository.

---

**Project:** Face Recognition System  
**Dataset:** Labeled Faces in the Wild (LFW)  
**Framework:** PyTorch  
**Backend:** FastAPI  
**Frontend:** HTML, CSS, JavaScript  
**Evaluation:** Face Verification and Recognition
