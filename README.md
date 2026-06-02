# 🧠 Human Action Recognition using LSTM + MediaPipe(Pose Estimation)

A deep learning pipeline that recognizes human actions from video using **MediaPipe Pose Estimation** for skeleton extraction and an **LSTM neural network** for sequence classification.

**Supported Actions:** Clapping · Sitting · Standing · Walking

---

## 📌 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Pipeline](#pipeline)
- [Requirements](#requirements)
- [Setup & Usage](#setup--usage)
- [Model Architecture](#model-architecture)
- [Results](#results)
- [Dataset](#dataset)

---

## Overview

This project detects and classifies human body actions from video clips in real time. It uses:

- **MediaPipe Pose** to extract 33 body keypoints (x, y, z, visibility) per frame → 132 features/frame
- A **sliding window of 30 frames** to form temporal sequences
- An **LSTM model** to classify each sequence into one of 4 action classes

---

## Project Structure

```
HumanActionRecognition/
├── Dataset/                  ← Video files (.mp4) organized by action name
├── Preprocess.ipynb          ← Extract pose landmarks from videos → X.npy, y.npy
├── Training.ipynb            ← Train LSTM model → posedetect1.h5
├── Testing.ipynb             ← Evaluate model (confusion matrix, metrics)
├── Checking.ipynb            ← Real-time inference on webcam or video
├── action_dict.json          ← Label-to-index mapping (auto-generated)
├── X.npy                     ← Feature sequences (auto-generated)
├── y.npy                     ← Labels (auto-generated)
├── posedetect1.h5            ← Saved model weights (auto-generated)
└── README.md
```

> ⚠️ Large files (`X.npy`, `y.npy`, `posedetect1.h5`, `Dataset/`) are excluded from this repo.  
> Download them from: **[Google Drive Link — add your link here]**

---

## Pipeline

```
Video Files (Dataset/)
        ↓
[Preprocess.ipynb]
MediaPipe extracts 132 landmarks/frame
Sliding window (30 frames) creates sequences
Saves → X.npy, y.npy, action_dict.json
        ↓
[Training.ipynb]
LSTM model trained on sequences
Saves → posedetect1.h5
        ↓
[Testing.ipynb]
Evaluates model on test split
Outputs → Confusion Matrix, Accuracy, F1 Score
        ↓
[Checking.ipynb]
Real-time prediction on video/webcam
Displays action label + confidence on screen
```

---

## Requirements

```
Python >= 3.9
tensorflow >= 2.x
mediapipe
opencv-python
numpy
scikit-learn
matplotlib
```

Install all dependencies:

```bash
pip install tensorflow mediapipe opencv-python numpy scikit-learn matplotlib
```

---

## Setup & Usage

### 1. Prepare your Dataset

Place `.mp4` video files inside a `Dataset/` folder. Name each file starting with the action label:

```
Dataset/
├── clapping (1).mp4
├── clapping (2).mp4
├── sitting (1).mp4
├── walking (1).mp4
...
```

### 2. Preprocess

Run `Preprocess.ipynb` to extract pose keypoints and generate:
- `X.npy` — shape: `(samples, 30, 132)`
- `y.npy` — integer class labels
- `action_dict.json` — `{"clapping": 0, "sitting": 1, ...}`

### 3. Train

Run `Training.ipynb` to train the LSTM model for 10 epochs and save `posedetect1.h5`.

### 4. Test / Evaluate

Run `Testing.ipynb` to generate:
- Confusion matrix
- Accuracy, Precision, Recall, F1 Score

### 5. Real-Time Inference

Run `Checking.ipynb` to run prediction on a video file or webcam feed.  
Change the video source in the notebook:

```python
# For a video file:
cap = cv2.VideoCapture("Walking (10).mp4")

# For webcam:
cap = cv2.VideoCapture(0)
```

Press **`q`** to quit the window.

---

## Model Architecture

```
Input: (30 timesteps × 132 features)
         ↓
    LSTM (128 units)
         ↓
    Dropout (0.3)
         ↓
    Dense (64, ReLU)
         ↓
    Dense (4, Softmax)   ← one output per action class
```

- **Loss:** Sparse Categorical Crossentropy  
- **Optimizer:** Adam  
- **Batch Size:** 32  
- **Epochs:** 10  

---

## Results

| Metric    | Score  |
|-----------|--------|
| Accuracy  | —      |
| Precision | —      |
| Recall    | —      |
| F1 Score  | —      |

> Fill in your actual scores after running `Testing.ipynb`.

---

## Dataset

Videos were collected for 4 action classes:

| Action    | Description                        |
|-----------|------------------------------------|
| Clapping  | Person clapping hands              |
| Sitting   | Person seated in a chair or floor  |
| Standing  | Person standing still              |
| Walking   | Person walking forward             |

Each class has multiple short `.mp4` clips. The sliding window approach generates many training samples per video, making the dataset suitable even with a small number of videos.

---

## Author

[GitHub](https://github.com/Ahamed-Afrin) · [LinkedIn](https://www.linkedin.com/in/afrin-mufeena-s-a99545278/)

---

## License

This project is licensed under the MIT License.