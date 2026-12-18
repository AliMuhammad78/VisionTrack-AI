
<div align="center">

# VisionTrack AI 

### Intelligent Visitor Tracking & Directional People Counting

Transforming ordinary CCTV footage into meaningful visitor-flow analytics using deep learning and computer vision.

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![YOLO26](https://img.shields.io/badge/YOLO26-Computer_Vision-00599C?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-27338e?style=for-the-badge&logo=opencv&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)

**Developed by Muhammad Ali**

</div> 

---

## Project Overview

VisionTrack AI is a deep learning-based visitor analytics system designed to detect, track, and count people entering or leaving a monitored area through CCTV footage.

The system combines YOLO26n object detection, BoT-SORT multi-object tracking, a custom direction-aware virtual gate algorithm, and an interactive web application.

The project covers the complete machine learning development lifecycle, from dataset preparation and annotation to fine-tuning, independent testing, tracking experiments, and deployment.

## Demonstration

 

https://github.com/user-attachments/assets/0fdc7061-1842-44ad-ac5c-9a34fd5e0606





## Key  Features

- Person detection using YOLO26n
- Pretrained and custom fine-tuned model selection
- Multi-object tracking using BoT-SORT with ReID
- Direction-aware entry and exit counting
- Manual and experimental automatic gate calibration
- Colour-coded tracking and crossing states
- GPU-accelerated video processing
- Interactive visitor analytics dashboard
- Timestamped crossing events and snapshots
- CSV report export
- SQLite-based processing history
- Model evaluation and comparison interface
- Detailed tracking and crossing diagnostics

## System Architecture

```mermaid
flowchart TD
    A[Video Upload] --> B[Model Selection]
    B --> C[Virtual Gate Calibration]
    C --> D[YOLO26n Person Detection]
    D --> E[BoT-SORT Tracking]
    E --> F[Direction-Aware Gate Counter]
    F --> G[Entry and Exit Events]
    G --> H[SQLite Database]
    G --> I[Annotated Video]
    H --> J[Analytics Dashboard]
    I --> J
    J --> K[CSV Reports and Snapshots]
```

## Technology Stack

| Component | Technology |
|---|---|
| Deep Learning | PyTorch |
| Object Detection | Ultralytics YOLO26n |
| Multi-Object Tracking | BoT-SORT |
| Computer Vision | OpenCV |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Database | SQLite |
| GPU Computing | NVIDIA CUDA |
| Video Processing | OpenCV, FFmpeg |
| Programming Language | Python |

## Dataset Preparation

Video frames were extracted from CCTV-style footage and organized into separate training, validation, and testing datasets.

| Dataset | Images |
|---|---:|
| Training | 306 |
| Validation | 100 |
| Testing | 100 |
| **Total** | **506** |

Dataset preparation involved:

- Frame extraction and selection
- Automatic person annotation using YOLO
- Manual annotation review and correction
- YOLO-format bounding box labels
- Video-based training and validation splitting
- Separate held-out testing dataset

The dataset contains one object class: **Person**.

## Model Fine-Tuning

Transfer learning was performed using pretrained YOLO26n weights.

| Hyperparameter | Configuration |
|---|---|
| Base Model | YOLO26n |
| Maximum Epochs | 50 |
| Completed Epochs | 48 |
| Best Epoch | 33 |
| Batch Size | 8 |
| Image Size | 640 × 640 |
| Optimizer | AdamW |
| Initial Learning Rate | 0.001 |
| Weight Decay | 0.0005 |
| Early Stopping Patience | 15 |
| Warmup Epochs | 3 |
| Mixed Precision | Enabled |
| GPU | NVIDIA GeForce RTX 5050 |

Data augmentation included rotation, translation, scaling, horizontal flipping, and mosaic augmentation.

### Training Curves

![Training Results](frontend/assets/training_results.png)

## Model Evaluation

### Validation Results

| Metric | Pretrained | Fine-tuned |
|---|---:|---:|
| Precision | 93.95% | **94.77%** |
| Recall | **95.58%** | 86.28% |
| mAP@50 | **98.92%** | 95.21% |
| mAP@50–95 | **96.53%** | 75.38% |

### Independent Test Results

| Metric | Pretrained | Fine-tuned |
|---|---:|---:|
| Precision | **94.15%** | 72.21% |
| Recall | **91.11%** | 71.61% |
| F1-score | **92.60%** | 71.91% |
| mAP@50 | **97.28%** | 79.35% |
| mAP@50–95 | **91.49%** | 56.39% |

### Experimental Findings

Although fine-tuning improved validation precision slightly, the pretrained model achieved stronger performance on the independent test dataset.

The results highlight the importance of dataset diversity, overfitting prevention, and independent evaluation.

The pretrained model is therefore the default model for the application.

### Confusion Matrix Comparison

| Pretrained Model | Fine-tuned Model |
|---|---|
| ![Pretrained](frontend/assets/testing/pretrained/confusion_matrix_normalized.png) | ![Fine-tuned](frontend/assets/testing/fine-tuned/confusion_matrix_normalized.png) |

## Direction-Aware Virtual Gate

Unlike basic line-crossing counters, VisionTrack uses two finite virtual gate lines to determine movement direction.

- **Entry:** Line A → Line B
- **Exit:** Line B → Line A

The algorithm incorporates:

- Bottom-centre bounding box tracking
- Exponential moving average smoothing
- Crossing tolerance and hysteresis
- Track-state management
- Observation-gap handling
- Incomplete crossing rejection

### Tracking Colours

| Colour | State |
|---|---|
| Blue | Normal tracking |
| Yellow | Crossing pending |
| Green | Confirmed entry |
| Red | Confirmed exit |

## Tracker Optimization

Controlled experiments were conducted to evaluate tracking stability and investigate identity switches.

The experiments compared BoT-SORT matching thresholds of 0.80 and 0.65.

| Metric | Threshold 0.80 | Threshold 0.65 |
|---|---:|---:|
| Distinct Track IDs | 30 | 39 |
| Disappearances | 54 | 80 |
| Reappearances | 30 | 47 |
| Detected Crossings | 3 | 3 |

The baseline threshold of 0.80 was retained because it produced fewer track interruptions in this experiment.

Additional offline replay experiments investigated EMA smoothing, median filtering, crossing confirmation, and sudden bounding box movements.

## Application Pages

| Page | Function |
|---|---|
| Home | Project introduction |
| Analyze | Video upload and model selection |
| Calibrate | Interactive virtual gate configuration |
| Results | Processed video, analytics and event history |
| Model Lab | Training, validation and testing comparisons |
| About | Project information and methodology |

## Project Structure

```text
VisionTrack-AI/
├── app/
│   ├── main.py
│   ├── tracking.py
│   ├── virtual_gate.py
│   ├── calibrate_gate.py
│   ├── auto_gate.py
│   ├── analytics.py
│   ├── database.py
│   └── schemas.py
├── config/
├── frontend/
│   ├── assets/
│   ├── index.html
│   ├── analyze.html
│   ├── calibrate.html
│   ├── results.html
│   ├── models.html
│   └── about.html
├── runs/
│   ├── training/
│   ├── evaluation/
│   ├── testing/
│   ├── replay/
│   └── tracker_comparison/
├── tracker/
├── training/
├── tests/
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/AliMuhammad78/VisionTrack-AI.git
cd VisionTrack-AI
```

### 2. Create a virtual environment

```bash
conda create -n visiontrack python=3.11 -y
conda activate visiontrack
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Install a CUDA-compatible PyTorch build for your GPU if necessary.

FFmpeg must also be installed for browser-compatible video conversion.

### 4. Configure model weights

Place the required checkpoint files in the following locations:

```text
models/weights/yolo26n.pt

runs/training/yolo26n_finetune_v1/weights/best.pt
```

Pretrained and fine-tuned model weights are included for inference. Raw datasets and uploaded videos are excluded.

### 5. Initialize the database

```bash
python -m app.database
```

### 6. Start the application

```bash
python -m uvicorn app.main:app --reload
```

Open the application at:

```text
http://127.0.0.1:8000/dashboard
```

## Limitations and Future Improvements

- Tracking accuracy may decrease during heavy occlusion.
- Identity switches may affect directional counting.
- Fine-tuning requires a larger and more diverse dataset.
- Automatic gate suggestions require manual confirmation.
- Future development may include live CCTV streams, multi-camera analytics, and improved tracking stability.

## Author

**Muhammad Ali**

Final Year BS Computer Science Student — University of Gujrat

AI · Machine Learning · Deep Learning · Computer Vision

[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github)](https://github.com/AliMuhammad78)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin)](https://linkedin.com/in/muhammad-ali-saagar-91294a290)

---

<div align="center">

**VisionTrack AI — Turning Video into Intelligence**

If you find this project interesting, consider giving it a star.

</div>
