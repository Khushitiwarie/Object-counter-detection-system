# Fastener Detection & Classification System

A computer vision application for detecting, classifying, and counting 13 types of industrial hardware fasteners using a custom-trained **YOLOv11s** object detection model, served through a **FastAPI** backend and an interactive web inspection interface.

---

## Table of Contents

1. [Features](#features)
2. [Tech Stack](#tech-stack)
3. [Dataset & Training Details](#dataset--training-details)
4. [Sample Images & Validation Outputs](#sample-images--validation-outputs)
5. [System Requirements](#system-requirements)
6. [One-Click Setup & Running the Project](#one-click-setup--running-the-project)
7. [Manual Setup](#manual-setup)
8. [Standalone CLI Inference](#standalone-cli-inference)
9. [API Endpoints](#api-endpoints)
10. [Project Structure](#project-structure)

---

## Features

- **Image Inspection**: Upload images via file picker, drag-and-drop onto the canvas, or load a sample from the dataset.
- **Live Webcam Detection**: Real-time camera inference in the browser with live FPS readout and confidence/IoU adjustments.
- **Video Analysis**: Frame-by-frame detection overlay on local video files (`.mp4`, `.webm`, `.mov`).
- **False-Positive Mitigation**:
  - Class-agnostic Non-Maximum Suppression (`agnostic_nms`) to suppress overlapping duplicate classifications on the same fastener.
  - Multi-cascade Haar face guard (`haarcascade_frontalface_alt2`, `alt`, `profileface`, `default` + eye verification) with `1.5 s` temporal memory and an oversized-box cutoff (`> 18%` frame area) to prevent webcam background/face misclassifications.
- **Interactive Inspector**: Clickable class-count filters, hover-to-highlight object rows, overlay visibility toggles, annotated PNG download, and structured JSON export.
- **Standalone Desktop CLI**: Includes `my_model/yolo_detect.py` for headless/OpenCV inference on images, folders, videos, USB cameras, and Raspberry Pi cameras.

---

## Tech Stack

| Layer | Technology | Version / Role |
|---|---|---|
| Object Detection Model | Ultralytics YOLOv11 (`yolo11s.pt`) | Custom fine-tuned weights (`my_model/my_model.pt`) |
| Deep Learning Runtime | PyTorch & TorchVision | Model inference engine |
| Computer Vision | OpenCV (`cv2`), Pillow (`PIL`) | EXIF normalization, Haar face guard, CLI video I/O |
| Backend API | FastAPI, Uvicorn, Python-Multipart | Async REST API & static file serving |
| Frontend UI | HTML5, CSS3, Vanilla JavaScript, Canvas API | Client-side bounding-box rendering, webcam & video loops |
| Annotation Tool | Label Studio | Bounding-box dataset labeling (`notes.json`) |

---

## Dataset & Training Details

### Timeline & Provenance

| Phase | Date | Details |
|---|---|---|
| Image Capture | July 7, 2025 | `138` hardware fastener photographs (`IMG_20250707_*.jpg`) captured across varied surfaces |
| Annotation & Export | July 10, 2025 | Labeled in Label Studio (`version 1.0`), exported in YOLO format (`507` bounding boxes, `0` empty labels) |
| Model Training | July 10, 2025 | Fine-tuned from `yolo11s.pt` for `60` epochs (`234.34 s` total training duration) |

### Fastener Classes (13 Categories, 507 Total Instances)

| Class ID | Class Name | Labeled Instances |
|---|---|---|
| `0` | Clamp Nut | 41 |
| `1` | Connector Stud | 43 |
| `2` | Flat bolt | 55 |
| `3` | Hex Bolt | 36 |
| `4` | Mini Bolt | 37 |
| `5` | Nail | 36 |
| `6` | Nut | 24 |
| `7` | Short Bolt | 45 |
| `8` | Small Nail | 39 |
| `9` | Small Screw | 45 |
| `10` | Spacer | 33 |
| `11` | Threaded Coupling | 46 |
| `12` | Washer | 27 |

### Training Configuration (`my_model/train/args.yaml`)

- **Base Model**: `yolo11s.pt` (`pretrained: true`)
- **Input Resolution**: `640 x 640`
- **Epochs**: `60` (`patience: 100`)
- **Batch Size**: `16`
- **Optimizer & LR**: `optimizer: auto`, `lr0: 0.01`, `lrf: 0.01`, `momentum: 0.937`, `weight_decay: 0.0005`, `warmup_epochs: 3.0`
- **Loss Weights**: `box: 7.5`, `cls: 0.5`, `dfl: 1.5`
- **Augmentations**: `mosaic: 1.0` (`close_mosaic: 10`), `fliplr: 0.5`, `scale: 0.5`, `translate: 0.1`, `hsv_h: 0.015`, `hsv_s: 0.7`, `hsv_v: 0.4`, `erasing: 0.4`, `auto_augment: randaugment`

### Validation Metrics (`my_model/train/results.csv`)

| Metric | Value | Notes |
|---|---|---|
| Peak `mAP@50` | `0.9894` | Achieved at Epoch 25 (`Precision: 0.9211`, `Recall: 0.9524`) |
| Peak `mAP@50-95` | `0.4641` | Achieved at Epoch 52 |
| Final `Precision` (Epoch 60) | `0.8920` | — |
| Final `Recall` (Epoch 60) | `0.9303` | — |
| Final `mAP@50` (Epoch 60) | `0.9414` | — |
| Final `mAP@50-95` (Epoch 60) | `0.4476` | — |
| Confusion Matrix Accuracy | `40 / 42` | 2 validation confusions (`Spacer` -> `Connector Stud`, `Small Nail` -> `Nail`) |

---

## Sample Images & Validation Outputs

### Dataset Samples

| Sample 1 (`02f0dfd8-IMG_20250707_111053.jpg`) | Sample 2 (`026faeba-IMG_20250707_113139.jpg`) |
|---|---|
| ![Sample 1](image_Data/02f0dfd8-IMG_20250707_111053.jpg) | ![Sample 2](image_Data/026faeba-IMG_20250707_113139.jpg) |

### Validation Predictions & Training Curves

| Validation Batch Predictions | Training & Validation Curves |
|---|---|
| ![Validation Predictions](my_model/train/val_batch0_pred.jpg) | ![Training Curves](my_model/train/results.png) |

![Confusion Matrix](my_model/train/confusion_matrix.png)

---

## System Requirements

| Component | Minimum | Recommended |
|---|---|---|
| Operating System | Windows 10/11, Ubuntu 20.04+, macOS 12+ | Windows 11 or Ubuntu 22.04+ |
| Python | 3.10 | 3.12 (64-bit) |
| RAM | 4 GB | 8 GB or higher |
| Storage | 2.5 GB free (for PyTorch & dependencies) | 4 GB free |
| Camera (Optional) | Standard USB / integrated webcam | 720p webcam for live inspection |
| GPU (Optional) | CPU supported out of the box | NVIDIA CUDA GPU for faster batch/video FPS |

---

## One-Click Setup & Running the Project

### Windows

Double-click **`setup.bat`** (or run `.\setup.bat` from PowerShell inside `Yolo/`). It automatically:
1. Checks that Python is available in `PATH`.
2. Creates an isolated `.venv` virtual environment.
3. Installs all required packages from `requirements.txt`.
4. Opens `http://127.0.0.1:8000` in your default browser and starts the server.

### Linux / macOS

```bash
chmod +x setup.sh
./setup.sh
```

Then open `http://127.0.0.1:8000` in your browser.

---

## Manual Setup

If you prefer to set up the environment manually:

```bash
# 1. Navigate to the project folder
cd Yolo

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# 4. Run the web application
python app.py
```

Open **`http://127.0.0.1:8000`** in your browser.

---

## Standalone CLI Inference

You can also run detections directly from the terminal using `my_model/yolo_detect.py`:

```bash
# Run on a folder of images
python my_model/yolo_detect.py --model my_model/my_model.pt --source image_Data --thresh 0.45

# Run on a single image
python my_model/yolo_detect.py --model my_model/my_model.pt --source image_Data/02f0dfd8-IMG_20250707_111053.jpg

# Run on a USB webcam and record output
python my_model/yolo_detect.py --model my_model/my_model.pt --source usb0 --resolution 1280x720 --record
```

CLI keyboard controls: `q` to quit, `s` to pause/resume, `p` to save `capture.png`.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the web interface (`static/index.html`) |
| `GET` | `/api/info` | Returns model filename, 13 class labels, and sample filenames |
| `GET` | `/api/samples/{filename}` | Serves a sample image from `image_Data/` |
| `POST` | `/api/detect` | Accepts `file`, `conf`, `iou`, `imgsz`, `agnostic_nms`, and `filter_faces`; returns bounding boxes, class counts, and latency |

---

## Project Structure

```text
Yolo/
├── app.py                  # FastAPI backend and inference pipeline
├── requirements.txt        # Python dependencies
├── setup.bat               # Windows one-click environment setup & launch
├── setup.sh                # Linux/macOS one-click environment setup & launch
├── README.md               # Project documentation
├── static/
│   ├── index.html          # Main inspection UI
│   ├── styles.css          # Workbench stylesheet
│   └── app.js              # Canvas rendering, webcam, video, and export logic
├── image_Data/             # 138 labeled dataset images (JPG)
└── my_model/
    ├── my_model.pt         # Trained YOLOv11s weights
    ├── yolo_detect.py      # Standalone OpenCV CLI inference script
    └── train/              # Training config, metrics (results.csv), and evaluation plots
```
