# Real-Time Everyday Object Detector using YOLOv8 + OpenCV + Streamlit

A real-time AI object detection system built using **YOLOv8**, **OpenCV**, and **Streamlit** to detect everyday objects such as **pen, cell phone, bottle, cup, backpack, remote, scissors**, and more.

## Features

- Real-time webcam object detection
- Custom-trained YOLOv8 model
- Bounding boxes with class labels
- FPS display
- Streamlit web UI
- Support for custom datasets
- COCO + Roboflow merged dataset pipeline

## Tech Stack

- Python
- YOLOv8 (Ultralytics)
- OpenCV
- Streamlit
- PyTorch
- NumPy
- PyYAML

## Project Structure

object-detector/
│
├── data_sources/
│   ├── coco_raw/
│   │   ├── images/
│   │   │   ├── train/
│   │   │   └── val/
│   │   └── labels/
│   │       ├── train/
│   │       └── val/
│   │
│   └── roboflow_raw/
│       ├── train/
│       │   ├── images/
│       │   └── labels/
│       ├── valid/
│       │   ├── images/
│       │   └── labels/
│       ├── test/
│       │   ├── images/
│       │   └── labels/
│       └── data.yaml
│
├── merged_dataset/
│   ├── images/
│   │   ├── train/
│   │   └── val/
│   ├── labels/
│   │   ├── train/
│   │   └── val/
│   └── data.yaml
│
├── models/
│   └── best.pt
│
├── scripts/
│   ├── merge_and_remap.py
│   └── check_dataset.py
│
├── detect.py
├── app.py
├── train.py
├── requirements.txt
├── .gitignore
└── README.md

## Installation

Clone the repository:

git clone https://github.com/your-username/Real-time-AI-object-detection.git
cd Real-time-AI-object-detection

## Install dependencies:

pip install -r requirements.txt
 
---
## Dataset Setup

Place your datasets in:

data_sources/coco_raw/
data_sources/roboflow_raw/

Then merge and remap classes:

- python scripts/merge_and_remap.py

Check merged dataset:

- python scripts/check_dataset.py

---

---

### Training

Train the YOLOv8 model:

- python train.py

After training, the best model will be saved in:

- daily_objects/weights/best.pt

Copy best.pt into the models/ folder:

- models/best.pt

---

## Real-Time Detection with OpenCV

Run:

- python detect.py

Controls:

- Press q to quit
- Press ESC to quit

## Streamlit Web App
Run:

- streamlit run app.py

## Future Improvements
- Add more pen images for better accuracy
- Add object counting
- Save detection logs
- Add screenshot capture
- Deploy on cloud
- Convert to mobile/web app

---
## Author

- Vighnesh M
---