# Face-App

A Python face detection app built with OpenCV.

## Features
- Live webcam face detection with a face counter
- Eye and smile detection
- Press `s` to save a snapshot, `q` to quit
- Detect faces in a photo (`photo_detect.py`)
- Blur faces in a photo (`blur_photo.py`)

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install "opencv-python<5"
```

## Run
```bash
python face_detect.py
```

## How it works
The app uses OpenCV's Haar cascade detectors, which are ready-trained models that find faces, eyes and smiles in a grayscale picture.