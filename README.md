# Facial-Recognition-Cats

A Python computer vision project built with Google MediaPipe (`FaceLandmarker` and `HandLandmarker`) and OpenCV that detects facial expressions and hand gestures and pairs them with corresponding cat reaction images.

## Overview

This application analyzes facial landmarks and hand landmarks to recognize specific expressions (such as smiling, frowning, open mouth, closed eyes, side-eye, and neutral expressions) alongside hand gestures (such as a closed fist or an extended middle finger). When a gesture or expression is detected, the program matches and displays the corresponding reaction asset.

## Project Structure

```text
Facial-Recognition-Cats-main/
├── main.py                      # Entry point for landmark detection and gesture/expression matching
├── masking.py                   # Image processing, masking, and overlay helper functions
├── media/                       # MediaPipe .task model bundles and original reaction images
│   ├── face_landmarker.task     # Google MediaPipe Face Landmarker model (ignored in Git)
│   ├── hand_landmarker.task     # Google MediaPipe Hand Landmarker model (ignored in Git)
│   ├── eyes_closed_face.jpg
│   ├── fight_hand.jpg
│   ├── frown_face.jpg
│   ├── happy_face.jpg
│   ├── middle_finger_hand.jpg
│   ├── neutral_face.jpg
│   ├── open_mouth_face.jpg
│   └── side_eye_image.jpg
├── resized_files/               # Standardized/resized versions of the reaction images
└── README.md                    # Project documentation
```

## How It Works

1. **Model Initialization (`main.py`):**
   - Loads Google MediaPipe's `FaceLandmarker` and `HandLandmarker` tasks from the `media/` directory.
2. **Landmark Extraction:**
   - Processes input frames/images (converting BGR frames from OpenCV into RGB format for MediaPipe).
   - Extracts normalized 2D/3D coordinates for facial features (eyes, eyebrows, mouth, irises) and 21-point hand landmarks (wrist, knuckles, middle joints, and fingertips).
3. **Expression & Gesture Classification:**
   - **Hand Gestures:** Evaluates relative distances between fingertips, middle joints (PIP/IP), and the wrist (`0`) to identify gestures such as a closed fist (`fight_hand.jpg`) or an isolated extended middle finger (`middle_finger_hand.jpg`).
   - **Facial Expressions:** Evaluates landmark distances and blendshapes/ratios to classify expressions (`happy_face.jpg`, `frown_face.jpg`, `open_mouth_face.jpg`, `eyes_closed_face.jpg`, `side_eye_image.jpg`, and `neutral_face.jpg`).
4. **Image Resizing & Display (`masking.py`):**
   - Uses OpenCV to resize and display the matched cat reaction image alongside or in response to the detected input.

## Prerequisites

- **Python 3.10+** (tested with Python 3.14)
- **MediaPipe** (`mediapipe`)
- **OpenCV** (`opencv-python`)

## Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/joeljijo30/Facial-Recognition-Cats.git
   cd Facial-Recognition-Cats
   ```

2. **Install required Python packages:**
   ```bash
   pip install mediapipe opencv-python
   ```

3. **Download MediaPipe Model Files:**
   Because `.task` model files are excluded from version control, ensure the following Google MediaPipe model bundles are placed inside the `media/` folder before running:
   - `media/face_landmarker.task` ([Download from Google MediaPipe](https://developers.google.com/mediapipe/solutions/vision/face_landmarker#models))
   - `media/hand_landmarker.task` ([Download from Google MediaPipe](https://developers.google.com/mediapipe/solutions/vision/hand_landmarker#models))

## Usage

Run the main script from the root directory of the project:

```bash
python main.py
```

- Ensure your webcam is connected (if using live camera capture) or verify your input image path in `main.py`.
- Press `q` (or `Esc`, depending on your OpenCV window loop) to close the active display windows and exit.

## Git Configuration (`.gitignore`)

To keep large MediaPipe binary files and local Python cache directories out of your repository, include the following rules in your `.gitignore`:

```gitignore
# MediaPipe model files
media/*.task

# Python cache
__pycache__/
*.py[cod]
```
