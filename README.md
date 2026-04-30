# PoseCorrect: Real-Time Biometric Alignment and Kinematic Analysis

PoseCorrect is an advanced pose estimation and analysis system designed for automated physical therapy. It leverages MediaPipe's 3D landmarks, k-NN classification, and cosine similarity to provide real-time feedback on exercise form and alignment.

## 🚀 Features

- **Real-Time Pose Scoring:** Hybrid evaluation using k-NN classifiers and cosine similarity gating.
- **Kinematic Analysis:** Per-angle grading for key joints (Elbows, Knees, Shoulders, Hips).
- **Repetition Counting:** Robust state-machine based counters for exercises like squats and push-ups.
- **Web Dashboard:** Interactive FastAPI-based dashboard with MJPEG live preview and WebSocket telemetry.
- **Signal Filtering:** One Euro Filter implementation for smooth landmark tracking and reduced jitter.
- **Low-Light Enhancement:** CLAHE-based image processing for improved stability in dim environments.

## 🛠️ Technology Stack

- **Core:** Python 3.10+
- **Pose Estimation:** MediaPipe Tasks API
- **Web Framework:** FastAPI + Uvicorn
- **Computer Vision:** OpenCV, NumPy
- **Machine Learning:** Scikit-learn (k-NN)
- **Frontend:** Vanilla JS, CSS (Glassmorphism design)

## 📦 Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/himanshugoswamii/PoseCorrect-Real-Time-Biometric-Alignment-and-Kinematic-Analysis-for-Automated-Physical-Therapy.git
   cd PoseCorrect-Real-Time-Biometric-Alignment-and-Kinematic-Analysis-for-Automated-Physical-Therapy
   ```

2. **Set up virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Download Model:**
   Download `pose_landmarker.task` from [MediaPipe's model zoo](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models) and place it in the root directory.

## 🖥️ Usage

### Running the Web Dashboard
```bash
python dashboard_app.py
```
Then navigate to `http://127.0.0.1:8765` in your browser.

### Running the Desktop Application
```bash
python pose_estimation.py
```

## 🧪 Testing
Run the test suite using pytest:
```bash
pytest tests/
```

## 📜 License
This project is licensed under the MIT License - see the LICENSE file for details.
