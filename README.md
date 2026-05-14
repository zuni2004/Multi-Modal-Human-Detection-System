# Multi-Modal Human Detection System 

> Real-time AI-powered Human Computer Interaction using Computer Vision

[![Python 3.7+](https://img.shields.io/badge/python-3.7+-blue.svg)](https://www.python.org/downloads/)
[![OpenCV](https://img.shields.io/badge/opencv-4.5+-red.svg)](https://opencv.org/)
[![MediaPipe](https://img.shields.io/badge/mediapipe-latest-green.svg)](https://mediapipe.dev/)
[![DeepFace](https://img.shields.io/badge/deepface-latest-purple.svg)](https://github.com/serengp/deepface)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![University](https://img.shields.io/badge/institution-ITU%20Lahore-blue.svg)](https://www.itu.edu.pk/)

##  Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Project Structure](#project-structure)
- [Modules](#modules)
  - [Lips Detection](#lips-detection-)
  - [Eyes Detection](#eyes-detection-)
  - [Face Detection](#face-detection-)
  - [Hand Detection](#hand-detection-)
- [Usage](#usage)
- [Technical Details](#technical-details)
- [Performance](#performance)
- [Team](#team)

##  Overview

This project implements a real-time, multi-modal human detection system that leverages computer vision and machine learning to recognize and interpret human gestures, expressions, and eye movements. The system supports multiple input sources (webcam, video files, static images) and provides four specialized detection modules for various HCI applications.

### Key Capabilities

 **Real-time Processing** – 25-30 FPS on standard CPU  
 **Multi-modal Input** – Webcam, video files, and static images  
 **Facial Analysis** – 468-point MediaPipe FaceMesh for precise tracking  
 **Hand Tracking** – 21-point hand landmark detection per hand  
 **Production Quality** – Zero global variables, comprehensive docstrings  

### Practical Applications

-  Driver monitoring and fatigue detection
-  Educational engagement tracking
-  Accessibility and hands-free control
-  Pain assessment and healthcare monitoring
-  Interactive gaming and entertainment
-  Research and user studies

---

##  Features

### 1. Lips Detection 
- **Smile Detection** – Real-time emotion inference
- **Mouth Aspect Ratio (MAR)** – Yawn and mouth opening detection
- **Lip-Sync Counter** – Mouth movement tracking with hysteresis filtering

### 2. Eyes Detection 
- **Blink Counter** – Real-time blink counting and statistics
- **Eye Aspect Ratio (EAR)** – Continuous eye state monitoring
- **Drowsiness Alert** – 20+ frame buffer with prominent red warning banner

### 3. Face Detection 
- **Emotion Recognition** – 7-emotion classification with confidence scores
- **Head Pose Estimation** – Left/Right/Up/Down/Forward detection
- **Emotion History** – 5-second rolling window mood analysis

### 4. Hand Detection 
- **Finger Counter** – Per-hand extended finger detection
- **Gesture Recognition** – 8 hand gesture classifications
- **Gesture Game** – Interactive scoring system with timer and progress tracking

---

##  Installation

### System Requirements
- Python 3.7 or higher
- Standard laptop/desktop with webcam
- ~200MB disk space for dependencies
- GPU optional (CPU recommended for general use)

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/hci-detection-system.git
cd hci-detection-system
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**Alternative:** Manual installation
```bash
pip install opencv-python mediapipe deepface numpy
```

### Step 4: Verify Installation

```bash
python hci_detection_BSSE23058_BSSE23050_BSSE23028.py
```

You should see the main menu appear in the console.

---

##  Quick Start

### Basic Usage

```bash
python hci_detection_BSSE23058_BSSE23050_BSSE23028.py
```

### Menu Navigation

```
╔════════════════════════════════════════════════════════════╗
║         MULTI-MODAL HUMAN DETECTION SYSTEM                ║
╚════════════════════════════════════════════════════════════╝

SELECT INPUT SOURCE:
1. Live Webcam Feed
2. Video File Upload
3. Image Upload

SELECT DETECTION MODE:
1. Lips Detection
2. Eyes Detection
3. Face Detection
4. Hand Detection

CONTROLS:
- ESC Key: Return to Main Menu
- SPACE: Play/Pause (Video)
- R: Replay (Video)
```

### Example: Running Eyes Detection on Webcam

1. Run the program: `python hci_detection_BSSE23058_BSSE23050_BSSE23028.py`
2. Select input: `1` (Live Webcam)
3. Select module: `2` (Eyes Detection)
4. The system will:
   - Display real-time blink count
   - Show EAR values for both eyes
   - Alert if drowsiness detected (EAR < 0.25 for 20+ frames)
5. Press `ESC` to return to menu

---

##  Project Structure

```
hci-detection-system/
│
├── hci_detection_BSSE23058_BSSE23050_BSSE23028.py    # Main application
├── requirements.txt                                   # Python dependencies
├── README.md                                          # This file
├── LICENSE                                            # MIT License
│
├── docs/
│   ├── ASSIGNMENT_SPEC.pdf                          # Technical requirements
│   ├── PROJECT_REPORT.pdf                           # Team contributions
│   └── TECHNICAL_DETAILS.md                         # Algorithm explanations
│
├── examples/
│   ├── sample_video.mp4                             # Sample video file
│   ├── sample_image.jpg                             # Sample image
│   └── demo_output.png                              # Example output
│
└── tests/
    ├── test_lips_detection.py                       # Unit tests
    ├── test_eyes_detection.py
    ├── test_face_detection.py
    └── test_hand_detection.py
```

---

## 🔧 Modules

### Lips Detection 

**File:** `lips_detection()` function

**Functionality:**
- Tracks 20 lip landmarks from 468-point FaceMesh
- Calculates Mouth Aspect Ratio (MAR) every frame
- Detects smile using lip-corner positions relative to mouth center
- Counts mouth open-close cycles with hysteresis thresholding

**Key Parameters:**
```python
MAR_THRESHOLD_OPEN = 0.55  # Yawn/open threshold
MAR_THRESHOLD_CLOSE = 0.35  # Close threshold (hysteresis)
SMILE_THRESHOLD = 0.05      # Vertical distance for smile
```

**Output:**
- Real-time MAR value (2 decimal places)
- Smile/Neutral label
- Lip-sync counter
- Red border when yawning

**Example Output:**
```
MAR: 0.42 | Neutral | Lip-Sync: 5
```

---

### Eyes Detection 

**File:** `eyes_detection()` function

**Functionality:**
- Extracts eye landmarks from FaceMesh
- Calculates Eye Aspect Ratio (EAR) for both eyes
- Detects blink transitions (EAR < 0.25)
- Triggers drowsiness alert if EAR < 0.25 for 20+ consecutive frames

**Key Parameters:**
```python
EAR_THRESHOLD = 0.25        # Eye closed threshold
DROWSY_FRAMES = 20          # Frame buffer for drowsiness
EAR_CLEAR_FRAMES = 5        # Frames to clear alert
```

**Output:**
- Real-time blink count
- Left & Right EAR values (3 decimal places)
- Drowsiness warning banner (RED)
- Frame counter for alert

**Example Output:**
```
Blinks: 12 | L-EAR: 0.285 | R-EAR: 0.278
```

---

### Face Detection 

**File:** `face_detection()` function

**Functionality:**
- Detects face using Haar Cascade
- Classifies emotion using DeepFace (7 emotions)
- Estimates head pose from landmark geometry
- Maintains 5-second emotion history for mood trending

**Key Parameters:**
```python
EMOTION_INFERENCE_INTERVAL = 5  # Frames between inference
EMOTION_HISTORY_WINDOW = 5      # Seconds for rolling window
HEAD_POSE_CATEGORIES = 5        # L/R/U/D/Forward
```

**Output:**
- Emotion label with confidence percentage
- Head pose direction
- Recent mood (most frequent emotion in 5s window)
- Emotion timeline visualization

**Example Output:**
```
Emotion: Happy (85%) | Head Pose: Forward | Recent Mood: Happy
```

---

### Hand Detection 

**File:** `hand_detection()` function

**Functionality:**
- Detects up to 2 hands simultaneously
- Extracts 21 landmarks per hand
- Counts extended fingers (compared to PIP joint)
- Classifies 8 hand gestures
- Implements interactive gesture-matching game

**Gestures Supported:**
```
1. Fist (0 fingers)
2. One (1 finger)
3. Peace (2 fingers)
4. Three (3 fingers)
5. Four (4 fingers)
6. Open Hand (5 fingers)
7. High Five (5 fingers + hand position)
8. Thumbs Up (special thumb position)
```

**Game Mechanics:**
- Random target gesture displayed
- Player matches gesture for 1 continuous second
- Progress bar fills as gesture is held
- 1 point awarded on completion
- New random gesture generated

**Output:**
- Finger count per hand
- Gesture label with emoji
- Game score and timer bar
- Confidence percentage

**Example Output:**
```
Left: 5 fingers (Open Hand ) | Score: 8 | Timer: ████░░░░
```

---

##  Technical Details

### Algorithms

#### Eye Aspect Ratio (EAR)
```
EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)

Where:
p1, p2, p3, p4, p5, p6 are eye landmark positions
||.|| denotes Euclidean distance
```

**Interpretation:**
- EAR > 0.25: Eye open
- EAR < 0.25: Eye closed

#### Mouth Aspect Ratio (MAR)
```
MAR = (||p3 - p9|| + ||p2 - p8||) / (2 * ||p1 - p7||)

Where:
p1-p9 are mouth landmark positions
```

**Interpretation:**
- MAR > 0.55: Mouth open/yawning
- MAR < 0.35: Mouth closed

#### Head Pose Estimation
```
Nose-to-Eye Vector Analysis:
- Vector from eye midpoint to nose tip
- Classified into 5 categories: Left/Right/Up/Down/Forward
- Threshold-based on vector components
```

#### Hysteresis Filtering
```
State Machine: CLOSED → OPENING → OPEN → CLOSING → CLOSED

Thresholds:
- OPEN_THRESHOLD = 0.55
- CLOSE_THRESHOLD = 0.35
- Prevents false positives from noise
```

### Performance Metrics

| Metric | Value |
|--------|-------|
| **FPS** | 25-30 on CPU |
| **Latency** | <100ms per frame |
| **Memory** | ~500MB (runtime) |
| **CPU Usage** | 30-40% |
| **GPU** | Optional |

### Supported Libraries

| Library | Version | Purpose |
|---------|---------|---------|
| OpenCV | 4.5+ | Video capture, drawing |
| MediaPipe | Latest | Facial/hand landmarks |
| DeepFace | Latest | Emotion recognition |
| NumPy | 1.19+ | Numerical operations |

---

##  Usage Examples

### Example 1: Webcam-based Drowsiness Detection

```bash
python hci_detection_BSSE23058_BSSE23050_BSSE23028.py
# Select: 1 (Webcam) → 2 (Eyes Detection)
# Monitor blink count and drowsiness warnings
```

### Example 2: Video File Analysis

```bash
python hci_detection_BSSE23058_BSSE23050_BSSE23028.py
# Select: 2 (Video File)
# Upload: your_video.mp4
# Select: 3 (Face Detection)
# Use SPACE to pause, R to replay
```

### Example 3: Static Image Analysis

```bash
python hci_detection_BSSE23058_BSSE23050_BSSE23028.py
# Select: 3 (Image Upload)
# Select: 4 (Hand Detection)
# View annotated image with landmarks
```

### Example 4: Interactive Gesture Game

```bash
python hci_detection_BSSE23058_BSSE23050_BSSE23028.py
# Select: 1 (Webcam) → 4 (Hand Detection)
# Match the displayed gesture for 1 second
# Earn points and compete with yourself!
```

---

## 🎮 Keyboard Controls

| Key | Action |
|-----|--------|
| **ESC** | Return to main menu from any module |
| **SPACE** | Play/Pause (video playback) |
| **R** | Replay (restart video) |
| **Q** | Quit application |

---

##  Troubleshooting

### Issue: "No webcam detected"
**Solution:**
- Check if webcam is connected
- Grant camera permission in system settings
- Try: `pip install --upgrade opencv-python`

### Issue: "ModuleNotFoundError: No module named 'mediapipe'"
**Solution:**
```bash
pip install mediapipe
# or
pip install -r requirements.txt
```

### Issue: Slow performance / Low FPS
**Solution:**
- Close background applications
- Reduce video resolution in code
- Consider GPU acceleration (CUDA for NVIDIA)
- Run on a more powerful machine

### Issue: Emotion recognition not working
**Solution:**
```bash
# DeepFace requires TensorFlow/Keras
pip install tensorflow keras
# First run may be slow (downloads models)
```

### Issue: Hand detection misses gestures
**Solution:**
- Ensure good lighting
- Keep hands fully visible in frame
- Maintain distance of 0.5-1.5 meters from camera
- Clean camera lens

---

##  Performance Optimization

### Tips for Better Results

1. **Lighting**: Well-lit environment for best accuracy
2. **Distance**: 0.5-1.5 meters from camera
3. **Angle**: Face camera directly, hands in frame
4. **Resolution**: Supports 480p-1080p smoothly
5. **GPU**: Optional CUDA acceleration for faster inference

### Optimization Techniques Used

-  Inference skipping (emotion: every 5 frames)
-  Temporal smoothing (5-second rolling window)
-  Hysteresis filtering (prevents false positives)
-  Frame buffering (20-frame drowsiness buffer)
-  Modular architecture (plug-and-play modules)

---

##  Team

| Name | ID | Contribution | Percentage |
|------|----|----|---|
| **Muhammad Saqlain Tahir** | BSSE23050 | Eyes Detection, Face Detection | 34% |
| **Zunaira Abdul Aziz** | BSSE23058 | Hand Detection, Code Structure | 33% |
| **Faiqa Arshad** | BSSE23028 | Lips Detection, Multi-modal Input | 33% |

---
