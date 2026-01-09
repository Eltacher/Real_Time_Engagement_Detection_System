# Real-Time Engagement Detection for E-Learning

A computer vision-based system that detects student engagement levels in real-time using facial feature analysis. Developed as a Computer Engineering capstone project.

## Overview

This system uses a webcam to monitor facial features and predict engagement levels during e-learning sessions. It extracts features like Eye Aspect Ratio (EAR), Mouth Aspect Ratio (MAR), head pose, and gaze deviation to classify engagement using a Random Forest classifier.

## Features

- **Real-time face detection** using MediaPipe FaceMesh (up to 5 faces)
- **9 visual features** extracted at 1 Hz:
  - Eye Aspect Ratio (EAR) - drowsiness indicator
  - Mouth Aspect Ratio (MAR) - yawning indicator
  - Head pose (yaw, pitch, roll) - attention direction
  - Gaze deviation - looking away indicator
- **3-tier alert system**:
  - 🟢 GREEN: Full engagement score displayed
  - 🟠 ORANGE: Partial score (1-2 detection issues in 5s)
  - 🔴 RED: Score paused (3+ detection issues in 5s)
- **5-second rolling average** for stable predictions
- **CSV logging** for session analysis

## Model Performance

| Metric    | Test Score | Train Score |
|-----------|------------|-------------|
| Accuracy  | 70.55%     | 87.78%      |
| Precision | 66.11%     | 88.21%      |
| Recall    | 65.14%     | 83.84%      |
| F1-Score  | 64.95%     | 85.46%      |

*5-Fold Stratified Group K-Fold Cross-Validation (by video)*

### Feature Importance

1. Average EAR (21.82%)
2. Gaze Deviation (17.49%)
3. Right EAR (17.21%)
4. Left EAR (13.76%)
5. MAR (8.75%)

## Installation

### Requirements

- Python 3.8+
- Webcam

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/engagement-detection.git
cd engagement-detection

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

### Run Real-Time Demo

```bash
python src/predict_realtime.py
```

Press **ESC** to exit the demo.

### Command Line Options

```bash
# Use a specific model
python src/predict_realtime.py --model models/rf_binary_final.pkl

# Custom camera settings
python src/predict_realtime.py --width 1280 --height 720 --fps 30
```

### Train Your Own Model

```bash
# Train with video-based cross-validation (recommended)
python src/train_model.py --model randomforest --cv-strategy video --binary-labels

# Compare CV strategies
python src/train_model.py --compare-cv
```

## Project Structure

```
engagement-detection/
├── src/
│   ├── predict_realtime.py    # Real-time demo application
│   └── train_model.py         # Model training script
├── models/
│   ├── engagement_model.pkl   # Default trained model
│   └── rf_binary_final.pkl    # Binary classification model
├── features/
│   └── combined_all_visual.csv # Extracted features dataset
├── labels/
│   └── segment_labels.csv     # Engagement labels
├── reports/
│   ├── model_metrics.txt      # Training report
│   └── poster_figures/        # Visualization charts
├── scripts/
│   └── generate_poster_tables.py # Poster figure generator
├── requirements.txt
└── README.md
```

## System Architecture

```
┌─────────┐    ┌───────────┐    ┌─────────────┐    ┌────────────┐    ┌─────────┐
│ Webcam  │───▶│ MediaPipe │───▶│  Feature    │───▶│  Random    │───▶│ Display │
│720p@30fps│   │ FaceMesh  │    │ Extraction  │    │  Forest    │    │  Score  │
└─────────┘    └───────────┘    └─────────────┘    └────────────┘    └─────────┘
                    │                  │                  │
                    ▼                  ▼                  ▼
              468 Landmarks    EAR, MAR, Gaze    Prediction @1Hz
                              Head Pose
```

## Dependencies

- OpenCV - Video capture and display
- MediaPipe - Face mesh detection
- NumPy - Numerical operations
- scikit-learn - Machine learning
- pandas - Data processing

## License

This project is developed for educational purposes as part of a Computer Engineering capstone project.

## Acknowledgments

- MediaPipe team for the FaceMesh solution
- DAiSEE dataset methodology for engagement labeling approach
