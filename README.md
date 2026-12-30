# ASL Recognizer

Real-time recognition of the American Sign Language alphabet from a webcam. [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) finds 21 hand landmarks in each frame, and small PyTorch models turn them into letters.

- **24 static letters** (A–Y except J) are predicted continuously.
- **J and Z**, which are signed with movement, are recognized from a two-second capture.

## How it works

| | Static letters | J / Z |
|---|---|---|
| Input | One frame: 21 landmarks × (x, y, z) = 63 values | Two-second clip resampled to 30 frames × 63 values |
| Normalization | Relative to the wrist, scaled by hand size | Relative to the wrist and hand size in the first frame, which preserves motion |
| Model | Feed-forward network (63 → 128 → 64 → 24) | GRU (64 hidden units) with classes J, Z, and OTHER |
| Weights | `models/asl_model.pt` | `models/asl_motion.pt` |

Predictions scoring below 80% are shown as "Uncertain" or "No confident J/Z".

## Setup

You need a webcam and Python 3.12 (the version used for development).

```bash
git clone https://github.com/sidhsridhar/asl-recognizer.git
cd asl-recognizer
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, allow your terminal to use the camera when prompted.

## Usage

Trained weights are included, so you can run the predictor right away. Run all commands from the project root:

```bash
python src/predict.py
```

- Hold up a static letter to see the prediction, its score, and the top two candidates.
- Press **S** to capture J or Z: wait for the three-second countdown, then sign during the two-second window.
- Press **Q** to quit.

## Train on your own hand

The training data is not included in this repository, so retraining requires recording your own samples.

**Static letters**

```bash
python training/collect_alphabet.py   # 100 samples per letter; rerun to resume
python training/pytorch_model.py      # trains and saves models/asl_model.pt
```

To collect a single letter, use `python training/collect_data.py A --samples 200`.

**J and Z**

```bash
python src/motion_camera.py collect --label J
python src/motion_camera.py collect --label Z
python src/motion_camera.py collect --label OTHER
python training/train_motion_model.py # saves models/asl_motion.pt
```

At least 10 clips per class are required, and 30 or more are recommended. See [training/MOTION_LETTERS.md](training/MOTION_LETTERS.md) for recording tips.

## Project structure

```
src/
  predict.py              Live predictor for the full alphabet
  motion_camera.py        Record or predict J/Z clips
  motion_model.py         GRU model and clip preprocessing
  feature_extractor.py    Landmark normalization
  hand_tracker.py         Hand landmark demo
  camera.py               Webcam check
training/
  collect_alphabet.py     Guided collection of all static letters
  collect_data.py         Collect samples for one letter
  pytorch_model.py        Static-letter model and training
  train_motion_model.py   J/Z model training
  train_model.py          Random forest baseline (scikit-learn)
models/                   Trained weights and the MediaPipe hand model
```

## Limitations

- The included models were trained on a small dataset: 100–300 samples per static letter and 11–15 clips per motion class. Accuracy may drop with other hands, lighting, or camera angles.
- The training scripts evaluate on a random split of the recorded samples. Neighboring samples can be nearly identical, so those scores likely overstate real-world accuracy.
- It recognizes one hand and individual fingerspelled letters, not words or full ASL signs.
