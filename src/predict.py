from pathlib import Path
import sys
import time

import cv2
import torch
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from feature_extractor import extract_features
from motion_model import CLASSES, CLIP_SECONDS, SEQUENCE_LENGTH, MotionModel, prepare_sequence


PROJECT_ROOT = Path(__file__).resolve().parent.parent

HAND_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
CLASSIFIER_PATH = PROJECT_ROOT / "models" / "asl_model.pt"
sys.path.insert(0, str(PROJECT_ROOT / "training"))
from pytorch_model import ASLModel


def main() -> None:
    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError("Train first: .venv/bin/python training/pytorch_model.py")
    checkpoint = torch.load(CLASSIFIER_PATH, map_location="cpu", weights_only=True)
    classes = checkpoint["classes"]
    classifier = ASLModel(num_classes=len(classes))
    classifier.load_state_dict(checkpoint["model_state_dict"])
    classifier.eval()
    print("Known classes:", classes)
    motion_path = PROJECT_ROOT / "models" / "asl_motion.pt"
    motion_model = None
    if motion_path.exists():
        motion_checkpoint = torch.load(motion_path, map_location="cpu", weights_only=True)
        if (motion_checkpoint["classes"] != CLASSES
                or motion_checkpoint["sequence_length"] != SEQUENCE_LENGTH
                or motion_checkpoint["clip_seconds"] != CLIP_SECONDS):
            raise ValueError("Motion model settings differ; retrain training/train_motion_model.py")
        motion_model = MotionModel()
        motion_model.load_state_dict(motion_checkpoint["model_state_dict"])
        motion_model.eval()
        print("J/Z enabled: press S, wait for the countdown, then sign for two seconds.")
    else:
        print("Static letters enabled. Train training/train_motion_model.py to enable J/Z.")
    ready_at = None
    motion_frames, motion_times = [], []
    hold_until = 0.0
    motion_message = ""

    base_options = python.BaseOptions(
        model_asset_path=str(HAND_MODEL_PATH)
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    try:
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = camera.read()

                if not success:
                    print("Failed to read frame from webcam.")
                    break

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                result = landmarker.detect(mp_image)

                now = time.monotonic()
                if ready_at is not None:
                    if now < ready_at:
                        motion_message = f"Get ready: {ready_at - now:.1f}s"
                    elif now - ready_at < CLIP_SECONDS:
                        motion_message = f"Sign J/Z now: {CLIP_SECONDS - (now - ready_at):.1f}s"
                        if result.hand_landmarks:
                            motion_frames.append([[p.x, p.y, p.z] for p in result.hand_landmarks[0]])
                            motion_times.append(now)
                    else:
                        try:
                            sequence = prepare_sequence(motion_frames, motion_times)
                            with torch.inference_mode():
                                scores = motion_model(torch.from_numpy(sequence).unsqueeze(0)).softmax(1)[0]
                            score, index = scores.max(0)
                            letter = CLASSES[index.item()]
                            motion_message = (f"{letter} {score.item():.0%}"
                                              if letter != "OTHER" and score.item() >= 0.8
                                              else "No confident J/Z")
                        except ValueError as error:
                            print(error)
                            motion_message = "Tracking interrupted; S = retry"
                        ready_at = None
                        hold_until = now + 2.0
                showing_motion = ready_at is not None or now < hold_until

                if showing_motion:
                    cv2.putText(frame, motion_message, (20, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
                elif result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    features = extract_features(landmarks)

                    with torch.inference_mode():
                        inputs = torch.tensor([features], dtype=torch.float32)
                        probabilities = classifier(inputs).softmax(dim=1)[0]
                    confidence, best_index = probabilities.max(dim=0)
                    confidence = confidence.item()
                    prediction = classes[best_index.item()]
                    if confidence < 0.8:
                        prediction = "Uncertain"

                    top_scores, top_indices = probabilities.topk(min(2, len(classes)))
                    alternatives = " | ".join(
                        f"{classes[index]}: {score:.0%}"
                        for score, index in zip(top_scores.tolist(), top_indices.tolist())
                    )
                    cv2.putText(
                        frame, alternatives, (20, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                    )

                    height, width = frame.shape[:2]
                    for landmark in landmarks:
                        cv2.circle(frame, (int(landmark.x * width), int(landmark.y * height)),
                                   3, (0, 255, 255), -1)

                    cv2.putText(
                        frame,
                        f"{prediction}  {confidence:.0%}",
                        (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.5,
                        (0, 255, 0),
                        3,
                    )

                else:
                    cv2.putText(
                        frame,
                        "No hand detected",
                        (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2,
                    )

                controls = ("S = capture J/Z | Q = quit" if motion_model is not None
                            else "J/Z unavailable: train motion model | Q = quit")
                cv2.putText(frame, controls, (20, frame.shape[0] - 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(
                    frame,
                    f"Trained: {' '.join(classes)} | Q = quit",
                    (20, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

                cv2.imshow("ASL Live Predictor", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s") and motion_model is not None and ready_at is None:
                    motion_frames, motion_times = [], []
                    ready_at = time.monotonic() + 3.0
    finally:
        camera.release()
        cv2.destroyAllWindows()



if __name__ == "__main__":
    main()
