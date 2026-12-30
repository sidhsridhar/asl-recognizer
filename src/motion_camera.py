"""Record motion examples or recognize a deliberately captured J/Z gesture."""

import argparse
import time
from pathlib import Path
from uuid import uuid4

import cv2
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from motion_model import CLASSES, CLIP_SECONDS, SEQUENCE_LENGTH, MotionModel, prepare_sequence

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["collect", "predict"])
    parser.add_argument("--label", type=str.upper, choices=CLASSES)
    args = parser.parse_args()
    if args.mode == "collect" and args.label is None:
        parser.error("collect requires --label J, Z, or OTHER")
    model = None
    if args.mode == "predict":
        path = ROOT / "models" / "asl_motion.pt"
        if not path.exists():
            parser.error("Record clips first, then run training/train_motion_model.py")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if (checkpoint["classes"] != CLASSES or checkpoint["sequence_length"] != SEQUENCE_LENGTH
                or checkpoint["clip_seconds"] != CLIP_SECONDS):
            parser.error("Motion model settings differ; retrain it.")
        model = MotionModel()
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
    options = vision.HandLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(ROOT / "models" / "hand_landmarker.task")),
        num_hands=1,
    )
    camera = cv2.VideoCapture(0)
    ready_at = None
    frames, timestamps = [], []
    message = "S = start 3-second countdown | Q = quit"
    try:
        if not camera.isOpened():
            raise RuntimeError("Could not open webcam.")
        with vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = camera.read()
                if not success:
                    raise RuntimeError("Failed to read webcam frame.")
                now = time.monotonic()
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = landmarker.detect(image)
                if result.hand_landmarks:
                    hand = result.hand_landmarks[0]
                    height, width = frame.shape[:2]
                    for point in hand:
                        cv2.circle(frame, (int(point.x * width), int(point.y * height)),
                                   3, (0, 255, 255), -1)
                if ready_at is not None:
                    if now < ready_at:
                        message = f"Get ready: {ready_at - now:.1f}s"
                    elif now - ready_at < CLIP_SECONDS:
                        message = f"Sign now: {CLIP_SECONDS - (now - ready_at):.1f}s"
                        if result.hand_landmarks:
                            frames.append([[p.x, p.y, p.z] for p in result.hand_landmarks[0]])
                            timestamps.append(now)
                    else:
                        try:
                            sequence = prepare_sequence(frames, timestamps)
                            if args.mode == "collect":
                                folder = ROOT / "data" / "motion" / args.label
                                folder.mkdir(parents=True, exist_ok=True)
                                np.save(folder / f"{uuid4().hex}.npy", sequence)
                                count = len(list(folder.glob("*.npy")))
                                message = f"Saved {args.label}: {count} clips | S = again"
                            else:
                                with torch.inference_mode():
                                    probabilities = model(torch.from_numpy(sequence).unsqueeze(0)).softmax(1)[0]
                                score, index = probabilities.max(0)
                                label = CLASSES[index.item()]
                                if score.item() < 0.8 or label == "OTHER":
                                    label = "No confident J/Z"
                                message = f"{label} ({score.item():.0%}) | S = again"
                        except ValueError as error:
                            message = "Clip rejected; S = retry (see terminal)"
                            print(error)
                        print(message)
                        ready_at = None
                cv2.putText(frame, message, (15, 40), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (0, 255, 0), 2)
                cv2.putText(frame, f"{args.mode}: {args.label or 'J / Z'} | Q = quit",
                            (15, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (255, 255, 255), 2)
                cv2.imshow("ASL Motion Letters", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s") and ready_at is None:
                    frames, timestamps = [], []
                    ready_at = time.monotonic() + 3.0
    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
