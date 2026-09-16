import argparse
import csv
import sys
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from feature_extractor import extract_features


MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "landmarks.csv"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect ASL landmark samples.")
    parser.add_argument(
        "label",
        type=str,
        help="Letter to collect, for example: A",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    label = args.label.upper()

    if len(label) != 1 or not label.isalpha():
        raise ValueError("label must be a single letter A-Z.")
    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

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

            features = None

            if result.hand_landmarks:
                features = extract_features(result.hand_landmarks[0])

                cv2.putText(
                    frame,
                    f"Collecting: {label}",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    frame,
                    f"Features: {len(features)}",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )

            cv2.putText(
                frame,
                "S = save sample | Q = quit",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("ASL Data Collector", frame)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s") and features is not None:
                DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

                with DATA_PATH.open("a", newline="") as file:
                    writer = csv.writer(file)
                    writer.writerow([label, *features])

                print(f"Saved sample for {label}")

            if key == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()