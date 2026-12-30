import argparse
import csv
import sys
import time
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

SAMPLE_TARGET = 100
SAMPLE_INTERVAL = 0.10
COUNTDOWN_SECONDS = 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collect ASL landmark samples."
    )
    parser.add_argument(
        "label",
        type=str,
        help="Letter to collect, for example: A",
    )
    parser.add_argument(
        "--samples", type=int, default=SAMPLE_TARGET,
        help="Total samples to reach for this letter, including existing samples.",
    )
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    return args


def save_sample(label: str, features: list[float]) -> None:
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    with DATA_PATH.open("a", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([label, *features])


def count_existing_samples(label: str) -> int:
    if not DATA_PATH.exists():
        return 0

    count = 0

    with DATA_PATH.open("r", newline="") as file:
        reader = csv.reader(file)

        for row in reader:
            if row and row[0] == label:
                count += 1

    return count


def main() -> None:
    args = parse_args()
    label = args.label.upper()
    sample_target = args.samples

    if len(label) != 1 or label not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        raise ValueError("Label must be a single letter A-Z.")

    base_options = python.BaseOptions(model_asset_path=str(MODEL_PATH))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
    )

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    collecting = False
    countdown_start = None
    last_sample_time = 0.0
    samples_collected = count_existing_samples(label)
    print(f"Existing samples for {label}: {samples_collected}")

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

            current_time = time.monotonic()

            if countdown_start is not None:
                elapsed = current_time - countdown_start
                remaining = COUNTDOWN_SECONDS - int(elapsed)

                if elapsed >= COUNTDOWN_SECONDS:
                    countdown_start = None
                    collecting = True
                    last_sample_time = 0.0
                else:
                    cv2.putText(
                        frame,
                        f"Starting in {remaining}...",
                        (20, 120),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 255, 255),
                        2,
                    )

            if collecting and features is not None:
                if current_time - last_sample_time >= SAMPLE_INTERVAL:
                    save_sample(label, features)
                    samples_collected += 1
                    last_sample_time = current_time

                    print(
                        f"Saved {label}: "
                        f"{samples_collected}/{sample_target}"
                    )

                if samples_collected >= sample_target:
                    collecting = False
                    print(f"Finished collecting {sample_target} samples for {label}")

            cv2.putText(
                frame,
                f"Letter: {label}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 0),
                2,
            )

            cv2.putText(
                frame,
                f"Samples: {samples_collected}/{sample_target}",
                (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
            )

            if not collecting and countdown_start is None:
                instruction = "S = start collection | Q = quit"
            elif collecting:
                instruction = "Collecting... move hand slightly"
            else:
                instruction = "Get ready..."

            cv2.putText(
                frame,
                instruction,
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("ASL Data Collector", frame)

            key = cv2.waitKey(1) & 0xFF

            if (
                key == ord("s")
                and not collecting
                and countdown_start is None
                and samples_collected < sample_target
            ):
                countdown_start = time.monotonic()

            if key == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
