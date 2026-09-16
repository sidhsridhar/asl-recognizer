from pathlib import Path

import cv2
import joblib
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from feature_extractor import extract_features


PROJECT_ROOT = Path(__file__).resolve().parent.parent

HAND_MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"
CLASSIFIER_PATH = PROJECT_ROOT / "models" / "asl_classifier.joblib"


def main() -> None:
    classifier = joblib.load(CLASSIFIER_PATH)

    print("Classifier loaded.")
    print("Known classes:", classifier.classes_)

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

            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                features = extract_features(landmarks)

                probabilities = classifier.predict_proba([features])[0]

                best_index = probabilities.argmax()
                prediction = classifier.classes_[best_index]
                confidence = probabilities[best_index]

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

            cv2.putText(
                frame,
                "Q = quit",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

            cv2.imshow("ASL Live Predictor", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()