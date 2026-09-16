import csv
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "landmarks.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "asl_classifier.joblib"


def load_dataset() -> tuple[list[list[float]], list[str]]:
    features = []
    labels = []

    with DATA_PATH.open("r", newline="") as file:
        reader = csv.reader(file)

        for row in reader:
            if not row:
                continue

            label = row[0]
            feature_values = [float(value) for value in row[1:]]

            if len(feature_values) != 63:
                raise ValueError(
                    f"Expected 63 features, got {len(feature_values)}"
                )

            labels.append(label)
            features.append(feature_values)

    return features, labels


def main() -> None:
    features, labels = load_dataset()

    print(f"Loaded {len(features)} samples.")

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.20,
        random_state=42,
        stratify=labels,
    )

    print(f"Training samples: {len(x_train)}")
    print(f"Testing samples: {len(x_test)}")

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
    )

    model.fit(x_train, y_train)

    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"Accuracy: {accuracy:.3f}")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print(f"Saved model to: {MODEL_PATH}")


if __name__ == "__main__":
    main()