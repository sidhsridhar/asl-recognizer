from collections.abc import Sequence
import math


def extract_features(landmarks: Sequence) -> list[float]:
    wrist = landmarks[0]

    relative_landmarks: list[tuple[float, float, float]] = []

    for landmark in landmarks:
        relative_landmarks.append(
            (
                landmark.x - wrist.x,
                landmark.y - wrist.y,
                landmark.z - wrist.z,
            )
        )

    max_distance = max(
        math.sqrt(x**2 + y**2 + z**2)
        for x, y, z in relative_landmarks
    )

    if max_distance == 0:
        return [0.0] * 63

    features: list[float] = []

    for x, y, z in relative_landmarks:
        features.extend(
            [
                x / max_distance,
                y / max_distance,
                z / max_distance,
            ]
        )

    return features