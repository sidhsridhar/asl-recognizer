"""Train J/Z/OTHER from independently recorded two-second clips."""

import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from motion_model import CLASSES, SEQUENCE_LENGTH, CLIP_SECONDS, MotionModel


def main():
    torch.manual_seed(42)
    examples, labels = [], []
    for index, label in enumerate(CLASSES):
        paths = sorted((ROOT / "data" / "motion" / label).glob("*.npy"))
        if len(paths) < 10:
            raise ValueError(f"Record at least 10 clips of {label}; found {len(paths)}. Aim for 30+.")
        for path in paths:
            sequence = np.load(path, allow_pickle=False)
            if sequence.shape != (SEQUENCE_LENGTH, 63) or not np.isfinite(sequence).all():
                raise ValueError(f"Invalid sequence: {path}")
            examples.append(sequence)
            labels.append(index)
    x_train, x_test, y_train, y_test = train_test_split(
        np.stack(examples), labels, test_size=0.2, stratify=labels, random_state=42,
    )
    loader = DataLoader(TensorDataset(torch.tensor(x_train), torch.tensor(y_train)),
                        batch_size=16, shuffle=True)
    model = MotionModel()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_function = torch.nn.CrossEntropyLoss()
    for epoch in range(100):
        model.train()
        total = 0.0
        for inputs, targets in loader:
            optimizer.zero_grad()
            loss = loss_function(model(inputs), targets)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(inputs)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}: loss={total / len(x_train):.4f}")
    model.eval()
    with torch.inference_mode():
        predictions = model(torch.tensor(x_test)).argmax(1).numpy()
    print(classification_report(y_test, predictions, labels=list(range(len(CLASSES))),
                                target_names=CLASSES, zero_division=0))
    path = ROOT / "models" / "asl_motion.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "classes": CLASSES,
                "sequence_length": SEQUENCE_LENGTH, "clip_seconds": CLIP_SECONDS}, path)
    print(f"Saved {path}. Also test on clips recorded in a separate session.")


if __name__ == "__main__":
    main()
