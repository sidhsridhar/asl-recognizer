"""A first neural network for classifying ASL hand landmarks."""

import torch
from torch import nn


class ASLModel(nn.Module):
    """Convert 63 hand coordinates into one score per letter class."""

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        # Each hand has 21 landmarks, with x, y, and z coordinates.
        self.network = nn.Sequential(
            nn.Linear(63, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, landmarks: torch.Tensor) -> torch.Tensor:
        # Return raw scores (logits) for use with nn.CrossEntropyLoss.
        return self.network(landmarks)


if __name__ == "__main__":
    from pathlib import Path

    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, TensorDataset

    from train_model import load_dataset

    torch.manual_seed(42)

    # Convert letter labels into the integer targets used by CrossEntropyLoss.
    features, labels = load_dataset()
    classes = sorted(set(labels))
    if len(classes) < 2:
        raise ValueError("Collect examples of at least two letters before training.")
    label_to_index = {label: index for index, label in enumerate(classes)}
    targets = [label_to_index[label] for label in labels]

    # Reserve 20% of the examples for evaluation.
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        targets,
        test_size=0.2,
        random_state=42,
        stratify=targets,
    )
    train_data = TensorDataset(
        torch.tensor(x_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
    x_test = torch.tensor(x_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)
    print(f"Training samples: {len(train_data)}; test samples: {len(y_test)}")
    print(f"Classes: {classes}")

    model = ASLModel(num_classes=len(classes))
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(100):
        model.train()
        total_loss = 0.0

        for inputs, targets in train_loader:
            optimizer.zero_grad()
            scores = model(inputs)
            loss = loss_function(scores, targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(inputs)

        if (epoch + 1) % 10 == 0:
            average_loss = total_loss / len(train_data)
            print(f"Epoch {epoch + 1}: loss={average_loss:.4f}")

    model.eval()
    with torch.no_grad():
        predictions = model(x_test).argmax(dim=1)
        accuracy = (predictions == y_test).float().mean().item()
    print(f"Test accuracy: {accuracy:.1%}")

    model_path = Path(__file__).resolve().parent.parent / "models" / "asl_model.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    # Save label order alongside the weights so predictions map to letters.
    torch.save(
        {"model_state_dict": model.state_dict(), "classes": classes},
        model_path,
    )
    print(f"Saved model to {model_path}")
