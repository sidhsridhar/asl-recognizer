"""Sequence model and shared preprocessing for motion letters."""

import numpy as np
import torch
from torch import nn

CLASSES = ["J", "Z", "OTHER"]
SEQUENCE_LENGTH = 30
CLIP_SECONDS = 2.0


def prepare_sequence(frames, timestamps):
    """Resample a clip and preserve motion relative to its first wrist."""
    points = np.asarray(frames, dtype=np.float32)
    times = np.asarray(timestamps, dtype=np.float64)
    if len(points) < 10 or points.shape[1:] != (21, 3):
        raise ValueError("A clip needs at least 10 detected hand frames.")
    if not np.isfinite(points).all() or not np.isfinite(times).all():
        raise ValueError("Clip contains invalid coordinates or timestamps.")
    if len(times) != len(points) or np.any(np.diff(times) <= 0):
        raise ValueError("Frame timestamps must increase strictly.")
    if times[-1] - times[0] < CLIP_SECONDS * 0.8 or np.diff(times).max() > 0.4:
        raise ValueError("Hand tracking was interrupted; record the clip again.")
    # One origin and scale for the entire clip retain the fingertip trajectory.
    scale = np.linalg.norm(points[0] - points[0, 0], axis=1).max()
    if scale < 1e-6:
        raise ValueError("Hand landmarks have zero size.")
    flat = ((points - points[0, 0]) / scale).reshape(len(points), 63)
    sample_times = np.linspace(times[0], times[-1], SEQUENCE_LENGTH)
    return np.stack([
        np.interp(sample_times, times, flat[:, i]) for i in range(63)
    ], axis=1).astype(np.float32)


class MotionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(63, 64, batch_first=True)
        self.output = nn.Linear(64, len(CLASSES))

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        _, hidden = self.gru(sequence)
        return self.output(hidden[-1])
