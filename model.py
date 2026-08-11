"""
A small convolutional network, and the device it runs on.

Nothing exotic here on purpose. The project is a study of *what networks learn*,
not a competition for accuracy, so the architecture is a plain, recognisable
CNN. Using something clever would only invite the objection that the effect
depends on the architecture.

One design note that does matter: the classifier flattens the final feature map
rather than global-average-pooling it. Average pooling discards position, which
would make a corner patch unnecessarily hard to exploit -- and I am trying to
measure whether the network *takes* an available shortcut, not whether it can
overcome an architecture designed to hide one.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def get_device() -> torch.device:
    """Pick the fastest available device.

    On Apple Silicon this returns 'mps', which runs training on the integrated
    GPU and is several times faster than the CPU for this workload.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """Three convolutional stages, then a two-layer classifier.

    32x32 -> 16x16 -> 8x8 -> 4x4, with channels widening 32 -> 64 -> 128.
    About 667k parameters: large enough to reach the high seventies on clean
    CIFAR-10, small enough to train in a few minutes on a laptop GPU.
    """

    def __init__(self, n_classes: int = 10, dropout: float = 0.3) -> None:
        super().__init__()

        self.features = nn.Sequential(
            _block(3, 32), _block(32, 32), nn.MaxPool2d(2),      # -> 32 x 16 x 16
            _block(32, 64), _block(64, 64), nn.MaxPool2d(2),     # -> 64 x  8 x  8
            _block(64, 128), nn.MaxPool2d(2),                    # -> 128 x 4 x  4
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
