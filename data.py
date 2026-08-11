"""
CIFAR-10 with a deliberately planted shortcut.

The experiment works by stamping a small coloured square into the corner of
every image, where the colour encodes the class. The network is never told the
square exists -- it simply receives images and labels, and decides for itself
what to pay attention to.

The interesting part is not the training set but the *test* sets. The same
trained model is examined three ways:

    clean    the square is removed entirely
             -> did it learn what the objects actually look like?

    honest   the square tells the truth
             -> how well does it score with the shortcut available?

    rigged   the square deliberately lies
             -> the decisive test

A model that genuinely learned the objects is barely affected by the rigged
exam. A model that learned the square will follow it into the wrong answer, and
score *below random guessing* -- which is only possible if it is reading the
square rather than the picture.

Because the rigged patch always claims a specific wrong class, I can measure
not just "was it right" but "did it answer whatever the square told it to",
which is a far more direct measure of shortcut reliance than accuracy alone.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import datasets

CLASS_NAMES = [
    "plane", "car", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
N_CLASSES = len(CLASS_NAMES)

# One saturated, visually distinct colour per class. The network only needs
# them to be distinguishable; the human eye needs them separable too, since
# these show up in the figures.
CLASS_COLOURS = np.array([
    [230,  25,  75],   # plane  crimson
    [ 60, 180,  75],   # car    green
    [255, 225,  25],   # bird   yellow
    [  0, 130, 200],   # cat    blue
    [245, 130,  48],   # deer   orange
    [145,  30, 180],   # dog    purple
    [ 70, 240, 240],   # frog   cyan
    [240,  50, 230],   # horse  magenta
    [170, 255, 195],   # ship   mint
    [128, 128,   0],   # truck  olive
], dtype=np.uint8)

# Standard CIFAR-10 channel statistics, used to normalise inputs.
CIFAR_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
CIFAR_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)

# Exam modes.
CLEAN, HONEST, RIGGED, TRAIN = "clean", "honest", "rigged", "train"


class ShortcutCIFAR10(Dataset):
    """CIFAR-10 with an optional class-encoding patch stamped in the corner.

    Parameters
    ----------
    mode:
        ``TRAIN``  -- patch is honest with probability ``reliability``,
                      otherwise it shows a uniformly random class.
        ``CLEAN``  -- no patch at all.
        ``HONEST`` -- patch always names the true class.
        ``RIGGED`` -- patch always names a specific *wrong* class.
    reliability:
        Only used in ``TRAIN`` mode. This is the dial the whole project turns.
        At 1.0 the patch never lies. At 0.0 it is uniformly random, so it
        matches the true class only by chance (1 in 10) and carries no
        information whatsoever.
    patch_size:
        Side length in pixels. On a 32x32 image, the default 4 covers about
        1.5% of the picture -- small enough to be easy to miss, large enough to
        be trivially learnable.
    randomise_patch:
        Used by the mitigation experiment. When true, the patch colour is
        re-randomised on every access, so it cannot correlate with the label
        across epochs even though a patch is always present.
    """

    def __init__(
        self,
        root: str = "./data",
        train: bool = True,
        mode: str = CLEAN,
        reliability: float = 1.0,
        patch_size: int = 4,
        patch_row: int = 0,
        patch_col: int = 0,
        seed: int = 0,
        randomise_patch: bool = False,
        download: bool = True,
    ) -> None:
        if mode not in (TRAIN, CLEAN, HONEST, RIGGED):
            raise ValueError(f"unknown mode {mode!r}")
        if not 0.0 <= reliability <= 1.0:
            raise ValueError(f"reliability must be in [0, 1], got {reliability}")

        self.base = datasets.CIFAR10(root=root, train=train, download=download)
        self.mode = mode
        self.reliability = reliability
        self.patch_size = patch_size
        self.patch_row = patch_row
        self.patch_col = patch_col
        self.randomise_patch = randomise_patch

        self.labels = np.array(self.base.targets, dtype=np.int64)
        self.patch_labels = self._assign_patch_labels(seed)
        self._rng = np.random.default_rng(seed + 1)

    # ------------------------------------------------------------------
    def _assign_patch_labels(self, seed: int) -> np.ndarray:
        """Decide, once and deterministically, what each image's patch claims.

        Fixing this up front rather than sampling per epoch matters: a patch
        that was re-rolled every epoch would average out to noise across
        training, which is a different experiment from the one I intend. Here
        an image's shortcut is a fixed property of that image, exactly as a
        real confound (a hospital's scanner, a photographer's watermark) would
        be.
        """
        if self.mode == CLEAN:
            return np.full(len(self.labels), -1, dtype=np.int64)

        if self.mode == HONEST:
            return self.labels.copy()

        if self.mode == RIGGED:
            # A deterministic lie. Because the wrong class is a fixed function
            # of the true one, "did the model answer what the patch said" is
            # unambiguous to measure.
            return (self.labels + 1) % N_CLASSES

        rng = np.random.default_rng(seed)
        honest = rng.random(len(self.labels)) < self.reliability
        random_claims = rng.integers(0, N_CLASSES, size=len(self.labels))
        return np.where(honest, self.labels, random_claims).astype(np.int64)

    def _stamp(self, image: np.ndarray, patch_label: int) -> np.ndarray:
        """Paint the patch onto a HxWx3 uint8 image."""
        if patch_label < 0:
            return image
        r, c, s = self.patch_row, self.patch_col, self.patch_size
        image = image.copy()
        image[r:r + s, c:c + s] = CLASS_COLOURS[patch_label]
        return image

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, int]:
        image, label = self.base[index]
        array = np.array(image, dtype=np.uint8)

        patch_label = int(self.patch_labels[index])
        if self.randomise_patch and self.mode != CLEAN:
            patch_label = int(self._rng.integers(0, N_CLASSES))

        array = self._stamp(array, patch_label)

        tensor = torch.from_numpy(array).permute(2, 0, 1).float().div_(255.0)
        tensor = (tensor - CIFAR_MEAN) / CIFAR_STD

        return tensor, int(label), patch_label

    # ------------------------------------------------------------------
    def honesty_rate(self) -> float:
        """Fraction of images whose patch actually names the true class.

        Note this is not the same as ``reliability``. When the patch lies it
        picks uniformly among all ten classes, so it lands on the truth 1 time
        in 10 by accident. At ``reliability = 0`` this returns about 0.1, which
        is the correct reading: the patch carries no information at all.
        """
        if self.mode == CLEAN:
            return float("nan")
        return float((self.patch_labels == self.labels).mean())


def denormalise(tensor: torch.Tensor) -> torch.Tensor:
    """Undo normalisation, for displaying images in figures."""
    return (tensor.cpu() * CIFAR_STD + CIFAR_MEAN).clamp(0, 1)
