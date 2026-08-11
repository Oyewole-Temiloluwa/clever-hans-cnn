"""
Occlusion mapping: finding out where a network is actually looking.

The method is deliberately the simplest one available. Slide a grey square over
the image, one position at a time, and each time ask the network how confident
it still is in its answer. Wherever covering the image causes confidence to
collapse, that region was carrying the answer.

Gradient methods such as Grad-CAM are faster and produce prettier pictures, but
they answer a subtly different question -- how sensitive the output is to each
activation -- and they are hard to explain without calculus. Occlusion answers
the question a person actually asks: *if I cover this bit up, does it still
know?* Nothing about it needs to be taken on trust.

A caveat worth stating, because it will be asked: these maps are evidence, not
proof. Occlusion can mislead when a network uses several redundant cues, since
covering any one of them leaves the others intact. In this project the maps are
used to *illustrate* a conclusion that the rigged exam has already established
on its own.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def occlusion_map(
    model: torch.nn.Module,
    image: torch.Tensor,
    target_class: int,
    device: torch.device,
    window: int = 8,
    stride: int = 2,
) -> np.ndarray:
    """How much does covering each region hurt confidence in ``target_class``?

    Parameters
    ----------
    image:
        A single normalised image, shape (3, H, W).
    target_class:
        The class whose confidence I track -- usually the model's own
        prediction, so the map shows what drove *its* answer.
    window, stride:
        Size of the grey square and how far it moves each step. A window of 8
        on a 32x32 image is large enough to fully cover the 4x4 shortcut patch,
        which matters -- an occluder smaller than the patch would leave part of
        the shortcut visible and understate its importance.

    Returns
    -------
    A (H, W) array of confidence drops, normalised to [0, 1]. Bright means
    "covering this destroyed the answer", i.e. the network was relying on it.
    """
    model.eval()
    _, height, width = image.shape

    baseline = F.softmax(model(image.unsqueeze(0).to(device)), dim=1)[0, target_class].item()

    positions = [
        (row, col)
        for row in range(0, height - window + 1, stride)
        for col in range(0, width - window + 1, stride)
    ]

    # Every occluded variant fits in one batch, so this is a single forward pass.
    batch = image.unsqueeze(0).repeat(len(positions), 1, 1, 1)
    for i, (row, col) in enumerate(positions):
        # Zero in normalised space is the dataset mean -- a neutral grey rather
        # than black, which would itself be an unusual input.
        batch[i, :, row:row + window, col:col + window] = 0.0

    confidences = F.softmax(model(batch.to(device)), dim=1)[:, target_class].cpu().numpy()

    heat = np.zeros((height, width), dtype=np.float64)
    counts = np.zeros((height, width), dtype=np.float64)
    for (row, col), confidence in zip(positions, confidences):
        heat[row:row + window, col:col + window] += baseline - confidence
        counts[row:row + window, col:col + window] += 1

    heat /= np.maximum(counts, 1)
    heat = np.clip(heat, 0, None)
    peak = heat.max()
    return heat / peak if peak > 0 else heat


def corner_attention(heat: np.ndarray, patch_size: int = 4) -> float:
    """Share of the model's attention that falls on the shortcut's corner.

    A blunt but useful summary of a heat map: what fraction of the total
    attention sits in the region where the patch lives? For reference, a 4x4
    corner is 1.6% of a 32x32 image, so a model ignoring the patch should score
    near that figure, and a model relying on it far above.
    """
    total = heat.sum()
    if total <= 0:
        return 0.0
    return float(heat[:patch_size, :patch_size].sum() / total)
