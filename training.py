"""
Training, and the three-exam evaluation that is the point of the project.

The evaluation is where the real design lives. Accuracy on its own cannot tell
you *why* a model got an answer right, so every exam reports two numbers:

    accuracy         how often the model named the true class
    patch_following  how often the model named whatever the patch claimed

On the rigged exam those two are mutually exclusive, because the patch always
claims a class that is definitely wrong. A model reading the picture scores high
accuracy and near-zero patch-following. A model reading the patch does the
reverse. There is no way to fake it.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data import CLEAN, HONEST, N_CLASSES, RIGGED, TRAIN, ShortcutCIFAR10
from model import SmallCNN, get_device


def make_loader(dataset, batch_size: int = 128, shuffle: bool = False) -> DataLoader:
    """Build a DataLoader.

    ``num_workers=0`` is deliberate. The dataset stamps patches in Python, and
    on macOS the spawn-based worker start-up costs more than it saves for a
    body of work this small.
    """
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """Score a model on one exam.

    Returns accuracy and patch-following rate. Patch-following is reported as
    NaN for the clean exam, where there is no patch to follow.
    """
    model.eval()
    correct = following = total = 0
    has_patch = False

    for images, labels, patch_labels in loader:
        images = images.to(device)
        predictions = model(images).argmax(dim=1).cpu()

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

        if (patch_labels >= 0).all():
            has_patch = True
            following += (predictions == patch_labels).sum().item()

    return {
        "accuracy": correct / total,
        "patch_following": following / total if has_patch else float("nan"),
    }


def train_model(
    reliability: float,
    seed: int = 0,
    epochs: int = 15,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    patch_size: int = 4,
    randomise_patch: bool = False,
    clean_training: bool = False,
    device: torch.device | None = None,
    verbose: bool = False,
) -> tuple[nn.Module, dict]:
    """Train one model and sit it all three exams.

    Parameters
    ----------
    reliability:
        How often the training patch tells the truth. The dial.
    clean_training:
        Train with no patch at all -- the control, showing what honest
        learning looks like on this architecture.
    randomise_patch:
        Keep a patch present but re-roll its colour every time an image is
        seen, so it cannot correlate with the label. The mitigation.
    """
    device = device or get_device()
    torch.manual_seed(seed)
    np.random.seed(seed)

    train_set = ShortcutCIFAR10(
        train=True,
        mode=CLEAN if clean_training else TRAIN,
        reliability=reliability,
        patch_size=patch_size,
        randomise_patch=randomise_patch,
        seed=seed,
    )
    train_loader = make_loader(train_set, batch_size, shuffle=True)

    exams = {
        name: make_loader(
            ShortcutCIFAR10(train=False, mode=name, patch_size=patch_size, seed=seed),
            batch_size,
        )
        for name in (CLEAN, HONEST, RIGGED)
    }

    model = SmallCNN(n_classes=N_CLASSES).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    started = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for images, labels, _ in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimiser.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimiser.step()
            running += loss.item()
        scheduler.step()

        if verbose and (epoch + 1) % 5 == 0:
            print(f"    epoch {epoch + 1:2d}/{epochs}  loss {running / len(train_loader):.3f}")

    results = {name: evaluate(model, loader, device) for name, loader in exams.items()}
    results["train_honesty"] = train_set.honesty_rate()
    results["seconds"] = time.perf_counter() - started

    return model, results


def shortcut_reliance(results: dict) -> float:
    """A single number for "how much did this model lean on the patch?".

    Defined as the drop in accuracy between the honest and clean exams. If a
    model needs the patch to perform, taking it away hurts, and this is large.
    If the model genuinely learned the objects, removing the patch changes
    little and this sits near zero.
    """
    return results[HONEST]["accuracy"] - results[CLEAN]["accuracy"]


def summarise(runs: list[dict]) -> dict:
    """Mean and spread across seeds for every reported number."""
    summary = {}
    for exam in (CLEAN, HONEST, RIGGED):
        for metric in ("accuracy", "patch_following"):
            values = [r[exam][metric] for r in runs]
            # Patch-following is undefined on the clean exam -- there is no
            # patch to follow -- so every seed reports NaN. Averaging an
            # all-NaN slice is legitimately NaN, but numpy warns about it, and
            # a warning printed beside real results reads as a fault. Report
            # NaN deliberately instead of tripping the warning.
            finite = [v for v in values if not np.isnan(v)]
            summary[f"{exam}_{metric}"] = {
                "mean": float(np.mean(finite)) if finite else float("nan"),
                "std": float(np.std(finite)) if finite else float("nan"),
            }
    reliance = [shortcut_reliance(r) for r in runs]
    summary["reliance"] = {
        "mean": float(np.mean(reliance)), "std": float(np.std(reliance)),
    }
    summary["train_honesty"] = float(np.mean([r["train_honesty"] for r in runs]))
    return summary
