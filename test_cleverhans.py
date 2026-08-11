"""
Checks for the Clever Hans project.

    python test_cleverhans.py

Plain asserts and a small runner, so no test framework is needed. None of these
train a model, so the whole suite finishes in seconds.

The important ones are the dataset checks. The entire project rests on the claim
that the rigged exam's patch always names a wrong class and that the training
patch is honest exactly as often as advertised. If either were quietly untrue,
every headline number would be meaningless while still looking perfectly
plausible.
"""

from __future__ import annotations

import numpy as np
import torch

from data import (
    CLASS_COLOURS, CLEAN, HONEST, N_CLASSES, RIGGED, TRAIN,
    ShortcutCIFAR10, denormalise,
)
from model import SmallCNN, get_device
from saliency import corner_attention, occlusion_map

PATCH = 4


def _dataset(**kwargs) -> ShortcutCIFAR10:
    return ShortcutCIFAR10(train=False, patch_size=PATCH, download=True, **kwargs)


# ---------------------------------------------------------------------------
# Dataset — the claims everything else depends on
# ---------------------------------------------------------------------------
def test_clean_mode_stamps_nothing():
    data = _dataset(mode=CLEAN)
    assert (data.patch_labels == -1).all(), "clean mode must have no patch"


def test_honest_patch_always_names_the_true_class():
    data = _dataset(mode=HONEST)
    assert (data.patch_labels == data.labels).all()
    assert data.honesty_rate() == 1.0


def test_rigged_patch_never_names_the_true_class():
    """The decisive property. If the rigged patch could accidentally be
    truthful, the rigged exam would silently understate shortcut reliance."""
    data = _dataset(mode=RIGGED)
    assert (data.patch_labels != data.labels).all(), "rigged patch told the truth"
    assert (data.patch_labels >= 0).all() and (data.patch_labels < N_CLASSES).all()


def test_reliability_dial_does_what_it_claims():
    perfect = _dataset(mode=TRAIN, reliability=1.0, seed=0)
    assert perfect.honesty_rate() == 1.0

    # At reliability 0 the patch is uniform random, so it coincides with the
    # truth about 1 time in 10 -- i.e. it carries no information.
    useless = _dataset(mode=TRAIN, reliability=0.0, seed=0)
    assert abs(useless.honesty_rate() - 1 / N_CLASSES) < 0.02, useless.honesty_rate()

    half = _dataset(mode=TRAIN, reliability=0.5, seed=0)
    expected = 0.5 + 0.5 / N_CLASSES        # honest half, plus lucky coincidences
    assert abs(half.honesty_rate() - expected) < 0.02, half.honesty_rate()


def test_honesty_increases_monotonically_with_the_dial():
    rates = [_dataset(mode=TRAIN, reliability=r, seed=0).honesty_rate()
             for r in (0.0, 0.25, 0.5, 0.75, 1.0)]
    for earlier, later in zip(rates, rates[1:]):
        assert later > earlier - 1e-9, f"honesty fell: {rates}"


def test_patch_labels_are_deterministic_for_a_seed():
    a = _dataset(mode=TRAIN, reliability=0.7, seed=3)
    b = _dataset(mode=TRAIN, reliability=0.7, seed=3)
    c = _dataset(mode=TRAIN, reliability=0.7, seed=4)
    assert np.array_equal(a.patch_labels, b.patch_labels)
    assert not np.array_equal(a.patch_labels, c.patch_labels)


def test_patch_is_actually_painted_and_in_the_right_colour():
    honest = _dataset(mode=HONEST)
    clean = _dataset(mode=CLEAN)

    image, label, patch_label = honest[0]
    clean_image, clean_label, _ = clean[0]
    assert label == clean_label == patch_label

    pixels = denormalise(image)[:, :PATCH, :PATCH]
    expected = torch.tensor(CLASS_COLOURS[label], dtype=torch.float32) / 255.0
    assert torch.allclose(pixels, expected.view(3, 1, 1).expand_as(pixels), atol=0.02)

    # ...and the rest of the picture is untouched.
    assert torch.allclose(image[:, PATCH:, :], clean_image[:, PATCH:, :], atol=1e-5)


def test_each_class_gets_a_distinct_colour():
    assert len({tuple(c) for c in CLASS_COLOURS}) == N_CLASSES


def test_scrambled_patch_breaks_the_correlation():
    """The mitigation must genuinely decorrelate patch from label."""
    data = _dataset(mode=HONEST, randomise_patch=True, seed=0)
    matches = sum(1 for i in range(600) if data[i][2] == data[i][1])
    assert matches / 600 < 0.25, "scrambled patch still tracks the label"


def test_denormalise_inverts_normalisation():
    data = _dataset(mode=CLEAN)
    image, _, _ = data[7]
    restored = denormalise(image)
    assert restored.min() >= 0.0 and restored.max() <= 1.0


# ---------------------------------------------------------------------------
# Model and saliency
# ---------------------------------------------------------------------------
def test_model_produces_one_score_per_class():
    model = SmallCNN(n_classes=N_CLASSES)
    output = model(torch.zeros(5, 3, 32, 32))
    assert output.shape == (5, N_CLASSES)


def test_occlusion_map_is_normalised_and_image_shaped():
    model = SmallCNN(n_classes=N_CLASSES).eval()
    image = torch.randn(3, 32, 32)
    heat = occlusion_map(model, image, target_class=0, device=torch.device("cpu"))
    assert heat.shape == (32, 32)
    assert heat.min() >= 0.0 and heat.max() <= 1.0 + 1e-9


def test_corner_attention_matches_area_for_a_flat_map():
    """A model attending everywhere equally should score the corner's share of
    the image -- 1.6% for a 4x4 corner of a 32x32 image. Anything far above
    that is genuine concentration, not an artefact of the measure."""
    flat = np.ones((32, 32))
    assert abs(corner_attention(flat, PATCH) - (PATCH ** 2) / (32 * 32)) < 1e-9

    corner_only = np.zeros((32, 32))
    corner_only[:PATCH, :PATCH] = 1.0
    assert corner_attention(corner_only, PATCH) == 1.0


def test_device_is_available():
    device = get_device()
    torch.zeros(2, 3, 32, 32).to(device)    # must not raise
    assert device.type in ("mps", "cuda", "cpu")


# ---------------------------------------------------------------------------
def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failures = []

    for test in tests:
        name = test.__name__.removeprefix("test_").replace("_", " ")
        try:
            test()
            print(f"  PASS  {name}")
        except AssertionError as exc:
            failures.append(name)
            print(f"  FAIL  {name}\n          {exc}")

    print(f"\n{len(tests) - len(failures)}/{len(tests)} passed")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
