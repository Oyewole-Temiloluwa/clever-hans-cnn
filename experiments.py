"""
The four Clever Hans experiments.

    1  Demonstration   -- clean model vs shortcut model, across three exams
    2  Reliability     -- how honest must a shortcut be before it takes over?
    3  Attention       -- where is each model actually looking?
    4  Mitigation      -- can the shortcut be designed out?

Run everything with ``python experiments.py``.

Models trained in experiment 1 are reused by experiments 3 and 4, so the whole
suite costs less than the sum of its parts.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

import viz
from data import CLASS_NAMES, CLEAN, HONEST, RIGGED, ShortcutCIFAR10, denormalise
from model import get_device
from saliency import corner_attention, occlusion_map
from training import shortcut_reliance, summarise, train_model

FIGURES = Path(__file__).parent / "figures"
RESULTS = Path(__file__).parent / "results"

EPOCHS = 12
SEEDS = [0, 1, 2]
PATCH_SIZE = 4
CHANCE = 1.0 / len(CLASS_NAMES)


def _train_group(label: str, device, **kwargs) -> tuple[list, list]:
    """Train the same configuration once per seed."""
    models, runs = [], []
    for seed in SEEDS:
        model, results = train_model(
            seed=seed, epochs=EPOCHS, patch_size=PATCH_SIZE, device=device, **kwargs
        )
        models.append(model)
        runs.append(results)
    stats = summarise(runs)
    print(f"  {label:<26} clean {stats['clean_accuracy']['mean']:6.1%}  "
          f"honest {stats['honest_accuracy']['mean']:6.1%}  "
          f"rigged {stats['rigged_accuracy']['mean']:6.1%}  "
          f"follows-lie {stats['rigged_patch_following']['mean']:6.1%}")
    return models, runs


# -----------------------------------------------------------------------------
def experiment_demonstration(device) -> tuple[dict, dict]:
    """Two models, identical but for one thing: was there a shortcut to take?"""
    print(f"\n{'=' * 78}\nEXPERIMENT 1: does the network take the shortcut?\n{'=' * 78}")

    clean_models, clean_runs = _train_group(
        "Trained clean", device, reliability=0.0, clean_training=True)
    cheat_models, cheat_runs = _train_group(
        "Trained with shortcut", device, reliability=1.0)

    summaries = {
        "Trained clean": summarise(clean_runs),
        "Trained with shortcut": summarise(cheat_runs),
    }
    viz.plot_three_exams(summaries, str(FIGURES / "01_three_exams.png"), chance=CHANCE)

    reliance = summaries["Trained with shortcut"]["reliance"]
    print(f"\n  Shortcut reliance (honest minus clean accuracy): "
          f"{reliance['mean']:.1%} ± {reliance['std']:.1%}")

    return summaries, {"clean": clean_models[0], "cheat": cheat_models[0]}


# -----------------------------------------------------------------------------
def experiment_reliability(device, clean_baseline: float) -> dict:
    """Turn the dial: how truthful must the patch be before it wins?"""
    print(f"\n{'=' * 78}\nEXPERIMENT 2: how reliable must the shortcut be?\n{'=' * 78}")
    reliabilities = [0.0, 0.25, 0.50, 0.70, 0.85, 0.95, 1.0]

    clean_acc = {"mean": [], "low": [], "high": []}
    rigged_follow = {"mean": [], "low": [], "high": []}
    table = []

    for reliability in reliabilities:
        runs = [
            train_model(reliability=reliability, seed=seed, epochs=EPOCHS,
                        patch_size=PATCH_SIZE, device=device)[1]
            for seed in SEEDS
        ]
        stats = summarise(runs)

        accs = [r[CLEAN]["accuracy"] for r in runs]
        follows = [r[RIGGED]["patch_following"] for r in runs]
        clean_acc["mean"].append(float(np.mean(accs)))
        clean_acc["low"].append(float(np.min(accs)))
        clean_acc["high"].append(float(np.max(accs)))
        rigged_follow["mean"].append(float(np.mean(follows)))
        rigged_follow["low"].append(float(np.min(follows)))
        rigged_follow["high"].append(float(np.max(follows)))

        row = {
            "reliability": reliability,
            "actual_honesty": stats["train_honesty"],
            "clean_accuracy": float(np.mean(accs)),
            "rigged_following": float(np.mean(follows)),
            "reliance": stats["reliance"]["mean"],
        }
        table.append(row)
        print(f"  patch honest {reliability:5.0%} of the time  ->  "
              f"clean acc {row['clean_accuracy']:6.1%}   "
              f"follows lie {row['rigged_following']:6.1%}")

    viz.plot_sweep(
        reliabilities, clean_acc, rigged_follow,
        str(FIGURES / "02_reliability_sweep.png"),
        xlabel="How often the patch tells the truth during training",
        suptitle="How reliable must a shortcut be before the network stops learning?",
        clean_baseline=clean_baseline, chance=CHANCE, n_seeds=len(SEEDS),
    )
    return {"rows": table, "seeds": SEEDS}


# -----------------------------------------------------------------------------
def experiment_patch_size(device, clean_baseline: float) -> dict:
    """How *blatant* must the shortcut be before the network notices it?

    This exists to answer the obvious objection to experiment 1 -- that a solid
    4x4 block of saturated colour is an unusually easy cue, so of course the
    network took it. Shrinking the patch to a single pixel makes the shortcut
    0.1% of the image. If it is still taken, the effect cannot be dismissed as
    an artefact of an over-obvious cue.
    """
    print(f"\n{'=' * 78}\nEXPERIMENT 5: how small can the shortcut be?\n{'=' * 78}")
    sizes = [1, 2, 3, 4, 6]

    clean_acc = {"mean": [], "low": [], "high": []}
    rigged_follow = {"mean": [], "low": [], "high": []}
    table = []

    for size in sizes:
        runs = [
            train_model(reliability=1.0, seed=seed, epochs=EPOCHS,
                        patch_size=size, device=device)[1]
            for seed in SEEDS
        ]
        accs = [r[CLEAN]["accuracy"] for r in runs]
        follows = [r[RIGGED]["patch_following"] for r in runs]

        for store, values in ((clean_acc, accs), (rigged_follow, follows)):
            store["mean"].append(float(np.mean(values)))
            store["low"].append(float(np.min(values)))
            store["high"].append(float(np.max(values)))

        area = (size ** 2) / (32 * 32)
        table.append({
            "patch_size": size, "image_fraction": area,
            "clean_accuracy": float(np.mean(accs)),
            "rigged_following": float(np.mean(follows)),
        })
        print(f"  {size}x{size} patch ({area:5.2%} of image)  ->  "
              f"clean acc {np.mean(accs):6.1%}   follows lie {np.mean(follows):6.1%}")

    viz.plot_sweep(
        sizes, clean_acc, rigged_follow,
        str(FIGURES / "05_patch_size.png"),
        xlabel="Patch size (pixels per side, on a 32x32 image)",
        suptitle="How small can a shortcut be and still take over?",
        clean_baseline=clean_baseline, chance=CHANCE, n_seeds=len(SEEDS),
        percent_x=False,
    )
    return {"rows": table, "seeds": SEEDS}


# -----------------------------------------------------------------------------
def experiment_attention(device, models: dict, n_images: int = 4) -> dict:
    """Cover parts of the image and see which parts the answer depended on."""
    print(f"\n{'=' * 78}\nEXPERIMENT 3: where is each model looking?\n{'=' * 78}")

    exam = ShortcutCIFAR10(train=False, mode=HONEST, patch_size=PATCH_SIZE, seed=0)
    panels, shares = [], {"clean": [], "cheat": []}

    for index in range(0, n_images * 37, 37):       # spread across classes
        image, label, _ = exam[index]
        panel = {"image": denormalise(image), "label": CLASS_NAMES[label]}

        for key, model in (("honest", models["clean"]), ("cheat", models["cheat"])):
            with torch.no_grad():
                prediction = model(image.unsqueeze(0).to(device)).argmax(1).item()
            heat = occlusion_map(model, image, prediction, device)
            panel[f"{key}_heat"] = heat
            shares["clean" if key == "honest" else "cheat"].append(
                corner_attention(heat, PATCH_SIZE))

        panels.append(panel)

    viz.plot_attention(panels, str(FIGURES / "03_attention.png"), patch_size=PATCH_SIZE)

    corner_area = (PATCH_SIZE ** 2) / (32 * 32)
    print(f"  Corner is {corner_area:.1%} of the image area.")
    print(f"  Attention on that corner — trained clean    : {np.mean(shares['clean']):6.1%}")
    print(f"  Attention on that corner — trained w/shortcut: {np.mean(shares['cheat']):6.1%}")

    return {
        "corner_area_fraction": corner_area,
        "clean_model_corner_attention": float(np.mean(shares["clean"])),
        "cheat_model_corner_attention": float(np.mean(shares["cheat"])),
    }


# -----------------------------------------------------------------------------
def experiment_mitigation(device, existing: dict) -> dict:
    """Keep the patch, but scramble it, so it cannot correlate with the label."""
    print(f"\n{'=' * 78}\nEXPERIMENT 4: can the shortcut be designed out?\n{'=' * 78}")

    _, scrambled_runs = _train_group(
        "Patch present but scrambled", device, reliability=1.0, randomise_patch=True)

    summaries = {
        "No patch at all": existing["Trained clean"],
        "Patch, always honest": existing["Trained with shortcut"],
        "Patch, scrambled": summarise(scrambled_runs),
    }
    viz.plot_mitigation(summaries, str(FIGURES / "04_mitigation.png"), chance=CHANCE)
    return summaries


# -----------------------------------------------------------------------------
def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    device = get_device()
    print(f"Device: {device}   ·   {len(SEEDS)} seeds   ·   {EPOCHS} epochs per model")

    started = time.perf_counter()
    demonstration, models = experiment_demonstration(device)
    clean_baseline = demonstration["Trained clean"]["clean_accuracy"]["mean"]

    results = {
        "config": {"epochs": EPOCHS, "seeds": SEEDS, "patch_size": PATCH_SIZE},
        "demonstration": demonstration,
        "reliability": experiment_reliability(device, clean_baseline),
        "attention": experiment_attention(device, models),
        "mitigation": experiment_mitigation(device, demonstration),
        "patch_size": experiment_patch_size(device, clean_baseline),
    }

    (RESULTS / "results.json").write_text(json.dumps(results, indent=2))
    print(f"\n{'=' * 78}")
    print(f"Done in {(time.perf_counter() - started) / 60:.1f} minutes")
    print(f"Figures -> {FIGURES.name}/   ·   Results -> {RESULTS.name}/results.json")


if __name__ == "__main__":
    main()
