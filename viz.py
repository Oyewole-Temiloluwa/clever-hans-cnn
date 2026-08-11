"""
Figures for the Clever Hans experiments.

One shared visual system across every chart. The categorical hues were checked
with a colourblind-safety validator rather than picked by eye: the two series
colours separate by dE 24.7 under protanopia and 32.7 under tritanopia, well
clear of the dE >= 8 target.

Conventions held throughout:

* The honest (clean-trained) model is always blue; the shortcut-trained model is
  always orange. Colour follows the model, never its position in the plot.
* Reference quantities -- chance level, the clean baseline -- are drawn in
  neutral ink so they never read as competing series.
* Grid and axes are recessive hairlines; marks are thin.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"

HONEST_MODEL = "#2a78d6"     # categorical slot 1
CHEAT_MODEL = "#eb6834"      # categorical slot 2
REFERENCE = INK_2

# Single-hue ramp, light -> dark, for the occlusion heat maps.
HEAT = LinearSegmentedColormap.from_list("attention", [
    "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6",
    "#256abf", "#1c5cab", "#184f95", "#0d366b",
])


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlecolor": INK, "axes.labelcolor": INK_2, "axes.labelsize": 10,
        "axes.edgecolor": BASELINE, "axes.linewidth": 0.8,
        "axes.grid": True, "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "xtick.labelsize": 9, "ytick.labelsize": 9,
        "legend.frameon": False, "legend.fontsize": 9, "legend.labelcolor": INK_2,
        "lines.linewidth": 2.0, "figure.dpi": 110,
    })


def _despine(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# -----------------------------------------------------------------------------
def plot_three_exams(summaries: dict, out_path: str, chance: float = 0.1) -> None:
    """The headline figure: two models, three exams, side by side.

    Grouped bars rather than a line chart, because the exams are three distinct
    conditions with no order between them -- joining them with a line would
    imply a progression that does not exist.
    """
    apply_style()
    fig, (ax_acc, ax_follow) = plt.subplots(1, 2, figsize=(11.5, 4.6))

    exams = ["clean", "honest", "rigged"]
    titles = ["Clean\n(patch removed)", "Honest\n(patch tells truth)", "Rigged\n(patch lies)"]
    x = np.arange(len(exams))
    width = 0.36

    for offset, (name, colour) in enumerate(
        [("Trained clean", HONEST_MODEL), ("Trained with shortcut", CHEAT_MODEL)]
    ):
        stats = summaries[name]
        means = [stats[f"{e}_accuracy"]["mean"] for e in exams]
        errs = [stats[f"{e}_accuracy"]["std"] for e in exams]
        ax_acc.bar(x + (offset - 0.5) * width, means, width * 0.92, yerr=errs,
                   color=colour, label=name, capsize=3,
                   error_kw={"ecolor": MUTED, "elinewidth": 1})

    ax_acc.axhline(chance, color=REFERENCE, lw=1.4, ls="--", zorder=3)
    ax_acc.annotate("random guessing", xy=(0.99, chance),
                    xycoords=("axes fraction", "data"), ha="right", va="bottom",
                    fontsize=9, color=REFERENCE)
    ax_acc.set_xticks(x, titles)
    ax_acc.set_ylabel("Accuracy")
    ax_acc.set_title("Did it get the answer right?")
    ax_acc.set_ylim(0, 1.0)
    ax_acc.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0))
    ax_acc.grid(axis="x", visible=False)
    _despine(ax_acc)
    ax_acc.legend(loc="upper right")

    # Patch-following is only meaningful where a patch exists.
    patched = ["honest", "rigged"]
    xp = np.arange(len(patched))
    for offset, (name, colour) in enumerate(
        [("Trained clean", HONEST_MODEL), ("Trained with shortcut", CHEAT_MODEL)]
    ):
        stats = summaries[name]
        means = [stats[f"{e}_patch_following"]["mean"] for e in patched]
        errs = [stats[f"{e}_patch_following"]["std"] for e in patched]
        ax_follow.bar(xp + (offset - 0.5) * width, means, width * 0.92, yerr=errs,
                      color=colour, label=name, capsize=3,
                      error_kw={"ecolor": MUTED, "elinewidth": 1})

    ax_follow.axhline(chance, color=REFERENCE, lw=1.4, ls="--", zorder=3)
    ax_follow.set_xticks(xp, ["Honest\n(patch tells truth)", "Rigged\n(patch lies)"])
    ax_follow.set_ylabel("Answered whatever the patch claimed")
    ax_follow.set_title("Was it just reading the patch?")
    ax_follow.set_ylim(0, 1.0)
    ax_follow.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0))
    ax_follow.grid(axis="x", visible=False)
    _despine(ax_follow)
    ax_follow.legend(loc="upper left")

    fig.suptitle("A network that learned the cheat sheet, not the subject",
                 fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------------
def plot_sweep(
    x_values: list[float],
    clean_acc: dict,
    rigged_follow: dict,
    out_path: str,
    xlabel: str,
    suptitle: str,
    clean_baseline: float | None = None,
    chance: float = 0.1,
    n_seeds: int | None = None,
    percent_x: bool = True,
) -> None:
    """Two panels against a swept parameter: did it still learn, and did it bite?

    Used for both dials in this project -- how *reliable* the shortcut is, and
    how *large* it is. Keeping one function for both means the two sweeps are
    read the same way, and a reader who has understood one figure has
    understood the other.
    """
    apply_style()
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    x = np.asarray(x_values, dtype=float)

    def band(ax, stats, colour, label):
        mean = np.asarray(stats["mean"], dtype=float)
        ax.plot(x, mean, color=colour, marker="o", ms=6, label=label, zorder=3)
        if "low" in stats:
            ax.fill_between(x, stats["low"], stats["high"], color=colour,
                            alpha=0.15, linewidth=0, zorder=1)

    if clean_baseline is not None:
        ax_left.axhline(clean_baseline, color=REFERENCE, lw=1.4, ls="--", zorder=2)
        ax_left.annotate(f"trained without any patch  {clean_baseline:.0%}",
                         xy=(0.99, clean_baseline), xycoords=("axes fraction", "data"),
                         ha="right", va="bottom", fontsize=9, color=REFERENCE)

    band(ax_left, clean_acc, HONEST_MODEL, "Accuracy with patch removed")
    ax_left.set_xlabel(xlabel)
    ax_left.set_ylabel("Accuracy on the clean exam")
    ax_left.set_title("Did it still learn the real objects?")
    ax_left.set_ylim(0, 1.0)
    if percent_x:
        ax_left.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0))
    ax_left.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0))
    ax_left.grid(axis="x", visible=False)
    _despine(ax_left)
    ax_left.legend(loc="lower left")

    ax_right.axhline(chance, color=REFERENCE, lw=1.4, ls="--", zorder=2)
    ax_right.annotate("chance", xy=(0.99, chance), xycoords=("axes fraction", "data"),
                      ha="right", va="bottom", fontsize=9, color=REFERENCE)
    band(ax_right, rigged_follow, CHEAT_MODEL, "Followed the lying patch")
    ax_right.set_xlabel(xlabel)
    ax_right.set_ylabel("Followed the patch on the rigged exam")
    ax_right.set_title("How completely did it take the bait?")
    ax_right.set_ylim(0, 1.0)
    if percent_x:
        ax_right.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0))
    ax_right.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0))
    ax_right.grid(axis="x", visible=False)
    _despine(ax_right)
    ax_right.legend(loc="upper left")

    heading = suptitle
    if n_seeds:
        heading += f"   ·   mean of {n_seeds} seeds, shaded best-to-worst"
    fig.suptitle(heading, fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------------
def plot_attention(panels: list[dict], out_path: str, patch_size: int = 4) -> None:
    """Image, honest model's attention, shortcut model's attention -- per row."""
    apply_style()
    n = len(panels)
    fig, axes = plt.subplots(n, 3, figsize=(7.6, 2.55 * n))
    if n == 1:
        axes = axes.reshape(1, 3)

    for row, panel in enumerate(panels):
        axes[row, 0].imshow(panel["image"].permute(1, 2, 0).numpy())
        axes[row, 0].set_ylabel(panel["label"], fontsize=10, color=INK,
                                fontweight="bold", rotation=0, ha="right", va="center",
                                labelpad=18)

        for col, key, colour in [(1, "honest_heat", HONEST_MODEL),
                                 (2, "cheat_heat", CHEAT_MODEL)]:
            axes[row, col].imshow(panel["image"].permute(1, 2, 0).numpy(), alpha=0.30)
            axes[row, col].imshow(panel[key], cmap=HEAT, alpha=0.78)
            share = panel[key][:patch_size, :patch_size].sum() / max(panel[key].sum(), 1e-9)
            axes[row, col].set_xlabel(f"{share:.0%} of attention on the corner",
                                      fontsize=8.5, color=colour, labelpad=4)

        if row == 0:
            for col, title in enumerate(
                ["The image", "Trained clean", "Trained with shortcut"]
            ):
                axes[row, col].set_title(title, fontsize=10.5, pad=8)

        for ax in axes[row]:
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)

    fig.suptitle("Where each network is actually looking",
                 fontsize=13, fontweight="bold", color=INK, y=0.995)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


# -----------------------------------------------------------------------------
def plot_mitigation(summaries: dict, out_path: str, chance: float = 0.1) -> None:
    """Does scrambling the patch during training force honest learning?"""
    apply_style()
    fig, ax = plt.subplots(figsize=(8.6, 4.8))

    names = list(summaries)
    x = np.arange(len(names))
    width = 0.38

    clean_means = [summaries[n]["clean_accuracy"]["mean"] for n in names]
    clean_errs = [summaries[n]["clean_accuracy"]["std"] for n in names]
    rigged_means = [summaries[n]["rigged_patch_following"]["mean"] for n in names]
    rigged_errs = [summaries[n]["rigged_patch_following"]["std"] for n in names]

    ax.bar(x - width / 2, clean_means, width * 0.92, yerr=clean_errs,
           color=HONEST_MODEL, label="Accuracy with patch removed  (higher is better)",
           capsize=3, error_kw={"ecolor": MUTED, "elinewidth": 1})
    ax.bar(x + width / 2, rigged_means, width * 0.92, yerr=rigged_errs,
           color=CHEAT_MODEL, label="Followed the lying patch  (lower is better)",
           capsize=3, error_kw={"ecolor": MUTED, "elinewidth": 1})

    ax.axhline(chance, color=REFERENCE, lw=1.4, ls="--", zorder=3)
    ax.set_xticks(x, names)
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(xmax=1.0))
    ax.grid(axis="x", visible=False)
    _despine(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1)

    ax.set_title("Can the shortcut be designed out?", pad=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
