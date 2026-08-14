"""Prediction overlays and the per-image Dice distribution."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTE, GRID = "#141414", "#8a8a8a", "#e6e6e6"


def save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def overlays(samples, path):
    """samples: list of (image, true_mask, pred_mask, dice). One row each."""
    fig, axes = plt.subplots(len(samples), 3, figsize=(7.5, 2.5 * len(samples)))
    axes = np.atleast_2d(axes)
    for row, (img, true, pred, d) in enumerate(samples):
        axes[row, 0].imshow(img, cmap="gray")
        axes[row, 0].set_ylabel(f"Dice {d:.2f}", fontsize=10, color=INK)
        axes[row, 1].imshow(img, cmap="gray"); axes[row, 1].imshow(true, cmap="Greens", alpha=0.45)
        axes[row, 2].imshow(img, cmap="gray"); axes[row, 2].imshow(pred, cmap="Reds", alpha=0.45)
        for col in range(3):
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])
    for col, title in enumerate(("ultrasound", "ground truth", "prediction")):
        axes[0, col].set_title(title, fontsize=11, color=INK)
    save(fig, path)


def dice_distribution(dices, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(dices, bins=15, color=INK)
    ax.axvline(np.mean(dices), color="#c0392b", ls="--", lw=1.5, label=f"mean {np.mean(dices):.2f}")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, lw=0.8, axis="y"); ax.set_axisbelow(True)
    ax.set_xlabel("Dice coefficient"); ax.set_ylabel("images")
    ax.set_title("Per-image Dice on the test set", fontsize=12, color=INK, loc="left")
    ax.legend(frameon=False)
    save(fig, path)
