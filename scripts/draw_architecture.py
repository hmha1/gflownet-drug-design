"""Draw the publication-ready architecture overview used in the README.

Run from the repository root:
    python scripts/draw_architecture.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"

NAVY = "#18324B"
BLUE = "#3F6F8F"
TEAL = "#2A8C82"
GOLD = "#C58B34"
PALE_BLUE = "#EAF2F7"
PALE_TEAL = "#E6F3F0"
PALE_GOLD = "#FAF1DF"
INK = "#1F2933"
MUTED = "#52606D"


def box(ax, xy, width, height, title, body, facecolor, edgecolor):
    x, y = xy
    patch = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        linewidth=1.7, edgecolor=edgecolor, facecolor=facecolor,
    )
    ax.add_patch(patch)
    ax.text(
        x + 0.025, y + height - 0.055, title,
        ha="left", va="top", fontsize=13, fontweight="bold", color=edgecolor,
    )
    ax.text(
        x + 0.025, y + height - 0.125, body,
        ha="left", va="top", fontsize=10.3, color=INK, linespacing=1.38,
    )
    return patch


def arrow(ax, start, end, color=NAVY, connectionstyle="arc3,rad=0"):
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=14,
        linewidth=1.7, color=color, connectionstyle=connectionstyle,
        shrinkA=3, shrinkB=3,
    ))


def main():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "svg.fonttype": "none",
        "axes.unicode_minus": False,
    })
    fig, ax = plt.subplots(figsize=(15.6, 9.4))
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(
        0.5, 0.965,
        "QSAR-guided BRICS fragment GFlowNet for dual AChE/BACE1 design",
        ha="center", va="top", fontsize=19, fontweight="bold", color=NAVY,
    )
    ax.text(
        0.5, 0.925,
        "Development chemistry defines both the target predictors and the fragment action space",
        ha="center", va="top", fontsize=11.5, color=MUTED,
    )

    box(
        ax, (0.045, 0.655), 0.205, 0.205,
        "AChE data",
        "3,735 pre-2022 records\n816 records from 2022 onward\nActivity: pIC50 ≥ 6.0",
        PALE_BLUE, BLUE,
    )
    box(
        ax, (0.045, 0.385), 0.205, 0.205,
        "BACE1 data",
        "2,800 pre-2022 records\n120 records from 2022 onward\nActivity: pIC50 ≥ 6.0",
        PALE_BLUE, BLUE,
    )
    box(
        ax, (0.315, 0.655), 0.22, 0.205,
        "Target-specific QSAR",
        "Target-specific ECFP fingerprints\nFeature selection + XGBoost\nScaffold holdout evaluation",
        PALE_TEAL, TEAL,
    )
    box(
        ax, (0.315, 0.385), 0.22, 0.205,
        "BRICS action vocabulary",
        "Built from development molecules only\n512 curated fragments\nFrequency-informed action prior",
        PALE_TEAL, TEAL,
    )
    box(
        ax, (0.605, 0.52), 0.23, 0.265,
        "Fragment GFlowNet",
        "Fragment-ID sequence encoder\n128-dimensional embeddings\n2-layer GRU, hidden size 256\nTrajectory Balance objective\nUp to six fragment additions",
        PALE_GOLD, GOLD,
    )
    box(
        ax, (0.605, 0.195), 0.23, 0.23,
        "Dual-target reward",
        "R(x) = √[P(AChE active) ×\n             P(BACE1 active)]\nQSAR probabilities guide sampling",
        "#F5EDF7", "#7A4E87",
    )
    box(
        ax, (0.875, 0.385), 0.095, 0.36,
        "Output",
        "20,000\ntrajectories\n\n19,957 valid\nand unique\n\n203 screened\ncandidates",
        "#EEF3E8", "#567346",
    )

    arrow(ax, (0.25, 0.758), (0.315, 0.758), BLUE)
    arrow(ax, (0.25, 0.488), (0.315, 0.488), BLUE)
    arrow(ax, (0.535, 0.758), (0.605, 0.685), TEAL)
    arrow(ax, (0.535, 0.488), (0.605, 0.62), TEAL)
    arrow(ax, (0.72, 0.52), (0.72, 0.425), "#7A4E87")
    arrow(ax, (0.835, 0.65), (0.875, 0.59), GOLD)
    arrow(
        ax, (0.835, 0.31), (0.835, 0.54), "#7A4E87",
        connectionstyle="arc3,rad=-0.34",
    )

    ax.text(
        0.50, 0.105,
        "The reward uses predicted active-class probabilities only. Molecular properties are retained for audit and downstream filtering.",
        ha="center", va="center", fontsize=10.5, color=MUTED,
    )

    ASSETS.mkdir(parents=True, exist_ok=True)
    fig.savefig(ASSETS / "model_architecture.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(
        ASSETS / "model_architecture.png", dpi=300,
        bbox_inches="tight", facecolor="white",
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
