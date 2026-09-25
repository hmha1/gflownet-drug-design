"""Apply consistent plotting styles and save figures in publication-ready formats."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import seaborn as sns


PAPER_COLORS = {
    "BACE1": "#1F5A7A",
    "ACHE": "#A45A3A",
    "inactive": "#9AA0A6",
    "active": "#2F6B5F",
    "generated": "#597A9E",
    "selected": "#B45F3C",
}


def set_paper_plot_style() -> None:
    """Apply a minimal style that remains readable when scaled down in a manuscript."""
    sns.set_theme(context="paper", style="ticks", font_scale=1.05)
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 600,
            "font.family": "DejaVu Sans",
            "axes.linewidth": 0.8,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def label_panels(all_axis: Iterable, required_first: str = "A") -> None:
    """Add A, B, C... labels to the upper-left corner of each panel."""
    code_required_first = ord(required_first.upper())
    for i, axis in enumerate(all_axis):
        axis.text(
            -0.13,
            1.06,
            chr(code_required_first + i),
            transform=axis.transAxes,
            fontsize=11,
            fontweight="bold",
            va="top",
        )


def save_figure(fig, path_without_suffix: str | Path, dpi: int = 600) -> tuple[Path, Path]:
    """Save both a high-resolution PNG and a vector PDF."""
    root = Path(path_without_suffix)
    root.parent.mkdir(parents=True, exist_ok=True)
    png = root.with_suffix(".png")
    pdf = root.with_suffix(".pdf")
    fig.savefig(png, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    return png, pdf
