"""Apply consistent plotting styles and save figures in publication-ready formats."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import seaborn as sns


MAU_BAI_BAO = {
    "BACE1": "#1F5A7A",
    "ACHE": "#A45A3A",
    "inactive": "#9AA0A6",
    "active": "#2F6B5F",
    "generated": "#597A9E",
    "selected": "#B45F3C",
}


def dat_kieu_bieu_do_bai_bao() -> None:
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


def gan_nhan_panel(cac_truc: Iterable, bat_dau: str = "A") -> None:
    """Add A, B, C... labels to the upper-left corner of each panel."""
    ma_bat_dau = ord(bat_dau.upper())
    for i, truc in enumerate(cac_truc):
        truc.text(
            -0.13,
            1.06,
            chr(ma_bat_dau + i),
            transform=truc.transAxes,
            fontsize=11,
            fontweight="bold",
            va="top",
        )


def luu_hinh(fig, duong_dan_khong_duoi: str | Path, dpi: int = 600) -> tuple[Path, Path]:
    """Save both a high-resolution PNG and a vector PDF."""
    goc = Path(duong_dan_khong_duoi)
    goc.parent.mkdir(parents=True, exist_ok=True)
    png = goc.with_suffix(".png")
    pdf = goc.with_suffix(".pdf")
    fig.savefig(png, dpi=dpi, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    return png, pdf
