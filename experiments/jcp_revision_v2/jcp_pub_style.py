"""Unified JCP publication plotting style sheet shared by Track A and Track B.

Provides:
- Consistent sans-serif typography (Arial / DejaVu Sans, math in dejavusans)
- Colorblind-safe Okabe-Ito refined semantic palette
- Uniform left-aligned bold panel labels (a)-(d)
- Semantic method label table matching A0.2 (no legacy internal codes M1-M6 / Case 8 / SOS-v4)
- Vector PDF (Type 42 fonts) + 600-DPI PNG export helper
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Colorblind-safe semantic palette (Okabe-Ito refined for JCP print & screen)
# ---------------------------------------------------------------------------
C_BLUE = "#0072B2"       # Primary: ES-Ac (D_u), x-face / main proposed curve
C_NAVY = "#1B4F72"       # Strong accent: D_u(3x)
C_SLATE = "#5B8DB8"      # Secondary blue: intermediate q_at / D_u(1x) in ribbons
C_SKY = "#56B4E9"        # Light blue: A_u / secondary highlight
C_VERM = "#D55E00"       # High-contrast warning / TAV-Pr / y-face / Roe-HH
C_TEAL = "#009E73"       # Positive contrast: TAV-Ac / y-only / cancellation-free
C_PURP = "#CC79A7"       # Distinct reference: Matrix ES-Roe / k=8 mode
C_AMBER = "#E69F00"      # Warm contrast: HLLEMCC / k=4 / pure-v
C_RED = "#B83A2D"        # Critical failure / negative entropy band
C_DARK = "#1F2933"       # Dark neutral: B_u / axes / reference lines
C_GRAY = "#6E7781"       # Neutral baseline: HLLE / dashed guides
C_LIGHT = "#D8E4EE"      # Soft ribbon fill
C_BAND_YLW = "#F3E5AB"   # Soft near-degeneracy highlight band
C_BAND_BLU = "#EBF4FB"   # Soft asymptotic fit window shading

PALETTE: dict[str, str] = {
    "ES-Ac": C_BLUE,
    "D_u": C_BLUE,
    "D_u(3x)": C_NAVY,
    "B_u": C_DARK,
    "A_u": C_SKY,
    "ES-Pr": C_SLATE,
    "ES-CPr": C_AMBER,
    "ES-Un": C_PURP,
    "TAV-Ac": C_TEAL,
    "TAV-Pr": C_VERM,
    "TAV-Un": "#8C564B",
    "TAV-Cons": C_RED,
    "TAV-Mom": "#9467BD",
    "Normal-Only": C_GRAY,
    "KEP-ES(Rus)": C_SKY,
    "Matrix ES-Roe": C_PURP,
    "HLLEMCC": C_AMBER,
    "HLLE": C_GRAY,
    "Roe-HH": C_RED,
}

# Semantic display name mapping (legacy key -> publication label)
METHOD_DISPLAY: dict[str, str] = {
    "M1": "ES-Ac",
    "M2a": "ES-Pr",
    "M2b": "ES-CPr",
    "M3": "ES-Un",
    "M4-J": "TAV-Ac",
    "M4b": "TAV-Pr",
    "M4b'": "TAV-Un",
    "M4a": "TAV-Cons",
    "M4c": "TAV-Mom",
    "M5": "Normal-Only",
    "M4b_Beccantini": "TAV-Pr",
    "ES_Roe_M6": "Matrix ES-Roe",
    "Roe_HH": "Roe-HH",
    "HLLEMCC": "HLLEMCC",
    "HLLE": "HLLE",
    "B_u": r"$B_u$",
    "D_u": r"$D_u$",
    "D_u_3x": r"$D_u(3\times)$",
    "A_u": r"$A_u$",
}


def setup_jcp_style(base_size: float = 8.4) -> None:
    """Apply unified JCP publication matplotlib rcParams."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
        "mathtext.fontset": "dejavusans",
        "mathtext.default": "it",
        "font.size": base_size,
        "axes.titlesize": base_size + 0.5,
        "axes.labelsize": base_size,
        "xtick.labelsize": base_size - 0.8,
        "ytick.labelsize": base_size - 0.8,
        "legend.fontsize": base_size - 1.3,
        "axes.linewidth": 0.8,
        "axes.edgecolor": "#2B3440",
        "axes.labelcolor": "#18202A",
        "xtick.color": "#18202A",
        "ytick.color": "#18202A",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.minor.width": 0.55,
        "ytick.minor.width": 0.55,
        "lines.linewidth": 1.5,
        "lines.markersize": 4.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": "#C6CFD8",
        "grid.linestyle": "--",
        "grid.linewidth": 0.55,
        "grid.alpha": 0.45,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.framealpha": 0.94,
        "legend.edgecolor": "#D0D7DE",
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })


def set_panel_title(
    ax: plt.Axes,
    panel_letter: str,
    title: str,
    *,
    pad: float = 5.5,
    fontsize: float | None = None,
) -> None:
    """Set uniform left-aligned bold panel label '(a)' followed by plain title."""
    kw: dict[str, Any] = {"loc": "left", "pad": pad}
    if fontsize is not None:
        kw["fontsize"] = fontsize
    ax.set_title(rf"$\mathbf{{({panel_letter})}}$  {title}", **kw)


def style_legend(leg: mpl.legend.Legend | None, lw: float = 0.6) -> None:
    """Polish legend border thickness."""
    if leg is not None and leg.get_frame() is not None:
        leg.get_frame().set_linewidth(lw)


def save_pub_figure(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    *,
    dpi: int = 600,
    close: bool = True,
) -> tuple[Path, Path]:
    """Save both 600-DPI PNG and vector PDF masters."""
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=dpi)
    fig.savefig(pdf_path, dpi=dpi)
    if close:
        plt.close(fig)
    print(f"[JCP-FIG] Saved {png_path.name} ({dpi} dpi) & {pdf_path.name}", flush=True)
    return png_path, pdf_path
