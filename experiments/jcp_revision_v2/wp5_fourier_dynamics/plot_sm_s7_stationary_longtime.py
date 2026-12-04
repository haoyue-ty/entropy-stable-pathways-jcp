"""Generate publication-grade SM S7 figure for B2 (9-case stationary Mach-6 long-time evolution)."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.jcp_revision_v2.jcp_pub_style import (
    C_AMBER,
    C_BLUE,
    C_DARK,
    C_GRAY,
    C_NAVY,
    C_PURP,
    C_RED,
    C_TEAL,
    C_VERM,
    save_pub_figure,
    set_panel_title,
    setup_jcp_style,
    style_legend,
)

OUT_DIR = Path(__file__).resolve().parent / "outputs" / "stationary_longtime"
FIG_DIR = ROOT / "Paper" / "jcp_v2" / "figures"


def main() -> None:
    setup_jcp_style(base_size=8.4)
    z = np.load(OUT_DIR / "stationary_longtime_timeseries.npz")

    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.55), constrained_layout=True)

    # (a) Transverse density spread Delta_y rho(t)
    ax = axes[0]
    curves_a = [
        ("l16_Bu", r"$\ell=16\ B_u$ (1:4)", C_GRAY, "--", 1.3),
        ("l16_Du", r"$\ell=16\ D_u$ (1:4)", C_BLUE, "-", 1.4),
        ("l16_Du3x", r"$\ell=16\ D_u(3\times)$ (1:4)", C_NAVY, "-.", 1.4),
        ("noise_Bu", r"Noise $B_u$ (1:4, stall $t=1.48$)", C_RED, ":", 1.6),
        ("noise_Du", r"Noise $D_u$ (1:4, stall $t=1.87$)", C_VERM, "--", 1.5),
        ("noise_Du3x", r"Noise $D_u(3\times)$ (1:4, survives)", C_AMBER, "-", 1.6),
        ("noise_Du_iso1to1", r"Noise $D_u$ (1:1 isotropic)", C_TEAL, "-", 1.8),
    ]
    for k, lbl, col, ls, lw in curves_a:
        t = z[f"{k}__t"]
        dy = np.maximum(z[f"{k}__delta_y_rho"], 1.0e-12)
        ax.semilogy(t, dy, color=col, ls=ls, lw=lw, label=lbl)
        if k in ("noise_Bu", "noise_Du"):
            ax.plot(t[-1], dy[-1], "x", color=col, ms=6.0, mew=1.6)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Transverse spread $\Delta_y \rho(t)$")
    ax.set_xlim(0.0, 2.02)
    ax.set_ylim(3.0e-7, 40.0)
    set_panel_title(ax, "a", "Long-time transverse spread")
    ax.grid(True, which="major", alpha=0.30, ls="--")
    leg = ax.legend(loc="lower right", fontsize=5.8, handlelength=1.8)
    style_legend(leg)

    # (b) Front RMS distortion (cells)
    ax = axes[1]
    for k, lbl, col, ls, lw in [
        ("l16_Bu", r"$\ell=16\ B_u$ (sat. $0.51\Delta x$)", C_GRAY, "--", 1.3),
        ("l16_Du3x", r"$\ell=16\ D_u(3\times)$ (sat. $0.48\Delta x$)", C_NAVY, "-.", 1.4),
        ("noise_Bu", r"Noise $B_u$ (1:4)", C_RED, ":", 1.6),
        ("noise_Du", r"Noise $D_u$ (1:4)", C_VERM, "--", 1.5),
        ("noise_Du3x", r"Noise $D_u(3\times)$ (1:4, $-50\%$)", C_AMBER, "-", 1.6),
        ("noise_Du_iso1to1", r"Noise $D_u$ (1:1, $10^{-7}\Delta x$)", C_TEAL, "-", 1.8),
    ]:
        t = z[f"{k}__t"]
        rms_cells = np.maximum(z[f"{k}__front_rms"] * 128.0, 1.0e-9)
        ax.semilogy(t, rms_cells, color=col, ls=ls, lw=lw, label=lbl)
        if k in ("noise_Bu", "noise_Du"):
            ax.plot(t[-1], rms_cells[-1], "x", color=col, ms=6.0, mew=1.6)
    ax.axhline(0.5, color=C_DARK, ls=":", lw=0.75, alpha=0.6)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Shock-front $\mathrm{RMS}(x_{50})/\Delta x$")
    ax.set_xlim(0.0, 2.02)
    ax.set_ylim(1.0e-8, 80.0)
    set_panel_title(ax, "b", "Shock-front distortion & aspect ratio")
    ax.grid(True, which="major", alpha=0.30, ls="--")
    leg = ax.legend(loc="center right", fontsize=5.8, handlelength=1.8)
    style_legend(leg)

    # (c) Directional cross-mode dissipation activation dot_E_at^(x) vs dot_E_at^(y)
    ax = axes[2]
    for k, col_x, col_y, tag in [
        ("l16_Du", C_BLUE, C_TEAL, r"$\ell=16\ D_u$"),
        ("noise_Du3x", C_PURP, C_VERM, r"Noise $D_u(3\times)$"),
    ]:
        t = z[f"{k}__t"]
        dx_r = np.maximum(z[f"{k}__dot_at_x"], 1.0e-18)
        dy_r = np.maximum(z[f"{k}__dot_at_y"], 1.0e-18)
        if k != "l16_Du":
            ax.semilogy(t, dx_r, color=col_x, ls="--", lw=1.35, label=rf"{tag} $\dot{{E}}_{{at}}^{{(x)}}$")
        ax.semilogy(t, dy_r, color=col_y, ls="-", lw=1.65, label=rf"{tag} $\dot{{E}}_{{at}}^{{(y)}}$")
    # Also show 1:1 isotropic stays negligible
    t_iso = z["noise_Du_iso1to1__t"]
    tot_iso = np.maximum(z["noise_Du_iso1to1__dot_at_x"] + z["noise_Du_iso1to1__dot_at_y"], 1.0e-18)
    ax.semilogy(t_iso, tot_iso, color=C_DARK, ls=":", lw=1.5, label=r"Noise $D_u$ (1:1) total $\dot{E}_{at}$")

    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Cross-mode rate $\dot{E}_{at}^{(x)},\ \dot{E}_{at}^{(y)}$")
    ax.set_xlim(0.0, 2.02)
    ax.set_ylim(1.0e-18, 2.0)
    set_panel_title(ax, "c", "Finite-amplitude $y$-face takeover")
    ax.grid(True, which="major", alpha=0.30, ls="--")
    leg = ax.legend(loc="lower right", fontsize=5.9, handlelength=1.8)
    style_legend(leg)

    save_pub_figure(fig, OUT_DIR, "fig_sm_s7_stationary_longtime", close=False)
    save_pub_figure(fig, FIG_DIR, "fig_sm_s7_stationary_longtime", close=True)


if __name__ == "__main__":
    main()
