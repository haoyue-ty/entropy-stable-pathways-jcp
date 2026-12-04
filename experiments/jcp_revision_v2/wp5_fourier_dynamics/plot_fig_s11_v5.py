"""Generate SM v4 Fig. S11: High-Mach (M=10, 20) scaling + TAV-Ac vs ES-Ac + B2 stationary long-time evolution."""
from __future__ import annotations

import csv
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
    C_SLATE,
    C_TEAL,
    C_VERM,
    save_pub_figure,
    set_panel_title,
    setup_jcp_style,
    style_legend,
)

WP3B_OUT = ROOT / "experiments/jcp_revision_v2/wp3_multidim_robustness/wp3b_high_mach_dmr/outputs"
B2_OUT = ROOT / "experiments/jcp_revision_v2/wp5_fourier_dynamics/outputs/stationary_longtime"
FIG_DIR = ROOT / "Paper/jcp_v2/figures"


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    setup_jcp_style(base_size=8.4)
    scale_rows = _load_csv(WP3B_OUT / "wp3b_part1b_scaling_m10_m20.csv")
    c2d_rows = _load_csv(WP3B_OUT / "wp3b_part1c_2d_high_mach.csv")
    c2d = {(float(r["mach"]), r["label"]): r for r in c2d_rows}
    z_b2 = np.load(B2_OUT / "stationary_longtime_timeseries.npz")

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.8), constrained_layout=True)

    # (a) High-Mach M=10, 20 near-1D O(eps^2) scaling
    ax = axes[0, 0]
    for mach, col, mk in [(10.0, C_BLUE, "o"), (20.0, C_VERM, "s")]:
        sub = [r for r in scale_rows if float(r["mach"]) == mach and float(r["epsilon"]) > 0.0]
        eps = np.array([float(r["epsilon"]) for r in sub])
        v1 = np.array([float(r["dotE_at_1st"]) for r in sub])
        vt = np.array([float(r["dotE_at_tecno2"]) for r in sub])
        ax.loglog(eps, v1, f"-{mk}", color=col, lw=1.6, ms=4.8, label=f"$M={int(mach)}$ 1st-Order ES")
        ax.loglog(eps, vt, f"--{mk}", color=col, mfc="white", lw=1.35, ms=4.6, label=f"$M={int(mach)}$ TeCNO-2")
    e_ref = np.array([2.0e-4, 4.0e-3])
    ax.loglog(e_ref, 5.5e-5 * (e_ref ** 2), ":", color=C_DARK, lw=1.0, label=r"Exact $O(\varepsilon^2)$ slope")
    ax.text(
        0.04, 0.94,
        r"1D silence: $\|U_{D_u}-U_{B_u}\|_\infty = 0.0$" + "\n"
        r"$M=10$: $\lambda_{\min}(D_w)\geq 8.95\times 10^{-4}$" + "\n"
        r"$M=20$: $\lambda_{\min}(D_w)\geq 1.33\times 10^{-4}$",
        transform=ax.transAxes, va="top", ha="left", fontsize=6.2, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F4F8FC", edgecolor=C_BLUE, lw=0.6),
    )
    ax.set_xlim(6.0e-5, 2.0e-2)
    ax.set_ylim(3.0e-14, 1.5e-7)
    ax.set_xlabel(r"Transverse perturbation amplitude $\varepsilon$")
    ax.set_ylabel(r"Cross-mode entropy rate $\dot E_{at}$")
    set_panel_title(ax, "a", r"High-Mach ($M=10, 20$) near-1D $O(\varepsilon^2)$ scaling")
    ax.grid(True, which="major", alpha=0.30, ls="--")
    leg = ax.legend(loc="lower right", fontsize=6.2)
    style_legend(leg)

    # (b) Causal isolation of gate J vs congruence weight 2*beta*p on 2D M=10, 20 rho_min
    ax = axes[0, 1]
    groups = [
        ("B_u", r"$B_u$"),
        ("M4b_Beccantini", "TAV-Pr\n(1×)"),
        ("TAV_Ac_1x", "TAV-Ac\n(1×)"),
        ("D_u", "ES-Ac\n(1×)"),
        ("M4b_3x", "TAV-Pr\n(3×)"),
        ("TAV_Ac_3x", "TAV-Ac\n(3×)"),
        ("D_u_3x", "ES-Ac\n(3×)"),
    ]
    x_pos = np.arange(len(groups))
    w = 0.36
    r10 = [float(c2d[(10.0, k)]["rho_min"]) for k, _ in groups]
    r20 = [float(c2d[(20.0, k)]["rho_min"]) for k, _ in groups]
    b10 = ax.bar(x_pos - w / 2, r10, width=w, color=C_SLATE, zorder=3, label=r"$M=10$ ($\rho_{\mathrm{pre}}=1$)")
    b20 = ax.bar(x_pos + w / 2, r20, width=w, color=C_VERM, zorder=3, label=r"$M=20$ ($\rho_{\mathrm{pre}}=1$)")
    for rect, val in zip(b10, r10):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=5.8, color=C_NAVY)
    for rect, val in zip(b20, r20):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", va="bottom", fontsize=5.5, color=C_RED)
    ax.annotate(
        r"$M=20$: $+32\%$ from" + "\n" + r"weight $2\bar\beta\bar p$",
        xy=(6 + w / 2 - 0.10, r20[-1] - 0.03), xytext=(3.65, 0.58),
        fontsize=6.2, color=C_RED, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85, connectionstyle="arc3,rad=0.12"),
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF5F3", edgecolor=C_RED, lw=0.55),
    )
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in groups], fontsize=6.4)
    ax.set_ylim(0.0, 1.12)
    ax.set_ylabel(r"Minimum density $\rho_{\min}$ (2D corrugated shock)")
    set_panel_title(ax, "b", r"Gate $J$ vs. $2\bar\beta\bar p$ weight at $M=10, 20$")
    ax.grid(True, axis="y", alpha=0.30, ls="--", zorder=0)
    leg = ax.legend(loc="upper left", fontsize=6.3)
    style_legend(leg)

    # (c) B2 Stationary Mach-6 long-time Delta_y rho(t)
    ax = axes[1, 0]
    for k, lbl, col, ls, lw in [
        ("l16_Bu", r"$\ell=16\ B_u$ (1:4, sat.)", C_GRAY, "--", 1.3),
        ("l16_Du3x", r"$\ell=16\ D_u$(3×) (1:4, sat.)", C_NAVY, "-.", 1.35),
        ("noise_Bu", r"Noise $B_u$ (1:4, stall $t=1.48$)", C_RED, ":", 1.6),
        ("noise_Du", r"Noise $D_u$ (1:4, stall $t=1.64$)", C_VERM, "--", 1.5),
        ("noise_Du3x", r"Noise $D_u$(3×) (1:4, survives)", C_AMBER, "-", 1.65),
        ("noise_Du_iso1to1", r"Noise $D_u$ (1:1 isotropic)", C_TEAL, "-", 1.8),
    ]:
        t = z_b2[f"{k}__t"]
        dy = np.maximum(z_b2[f"{k}__delta_y_rho"], 1.0e-12)
        ax.semilogy(t, dy, color=col, ls=ls, lw=lw, label=lbl)
        if k in ("noise_Bu", "noise_Du"):
            ax.plot(t[-1], dy[-1], "x", color=col, ms=6.0, mew=1.6)
    ax.set_xlabel(r"Time $t$ (stationary Mach-6 shock)")
    ax.set_ylabel(r"Transverse spread $\Delta_y \rho(t)$")
    ax.set_xlim(0.0, 2.02)
    ax.set_ylim(3.0e-7, 45.0)
    set_panel_title(ax, "c", r"Stationary Mach-6 long-time evolution ($t_f=2.0$)")
    ax.grid(True, which="major", alpha=0.30, ls="--")
    leg = ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.43), fontsize=5.8)
    style_legend(leg)

    # (d) B2 Front RMS & finite-amplitude y-face takeover
    ax = axes[1, 1]
    for k, lbl, col, ls, lw in [
        ("l16_Bu", r"$\ell=16\ B_u$ (RMS $=0.51\Delta x$)", C_GRAY, "--", 1.3),
        ("noise_Bu", r"Noise $B_u$ (1:4, RMS $22\Delta x$)", C_RED, ":", 1.6),
        ("noise_Du", r"Noise $D_u$ (1:4)", C_VERM, "--", 1.5),
        ("noise_Du3x", r"Noise $D_u$(3×) (1:4, RMS $-50\%$)", C_AMBER, "-", 1.65),
        ("noise_Du_iso1to1", r"Noise $D_u$ (1:1, $10^{-7}\Delta x$)", C_TEAL, "-", 1.8),
    ]:
        t = z_b2[f"{k}__t"]
        rms_c = np.maximum(z_b2[f"{k}__front_rms"] * 128.0, 1.0e-9)
        ax.semilogy(t, rms_c, color=col, ls=ls, lw=lw, label=lbl)
        if k in ("noise_Bu", "noise_Du"):
            ax.plot(t[-1], rms_c[-1], "x", color=col, ms=6.0, mew=1.6)
    ax.axhline(0.5, color=C_DARK, ls=":", lw=0.75, alpha=0.6)
    ax.text(
        0.04, 0.94,
        r"1:4 $\ell=0$: $B_u\equiv D_u$ ($+1.21\Delta x$ drift)" + "\n"
        r"1:4 $\ell=16$: $y$-face share $=100.0\%$" + "\n"
        r"1:4 noise $D_u$(3×): $y$-face $=99.6\%$",
        transform=ax.transAxes, va="top", ha="left", fontsize=6.0, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F4F8FC", edgecolor=C_BLUE, lw=0.55),
    )
    ax.set_xlabel(r"Time $t$ (stationary Mach-6 shock)")
    ax.set_ylabel(r"Shock-front $\mathrm{RMS}(x_{50})/\Delta x$")
    ax.set_xlim(0.0, 2.02)
    ax.set_ylim(1.0e-8, 90.0)
    set_panel_title(ax, "d", r"Front distortion, aspect ratio & $y$-face takeover")
    ax.grid(True, which="major", alpha=0.30, ls="--")
    leg = ax.legend(loc="center right", fontsize=5.8)
    style_legend(leg)

    save_pub_figure(fig, FIG_DIR, "fig_sm_s11_high_mach_and_stationary_longtime")


if __name__ == "__main__":
    main()
