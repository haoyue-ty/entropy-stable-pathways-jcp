"""Generate publication-grade Fig. A1 / S11b (unified JCP master serif style):
Multi-indicator shock-front extraction, representative pressure profiles,
threshold sensitivity, and full-field cross-validation on the 2D Mach-20
corrugated shock (128x32, t_f=0.02).

Palette & visual grammar matched directly to Figs. 1-9 (muted Steel-Blue +
Terracotta + Cool-Gray, closed 4-sided frames, inward ticks, fixed right
twinx spine, zero butter-yellow washes and zero colored pill callouts).

Saves 600-DPI PNG + vector PDF to:
  Paper/jcp_v2/figures_v6_jcp_style/figA1_v6_m20_front_extraction.{png,pdf}
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.jcp_revision_v2.wp8_v6_review_revision.render_updated_fig1_fig4 import (
    JCP_BAND,
    JCP_BRICK,
    JCP_GRAY,
    JCP_ICE,
    JCP_INK,
    JCP_NAVY,
    JCP_SLATE,
    JCP_STEEL,
    JCP_TERRA,
    configure_bar_axes,
    configure_twinx,
    set_jcp_panel_title,
    setup_v6_serif_style,
    style_jcp_legend,
)
from experiments.jcp_revision_v2.wp8_v6_review_revision.run_wp8_2_m20_front_extraction import (
    extract_front_curves,
)
from solver.cases.normal_shock import normal_shock_states
from solver.core.euler import IdealGas

WP8_OUT = Path(__file__).resolve().parent / "outputs"
FIG_V6_DIR = ROOT / "Paper/jcp_v2/figures_v6_jcp_style"


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_figA1_v6() -> None:
    setup_v6_serif_style(base_size=8.6)
    fields = np.load(WP8_OUT / "wp8_2_high_mach_fields.npz")
    sum_rows = [r for r in _load_csv(WP8_OUT / "wp8_2_high_mach_multi_front.csv") if float(r["mach"]) == 20.0]
    sens_rows = [r for r in _load_csv(WP8_OUT / "wp8_2_threshold_sensitivity.csv") if float(r["mach"]) == 20.0]

    gas = IdealGas(1.4)
    pre, post = normal_shock_states(20.0, gas)
    nx, ny = 128, 32
    dx = 1.0 / nx
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) / ny

    pnorm_map: dict[str, np.ndarray] = {}
    curve_map: dict[str, dict[str, np.ndarray]] = {}
    for lbl in ("B_u", "D_u", "D_u_3x", "TAV_Ac_1x", "TAV_Ac_3x", "M4b_Beccantini", "M4b_3x"):
        pr = fields[f"M20_{lbl}_prim"]
        pn = (pr[..., 3] - pre[3]) / (post[3] - pre[3])
        pnorm_map[lbl] = pn
        curve_map[lbl] = extract_front_curves(pn, x, dx, tau=0.50)

    du_first = curve_map["D_u"]["first"]
    du_last = curve_map["D_u"]["last"]
    j_jump = int(np.argmax(du_last - du_first))

    fig = plt.figure(figsize=(9.2, 6.8))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.28)

    # =========================================================================
    # Panel (a): Representative M=20 normalized pressure profile at j_jump
    # =========================================================================
    ax = fig.add_subplot(outer[0, 0])
    prof_specs = [
        ("B_u", r"$B_u$ ($q_{at}=0$)", JCP_INK, ":", 1.30),
        ("M4b_Beccantini", r"TAV-Pr ($1\times$)", JCP_TERRA, "-.", 1.25),
        ("TAV_Ac_1x", r"TAV-Ac ($1\times$)", JCP_SLATE, "--", 1.30),
        ("D_u", r"ES-Ac $D_u$ ($1\times$)", JCP_STEEL, "-", 1.70),
        ("D_u_3x", r"ES-Ac $D_u(3\times)$", JCP_NAVY, "-", 1.50),
    ]
    for lbl, name, col, ls, lw in prof_specs:
        ax.plot(x, pnorm_map[lbl][j_jump], ls=ls, color=col, lw=lw, label=name)

    ax.axhline(0.50, color=JCP_SLATE, ls="--", lw=0.80, zorder=1)
    ax.axhspan(0.46, 0.54, color=JCP_BAND, alpha=0.80, zorder=0,
               label=r"Shoulder ($[0.46,0.54]$)")

    xf_du = curve_map["D_u"]["first"][j_jump]
    xl_du = curve_map["D_u"]["last"][j_jump]
    xm_du = curve_map["D_u"]["max_grad"][j_jump]
    xc_du = curve_map["D_u"]["grad_centroid"][j_jump]
    pm_du = float(np.interp(xm_du, x, pnorm_map["D_u"][j_jump]))

    ax.plot(xf_du, 0.50, "o", color=JCP_BRICK, ms=5.8, zorder=6)
    ax.plot(xl_du, 0.50, "s", color=JCP_STEEL, ms=5.4, zorder=6)
    ax.plot(xm_du, pm_du, "D", color=JCP_TERRA, mec=JCP_INK, mew=0.6, ms=5.2, zorder=6)
    ax.axvline(xc_du, color=JCP_NAVY, ls=":", lw=1.15, zorder=4)

    ax.annotate(
        r"First $p_{50}$ jump" + f"\n({(xl_du - xf_du)/dx:.1f} cells upstream)",
        xy=(xf_du, 0.50), xytext=(0.415, 0.645),
        fontsize=6.0, color=JCP_BRICK, ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=JCP_BRICK, lw=0.78),
    )
    ax.annotate(
        "Max-grad\n(diamond)",
        xy=(xm_du, pm_du), xytext=(0.412, 0.31),
        fontsize=6.1, color=JCP_TERRA, ha="center", va="center",
        arrowprops=dict(arrowstyle="->", color=JCP_TERRA, lw=0.78),
    )
    ax.annotate(
        r"Last $p_{50}$ (square) &" + "\ngrad. centroid (dotted)",
        xy=(xl_du, 0.50), xytext=(0.562, 0.25),
        fontsize=6.1, color=JCP_NAVY, ha="center",
        arrowprops=dict(arrowstyle="->", color=JCP_NAVY, lw=0.78),
    )

    ax.set_xlim(0.37, 0.62)
    ax.set_ylim(-0.04, 1.18)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel(r"Streamwise coordinate $x$ (row $y = " + f"{y[j_jump]:.3f}" + r"$)")
    ax.set_ylabel(r"Normalized pressure $p_{\mathrm{norm}}$")
    set_jcp_panel_title(ax, "a", r"$M=20$ pressure profile & shoulder (markers on $D_u\,1\times$)")
    ax.grid(True, which="major")
    style_jcp_legend(ax.legend(loc="upper left", fontsize=5.5, handlelength=1.55,
                               labelspacing=0.24, borderpad=0.35))

    # =========================================================================
    # Panel (b): Extracted shock-front curves x_front(y) (First p50 vs. Centroid)
    # =========================================================================
    ax = fig.add_subplot(outer[0, 1])
    ax.plot(y, (curve_map["D_u"]["first"] - np.mean(curve_map["D_u"]["first"])) / dx,
            "--o", color=JCP_TERRA, mfc="white", mew=0.9, ms=2.9, lw=1.05, alpha=0.85,
            label=r"$D_u$ ($1\times$): First $p_{50}$ (4 jumps)")
    ax.plot(y, (curve_map["TAV_Ac_1x"]["first"] - np.mean(curve_map["TAV_Ac_1x"]["first"])) / dx,
            ":^", color=JCP_GRAY, mfc=JCP_GRAY, ms=2.9, lw=1.05, alpha=0.90,
            label=r"TAV-Ac ($1\times$): First $p_{50}$ (8 jumps)")
    ax.plot(y, (curve_map["B_u"]["grad_centroid"] - np.mean(curve_map["B_u"]["grad_centroid"])) / dx,
            "-.", color=JCP_INK, lw=1.25, label=r"$B_u$: Centroid ($1.02$ cells)")
    ax.plot(y, (curve_map["D_u"]["grad_centroid"] - np.mean(curve_map["D_u"]["grad_centroid"])) / dx,
            "-", color=JCP_STEEL, lw=1.60, label=r"$D_u$ ($1\times$): Centroid ($0.76$ cells)")
    ax.plot(y, (curve_map["D_u_3x"]["grad_centroid"] - np.mean(curve_map["D_u_3x"]["grad_centroid"])) / dx,
            "-", color=JCP_NAVY, lw=1.75, label=r"$D_u(3\times)$: Centroid ($0.45$ cells)")

    ax.axhline(0.0, color=JCP_SLATE, lw=0.72, ls=":")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-4.3, 5.2)
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_xlabel(r"Transverse coordinate $y$")
    ax.set_ylabel(r"Front displacement $(x_s - \bar{x}_s) / \Delta x$ (cells)")
    set_jcp_panel_title(ax, "b", r"Spurious single-threshold jumps vs. gradient centroid")
    ax.grid(True, which="major")
    style_jcp_legend(ax.legend(loc="upper center", ncol=2, fontsize=5.6, columnspacing=0.85, handlelength=1.6))

    # =========================================================================
    # Panel (c): Pressure threshold sensitivity sweep tau in [0.20, 0.80]
    # =========================================================================
    ax = fig.add_subplot(outer[1, 0])
    sens_specs = [
        ("B_u", r"$B_u$", JCP_INK),
        ("M4b_Beccantini", r"TAV-Pr ($1\times$)", JCP_TERRA),
        ("TAV_Ac_1x", r"TAV-Ac ($1\times$)", JCP_SLATE),
        ("D_u", r"ES-Ac $D_u$ ($1\times$)", JCP_STEEL),
        ("D_u_3x", r"ES-Ac $D_u(3\times)$", JCP_NAVY),
    ]
    ax.axvspan(0.35, 0.53, color=JCP_BAND, alpha=0.80, zorder=0)
    ax.axvline(0.35, color=JCP_GRAY, ls=":", lw=0.75, zorder=1)
    ax.axvline(0.53, color=JCP_GRAY, ls=":", lw=0.75, zorder=1)
    ax.axvline(0.50, color=JCP_SLATE, ls="--", lw=0.85, zorder=1)
    for lbl, name, col in sens_specs:
        sub = sorted([r for r in sens_rows if r["label"] == lbl], key=lambda r: float(r["tau"]))
        ts = np.array([float(r["tau"]) for r in sub])
        rf = 1e3 * np.array([float(r["rms_first"]) for r in sub])
        rl = 1e3 * np.array([float(r["rms_last"]) for r in sub])
        ax.plot(ts, rf, "-o", color=col, lw=1.35, ms=2.8, label=f"{name} (first)")
        if np.max(np.abs(rf - rl)) > 0.1:
            ax.plot(ts, rl, "--", color=col, lw=1.05, alpha=0.78)
    ax.plot([], [], "--", color=JCP_SLATE, lw=1.05, label="Dashed: Last crossing (distinct)")

    ax.text(0.425, 29.2, "Shoulder band\n" + r"($\tau\in[0.35,0.53]$)", ha="center", va="top",
            fontsize=5.8, color=JCP_SLATE, style="italic")
    ax.text(0.490, 1.2, r"$\tau=0.50$", fontsize=6.1, color=JCP_SLATE, ha="right")
    ax.set_xlim(0.19, 0.81)
    ax.set_ylim(0.0, 42.0)
    ax.set_yticks([0, 10, 20, 30, 40])
    ax.set_xlabel(r"Normalized pressure threshold $\tau$")
    ax.set_ylabel(r"Extracted front RMS ($\times 10^{-3}$, domain $=1$)")
    set_jcp_panel_title(ax, "c", r"Threshold sensitivity (solid = first, dashed = last)")
    ax.grid(True, which="major")
    style_jcp_legend(ax.legend(loc="upper left", ncol=2, fontsize=5.4, columnspacing=0.80,
                               handlelength=1.45, labelspacing=0.24))

    # =========================================================================
    # Panel (d): Cross-validation across all same-base schemes at M=20
    # Restrained Fig. 6b/2a 3-tone JCP bar ramp + fixed closed right twinx spine
    # =========================================================================
    ax = fig.add_subplot(outer[1, 1])
    sdict = {r["label"]: r for r in sum_rows}
    order_d = [
        ("B_u", r"$B_u$"),
        ("M4b_Beccantini", "TAV-Pr\n(1×)"),
        ("TAV_Ac_1x", "TAV-Ac\n(1×)"),
        ("D_u", "ES-Ac\n(1×)"),
        ("M4b_3x", "TAV-Pr\n(3×)"),
        ("TAV_Ac_3x", "TAV-Ac\n(3×)"),
        ("D_u_3x", "ES-Ac\n(3×)"),
    ]
    xd = np.arange(len(order_d), dtype=float)
    w = 0.25
    r_1st = np.array([1e3 * float(sdict[k]["rms_first_p50"]) for k, _ in order_d])
    r_lst = np.array([1e3 * float(sdict[k]["rms_last_p50"]) for k, _ in order_d])
    r_cnt = np.array([1e3 * float(sdict[k]["rms_grad_centroid"]) for k, _ in order_d])
    stdy = np.array([float(sdict[k]["std_y_pnorm_rms_all"]) for k, _ in order_d])

    ax.axvline(0.5, color=JCP_SLATE, ls=":", lw=0.85, zorder=1)
    ax.axvline(3.5, color=JCP_SLATE, ls=":", lw=0.85, zorder=1)

    ax.bar(xd - w, r_1st, width=w, color=JCP_TERRA, edgecolor=JCP_INK, lw=0.45,
           label=r"First $p_{50}$ RMS", zorder=3)
    ax.bar(xd,     r_lst, width=w, color=JCP_ICE,   edgecolor=JCP_INK, lw=0.45,
           label=r"Last $p_{50}$ RMS", zorder=3)
    ax.bar(xd + w, r_cnt, width=w, color=JCP_NAVY,  edgecolor=JCP_INK, lw=0.45,
           label=r"Grad. centroid RMS", zorder=3)

    configure_bar_axes(ax, has_twinx=True)
    ax.set_xticks(xd)
    ax.set_xticklabels([lbl for _, lbl in order_d], fontsize=6.3)
    ax.set_xlim(-0.56, len(order_d) - 0.44)
    ax.set_ylim(0.0, 29.0)
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_ylabel(r"Extracted front RMS ($\times 10^{-3}$)")
    set_jcp_panel_title(ax, "d", r"$M=20$ cross-validation: front RMS vs. $\mathrm{std}_y(p_{\mathrm{norm}})$")
    ax.grid(True, axis="y", zorder=0)

    ax2 = ax.twinx()
    configure_twinx(ax2, color=JCP_INK)
    l_sy, = ax2.plot(xd, stdy, "-o", color=JCP_INK, mfc="white", mec=JCP_INK, mew=1.15,
                     lw=1.45, ms=4.8, label=r"Full-field $\mathrm{std}_y(p_{\mathrm{norm}})$ (right)", zorder=5)
    ax2.set_ylabel(r"Full-field $\mathrm{std}_y(p_{\mathrm{norm}})$", color=JCP_INK)
    ax2.set_ylim(0.015, 0.082)
    ax2.set_yticks([0.02, 0.04, 0.06, 0.08])

    for xi, sy in zip(xd, stdy):
        ax2.text(xi, sy + 0.0020, f"{sy:.3f}", ha="center", va="bottom",
                 fontsize=6.2, color=JCP_INK)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    style_jcp_legend(ax.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=5.6, ncol=2,
                               columnspacing=0.95, handlelength=1.55))

    png_out = FIG_V6_DIR / "figA1_v6_m20_front_extraction.png"
    pdf_out = FIG_V6_DIR / "figA1_v6_m20_front_extraction.pdf"
    fig.savefig(png_out, dpi=600)
    fig.savefig(pdf_out)
    plt.close(fig)
    print(f"[FigA1] Exported {png_out.name} (600 dpi) & {pdf_out.name}")


if __name__ == "__main__":
    plot_figA1_v6()
