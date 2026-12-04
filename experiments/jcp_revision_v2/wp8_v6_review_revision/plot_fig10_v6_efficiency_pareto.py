"""Generate publication-grade Fig. 10 (unified JCP master serif style):
Multi-dimensional computational efficiency, frame vs. operator decomposition,
q_aa trade-off (stacked dual-panel), and Accuracy-Stability-Cost Pareto map.

Palette & visual grammar matched directly to Figs. 1-9 (muted Steel-Blue +
Terracotta + Cool-Gray, closed 4-sided frames, inward ticks, restrained bar
tones with hatching, zero pill callout boxes and zero pastel washes).

Saves 600-DPI PNG + vector PDF to:
  Paper/jcp_v2/figures_v6_jcp_style/fig10_v6_jcp_preview.{png,pdf}
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.jcp_revision_v2.wp8_v6_review_revision.render_updated_fig1_fig4 import (
    JCP_APRICOT,
    JCP_BRICK,
    JCP_GRAY,
    JCP_ICE,
    JCP_INK,
    JCP_NAVY,
    JCP_PALE_GRAY,
    JCP_SLATE,
    JCP_STEEL,
    JCP_TERRA,
    configure_bar_axes,
    configure_twinx,
    set_jcp_panel_title,
    setup_v6_serif_style,
    style_jcp_legend,
)

WP7_OUT = ROOT / "experiments/jcp_revision_v2/wp7_advisor_revision/outputs"
WP8_OUT = Path(__file__).resolve().parent / "outputs"
FIG_V6_DIR = ROOT / "Paper/jcp_v2/figures_v6_jcp_style"


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_fig10_v6() -> None:
    setup_v6_serif_style(base_size=8.6)

    smap = {r["scheme"]: r for r in _load_csv(WP7_OUT / "computational_cost_summary.csv")}
    c8map = {r["scheme"]: r for r in _load_csv(WP7_OUT / "computational_cost_case8_cfl.csv")}
    qaa_canon = {float(r["q_aa"]): r for r in _load_csv(WP7_OUT / "computational_cost_qaa_cfl_sweep.csv")}
    qaa_ext = [r for r in _load_csv(WP8_OUT / "wp8_3_mcs6_qaa_sweep.csv") if r["mode"] == "fixed_qat"]
    frame_rows = _load_csv(WP8_OUT / "wp8_3_same_physics_frame_control.csv")

    fig = plt.figure(figsize=(9.2, 7.1))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.49, wspace=0.28)

    # =========================================================================
    # Panel (a): Fixed-step single-core cost (128x32 ms/step; ratio vs HLLEMCC)
    # Restrained 3-tone JCP ramp + hatching (matching Fig. 8d)
    # =========================================================================
    ax = fig.add_subplot(outer[0, 0])
    order = [
        ("HLLE", "HLLE", JCP_GRAY, None),
        ("HLLEMCC", "HLLEMCC", JCP_GRAY, None),
        ("KEP-ES(Rus)", "KEP-ES (Rus)", JCP_GRAY, None),
        ("Matrix ES-Roe", "Matrix ES-Roe", JCP_GRAY, None),
        ("TAV-Pr (M4b)", "TAV-Pr", JCP_PALE_GRAY, "///"),
        ("TAV-Ac (M4-J)", "TAV-Ac", JCP_PALE_GRAY, "///"),
        ("1st-Order ES (Du)", "ES-Ac (1×)", JCP_STEEL, None),
        ("1st-Order ES (Du 3x)", "ES-Ac (3×)", JCP_NAVY, None),
        ("TeCNO-2 (minmod)", "TeCNO-2 (minmod)", JCP_TERRA, None),
        ("TeCNO-2 (eno2)", "TeCNO-2 (minabs)", JCP_APRICOT, "///"),
    ]
    x = np.arange(len(order), dtype=float)
    ms_step = [float(smap[k]["compiled_128x32_ms_per_step"]) for k, _, _, _ in order]
    ref_step = float(smap["HLLEMCC"]["compiled_128x32_ms_per_step"])

    ax.axvline(3.5, color=JCP_SLATE, ls=":", lw=0.85, zorder=1)
    ax.text(6.55, 6.80, "Same Chandrashekar EC base", ha="center", va="top",
            fontsize=6.4, color=JCP_SLATE, style="italic")

    for xi, ms, (key, _, col, hat) in zip(x, ms_step, order):
        ax.bar(
            xi, ms, width=0.58, color=col, hatch=hat,
            edgecolor=JCP_INK, lw=0.48, zorder=3,
        )
        is_es = key.startswith("1st-Order ES")
        ax.text(
            xi, ms + 0.05,
            f"{ms:.2f}\n({ms/ref_step:.2f}×)",
            ha="center", va="bottom", fontsize=5.6, linespacing=0.88,
            color=JCP_NAVY if is_es else JCP_INK,
            fontweight="bold" if is_es else "normal",
        )

    ax.axhline(ref_step, color=JCP_INK, ls="--", lw=0.85, zorder=2)
    ax.annotate(
        r"Fused congruence: $-20\%$ vs. TAV-Ac",
        xy=(6.0, ms_step[6] + 0.68), xytext=(5.75, 6.12),
        fontsize=6.2, color=JCP_NAVY, ha="center",
        arrowprops=dict(arrowstyle="->", color=JCP_NAVY, lw=0.78),
    )

    leg_a = [
        mpatches.Patch(facecolor=JCP_GRAY, edgecolor=JCP_INK, lw=0.48, label="External baseline"),
        mpatches.Patch(facecolor=JCP_PALE_GRAY, edgecolor=JCP_INK, lw=0.48, hatch="///", label="TAV proxy"),
        mpatches.Patch(facecolor=JCP_STEEL, edgecolor=JCP_INK, lw=0.48, label=r"ES-Ac ($1\times / 3\times$)"),
        mpatches.Patch(facecolor=JCP_TERRA, edgecolor=JCP_INK, lw=0.48, label="TeCNO-2 (2nd-order)"),
        mlines.Line2D([], [], color=JCP_INK, ls="--", lw=0.85, label=r"HLLEMCC ($3.17$ ms)"),
    ]
    style_jcp_legend(ax.legend(handles=leg_a, loc="upper left", fontsize=5.6, handlelength=1.45, labelspacing=0.30))

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _, _ in order], fontsize=6.0,
                       rotation=30, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.58, len(order) - 0.42)
    ax.set_ylim(0.0, 7.05)
    ax.set_yticks([0, 1, 2, 3, 4, 5, 6, 7])
    ax.set_ylabel(r"SSP-RK3 step ($128{\times}32$, ms/step)")
    set_jcp_panel_title(ax, "a", "Fixed-step single-core cost (ratio vs. HLLEMCC)")
    ax.grid(True, axis="y", zorder=0)
    configure_bar_axes(ax)

    # =========================================================================
    # Panel (b): Multi-regime full runtime ratio vs. HLLEMCC
    # Strictly 2 physical-regime colors (Terracotta = Stationary, Steel = Moving)
    # with fine /// hatching for q_aa=2.0 tuned variants
    # =========================================================================
    ax = fig.add_subplot(outer[0, 1])
    hl_stat = [r for r in frame_rows if r["frame"] == "stationary" and r["scheme"] == "HLLEMCC"][0]
    hl_mov = [r for r in frame_rows if r["frame"] == "moving_quiescent" and r["scheme"] == "HLLEMCC"][0]
    fmap = {(r["frame"], r["scheme"]): r for r in frame_rows}

    regimes = [
        ("q_{aa}=3.96\nCFL 0.25", float(c8map["1st-Order ES (Du)"]["cfl_wall_s"]) / float(c8map["HLLEMCC"]["cfl_wall_s"]), JCP_TERRA, None),
        ("q_{aa}=2.0\nCFL 0.45", float(qaa_canon[2.0]["cfl_wall_s"]) / float(c8map["HLLEMCC"]["cfl_wall_s"]), JCP_APRICOT, "///"),
        ("Stat. m{=}6.2\nq_{aa}=3.96", float(fmap[("stationary", "ES-Ac (q_aa=3.96)")]["wall_s"]) / float(hl_stat["wall_s"]), JCP_TERRA, None),
        ("Mov. m{=}1.8\nq_{aa}=3.96", float(fmap[("moving_quiescent", "ES-Ac (q_aa=3.96)")]["wall_s"]) / float(hl_mov["wall_s"]), JCP_STEEL, None),
        ("Mov. m{=}1.8\nq_{aa}=2.0", float(fmap[("moving_quiescent", "ES-Ac (q_aa=2.0)")]["wall_s"]) / float(hl_mov["wall_s"]), JCP_ICE, "///"),
        ("480×120\nD_u(3×)", 306.1524 / 231.1191, JCP_NAVY, None),
        ("960×240\nD_u(3×)", 2137.6248 / 1076.6487, JCP_NAVY, None),
    ]
    xb = np.arange(len(regimes), dtype=float)
    xtick_labels_b = [
        r"MCS-6 ($q_{aa}{=}3.96$)",
        r"MCS-6 ($q_{aa}{=}2.0$)",
        r"Stat. $m{=}6.2$ ($3.96$)",
        r"Mov. $m{=}1.8$ ($3.96$)",
        r"Mov. $m{=}1.8$ ($2.0$)",
        r"DMR $480{\times}120$",
        r"DMR $960{\times}240$",
    ]
    ax.axvline(1.5, color=JCP_SLATE, ls=":", lw=0.85, zorder=1)
    ax.axvline(4.5, color=JCP_SLATE, ls=":", lw=0.85, zorder=1)
    ax.axhline(1.0, color=JCP_INK, ls="--", lw=0.85, zorder=2)

    for xi, (_, val, col, hat) in zip(xb, regimes):
        ax.bar(xi, val, width=0.56, color=col, hatch=hat, edgecolor=JCP_INK, lw=0.48, zorder=3)
        ax.text(xi, val + 0.11, f"{val:.2f}×", ha="center", va="bottom",
                fontsize=6.4, fontweight="bold", color=JCP_INK)

    ax.text(0.5, 5.42, "MCS-6 (stat.)", ha="center", va="top", fontsize=6.4, color=JCP_SLATE, style="italic")
    ax.text(3.0, 5.42, r"Same-physics $M_s=6$", ha="center", va="top", fontsize=6.4, color=JCP_SLATE, style="italic")
    ax.text(5.5, 5.42, "Moving DMR", ha="center", va="top", fontsize=6.4, color=JCP_SLATE, style="italic")

    ax.annotate(
        "Pure frame shift\n" + r"($m: 6.2 \rightarrow 1.8$)" + "\n" + r"$-56\%$ ($2.29\times$)",
        xy=(2.95, 2.38), xytext=(3.28, 3.60),
        fontsize=6.0, color=JCP_NAVY, ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=JCP_NAVY, lw=0.92, connectionstyle="arc3,rad=0.14"),
    )
    ax.plot([2.28, 2.70], [4.38, 3.92], color=JCP_NAVY, lw=0.75, ls=":", zorder=4)

    leg_b = [
        mpatches.Patch(facecolor=JCP_TERRA, edgecolor=JCP_INK, lw=0.48, label=r"Stationary ($q_{aa}{=}3.96$)"),
        mpatches.Patch(facecolor=JCP_APRICOT, edgecolor=JCP_INK, lw=0.48, hatch="///", label=r"Stationary ($q_{aa}{=}2.0$)"),
        mpatches.Patch(facecolor=JCP_STEEL, edgecolor=JCP_INK, lw=0.48, label=r"Moving ($q_{aa}{=}3.96$)"),
        mpatches.Patch(facecolor=JCP_ICE, edgecolor=JCP_INK, lw=0.48, hatch="///", label=r"Moving ($q_{aa}{=}2.0$)"),
        mpatches.Patch(facecolor=JCP_NAVY, edgecolor=JCP_INK, lw=0.48, label=r"Moving DMR ($3\times$)"),
    ]
    style_jcp_legend(ax.legend(handles=leg_b, loc="upper right", bbox_to_anchor=(0.99, 0.90),
                               fontsize=5.5, handlelength=1.40, labelspacing=0.28))

    ax.set_xticks(xb)
    ax.set_xticklabels(xtick_labels_b, fontsize=6.0,
                       rotation=28, ha="right", rotation_mode="anchor")
    ax.set_xlim(-0.56, len(regimes) - 0.44)
    ax.set_ylim(0.0, 5.65)
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_ylabel("Full wall-clock ratio (ES-Ac / HLLEMCC)")
    set_jcp_panel_title(ax, "b", "Full runtime ratio across stationary vs. moving regimes")
    ax.grid(True, axis="y", zorder=0)
    configure_bar_axes(ax)

    # =========================================================================
    # Panel (c): Stacked dual-panel q_aa sweep (fixed q_at = 0.396, MCS-6)
    # Clean physical-unit separation + explicit closed right spine on twinx
    # =========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 0], height_ratios=[1.0, 1.08], hspace=0.08)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1], sharex=ax_c1)

    qaas = np.array([float(r["q_aa"]) for r in qaa_ext])
    cfls = np.array([float(r["max_zero_rej_cfl"]) for r in qaa_ext])
    ws_cfl = np.array([float(r["cfl_shock_width_cells"]) for r in qaa_ext])
    ws_lock = np.array([float(r["locked_shock_width_cells"]) for r in qaa_ext])
    ehf_cfl = np.array([float(r["cfl_front_high_k"]) for r in qaa_ext])
    ehf_lock = np.array([float(r["locked_front_high_k"]) for r in qaa_ext])

    ehf_ref = ehf_cfl[-1]
    ehf_ratio = ehf_cfl / ehf_ref
    ehf_lock_ratio = ehf_lock / ehf_ref

    # Top subpanel (c1): Normalized high-k energy E_HF / E_HF(3.96)
    ax_c1.axvline(2.0, color=JCP_SLATE, ls=":", lw=0.85, zorder=1)
    ax_c1.axhline(1.0, color=JCP_GRAY, ls=":", lw=0.75, zorder=1)
    ax_c1.plot(qaas, ehf_ratio, "-^", color=JCP_TERRA, lw=1.45, ms=4.5, label=r"Max-CFL $E_{HF}/E_{HF}(3.96)$")
    ax_c1.plot(qaas, ehf_lock_ratio, "--v", color=JCP_SLATE, mfc="white", mew=1.1, lw=1.15, ms=4.1,
               label=r"Locked-$\Delta t$ $E_{HF}/E_{HF}(3.96)$")
    ax_c1.annotate(
        r"$q_{aa}=1.0$: $3.6\times$ default" + "\n" + r"($71\times$ vs. locked $\Delta t$)",
        xy=(1.0, ehf_ratio[1]), xytext=(1.22, 3.74),
        fontsize=5.8, color=JCP_BRICK, ha="left", va="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.25, alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=JCP_BRICK, lw=0.78),
    )
    ax_c1.annotate(
        r"Dip $0.28\times$",
        xy=(2.0, ehf_ratio[3]), xytext=(2.42, 1.48),
        fontsize=6.0, color=JCP_NAVY, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=JCP_NAVY, lw=0.75),
    )
    ax_c1.set_ylim(-0.15, 4.60)
    ax_c1.set_yticks([0, 1, 2, 3, 4])
    ax_c1.tick_params(axis="x", which="both", labelbottom=False)
    ax_c1.set_ylabel(r"$E_{HF}/E_{HF}(3.96)$", fontsize=8.0)
    ax_c1.grid(True, which="major")
    style_jcp_legend(ax_c1.legend(loc="upper right", fontsize=5.6, handlelength=1.55))
    set_jcp_panel_title(ax_c1, "c", r"Trade-off of reducing $q_{aa}$ (MCS-6, $q_{at}=0.396$)")

    # Bottom subpanel (c2): Shock width W_s (left) & Max zero-rejection CFL (right)
    ax_c2.axvline(2.0, color=JCP_SLATE, ls=":", lw=0.85, zorder=1)
    l_ws1, = ax_c2.plot(qaas, ws_cfl, "-o", color=JCP_STEEL, lw=1.45, ms=4.2, label=r"$W_s$ (max CFL)")
    l_ws2, = ax_c2.plot(qaas, ws_lock, "--s", color=JCP_ICE, mfc="white", mew=1.15, lw=1.15, ms=3.8,
                        label=r"$W_s$ (locked $\Delta t$)")
    ax_c2.set_ylim(1.85, 4.25)
    ax_c2.set_yticks([2.0, 2.5, 3.0, 3.5, 4.0])
    ax_c2.set_ylabel(r"$W_s$ (cells)", fontsize=8.0, color=JCP_STEEL)
    ax_c2.tick_params(axis="y", which="both", direction="in", right=False, colors=JCP_INK)
    ax_c2.grid(True, which="major")

    ax_c2r = ax_c2.twinx()
    configure_twinx(ax_c2r, color=JCP_NAVY)
    l_cfl, = ax_c2r.plot(qaas, cfls, "-.D", color=JCP_NAVY, lw=1.30, ms=3.8, label="Max CFL (right)")
    ax_c2r.set_ylabel("Max zero-rej. CFL", fontsize=8.0, color=JCP_NAVY)
    ax_c2r.set_ylim(0.15, 0.96)
    ax_c2r.set_yticks([0.2, 0.4, 0.6, 0.8])

    ax_c2.text(2.06, 1.96, r"$q_{aa}{=}2.0$: CFL $0.45$, $-45\%$ time", fontsize=5.9,
               color=JCP_NAVY, ha="left", va="bottom", style="italic")

    ax_c2.set_xlim(0.32, 4.16)
    ax_c2.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax_c2.set_xlabel(r"Normal acoustic coefficient $q_{aa}$")
    style_jcp_legend(ax_c2.legend(handles=[l_ws1, l_ws2, l_cfl], loc="upper right", ncol=2,
                                  fontsize=5.3, columnspacing=0.75, handlelength=1.45, labelspacing=0.22))

    # =========================================================================
    # Panel (d): Accuracy-Stability-Cost Pareto map on MCS-6
    # Semantic JCP family colors + marker area = log10(E_HF) (no rainbow cbar)
    # =========================================================================
    ax = fig.add_subplot(outer[1, 1])

    def _ehf_to_size(ehf: float) -> float:
        lv = float(np.clip(np.log10(max(ehf, 1e-9)), -9.0, -4.0))
        return 22.0 + 22.0 * (lv + 9.0)  # 22 (<=1e-9) to 132 (1e-4)

    # (key, wt_ms, W_s, rho_min, E_HF, marker, color, mfc_override, label, (tx, ty), ha)
    pts = [
        ("HLLE", 1000.0 * float(c8map["HLLE"]["cfl_wall_s"]), float(c8map["HLLE"]["cfl_shock_width_cells"]),
         float(c8map["HLLE"]["cfl_rho_min"]), float(c8map["HLLE"]["cfl_front_high_k"]),
         "s", JCP_GRAY, None, "HLLE (non-ES)", (125.0, 4.25), "left"),
        ("HLLEMCC", 1000.0 * float(c8map["HLLEMCC"]["cfl_wall_s"]), float(c8map["HLLEMCC"]["cfl_shock_width_cells"]),
         float(c8map["HLLEMCC"]["cfl_rho_min"]), float(c8map["HLLEMCC"]["cfl_front_high_k"]),
         "^", JCP_SLATE, None, "HLLEMCC (1.00×)\nnon-ES, Quirk amp.", (355.0, 0.35), "left"),
        ("KEP-ES(Rus)", 1000.0 * float(c8map["KEP-ES(Rus)"]["cfl_wall_s"]), float(c8map["KEP-ES(Rus)"]["cfl_shock_width_cells"]),
         float(c8map["KEP-ES(Rus)"]["cfl_rho_min"]), float(c8map["KEP-ES(Rus)"]["cfl_front_high_k"]),
         "D", JCP_SLATE, "white", "KEP-ES(Rus)\n(ES, $+43\\%$ wide)", (125.0, 7.80), "left"),
        ("Matrix ES-Roe", 1000.0 * float(c8map["Matrix ES-Roe"]["cfl_wall_s"]), float(c8map["Matrix ES-Roe"]["cfl_shock_width_cells"]),
         float(c8map["Matrix ES-Roe"]["cfl_rho_min"]), float(c8map["Matrix ES-Roe"]["cfl_front_high_k"]),
         "X", JCP_BRICK, None, "Matrix ES-Roe\n(Quirk breakup)", (125.0, 0.30), "left"),
        ("TAV-Pr", 1000.0 * float(c8map["TAV-Pr (M4b)"]["cfl_wall_s"]), float(c8map["TAV-Pr (M4b)"]["cfl_shock_width_cells"]),
         float(c8map["TAV-Pr (M4b)"]["cfl_rho_min"]), float(c8map["TAV-Pr (M4b)"]["cfl_front_high_k"]),
         "v", JCP_TERRA, None, "TAV-Pr ($5.04\\times$)\n($11.7\\times$ leak)", (2450.0, 5.75), "left"),
        ("TAV-Ac", 1000.0 * float(c8map["TAV-Ac (M4-J)"]["cfl_wall_s"]), float(c8map["TAV-Ac (M4-J)"]["cfl_shock_width_cells"]),
         float(c8map["TAV-Ac (M4-J)"]["cfl_rho_min"]), float(c8map["TAV-Ac (M4-J)"]["cfl_front_high_k"]),
         "d", JCP_APRICOT, None, "TAV-Ac ($5.56\\times$)\n($1.05\\times$ leak)", (2450.0, 1.55), "left"),
        ("ES-Ac_396", 1000.0 * float(c8map["1st-Order ES (Du)"]["cfl_wall_s"]), float(c8map["1st-Order ES (Du)"]["cfl_shock_width_cells"]),
         float(c8map["1st-Order ES (Du)"]["cfl_rho_min"]), float(c8map["1st-Order ES (Du)"]["cfl_front_high_k"]),
         "o", JCP_NAVY, None, r"ES-Ac ($q_{aa}{=}3.96$)" + "\n(default, $4.55\\times$)", (1260.0, 6.25), "center"),
        ("ES-Ac_20", 1000.0 * float(qaa_canon[2.0]["cfl_wall_s"]), float(qaa_canon[2.0]["shock_width_cells"]),
         float(qaa_canon[2.0]["rho_min"]), float(qaa_canon[2.0]["front_high_k"]),
         "o", JCP_STEEL, None, r"ES-Ac ($q_{aa}{=}2.0$)" + "\n($2.49\\times$, $\\rho_{\\min}{=}0.96$)", (1380.0, 0.55), "center"),
        ("ES-Ac_10", 1000.0 * float(qaa_canon[1.0]["cfl_wall_s"]), float(qaa_canon[1.0]["shock_width_cells"]),
         float(qaa_canon[1.0]["rho_min"]), float(qaa_canon[1.0]["front_high_k"]),
         "o", JCP_ICE, None, r"ES-Ac ($q_{aa}{=}1.0$)" + "\n($1.75\\times$, $3.6\\times E_{HF}$)", (460.0, 6.30), "center"),
        ("TeCNO2_mm", 1000.0 * float(c8map["TeCNO-2 (minmod)"]["cfl_wall_s"]), float(c8map["TeCNO-2 (minmod)"]["cfl_shock_width_cells"]),
         float(c8map["TeCNO-2 (minmod)"]["cfl_rho_min"]), float(c8map["TeCNO-2 (minmod)"]["cfl_front_high_k"]),
         "P", JCP_TERRA, "white", "TeCNO-2 (minmod)\n($4.77\\times$, $\\rho_{\\min}{=}0.61$)", (1480.0, 11.15), "center"),
        ("TeCNO2_ma", 1000.0 * float(c8map["TeCNO-2 (eno2)"]["cfl_wall_s"]), float(c8map["TeCNO-2 (eno2)"]["cfl_shock_width_cells"]),
         float(c8map["TeCNO-2 (eno2)"]["cfl_rho_min"]), float(c8map["TeCNO-2 (eno2)"]["cfl_front_high_k"]),
         "*", JCP_BRICK, None, "TeCNO-2 (minabs)\n($10.54\\times$, $\\rho_{\\min}{=}0.57$)", (2350.0, 14.35), "right"),
    ]

    # Connect ES-Ac q_aa trajectory: 3.96 -> 2.0 -> 1.0 (clean directional arrows only)
    traj_x = [pts[6][1], pts[7][1], pts[8][1]]
    traj_y = [pts[6][2], pts[7][2], pts[8][2]]
    ax.annotate("", xy=(traj_x[1] * 1.05, traj_y[1] + 0.08), xytext=(traj_x[0] * 0.93, traj_y[0] - 0.06),
                arrowprops=dict(arrowstyle="->", color=JCP_NAVY, lw=1.05, ls="--"))
    ax.annotate("", xy=(traj_x[2] * 1.05, traj_y[2] - 0.06), xytext=(traj_x[1] * 0.94, traj_y[1] + 0.06),
                arrowprops=dict(arrowstyle="->", color=JCP_BRICK, lw=0.95, ls=":"))

    for key, wt, ws, _rmin, ehf, mk, col, mfc_ov, lbl, (tx, ty), ha in pts:
        is_ours = key.startswith("ES-Ac")
        sz = _ehf_to_size(ehf)
        face = mfc_ov if mfc_ov is not None else col
        edge = JCP_INK if (is_ours or mfc_ov is None) else col
        ax.scatter(
            wt, ws, s=sz, facecolors=face, edgecolors=edge, marker=mk,
            linewidths=1.10 if is_ours else (1.15 if mfc_ov == "white" else 0.65),
            zorder=6 if is_ours else 4,
        )
        ax.annotate(
            lbl, xy=(wt, ws), xytext=(tx, ty), textcoords="data",
            fontsize=5.8, color=JCP_NAVY if is_ours else (JCP_BRICK if key == "Matrix ES-Roe" else JCP_INK),
            fontweight="bold" if key in ("ES-Ac_396", "ES-Ac_20") else "normal",
            ha=ha, va="center",
            arrowprops=dict(arrowstyle="-", color=JCP_SLATE, lw=0.58, shrinkA=2, shrinkB=4),
        )

    size_handles = [
        ax.scatter([], [], s=_ehf_to_size(v), facecolors=JCP_GRAY, edgecolors=JCP_INK, lw=0.55, label=lbl)
        for v, lbl in [(1e-8, r"$10^{-8}$"), (1e-6, r"$10^{-6}$"), (1e-4, r"$10^{-4}$")]
    ]
    leg_sz = ax.legend(
        handles=size_handles, title=r"Area: $E_{HF}$", title_fontsize=6.0,
        loc="upper left", fontsize=5.8, scatterpoints=1, labelspacing=1.02,
        handletextpad=0.55, borderpad=0.45,
    )
    style_jcp_legend(leg_sz)
    ax.text(0.025, 0.675, r"All other schemes: $\rho_{\min}\geq 0.92$",
            transform=ax.transAxes, fontsize=5.8, color=JCP_SLATE, style="italic")

    ax.set_xscale("log")
    ax.set_xlim(112.0, 5600.0)
    ax.set_xticks([150, 300, 600, 1200, 2500, 5000])
    ax.set_xticklabels(["150", "300", "600", "1200", "2500", "5000"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylim(-0.85, 16.0)
    ax.set_yticks([0, 3, 6, 9, 12, 15])
    ax.set_xlabel("MCS-6 runtime at max zero-rejection CFL (ms, log scale)")
    ax.set_ylabel(r"Shock width $W_s$ (cells, $\Delta x = 1/128$)")
    set_jcp_panel_title(ax, "d", r"Accuracy–stability–cost Pareto map (area: $E_{HF}$)")
    ax.grid(True, which="major", zorder=0)

    png_out = FIG_V6_DIR / "fig10_v6_jcp_preview.png"
    pdf_out = FIG_V6_DIR / "fig10_v6_jcp_preview.pdf"
    fig.savefig(png_out, dpi=600)
    fig.savefig(pdf_out)
    plt.close(fig)
    print(f"[Fig10] Exported {png_out.name} (600 dpi) & {pdf_out.name}")


if __name__ == "__main__":
    plot_fig10_v6()
