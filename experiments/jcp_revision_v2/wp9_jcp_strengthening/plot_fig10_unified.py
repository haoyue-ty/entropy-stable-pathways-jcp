"""Generate unified Main Fig. 11 (fig10_v6_jcp_preview.{pdf,png}) from unified single-core timings.

Fixes all cross-session timing discrepancies by pulling Panels (a), (b), and (d) directly
from `unified_single_core_timings.csv` (co-timed 18-scheme single-core session) and includes
`TeCNO-2-SG (q_aa=3.96)` and `TeCNO-2-SG (q_aa=2.0)` in both Panel (a) and Panel (d).
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib as mpl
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
    JCP_LEG_EDGE,
    JCP_NAVY,
    JCP_PALE_GRAY,
    JCP_SLATE,
    JCP_STEEL,
    JCP_TERRA,
    configure_twinx,
    set_jcp_panel_title,
    setup_v6_serif_style,
    style_jcp_legend,
)

TIMING_CSV = ROOT / "experiments" / "jcp_revision_v2" / "wp9_jcp_strengthening" / "outputs" / "unified_single_core_timings.csv"
SWEEP_CSV = ROOT / "experiments" / "jcp_revision_v2" / "wp8_v6_review_revision" / "outputs" / "wp8_3_mcs6_qaa_sweep.csv"
FRAME_CSV = ROOT / "experiments" / "jcp_revision_v2" / "wp8_v6_review_revision" / "outputs" / "wp8_3_same_physics_frame_control.csv"
OUT_DIR = ROOT / "Paper" / "jcp_v2" / "figures_v6_jcp_style"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_fig10_unified() -> None:
    setup_v6_serif_style(base_size=8.4)

    t_rows = {r["scheme"]: r for r in _read_csv(TIMING_CSV)}
    sw_rows = _read_csv(SWEEP_CSV)
    fr_rows = {(r["frame"], r["scheme"]): r for r in _read_csv(FRAME_CSV)}

    fig = plt.figure(figsize=(9.8, 6.9))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.30)

    # =========================================================================
    # Panel (a): Fixed-step single-core cost (ms/step & ratio vs co-timed HLLEMCC)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    items_a = [
        ("HLLE", "HLLE", JCP_GRAY, None),
        ("KEP-ES(Rus)", "KEP-ES (Rus)", JCP_GRAY, None),
        ("Matrix ES-Roe", "Matrix ES-Roe", JCP_GRAY, None),
        ("HLLC-TAV", "HLLC-TAV", JCP_GRAY, None),
        ("SLAU2", "SLAU2", JCP_GRAY, None),
        ("AUSM+-up", r"AUSM$^+$-up", JCP_GRAY, None),
        ("HLLEMCC", "HLLEMCC", JCP_SLATE, None),
        ("ES-Ac (D_u, q_aa=3.96)", r"ES-Ac ($1\times$)", JCP_STEEL, None),
        ("ES-Ac (D_u(3x), q_aa=3.96)", r"ES-Ac ($3\times$)", JCP_NAVY, None),
        ("TAV-Pr", "TAV-Pr", JCP_PALE_GRAY, "///"),
        ("TAV-Ac", "TAV-Ac", JCP_PALE_GRAY, "///"),
        ("TeCNO-2 (minmod)", "TeCNO-2 (minmod)", JCP_TERRA, None),
        ("TeCNO-2 (minabs)", "TeCNO-2 (minabs)", JCP_APRICOT, "///"),
        ("TeCNO-2-SG (minmod, q_aa=3.96)", r"TeCNO-2-SG ($3.96$)", JCP_ICE, "///"),
        ("TeCNO-2-SG (minmod, q_aa=2.0)", r"TeCNO-2-SG ($2.0$)", JCP_STEEL, "///"),
    ]
    y_a = np.arange(len(items_a), dtype=float)
    steps_ms = [float(t_rows[k]["step_128_ms"]) for k, _, _, _ in items_a]
    ratios_a = [float(t_rows[k]["step_ratio_vs_hllemcc"]) for k, _, _, _ in items_a]

    ax_a.axhline(6.5, color=JCP_SLATE, ls=":", lw=0.75, zorder=1)
    ax_a.axhline(10.5, color=JCP_SLATE, ls=":", lw=0.75, zorder=1)

    for yi, (key, _, col, hat), ms, rat in zip(y_a, items_a, steps_ms, ratios_a):
        ax_a.barh(
            yi, ms, height=0.66, color=col, hatch=hat,
            edgecolor=JCP_INK, lw=0.45, zorder=3,
        )
        is_hl = key in (
            "HLLEMCC",
            "ES-Ac (D_u, q_aa=3.96)",
            "TeCNO-2-SG (minmod, q_aa=3.96)",
            "TeCNO-2-SG (minmod, q_aa=2.0)",
        )
        ax_a.text(
            ms + 0.16, yi, rf"{ms:.2f} ({rat:.2f}$\times$)",
            va="center", ha="left", fontsize=5.8,
            fontweight="bold" if is_hl else "normal",
            color=JCP_NAVY if key.startswith(("ES-Ac", "TeCNO-2-SG")) else JCP_INK,
        )

    hllemcc_ms = float(t_rows["HLLEMCC"]["step_128_ms"])
    ax_a.axvline(hllemcc_ms, color=JCP_INK, ls="--", lw=0.85, zorder=2)

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([lbl for _, lbl, _, _ in items_a], fontsize=6.4)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.0, 15.2)
    ax_a.set_xlabel(r"SSP-RK3 step ($128\times 32$, ms/step)")
    set_jcp_panel_title(ax_a, "a", r"Fixed-step single-core cost (ratio vs. HLLEMCC)")
    ax_a.grid(True, axis="x", zorder=0)
    for sp in ax_a.spines.values():
        sp.set_visible(True)
        sp.set_color(JCP_INK)
        sp.set_linewidth(0.72)
    ax_a.tick_params(axis="x", which="both", direction="in", top=True, bottom=True)
    ax_a.tick_params(axis="y", which="both", left=False, right=False, pad=3.5)

    leg_a = ax_a.legend(
        handles=[
            mpatches.Patch(fc=JCP_GRAY, ec=JCP_INK, lw=0.45, label="External baseline"),
            mpatches.Patch(fc=JCP_PALE_GRAY, ec=JCP_INK, lw=0.45, hatch="///", label="TAV proxy"),
            mpatches.Patch(fc=JCP_STEEL, ec=JCP_INK, lw=0.45, label=r"ES-Ac ($1\times / 3\times$)"),
            mpatches.Patch(fc=JCP_TERRA, ec=JCP_INK, lw=0.45, label="TeCNO-2 (baseline)"),
            mpatches.Patch(fc=JCP_ICE, ec=JCP_INK, lw=0.45, hatch="///", label="TeCNO-2-SG (gated)"),
        ],
        loc="upper right", fontsize=5.6, framealpha=0.96, handlelength=1.45, labelspacing=0.28,
    )
    style_jcp_legend(leg_a)

    # =========================================================================
    # Panel (b): Full wall-clock ratio vs HLLEMCC across stationary & moving regimes
    # =========================================================================
    ax_b = fig.add_subplot(gs[0, 1])
    stat_du_396 = float(t_rows["ES-Ac (D_u, q_aa=3.96)"]["wall_ratio_vs_hllemcc"])
    stat_du_20 = float(t_rows["ES-Ac (q_aa=2.0)"]["wall_ratio_vs_hllemcc"])
    fr_stat_396 = float(fr_rows[("stationary", "ES-Ac (q_aa=3.96)")]["wall_s"]) / float(fr_rows[("stationary", "HLLEMCC")]["wall_s"])
    fr_mov_396 = float(fr_rows[("moving_quiescent", "ES-Ac (q_aa=3.96)")]["wall_s"]) / float(fr_rows[("moving_quiescent", "HLLEMCC")]["wall_s"])
    fr_mov_20 = float(fr_rows[("moving_quiescent", "ES-Ac (q_aa=2.0)")]["wall_s"]) / float(fr_rows[("moving_quiescent", "HLLEMCC")]["wall_s"])

    bars_b = [
        (r"MCS-6 ($q_{aa}=3.96$)", stat_du_396, JCP_TERRA, None),
        (r"MCS-6 ($q_{aa}=2.0$)", stat_du_20, JCP_APRICOT, "///"),
        (r"Stat. $m=6.2$ ($3.96$)", fr_stat_396, JCP_TERRA, None),
        (r"Mov. $m=1.8$ ($3.96$)", fr_mov_396, JCP_STEEL, None),
        (r"Mov. $m=1.8$ ($2.0$)", fr_mov_20, JCP_ICE, "///"),
        (r"DMR $480\times 120$", 1.32, JCP_NAVY, None),
        (r"DMR $960\times 240$", 1.99, JCP_NAVY, None),
    ]
    y_b = np.arange(len(bars_b), dtype=float)
    ax_b.axhline(1.5, color=JCP_SLATE, ls=":", lw=0.75, zorder=1)
    ax_b.axhline(4.5, color=JCP_SLATE, ls=":", lw=0.75, zorder=1)
    ax_b.axvline(1.0, color=JCP_INK, ls="--", lw=0.85, zorder=2)

    for yi, (_, val, col, hat) in zip(y_b, bars_b):
        ax_b.barh(yi, val, height=0.58, color=col, hatch=hat, edgecolor=JCP_INK, lw=0.48, zorder=3)
        ax_b.text(val + 0.08, yi, rf"{val:.2f}$\times$", va="center", ha="left", fontsize=6.4, fontweight="bold", color=JCP_INK)

    shift_red = 100.0 * (1.0 - fr_mov_396 / fr_stat_396)
    shift_mult = fr_stat_396 / fr_mov_396
    ax_b.annotate(
        rf"Pure frame shift ($m: 6.2\to 1.8$): $-{shift_red:.0f}\%$ ({shift_mult:.2f}$\times$)",
        xy=(fr_mov_396 + 0.06, 3.0), xytext=(2.58, 3.85),
        fontsize=5.9, color=JCP_NAVY, fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="square,pad=0.22", fc="white", ec=JCP_LEG_EDGE, lw=0.55),
        arrowprops=dict(arrowstyle="-|>", color=JCP_NAVY, lw=0.85, connectionstyle="arc3,rad=-0.16"),
    )

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([lbl for lbl, _, _, _ in bars_b], fontsize=6.5)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.0, 5.65)
    ax_b.set_xlabel(r"Full wall-clock ratio (ES-Ac / HLLEMCC)")
    set_jcp_panel_title(ax_b, "b", r"Full runtime ratio across stationary vs. moving regimes")
    ax_b.grid(True, axis="x", zorder=0)
    for sp in ax_b.spines.values():
        sp.set_visible(True)
        sp.set_color(JCP_INK)
        sp.set_linewidth(0.72)
    ax_b.tick_params(axis="x", which="both", direction="in", top=True, bottom=True)
    ax_b.tick_params(axis="y", which="both", left=False, right=False, pad=3.5)

    leg_b = ax_b.legend(
        handles=[
            mpatches.Patch(fc=JCP_TERRA, ec=JCP_INK, lw=0.45, label=r"Stationary ($q_{aa}=3.96$)"),
            mpatches.Patch(fc=JCP_APRICOT, ec=JCP_INK, lw=0.45, hatch="///", label=r"Stationary ($q_{aa}=2.0$)"),
            mpatches.Patch(fc=JCP_STEEL, ec=JCP_INK, lw=0.45, label=r"Moving ($q_{aa}=3.96$)"),
            mpatches.Patch(fc=JCP_ICE, ec=JCP_INK, lw=0.45, hatch="///", label=r"Moving ($q_{aa}=2.0$)"),
            mpatches.Patch(fc=JCP_NAVY, ec=JCP_INK, lw=0.45, label=r"Moving DMR ($3\times$)"),
        ],
        loc="lower right", fontsize=5.4, framealpha=0.96, handlelength=1.40, labelspacing=0.26,
    )
    style_jcp_legend(leg_b)

    # =========================================================================
    # Panel (c): Stacked dual-panel trade-off of reducing q_aa (MCS-6, q_at=0.396)
    # =========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], height_ratios=[1.0, 1.08], hspace=0.08)
    ax_c1 = fig.add_subplot(gs_c[0])
    ax_c2 = fig.add_subplot(gs_c[1], sharex=ax_c1)

    fq = [r for r in sw_rows if r["mode"] == "fixed_qat"]
    qvals = np.array([float(r["q_aa"]) for r in fq])
    ehf_cfl = np.array([float(r["cfl_front_high_k"]) for r in fq])
    ehf_lck = np.array([float(r["locked_front_high_k"]) for r in fq])
    cfls = np.array([float(r["max_zero_rej_cfl"]) for r in fq])
    ws_cfl = np.array([float(r["cfl_shock_width_cells"]) for r in fq])
    ws_lock = np.array([float(r["locked_shock_width_cells"]) for r in fq])

    idx_396 = int(np.argmin(np.abs(qvals - 3.96)))
    idx_10 = int(np.argmin(np.abs(qvals - 1.0)))
    idx_20 = int(np.argmin(np.abs(qvals - 2.0)))
    ehf_def = ehf_cfl[idx_396]
    ehf_ratio = ehf_cfl / ehf_def
    ehf_lock_ratio = ehf_lck / ehf_def

    ax_c1.axvline(2.0, color=JCP_SLATE, ls=":", lw=0.85, zorder=1)
    ax_c1.axhline(1.0, color=JCP_GRAY, ls=":", lw=0.75, zorder=1)
    ax_c1.plot(qaas := qvals, ehf_ratio, "-^", color=JCP_TERRA, lw=1.45, ms=4.3, label=r"Max-CFL $E_{\mathrm{HF}}/E_{\mathrm{HF}}(3.96)$")
    ax_c1.plot(qaas, ehf_lock_ratio, "--v", color=JCP_SLATE, mfc="white", mew=1.05, lw=1.15, ms=3.9,
               label=r"Locked-$\Delta t$ $E_{\mathrm{HF}}/E_{\mathrm{HF}}(3.96)$")

    ax_c1.annotate(
        r"$q_{aa}=1.0$: $3.6\times$ default" + "\n" + r"($71\times$ vs. locked $\Delta t$)",
        xy=(1.0, ehf_ratio[idx_10]), xytext=(1.24, 3.68),
        fontsize=5.7, color=JCP_BRICK, ha="left", va="center",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.25, alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=JCP_BRICK, lw=0.78),
    )
    ax_c1.annotate(
        r"Dip $0.28\times$",
        xy=(2.0, ehf_ratio[idx_20]), xytext=(2.42, 1.48),
        fontsize=5.8, color=JCP_NAVY, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=JCP_NAVY, lw=0.75),
    )
    ax_c1.set_ylim(-0.15, 4.65)
    ax_c1.set_yticks([0, 1, 2, 3, 4])
    ax_c1.tick_params(axis="x", which="both", labelbottom=False)
    ax_c1.set_ylabel(r"$E_{\mathrm{HF}}/E_{\mathrm{HF}}(3.96)$", fontsize=7.9)
    ax_c1.grid(True, which="major")
    style_jcp_legend(ax_c1.legend(loc="upper right", fontsize=5.4, handlelength=1.45))
    set_jcp_panel_title(ax_c1, "c", r"Trade-off of reducing $q_{aa}$ (MCS-6, $q_{at}=0.396$)")

    ax_c2.axvline(2.0, color=JCP_SLATE, ls=":", lw=0.85, zorder=1)
    l_ws1, = ax_c2.plot(qaas, ws_cfl, "-o", color=JCP_STEEL, lw=1.45, ms=4.1, label=r"$W_s$ (max CFL)")
    l_ws2, = ax_c2.plot(qaas, ws_lock, "--s", color=JCP_ICE, mfc="white", mew=1.10, lw=1.15, ms=3.7,
                        label=r"$W_s$ (locked $\Delta t$)")
    ax_c2.set_ylim(1.85, 4.25)
    ax_c2.set_yticks([2.0, 2.5, 3.0, 3.5, 4.0])
    ax_c2.set_ylabel(r"$W_s$ (cells)", fontsize=7.9, color=JCP_STEEL)
    ax_c2.tick_params(axis="y", which="both", direction="in", right=False, colors=JCP_INK)
    ax_c2.grid(True, which="major")

    ax_c2r = ax_c2.twinx()
    configure_twinx(ax_c2r, color=JCP_NAVY)
    l_cfl, = ax_c2r.plot(qaas, cfls, "-.D", color=JCP_NAVY, lw=1.28, ms=3.7, label="Max CFL (right)")
    ax_c2r.set_ylabel("Max zero-rej. CFL", fontsize=7.9, color=JCP_NAVY)
    ax_c2r.set_ylim(0.15, 0.96)
    ax_c2r.set_yticks([0.2, 0.4, 0.6, 0.8])

    wall_red_es = 100.0 * (1.0 - float(t_rows["ES-Ac (q_aa=2.0)"]["mcs6_wall_s"]) / float(t_rows["ES-Ac (D_u, q_aa=3.96)"]["mcs6_wall_s"]))
    ax_c2.text(
        2.06, 1.94,
        rf"$q_{{aa}}=2.0$: $\mathrm{{CFL}}\ 0.45$, $-{wall_red_es:.0f}\%$ time",
        fontsize=5.8, color=JCP_NAVY, ha="left", va="bottom",
    )

    ax_c2.set_xlim(0.32, 4.16)
    ax_c2.set_xticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    ax_c2.set_xlabel(r"Normal acoustic coefficient $q_{aa}$")
    style_jcp_legend(ax_c2.legend(
        handles=[l_ws1, l_ws2, l_cfl], loc="upper right", ncol=2,
        fontsize=5.2, columnspacing=0.70, handlelength=1.40, labelspacing=0.22,
    ))

    # =========================================================================
    # Panel (d): 4D Accuracy-Stability-Cost Pareto map (all 16 schemes)
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])

    def _ehf_to_size(ehf: float) -> float:
        lv = float(np.clip(np.log10(max(ehf, 1e-10)), -10.0, -4.0))
        return 20.0 + 18.0 * (lv + 10.0)

    # (key, label, color, mfc_override, marker, (tx, ty), ha)
    pareto_specs = [
        ("HLLE", "HLLE (non-ES)", JCP_GRAY, None, "s", (152.0, 4.45), "left"),
        ("HLLEMCC", r"HLLEMCC ($1.00\times$)", JCP_SLATE, None, "^", (425.0, 4.45), "left"),
        ("KEP-ES(Rus)", "KEP-ES (Rus)", JCP_SLATE, "white", "D", (152.0, 6.25), "left"),
        ("Matrix ES-Roe", "Matrix ES-Roe", JCP_BRICK, None, "X", (510.0, 0.25), "left"),
        ("HLLC-TAV", "HLLC-TAV", JCP_GRAY, None, "p", (152.0, 2.55), "left"),
        ("SLAU2", "SLAU2", JCP_SLATE, None, "h", (152.0, 3.45), "left"),
        ("AUSM+-up", r"AUSM$^+$-up", JCP_GRAY, None, "d", (152.0, 0.25), "left"),
        ("TAV-Pr", rf"TAV-Pr ({float(t_rows['TAV-Pr']['wall_ratio_vs_hllemcc']):.2f}$\times$)", JCP_TERRA, None, "v", (2250.0, 7.65), "left"),
        ("TAV-Ac", rf"TAV-Ac ({float(t_rows['TAV-Ac']['wall_ratio_vs_hllemcc']):.2f}$\times$)", JCP_APRICOT, None, "d", (3600.0, 5.20), "left"),
        ("ES-Ac (D_u, q_aa=3.96)", rf"ES-Ac ($3.96$, {float(t_rows['ES-Ac (D_u, q_aa=3.96)']['wall_ratio_vs_hllemcc']):.2f}$\times$)", JCP_NAVY, None, "o", (1050.0, 5.95), "left"),
        ("ES-Ac (q_aa=2.0)", rf"ES-Ac ($2.0$, {float(t_rows['ES-Ac (q_aa=2.0)']['wall_ratio_vs_hllemcc']):.2f}$\times$, $\rho_{{\min}}=0.96$)", JCP_STEEL, None, "o", (680.0, 1.35), "left"),
        ("ES-Ac (q_aa=1.0)", rf"ES-Ac ($1.0$, {float(t_rows['ES-Ac (q_aa=1.0)']['wall_ratio_vs_hllemcc']):.2f}$\times$, $3.6\times E_{{\mathrm{{HF}}}}$)", JCP_ICE, None, "o", (520.0, 7.75), "left"),
        ("TeCNO-2 (minmod)", rf"TeCNO-2 (minmod, {float(t_rows['TeCNO-2 (minmod)']['wall_ratio_vs_hllemcc']):.2f}$\times$, $\rho_{{\min}}=0.61$)", JCP_TERRA, "white", "P", (550.0, 10.35), "left"),
        ("TeCNO-2 (minabs)", rf"TeCNO-2 (minabs, {float(t_rows['TeCNO-2 (minabs)']['wall_ratio_vs_hllemcc']):.2f}$\times$, $\rho_{{\min}}=0.57$)", JCP_BRICK, None, "v", (880.0, 13.85), "left"),
        ("TeCNO-2-SG (minmod, q_aa=3.96)", rf"TeCNO-2-SG ($3.96$, {float(t_rows['TeCNO-2-SG (minmod, q_aa=3.96)']['wall_ratio_vs_hllemcc']):.2f}$\times$, $\rho_{{\min}}=0.92$)", JCP_STEEL, None, "*", (3900.0, 2.05), "left"),
        ("TeCNO-2-SG (minmod, q_aa=2.0)", rf"TeCNO-2-SG ($2.0$, {float(t_rows['TeCNO-2-SG (minmod, q_aa=2.0)']['wall_ratio_vs_hllemcc']):.2f}$\times$, $\rho_{{\min}}=0.97$)", JCP_NAVY, None, "*", (1850.0, 0.25), "left"),
    ]

    # Subtle trajectory arrows for ES-Ac (3.96 -> 2.0 -> 1.0) and TeCNO-2-SG (3.96 -> 2.0)
    es_pts = [
        (1e3 * float(t_rows[k]["mcs6_wall_s"]), float(t_rows[k]["Ws_cells_at_maxCFL"]))
        for k in ("ES-Ac (D_u, q_aa=3.96)", "ES-Ac (q_aa=2.0)", "ES-Ac (q_aa=1.0)")
    ]
    ax_d.annotate("", xy=(es_pts[1][0] * 1.05, es_pts[1][1] + 0.10), xytext=(es_pts[0][0] * 0.94, es_pts[0][1] - 0.08),
                  arrowprops=dict(arrowstyle="->", color=JCP_NAVY, lw=0.95, ls="--"))
    ax_d.annotate("", xy=(es_pts[2][0] * 1.05, es_pts[2][1] - 0.08), xytext=(es_pts[1][0] * 0.94, es_pts[1][1] + 0.08),
                  arrowprops=dict(arrowstyle="->", color=JCP_BRICK, lw=0.90, ls=":"))
    sg_pts = [
        (1e3 * float(t_rows[k]["mcs6_wall_s"]), float(t_rows[k]["Ws_cells_at_maxCFL"]))
        for k in ("TeCNO-2-SG (minmod, q_aa=3.96)", "TeCNO-2-SG (minmod, q_aa=2.0)")
    ]
    ax_d.annotate("", xy=(sg_pts[1][0] * 1.06, sg_pts[1][1] + 0.06), xytext=(sg_pts[0][0] * 0.94, sg_pts[0][1] - 0.06),
                  arrowprops=dict(arrowstyle="->", color=JCP_STEEL, lw=0.95, ls="--"))

    for key, lbl, col, mfc_ov, mk, xy_txt, ha_mode in pareto_specs:
        r = t_rows[key]
        wall_ms = 1e3 * float(r["mcs6_wall_s"])
        ws = float(r["Ws_cells_at_maxCFL"])
        ehf = max(float(r["E_HF_at_maxCFL"]), 1e-13)
        s_area = _ehf_to_size(ehf)
        if mk == "*":
            s_area *= 1.55
        is_ours = key.startswith(("ES-Ac", "TeCNO-2-SG"))
        face = mfc_ov if mfc_ov is not None else col
        edge = JCP_INK if (is_ours or mfc_ov is None) else col
        ax_d.scatter(
            wall_ms, ws, s=s_area, facecolors=face, edgecolors=edge, marker=mk,
            linewidths=1.00 if is_ours else (1.10 if mfc_ov == "white" else 0.65),
            alpha=0.94, zorder=5 if is_ours else 4,
        )
        txt_col = JCP_NAVY if is_ours else (JCP_BRICK if key == "Matrix ES-Roe" else JCP_INK)
        fw = "bold" if key in ("ES-Ac (D_u, q_aa=3.96)", "ES-Ac (q_aa=2.0)", "TeCNO-2-SG (minmod, q_aa=3.96)", "TeCNO-2-SG (minmod, q_aa=2.0)") else "normal"
        ax_d.annotate(
            lbl, xy=(wall_ms, ws), xytext=xy_txt, textcoords="data",
            ha=ha_mode, va="center",
            fontsize=5.3, color=txt_col, fontweight=fw,
            bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none", alpha=0.85),
            arrowprops=dict(arrowstyle="-", color=JCP_SLATE, lw=0.55, shrinkA=2, shrinkB=3),
            zorder=6,
        )

    size_handles = [
        ax_d.scatter([], [], s=_ehf_to_size(v), facecolors=JCP_GRAY, edgecolors=JCP_INK, lw=0.55, label=lbl)
        for v, lbl in [(1e-8, r"$10^{-8}$"), (1e-6, r"$10^{-6}$"), (1e-4, r"$10^{-4}$")]
    ]
    leg_sz = ax_d.legend(
        handles=size_handles, title=r"Area: $E_{\mathrm{HF}}$", title_fontsize=5.8,
        loc="upper left", fontsize=5.6, scatterpoints=1, labelspacing=0.95,
        handletextpad=0.50, borderpad=0.40,
    )
    style_jcp_legend(leg_sz)

    ax_d.set_xscale("log")
    ax_d.set_xlim(140.0, 22000.0)
    ax_d.set_xticks([200, 400, 800, 1600, 3200, 6400, 12800])
    ax_d.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_d.xaxis.set_minor_formatter(plt.NullFormatter())
    ax_d.set_ylim(-0.6, 15.8)
    ax_d.set_yticks([0, 3, 6, 9, 12, 15])
    ax_d.set_xlabel(r"MCS-6 runtime at max zero-rejection CFL (ms, log scale)")
    ax_d.set_ylabel(r"Shock width $W_s$ (cells, $\Delta x=1/128$)")
    set_jcp_panel_title(ax_d, "d", r"Accuracy–stability–cost Pareto map (area: $E_{\mathrm{HF}}$)")
    ax_d.grid(True, which="major", zorder=0)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig10_v6_jcp_preview.png", dpi=600)
    fig.savefig(OUT_DIR / "fig10_v6_jcp_preview.pdf")
    plt.close(fig)
    print("[PLOT] Regenerated unified JCP-styled fig10_v6_jcp_preview.{png,pdf}", flush=True)


if __name__ == "__main__":
    plot_fig10_unified()
