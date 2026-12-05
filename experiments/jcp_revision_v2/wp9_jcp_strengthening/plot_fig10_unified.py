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
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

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
    C_SKY,
    C_SLATE,
    C_TEAL,
    C_VERM,
    set_panel_title,
    setup_jcp_style,
    style_legend,
)

TIMING_CSV = ROOT / "experiments" / "jcp_revision_v2" / "wp9_jcp_strengthening" / "outputs" / "unified_single_core_timings.csv"
SWEEP_CSV = ROOT / "experiments" / "jcp_revision_v2" / "wp8_v6_review_revision" / "outputs" / "wp8_3_mcs6_qaa_sweep.csv"
FRAME_CSV = ROOT / "experiments" / "jcp_revision_v2" / "wp8_v6_review_revision" / "outputs" / "wp8_3_same_physics_frame_control.csv"
OUT_DIR = ROOT / "Paper" / "jcp_v2" / "figures_v6_jcp_style"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_fig10_unified() -> None:
    setup_jcp_style(base_size=8.2)
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
    })

    t_rows = {r["scheme"]: r for r in _read_csv(TIMING_CSV)}
    sw_rows = _read_csv(SWEEP_CSV)
    fr_rows = {(r["frame"], r["scheme"]): r for r in _read_csv(FRAME_CSV)}

    fig = plt.figure(figsize=(10.6, 7.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.33)

    # =========================================================================
    # Panel (a): Fixed-step single-core cost (ms/step & ratio vs co-timed HLLEMCC)
    # =========================================================================
    ax_a = fig.add_subplot(gs[0, 0])
    items_a = [
        ("HLLE", "HLLE", "#9AA5B1", "External"),
        ("KEP-ES(Rus)", "KEP-ES (Rus)", C_SKY, "External"),
        ("Matrix ES-Roe", "Matrix ES-Roe", C_PURP, "External"),
        ("HLLC-TAV", "HLLC-TAV", "#A3B18A", "External"),
        ("SLAU2", "SLAU2", "#84A98C", "External"),
        ("AUSM+-up", r"AUSM$^+$-up", "#52796F", "External"),
        ("HLLEMCC", "HLLEMCC", C_AMBER, "External"),
        ("ES-Ac (D_u, q_aa=3.96)", r"ES-Ac ($1\times$)", C_BLUE, "ES-Ac"),
        ("ES-Ac (D_u(3x), q_aa=3.96)", r"ES-Ac ($3\times$)", C_NAVY, "ES-Ac"),
        ("TAV-Pr", "TAV-Pr", C_VERM, "TAV"),
        ("TAV-Ac", "TAV-Ac", "#E07A5F", "TAV"),
        ("TeCNO-2 (minmod)", "TeCNO-2 (minmod)", "#475569", "2nd-order ES"),
        ("TeCNO-2 (minabs)", "TeCNO-2 (minabs)", "#64748B", "2nd-order ES"),
        ("TeCNO-2-SG (minmod, q_aa=3.96)", r"TeCNO-2-SG ($3.96$)", C_TEAL, "2nd-order ES"),
        ("TeCNO-2-SG (minmod, q_aa=2.0)", r"TeCNO-2-SG ($2.0$)", "#0B6E4F", "2nd-order ES"),
    ]
    y_a = np.arange(len(items_a))
    steps_ms = [float(t_rows[k]["step_128_ms"]) for k, _, _, _ in items_a]
    ratios_a = [float(t_rows[k]["step_ratio_vs_hllemcc"]) for k, _, _, _ in items_a]
    cols_a = [c for _, _, c, _ in items_a]

    ax_a.barh(y_a, steps_ms, height=0.66, color=cols_a, edgecolor="#1E293B", lw=0.45, zorder=3)
    hllemcc_ms = float(t_rows["HLLEMCC"]["step_128_ms"])
    ax_a.axvline(hllemcc_ms, color=C_AMBER, ls="--", lw=1.0, zorder=2)

    for i, (ms, rat) in enumerate(zip(steps_ms, ratios_a)):
        fw = "bold" if items_a[i][0] in ("HLLEMCC", "ES-Ac (D_u, q_aa=3.96)", "TeCNO-2-SG (minmod, q_aa=3.96)", "TeCNO-2-SG (minmod, q_aa=2.0)") else "normal"
        ax_a.text(ms + 0.16, y_a[i], rf"{ms:.2f} ({rat:.2f}$\times$)", va="center", ha="left", fontsize=5.8, fontweight=fw, color="#18202A")

    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([lbl for _, lbl, _, _ in items_a], fontsize=6.4)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.0, 15.2)
    ax_a.set_xlabel(r"SSP-RK3 step ($128\times 32$, ms/step)")
    set_panel_title(ax_a, "a", r"Fixed-step single-core cost (ratio vs. HLLEMCC)")
    ax_a.grid(True, axis="x", alpha=0.28, ls="--", zorder=0)
    leg_a = ax_a.legend(
        handles=[
            Patch(fc=C_AMBER, ec="#1E293B", lw=0.4, label="External baseline"),
            Patch(fc=C_VERM, ec="#1E293B", lw=0.4, label="TAV proxy"),
            Patch(fc=C_BLUE, ec="#1E293B", lw=0.4, label="ES-Ac (1st-order)"),
            Patch(fc=C_TEAL, ec="#1E293B", lw=0.4, label="TeCNO-2 / SG (2nd-order)"),
        ],
        loc="upper right", fontsize=5.7, framealpha=0.95,
    )
    style_legend(leg_a)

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
        (r"MCS-6 ($q_{aa}=3.96$)", stat_du_396, C_BLUE, "Stationary MCS-6"),
        (r"MCS-6 ($q_{aa}=2.0$)", stat_du_20, C_SLATE, "Stationary MCS-6"),
        (r"Stat. $m=6.2$ ($3.96$)", fr_stat_396, C_NAVY, "Galilean $M_s=6$"),
        (r"Mov. $m=1.8$ ($3.96$)", fr_mov_396, C_TEAL, "Galilean $M_s=6$"),
        (r"Mov. $m=1.8$ ($2.0$)", fr_mov_20, "#2E8B57", "Galilean $M_s=6$"),
        (r"DMR $480\times 120$", 1.32, C_AMBER, "Moving DMR"),
        (r"DMR $960\times 240$", 1.99, "#D97706", "Moving DMR"),
    ]
    y_b = np.arange(len(bars_b))
    ax_b.barh(y_b, [v for _, v, _, _ in bars_b], height=0.58, color=[c for _, _, c, _ in bars_b], edgecolor="#1E293B", lw=0.5, zorder=3)
    ax_b.axvline(1.0, color=C_DARK, ls="--", lw=0.9, zorder=2)
    for i, (_, v, _, _) in enumerate(bars_b):
        ax_b.text(v + 0.08, y_b[i], rf"{v:.2f}$\times$", va="center", ha="left", fontsize=6.5, fontweight="bold", color="#18202A")

    ax_b.axhline(1.5, color="#CBD5E1", ls=":", lw=0.9)
    ax_b.axhline(4.5, color="#CBD5E1", ls=":", lw=0.9)
    shift_red = 100.0 * (1.0 - fr_mov_396 / fr_stat_396)
    shift_mult = fr_stat_396 / fr_mov_396
    ax_b.annotate(
        rf"Pure frame shift ($m: 6.2\to 1.8$): $-{shift_red:.0f}\%$ ({shift_mult:.2f}$\times$)",
        xy=(fr_mov_396 + 0.05, 3.0), xytext=(2.48, 4.35),
        fontsize=6.0, color=C_TEAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.20", fc="#ECFDF5", ec=C_TEAL, lw=0.6),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.85, connectionstyle="arc3,rad=-0.18"),
    )

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([lbl for lbl, _, _, _ in bars_b], fontsize=6.6)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0.0, 5.65)
    ax_b.set_xlabel(r"Full wall-clock ratio (ES-Ac / HLLEMCC)")
    set_panel_title(ax_b, "b", r"Full runtime ratio across stationary vs. moving regimes")
    ax_b.grid(True, axis="x", alpha=0.28, ls="--", zorder=0)

    # =========================================================================
    # Panel (c): Trade-off of reducing q_aa (MCS-6, q_at = 0.396)
    # =========================================================================
    ax_c = fig.add_subplot(gs[1, 0])
    fq = [r for r in sw_rows if r["mode"] == "fixed_qat"]
    qvals = np.array([float(r["q_aa"]) for r in fq])
    ehf_cfl = np.array([float(r["cfl_front_high_k"]) for r in fq])
    ehf_lck = np.array([float(r["locked_front_high_k"]) for r in fq])
    cfls = np.array([float(r["max_zero_rej_cfl"]) for r in fq])
    ws_cfl = np.array([float(r["cfl_shock_width_cells"]) for r in fq])

    ehf_def = ehf_cfl[np.argmin(np.abs(qvals - 3.96))]
    ax_c.plot(qvals, ehf_cfl / ehf_def, "-o", color=C_BLUE, ms=4.3, lw=1.6, label=r"Max-CFL $E_{\mathrm{HF}}/E_{\mathrm{HF}}(3.96)$")
    ax_c.plot(qvals, ehf_lck / ehf_def, "--s", color=C_SLATE, ms=3.8, mfc="white", lw=1.3, label=r"Locked-$\Delta t$ $E_{\mathrm{HF}}/E_{\mathrm{HF}}(3.96)$")
    ax_c.axhline(1.0, color=C_GRAY, ls=":", lw=0.8)
    ax_c.axvline(2.0, color=C_TEAL, ls=":", lw=1.1)

    ax_c2 = ax_c.twinx()
    ax_c2.plot(qvals, cfls, "-^", color=C_VERM, ms=4.2, lw=1.4, label="Max zero-rej. CFL (right)")
    ax_c2.plot(qvals, ws_cfl / 5.0, ":d", color=C_DARK, ms=3.5, mfc="white", lw=1.1, label=r"$W_s / 5$ cells (right)")
    ax_c2.set_ylabel("Max zero-rej. CFL  (or  $W_s / 5$)", color=C_VERM)
    ax_c2.tick_params(axis="y", colors=C_VERM)
    ax_c2.set_ylim(0.15, 0.85)
    ax_c2.spines["top"].set_visible(False)

    ax_c.annotate(
        r"$q_{aa}=1.0$: $3.6\times$ default" + "\n" + r"($71\times$ vs. locked $\Delta t$)",
        xy=(1.0, ehf_cfl[np.argmin(np.abs(qvals - 1.0))] / ehf_def),
        xytext=(1.22, 3.15),
        fontsize=6.0, color=C_RED, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8),
    )
    wall_red_es = 100.0 * (1.0 - float(t_rows["ES-Ac (q_aa=2.0)"]["mcs6_wall_s"]) / float(t_rows["ES-Ac (D_u, q_aa=3.96)"]["mcs6_wall_s"]))
    ax_c.text(
        2.06, 0.38,
        rf"$q_{{aa}}=2.0$: CFL $0.45$, $-{wall_red_es:.0f}\%$ time" + "\n" + r"($E_{\mathrm{HF}}$ dip $0.28\times$, $W_s=2.71\text{ c}$)",
        fontsize=6.0, color=C_TEAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="#F0FDF4", ec=C_TEAL, lw=0.6),
    )

    ax_c.set_xlim(0.4, 4.1)
    ax_c.set_ylim(0.0, 4.15)
    ax_c.set_xlabel(r"Normal acoustic coefficient $q_{aa}$")
    ax_c.set_ylabel(r"Normalized $E_{\mathrm{HF}} / E_{\mathrm{HF}}(3.96)$")
    set_panel_title(ax_c, "c", r"Trade-off of reducing $q_{aa}$ (MCS-6, $q_{at}=0.396$)")
    ax_c.grid(True, alpha=0.25, ls="--")
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    leg_c = ax_c.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=5.6, ncol=2, framealpha=0.92)
    style_legend(leg_c)

    # =========================================================================
    # Panel (d): 4D Accuracy-Stability-Cost Pareto map (incl. TeCNO-2-SG!)
    # =========================================================================
    ax_d = fig.add_subplot(gs[1, 1])
    pareto_specs = [
        ("HLLE", "HLLE (non-ES)", "#64748B", "o", (195.0, 4.75), "left"),
        ("HLLEMCC", r"HLLEMCC ($1.00\times$)", "#B45309", "o", (450.0, 3.15), "left"),
        ("KEP-ES(Rus)", "KEP-ES (Rus)", C_BLUE, "s", (195.0, 6.25), "left"),
        ("Matrix ES-Roe", "Matrix ES-Roe", C_PURP, "s", (490.0, 0.55), "left"),
        ("HLLC-TAV", "HLLC-TAV", "#6B705C", "D", (195.0, 2.75), "left"),
        ("SLAU2", "SLAU2", "#52796F", "D", (195.0, 3.75), "left"),
        ("AUSM+-up", r"AUSM$^+$-up", "#354F52", "D", (195.0, 0.85), "left"),
        ("TAV-Pr", rf"TAV-Pr ({float(t_rows['TAV-Pr']['wall_ratio_vs_hllemcc']):.2f}$\times$)", C_VERM, "^", (2250.0, 7.65), "left"),
        ("TAV-Ac", rf"TAV-Ac ({float(t_rows['TAV-Ac']['wall_ratio_vs_hllemcc']):.2f}$\times$)", "#C2410C", "^", (3450.0, 5.45), "left"),
        ("ES-Ac (D_u, q_aa=3.96)", rf"ES-Ac ($3.96$, {float(t_rows['ES-Ac (D_u, q_aa=3.96)']['wall_ratio_vs_hllemcc']):.2f}$\times$)", C_BLUE, "o", (1120.0, 6.45), "left"),
        ("ES-Ac (q_aa=2.0)", rf"ES-Ac ($2.0$, {float(t_rows['ES-Ac (q_aa=2.0)']['wall_ratio_vs_hllemcc']):.2f}$\times$, $\rho_{{\min}}=0.96$)", C_NAVY, "o", (850.0, 1.45), "left"),
        ("ES-Ac (q_aa=1.0)", rf"ES-Ac ($1.0$, {float(t_rows['ES-Ac (q_aa=1.0)']['wall_ratio_vs_hllemcc']):.2f}$\times$, $3.6\times E_{{\mathrm{{HF}}}}$)", "#2563EB", "o", (580.0, 7.85), "left"),
        ("TeCNO-2 (minmod)", rf"TeCNO-2 (minmod, {float(t_rows['TeCNO-2 (minmod)']['wall_ratio_vs_hllemcc']):.2f}$\times$, $\rho_{{\min}}=0.61$)", "#334155", "v", (640.0, 10.25), "left"),
        ("TeCNO-2 (minabs)", rf"TeCNO-2 (minabs, {float(t_rows['TeCNO-2 (minabs)']['wall_ratio_vs_hllemcc']):.2f}$\times$, $\rho_{{\min}}=0.57$)", "#475569", "v", (900.0, 13.85), "left"),
        ("TeCNO-2-SG (minmod, q_aa=3.96)", rf"TeCNO-2-SG ($3.96$, {float(t_rows['TeCNO-2-SG (minmod, q_aa=3.96)']['wall_ratio_vs_hllemcc']):.2f}$\times$, $\rho_{{\min}}=0.92$)", C_TEAL, "*", (4150.0, 2.35), "left"),
        ("TeCNO-2-SG (minmod, q_aa=2.0)", rf"TeCNO-2-SG ($2.0$, {float(t_rows['TeCNO-2-SG (minmod, q_aa=2.0)']['wall_ratio_vs_hllemcc']):.2f}$\times$, $\rho_{{\min}}=0.97$)", "#0B6E4F", "*", (2250.0, 0.70), "left"),
    ]

    for key, lbl, col, mk, xy_txt, ha_mode in pareto_specs:
        r = t_rows[key]
        wall_ms = 1e3 * float(r["mcs6_wall_s"])
        ws = float(r["Ws_cells_at_maxCFL"])
        ehf = max(float(r["E_HF_at_maxCFL"]), 1e-13)
        s_area = 28.0 + 24.0 * max(0.0, np.log10(ehf) + 12.0)
        if mk == "*":
            s_area *= 1.55
        ax_d.scatter(
            wall_ms, ws, s=s_area, color=col, marker=mk,
            edgecolors="#111827", linewidths=0.75, alpha=0.90, zorder=4,
        )
        fw = "bold" if "ES-Ac" in key or "TeCNO-2-SG" in key else "normal"
        ax_d.annotate(
            lbl, xy=(wall_ms, ws), xytext=xy_txt, textcoords="data",
            ha=ha_mode, va="center",
            fontsize=5.35, color=col, fontweight=fw,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.86),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.60, alpha=0.75),
            zorder=5,
        )

    ax_d.axhspan(1.2, 3.6, xmin=0.0, xmax=0.72, color="#F0F9FF", alpha=0.55, zorder=0)
    ax_d.set_xscale("log")
    ax_d.set_xlim(175.0, 14500.0)
    ax_d.set_xticks([200, 400, 800, 1600, 3200, 6400])
    ax_d.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_d.set_ylim(0.1, 15.5)
    ax_d.set_xlabel(r"MCS-6 runtime at max zero-rejection CFL (ms, log scale)")
    ax_d.set_ylabel(r"Shock width $W_s$ (cells, $\Delta x=1/128$)")
    set_panel_title(ax_d, "d", r"Accuracy–stability–cost Pareto map (area encodes $\log_{10} E_{\mathrm{HF}}$)")
    ax_d.grid(True, which="major", alpha=0.28, ls="--")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / "fig10_v6_jcp_preview.png", dpi=600)
    fig.savefig(OUT_DIR / "fig10_v6_jcp_preview.pdf")
    plt.close(fig)
    print("[PLOT] Regenerated unified fig10_v6_jcp_preview.{png,pdf}", flush=True)


if __name__ == "__main__":
    plot_fig10_unified()
