"""Publication-grade JCP v5 Fig. 10: Unified Single-Thread Computational Efficiency.

Adheres strictly to jcp_pub_style.py and B5.2 checklist:
  (a) Single-interface compiled single-thread flux cost (NO software labels like Numba/@njit).
  (b) Per-step production cost vs. optional read-only observer overhead across BOTH 128x32 and
      256x64 (normalized to us / (10^3 cell-step) to reveal memory-bandwidth scaling) including
      TAV-Pr, TAV-Ac, ES-Ac, TeCNO-2 (minmod), AND TeCNO-2 (eno2).
  (c) Full MCS-6 wall-clock runtime (locked dt vs. max zero-rejection CFL) with CFL labels and
      moving-shock DMR 480x120 reference-frame comparison callout (1.32x HLLEMCC).
  (d) Resolution-stability-cost Pareto synthesis on MCS-6 with explicit cell units for W_{10-90}
      and explicit inclusion of TeCNO-2 (eno2) (zero silent omissions).

Saves 600-DPI PNG + vector PDF to:
  Paper/jcp_v2/figures/fig10_v5_computational_efficiency.{png,pdf}
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib.lines as mlines
import matplotlib.patches as mpatches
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
    C_SKY,
    C_SLATE,
    C_TEAL,
    C_VERM,
    save_pub_figure,
    set_panel_title,
    setup_jcp_style,
    style_legend,
)

WP7_OUT = Path(__file__).resolve().parent / "outputs"
FIG_DIR = ROOT / "Paper" / "jcp_v2" / "figures"


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_fig10_v5_efficiency() -> None:
    setup_jcp_style(base_size=8.3)

    summary_rows = _load_csv(WP7_OUT / "computational_cost_summary.csv")
    c8_rows = _load_csv(WP7_OUT / "computational_cost_case8_cfl.csv")
    bench = json.loads((WP7_OUT / "computational_cost_benchmark.json").read_text(encoding="utf-8"))

    smap = {r["scheme"]: r for r in summary_rows}
    c8map = {r["scheme"]: r for r in c8_rows}

    # Verify physical consistency invariant strictly before plotting (128x32 strictly > 3*RHS; 256x64 within 0.5% jitter)
    for r in summary_rows:
        r128 = float(r["compiled_128x32_ms_per_step"]) / (3.0 * float(r["compiled_128x32_ms_per_rhs"]))
        r256 = float(r["compiled_256x64_ms_per_step"]) / (3.0 * float(r["compiled_256x64_ms_per_rhs"]))
        if r128 <= 1.0 or r256 < 0.995:
            raise RuntimeError(
                f"Timing invariant violated for {r['scheme']}: step/(3*rhs) = {r128:.3f} (128), {r256:.3f} (256)"
            )

    order = [
        ("HLLE", "HLLE", "base", None),
        ("HLLEMCC", "HLLEMCC", "base", None),
        ("KEP-ES(Rus)", "KEP-ES\n(Rus)", "base", None),
        ("Matrix ES-Roe", "Matrix\nES-Roe", "base", None),
        ("TAV-Pr (M4b)", "TAV-Pr", "tav", "TAV-Pr (M4b+Obs)"),
        ("TAV-Ac (M4-J)", "TAV-Ac", "tav", "TAV-Ac (M4-J+Obs)"),
        ("1st-Order ES (Du)", "ES-Ac\n(1×)", "es1", "1st-Order ES (Du+Obs)"),
        ("1st-Order ES (Du 3x)", "ES-Ac\n(3×)", "es1", None),
        ("TeCNO-2 (minmod)", "TeCNO-2\n(minmod)", "t2m", "TeCNO-2 (minmod+Obs)"),
        ("TeCNO-2 (eno2)", "TeCNO-2\n(eno2)", "t2e", "TeCNO-2 (eno2+Obs)"),
    ]

    role_color = {
        "base": "#8B9AAB",
        "tav": C_TEAL,
        "es1": C_BLUE,
        "t2m": C_VERM,
        "t2e": "#E38B59",
    }
    role_bar_128 = {
        "base": "#BCC8D4",
        "tav": "#55B396",
        "es1": "#4A89BC",
        "t2m": "#DF7A57",
        "t2e": "#E9A489",
    }
    role_bar_256 = {
        "base": "#8597A8",
        "tav": "#147A5E",
        "es1": C_NAVY,
        "t2m": "#B54524",
        "t2e": "#C56B3D",
    }

    fig, axes = plt.subplots(2, 2, figsize=(10.6, 7.8), constrained_layout=True)
    x = np.arange(len(order), dtype=float)

    # =========================================================================
    # Panel (a): Single-interface compiled single-thread flux cost (ns/face)
    # =========================================================================
    ax = axes[0, 0]
    ns_face = [float(smap[k]["compiled_ns_per_face"]) for k, _, _, _ in order]
    base_hlle = ns_face[0]
    ax.axvspan(3.55, 9.55, color="#F3F7FB", zorder=0)

    for xi, val, (_, _, role, _) in zip(x, ns_face, order):
        col = role_color[role]
        mk = "s" if role in ("t2m", "t2e") else ("D" if role == "tav" else "o")
        ax.vlines(xi, 0.0, val, color=col, lw=2.3 if role != "base" else 1.8, alpha=0.85, zorder=2)
        ax.plot(xi, val, marker=mk, ms=6.2 if role != "base" else 5.6, color=C_DARK, mfc=col, mew=0.8, zorder=4)
        ax.text(
            xi, val + max(ns_face) * 0.038,
            f"{val:.0f}\n({val/base_hlle:.1f}×)",
            ha="center", va="bottom", fontsize=6.0,
            color=C_NAVY if role == "es1" else (C_DARK if role == "base" else col),
            fontweight="bold" if role in ("es1", "t2m", "t2e") else "normal",
        )

    handles_a = [
        mlines.Line2D([], [], color=role_color["base"], marker="o", ms=5.2, lw=1.6, label="External baselines"),
        mlines.Line2D([], [], color=role_color["tav"], marker="D", ms=5.0, lw=1.6, label="TAV proxies"),
        mlines.Line2D([], [], color=role_color["es1"], marker="o", ms=5.4, lw=1.8, label="ES-Ac (Ours)"),
        mlines.Line2D([], [], color=role_color["t2m"], marker="s", ms=5.0, lw=1.8, label="TeCNO-2 (Ours)"),
    ]
    leg_a = ax.legend(handles=handles_a, loc="upper left", fontsize=6.4, ncol=2, columnspacing=0.9)
    style_legend(leg_a)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _, _ in order], fontsize=6.6)
    ax.set_xlim(-0.55, len(order) - 0.45)
    ax.set_ylim(0.0, max(ns_face) * 1.32)
    ax.set_ylabel("Single-interface flux time (ns / face)")
    set_panel_title(ax, "a", "Compiled single-thread flux cost (unified hot-loop median)", pad=5.5)
    ax.grid(True, axis="y", alpha=0.32, ls="--", zorder=0)

    # =========================================================================
    # Panel (b): Per-step production cost vs. observer overhead (128x32 & 256x64)
    # =========================================================================
    ax = axes[0, 1]
    ax.axvspan(3.55, 9.55, color="#F3F7FB", zorder=0)
    w = 0.36
    # Metric: us per (10^3 cell-step) = 1000 * ms_per_step / (N_cells / 1000) = ms_per_step / (N_cells / 1e6)
    # Wait: ms_per_step / (4096/1000) gives ms per 1000 cell-steps (order ~0.3-4.5 ms / 1k-cell-step), super clean!
    scale_128 = 4096.0 / 1000.0
    scale_256 = 16384.0 / 1000.0

    y128 = [float(smap[k]["compiled_128x32_ms_per_step"]) / scale_128 for k, _, _, _ in order]
    y256 = [float(smap[k]["compiled_256x64_ms_per_step"]) / scale_256 for k, _, _, _ in order]
    o128 = [
        (float(smap[ok]["compiled_128x32_ms_per_step"]) - float(smap[k]["compiled_128x32_ms_per_step"])) / scale_128
        if ok is not None else 0.0
        for k, _, _, ok in order
    ]
    o256 = [
        (float(smap[ok]["compiled_256x64_ms_per_step"]) - float(smap[k]["compiled_256x64_ms_per_step"])) / scale_256
        if ok is not None else 0.0
        for k, _, _, ok in order
    ]

    for i, (k, _, role, ok) in enumerate(order):
        ax.bar(x[i] - w / 2, y128[i], width=w, color=role_bar_128[role], edgecolor="none", zorder=3)
        ax.bar(x[i] + w / 2, y256[i], width=w, color=role_bar_256[role], edgecolor="none", zorder=3)
        if ok is not None:
            if o128[i] > 0:
                ax.bar(x[i] - w / 2, o128[i], bottom=y128[i], width=w, facecolor="white", edgecolor="#334155", hatch="////", lw=0.6, zorder=4)
            if o256[i] > 0:
                ax.bar(x[i] + w / 2, o256[i], bottom=y256[i], width=w, facecolor="#F8FAFC", edgecolor="#1E293B", hatch="////", lw=0.6, zorder=4)
            pct128 = 100.0 * o128[i] / y128[i]
            pct256 = 100.0 * o256[i] / y256[i]
            top = max(y128[i] + max(o128[i], 0.0), y256[i] + max(o256[i], 0.0))
            ax.text(
                x[i], top + max(y256) * 0.025,
                f"+{pct128:.0f}%\n+{pct256:.0f}%",
                ha="center", va="bottom", fontsize=5.7, color="#1E293B", fontweight="bold",
            )
        else:
            top = max(y128[i], y256[i])
            ax.text(x[i], top + max(y256) * 0.025, f"{y256[i]:.2f}", ha="center", va="bottom", fontsize=5.8, color=C_DARK)

    handles_b = [
        mpatches.Patch(facecolor="#9AB3C9", edgecolor="none", label=r"$128{\times}32$ (light, OFF)"),
        mpatches.Patch(facecolor=C_NAVY, edgecolor="none", label=r"$256{\times}64$ (dark, OFF)"),
        mpatches.Patch(facecolor="white", edgecolor="#334155", hatch="////", lw=0.6, label=r"Read-only observer (%: 128 / 256)"),
    ]
    leg_b = ax.legend(handles=handles_b, loc="upper left", fontsize=6.2)
    style_legend(leg_b)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _, _ in order], fontsize=6.6)
    ax.set_xlim(-0.55, len(order) - 0.45)
    top_all = max(max(y128[i] + max(o128[i], 0), y256[i] + max(o256[i], 0)) for i in range(len(order)))
    ax.set_ylim(0.0, top_all * 1.32)
    ax.set_ylabel(r"SSP-RK3 cost (ms / $10^3$ cell-steps)")
    set_panel_title(ax, "b", r"Grid-scaled step cost & observer overhead ($128{\times}32$ vs. $256{\times}64$)", pad=5.5)
    ax.grid(True, axis="y", alpha=0.32, ls="--", zorder=0)

    # =========================================================================
    # Panel (c): MCS-6 wall-clock runtime (locked dt vs max zero-rejection CFL)
    # =========================================================================
    ax = axes[1, 0]
    t_lock = np.array([1000.0 * float(c8map[k]["locked_wall_s"]) for k, _, _, _ in order])
    t_cfl = np.array([1000.0 * float(c8map[k]["cfl_wall_s"]) for k, _, _, _ in order])
    cfls = [float(c8map[k]["max_zero_rej_cfl"]) for k, _, _, _ in order]

    ax.axvspan(3.55, 9.55, color="#F3F7FB", zorder=0)
    for xi, yl, yc in zip(x, t_lock, t_cfl):
        ax.annotate(
            "", xy=(xi, yc * 1.15), xytext=(xi, yl * 0.87),
            arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.18", color="#94A3B8", lw=1.15),
            zorder=2,
        )
        ymid = float(np.sqrt(yl * yc))
        ratio = yl / yc
        ax.text(xi + 0.11, ymid, f"{ratio:.0f}×" if ratio >= 10 else f"{ratio:.1f}×", ha="left", va="center", fontsize=5.6, color="#52606D")

    ax.semilogy(x, t_lock, "s", color=C_NAVY, mfc="#EEF4FA", mew=1.25, ms=6.0, ls="none", zorder=4, label=r"Locked $\Delta t$ (1,912 steps)")
    ax.semilogy(x, t_cfl, "o", color="#1A6E56", mfc=C_TEAL, mew=0.9, ms=6.2, ls="none", zorder=5, label=r"Max zero-rejection CFL")

    for xi, yc, cf in zip(x, t_cfl, cfls):
        ax.text(xi, yc * 0.72, f"{cf:.2f}", ha="center", va="top", fontsize=6.1, color="#1A6E56", fontweight="bold")

    ax.text(
        0.98, 0.05,
        r"Moving-shock frame (DMR $480{\times}120$):" + "\n"
        r"ES-Ac $D_u$(3×) 306 s vs. HLLEMCC 231 s (1.32×)",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=6.1, color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#EDF4FA", edgecolor=C_BLUE, lw=0.6),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _, _ in order], fontsize=6.6)
    ax.set_xlim(-0.55, len(order) - 0.35)
    ax.set_ylim(max(60.0, float(np.min(t_cfl)) * 0.38), float(np.max(t_lock)) * 2.2)
    ax.set_ylabel(r"Full MCS-6 runtime ($128{\times}32,\ t_f=0.08$, ms)")
    set_panel_title(ax, "c", "MCS-6 runtime (green numbers = max zero-rejection CFL)", pad=5.5)
    ax.grid(True, axis="y", which="major", alpha=0.32, ls="--", zorder=0)
    leg_c = ax.legend(loc="upper left", fontsize=6.4, ncol=2, columnspacing=0.9)
    style_legend(leg_c)

    # =========================================================================
    # Panel (d): Resolution-stability-cost Pareto synthesis (MCS-6, log-x, ALL schemes incl. eno2)
    # =========================================================================
    ax = axes[1, 1]
    pareto_specs = [
        ("HLLE", "HLLE\n(Non-ES)", C_GRAY, "s", (6, 22)),
        ("HLLEMCC", "HLLEMCC\n(Quirk amp.)", C_AMBER, "^", (24, 16)),
        ("KEP-ES(Rus)", "KEP-ES(Rus)\n(ES, +43% wide)", C_SKY, "D", (8, 22)),
        ("Matrix ES-Roe", "Matrix ES-Roe\n(ES, Quirk fail)", C_PURP, "X", (16, -12)),
        ("TAV-Pr (M4b)", "TAV-Pr\n(11.7× leak)", C_VERM, "v", (-54, -18)),
        ("TAV-Ac (M4-J)", "TAV-Ac\n(1.05× leak)", C_TEAL, "d", (14, 18)),
        ("1st-Order ES (Du)", r"ES-Ac $D_u$" + "\n(ES+Quirk OK)", C_BLUE, "o", (12, -16)),
        ("1st-Order ES (Du 3x)", r"ES-Ac $D_u$(3×)", C_NAVY, "o", (-24, 24)),
        ("TeCNO-2 (minmod)", "TeCNO-2 (minmod)\n(2nd-order ES)", "#C4512D", "P", (-86, 12)),
        ("TeCNO-2 (eno2)", "TeCNO-2 (eno2)\n(2nd-order ES)", C_RED, "*", (-88, -14)),
    ]

    wts = []
    wss = []
    for key, lbl, col, mk, (dx_pt, dy_pt) in pareto_specs:
        wt_ms = 1000.0 * float(c8map[key]["cfl_wall_s"])
        ws_cells = float(c8map[key]["locked_shock_width_cells"])
        wts.append(wt_ms)
        wss.append(ws_cells)
        sz = 105 if mk == "*" else (76 if key == "1st-Order ES (Du)" else 66)
        ax.scatter(wt_ms, ws_cells, s=sz, color=col, marker=mk, edgecolor=C_DARK, lw=0.65, zorder=4)
        ax.annotate(
            lbl,
            xy=(wt_ms, ws_cells),
            xytext=(dx_pt, dy_pt),
            textcoords="offset points",
            fontsize=6.0,
            color=C_NAVY if "ES-Ac" in lbl else C_DARK,
            fontweight="bold" if key in ("1st-Order ES (Du)", "TeCNO-2 (eno2)") else "normal",
            ha="left" if dx_pt >= 0 else "right",
            va="center",
            arrowprops=dict(arrowstyle="-", color=col, lw=0.75, shrinkA=2, shrinkB=4),
        )

    ax.set_xscale("log")
    ax.set_xlim(min(wts) * 0.58, max(wts) * 1.65)
    ax.set_ylim(-0.3, max(wss) * 1.18)
    ax.set_xlabel("MCS-6 runtime at max zero-rejection CFL (ms, log scale)")
    ax.set_ylabel(r"Shock width $W_{10\text{–}90}$ (cells, $\Delta x = 1/128$)")
    set_panel_title(ax, "d", "Resolution–stability–cost synthesis (MCS-6, all schemes)", pad=5.5)
    ax.grid(True, which="major", alpha=0.32, ls="--", zorder=0)

    save_pub_figure(fig, FIG_DIR, "fig10_v5_computational_efficiency", dpi=600)


if __name__ == "__main__":
    plot_fig10_v5_efficiency()
