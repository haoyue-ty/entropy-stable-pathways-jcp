"""Publication-grade 600 DPI JCP figure for Case-8 directional ablation (WP5 extension).

Outputs:
  Paper/jcp_v2/figures/fig_wp5d_directional_ablation.{png,pdf}
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

OUT_DATA = Path(__file__).resolve().parent / "outputs" / "directional_ablation"
FIG_DIR = Path(__file__).resolve().parents[3] / "Paper" / "jcp_v2" / "figures"

# Okabe-Ito colorblind-safe publication palette (matches plot_wp5_figures.py)
C_DARK = "#222222"
C_VERM = "#D55E00"
C_BLUE = "#0072B2"
C_TEAL = "#009E73"
C_PURP = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"


def setup_jcp_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.8,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.8,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "legend.fontsize": 7.4,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_series() -> dict[str, dict[str, np.ndarray]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with (OUT_DATA / "directional_ablation_timeseries.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            grouped[row["case"]].append(row)
    out: dict[str, dict[str, np.ndarray]] = {}
    for case, rows in grouped.items():
        cols = [k for k in rows[0].keys() if k != "case"]
        out[case] = {col: np.array([float(r[col]) for r in rows]) for col in cols}
    return out


def load_summary() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with (OUT_DATA / "directional_ablation_summary.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            name = row["case"]
            out[name] = {k: float(v) for k, v in row.items() if k != "case"}
    return out


def main() -> None:
    setup_jcp_style()
    ts = load_series()
    sm = load_summary()

    fig, axes = plt.subplots(2, 2, figsize=(7.6, 6.0), constrained_layout=True)

    # Panel (a): k=4 modal front energy evolution
    ax = axes[0, 0]
    styles_a = [
        ("Bu", C_DARK, "-", 1.8, r"$B_u$ ($q_{at}=0$)"),
        ("Du_xonly", C_VERM, "--", 1.5, r"$D_u$ $x$-only ($0.396,0$)"),
        ("Du_yonly", C_TEAL, "-.", 1.6, r"$D_u$ $y$-only ($0,0.396$)"),
        ("Du_both", C_BLUE, "-", 1.7, r"$D_u$ both ($0.396,0.396$)"),
        ("Du3x_xonly", C_AMBER, ":", 1.6, r"$D_u(3{\times})$ $x$-only"),
        ("Du3x_yonly", C_PURP, "--", 1.4, r"$D_u(3{\times})$ $y$-only"),
    ]
    for cname, col, ls, lw, lbl in styles_a:
        t = ts[cname]["time"]
        ek4 = np.maximum(ts[cname]["E_k4"], 1e-12)
        ax.semilogy(t, ek4, color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax.set_xlim(0.0, 0.08)
    ax.set_ylim(1.5e-7, 6.0e-5)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Seeded mode energy $E_{k=4}(t)$")
    ax.set_title(r"(a) Seeded $k=4$ front energy evolution")
    ax.grid(True, which="major", alpha=0.25, linewidth=0.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, ncol=1, handlelength=2.0)

    # Inset zoom near T = 0.08 showing x-only damping vs y-only/both
    axins = ax.inset_axes([0.11, 0.09, 0.40, 0.34])
    for cname, col, ls, lw, _ in styles_a[:4]:
        t = ts[cname]["time"]
        m = t >= 0.060
        axins.plot(t[m], ts[cname]["E_k4"][m] * 1e7, color=col, linestyle=ls, linewidth=lw * 0.9)
    axins.set_xlim(0.060, 0.080)
    axins.set_ylim(2.2, 7.2)
    axins.text(
        0.50, 0.87, r"$t\in[0.06,0.08]$ ($\times 10^{-7}$)",
        transform=axins.transAxes, ha="center", va="center", fontsize=6.6,
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85),
    )
    axins.tick_params(labelsize=6.4)
    axins.grid(True, alpha=0.25, linewidth=0.4)

    # Panel (b): Nonlinearly excited k=8 modal front energy evolution
    ax = axes[0, 1]
    styles_b = [
        ("Bu", C_DARK, "-", 1.9, r"$B_u$ ($q_{at}=0$)"),
        ("Du_xonly", C_VERM, "--", 1.6, r"$D_u$ $x$-only ($+7.2\%$)"),
        ("Du3x_xonly", C_AMBER, ":", 1.8, r"$D_u(3{\times})$ $x$-only ($+21.5\%$)"),
        ("Du_both", C_BLUE, "-", 1.7, r"$D_u$ both ($-41.9\%$)"),
        ("Du_yonly", C_TEAL, "-.", 1.6, r"$D_u$ $y$-only ($-46.6\%$)"),
        ("Du3x_both", C_SKY, "-", 1.6, r"$D_u(3{\times})$ both ($-77.8\%$)"),
        ("Du3x_yonly", C_PURP, "--", 1.5, r"$D_u(3{\times})$ $y$-only ($-84.2\%$)"),
    ]
    for cname, col, ls, lw, lbl in styles_b:
        t = ts[cname]["time"]
        ax.plot(t, ts[cname]["E_k8"] * 1e6, color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax.set_xlim(0.0, 0.08)
    ax.set_ylim(0.0, 3.05)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Harmonic energy $E_{k=8}(t)\;(\times 10^{-6})$")
    ax.set_title(r"(b) Nonlinear $k=8$ harmonic: $x$-face vs. $y$-face split")
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=1, handlelength=2.0)

    # Panel (c): Face-directional entropy production rates in Du_both and Du3x_both (semilogy, unclipped)
    ax = axes[1, 0]
    t = ts["Du_both"]["time"]
    ax.semilogy(t, np.maximum(ts["Du_both"]["dot_E_at_y"], 1e-6), color=C_TEAL, linestyle="-", linewidth=1.8,
                label=r"$D_u$ $y$-faces ($\dot E_{at,y}$, $79.7\%$)")
    ax.semilogy(t[1:], np.maximum(ts["Du_both"]["dot_E_at_x"][1:], 1e-6), color=C_VERM, linestyle="--", linewidth=1.6,
                label=r"$D_u$ $x$-faces ($\dot E_{at,x}$, $20.3\%$)")
    ax.semilogy(t, np.maximum(ts["Du3x_both"]["dot_E_at_y"], 1e-6), color=C_BLUE, linestyle="-", linewidth=1.5, alpha=0.88,
                label=r"$D_u(3{\times})$ $y$-faces ($77.7\%$)")
    ax.semilogy(t[1:], np.maximum(ts["Du3x_both"]["dot_E_at_x"][1:], 1e-6), color=C_AMBER, linestyle=":", linewidth=1.8,
                label=r"$D_u(3{\times})$ $x$-faces ($22.3\%$)")
    ax.set_xlim(0.0, 0.08)
    ax.set_ylim(1.5e-3, 2.8)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Directional dissipation rate $\dot E_{at,\alpha}(t)$")
    ax.set_title(r"(c) Finite-amplitude $y$-face activation (flux $O(\varepsilon^3)$, $\dot E_{at}\;O(\varepsilon^4)$)", fontsize=8.8)
    ax.grid(True, which="major", alpha=0.25, linewidth=0.5)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    ax.annotate(
        "Transverse $y$-faces carry\n"
        r"$79.7\%$ ($1{\times}$) / $77.7\%$ ($3{\times}$)" "\nof total $E_{at}$",
        xy=(0.020, float(ts["Du_both"]["dot_E_at_y"][np.argmin(np.abs(t - 0.020))])),
        xytext=(0.034, 0.048),
        fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_TEAL, lw=0.8, alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9),
    )

    # Panel (d): Terminal relative change vs Bu across x-only, y-only, both (1x and 3x)
    ax = axes[1, 1]
    case_order = ["Du_xonly", "Du_yonly", "Du_both", "Du3x_xonly", "Du3x_yonly", "Du3x_both"]
    xlabels = [
        "$x$-only\n(1×)", "$y$-only\n(1×)", "both\n(1×)",
        "$x$-only\n(3×)", "$y$-only\n(3×)", "both\n(3×)",
    ]
    x = np.arange(len(case_order))
    w = 0.26
    v_k4 = [sm[c]["dE_k4_pct"] for c in case_order]
    v_k8 = [sm[c]["dE_k8_pct"] for c in case_order]
    v_hf = [sm[c]["dE_HF_pct"] for c in case_order]

    b1 = ax.bar(x - w, v_k4, width=w, color=C_AMBER, edgecolor=C_DARK, linewidth=0.5, label=r"$\Delta E_{k=4}$")
    b2 = ax.bar(x, v_k8, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.5, label=r"$\Delta E_{k=8}$")
    b3 = ax.bar(x + w, v_hf, width=w, color=C_TEAL, edgecolor=C_DARK, linewidth=0.5, label=r"$\Delta E_{\mathrm{HF}}$")
    ax.axhline(0.0, color=C_DARK, linewidth=0.9)
    ax.axvline(2.5, color="#999999", linestyle="--", linewidth=0.8)

    for bar in b3:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 2.0 if h >= 0 else -2.5
        ax.text(
            bar.get_x() + bar.get_width() * 0.5,
            h + dy,
            f"{h:+.1f}%",
            ha="center",
            va=va,
            fontsize=6.8,
            fontweight="bold",
            color=C_VERM if h > 0 else C_DARK,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=7.6)
    ax.set_ylim(-106, 36)
    ax.set_ylabel(r"Relative change vs. $B_u$ (%)")
    ax.set_title(r"(d) Terminal modal & high-$k$ energy shift ($T=0.08$)")
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=3, columnspacing=0.8)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / "fig_wp5d_directional_ablation.png"
    pdf_path = FIG_DIR / "fig_wp5d_directional_ablation.pdf"
    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[PLOT] Saved {png_path} and {pdf_path}")


if __name__ == "__main__":
    main()
