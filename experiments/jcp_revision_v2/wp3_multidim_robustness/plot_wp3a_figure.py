"""Publication-grade JCP figure for WP3A: Quirk (1994) Odd-Even Decoupling.

Run in Conda analysis-env.  Saves 600-DPI PNG + vector PDF to:
  Paper/jcp_v2/figures/fig_wp3a_quirk1994_odd_even.{png,pdf}
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

WP3A_OUT = Path(__file__).resolve().parent / "wp3a_quirk" / "outputs"
FIG_DIR = Path(__file__).resolve().parents[3] / "Paper" / "jcp_v2" / "figures"

# Okabe-Ito colorblind-safe publication palette (consistent with WP2/WP4/WP5)
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_PURP = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_DARK = "#222222"
C_GRAY = "#777777"


def setup_jcp_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.4,
        "axes.titlesize": 8.8,
        "axes.labelsize": 8.4,
        "xtick.labelsize": 7.6,
        "ytick.labelsize": 7.6,
        "legend.fontsize": 6.8,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.45,
        "lines.markersize": 4.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_wp3a() -> None:
    rows = load_csv(WP3A_OUT / "wp3a_quirk1994_summary.csv")
    traces = np.load(WP3A_OUT / "wp3a_traces.npz")
    fields = np.load(WP3A_OUT / "wp3a_fields.npz")

    by_key = {(r["grid"], float(r["delta_y"]), r["label"]): r for r in rows}

    fig = plt.figure(figsize=(9.2, 6.9))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.38, height_ratios=[1.12, 1.0])

    # =========================================================================
    # Panel (a): 4-strip 2D density contours in shock window (400x20, dy=1e-3, T=55)
    # =========================================================================
    inner_a = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=outer[0, 0], hspace=0.22)
    strip_specs = [
        ("Roe_HH", r"Roe-HH ($W_s=56.2$, collapse)", "400x20_dy1e-03_Roe_HH__rho"),
        ("ES_Roe_M6", r"Matrix ES-Roe (M6, strictly ES; collapse)", "400x20_dy1e-03_ES_Roe_M6__rho"),
        ("HLLEMCC", r"HLLEMCC ($\mathrm{ptp}_y\rho=0.124$, $W_s=5.80$)", "400x20_dy1e-03_HLLEMCC__rho"),
        ("D_u", r"$D_u$ (ours, $\mathrm{ptp}_y\rho=1.02\times 10^{-3}$, $W_s=4.79$)", "400x20_dy1e-03_D_u__rho"),
    ]
    x_lo, x_hi = 305, 375
    im_ref = None
    axes_a = []
    for idx, (lbl, title_txt, fkey) in enumerate(strip_specs):
        ax = fig.add_subplot(inner_a[idx, 0])
        axes_a.append(ax)
        rho = fields[fkey][:, x_lo:x_hi]
        im = ax.imshow(
            rho, origin="lower", aspect="auto",
            extent=[x_lo, x_hi, 0, 20],
            cmap="viridis", vmin=1.2, vmax=7.8, interpolation="nearest",
        )
        im_ref = im
        ax.axhline(10.0, color="white", ls=":", lw=0.65, alpha=0.75)
        ax.set_yticks([0, 10, 20])
        ax.set_yticklabels(["0", "10", "20"] if idx in (0, 3) else ["", "10", ""], fontsize=6.6)
        ax.text(
            0.015, 0.86, title_txt, transform=ax.transAxes,
            fontsize=6.4, color="white", fontweight="bold", va="top",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="#111111", alpha=0.70, edgecolor="none"),
        )
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.6)
        if idx < 3:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(r"Axial coordinate $x$ (cells)")
        if idx == 0:
            ax.set_title(r"$\mathbf{(a)}$  Mach-6 shock density ($400\times 20,\ \delta_y=10^{-3},\ T=55$)", loc="left", pad=6)
        if idx == 1:
            ax.set_ylabel(r"$y$ (cells)", labelpad=2)

    cbar = fig.colorbar(im_ref, ax=axes_a, location="right", pad=0.022, fraction=0.042, shrink=0.96)
    cbar.set_label(r"Density $\rho$", fontsize=7.4, labelpad=2)
    cbar.ax.tick_params(labelsize=6.6)

    # =========================================================================
    # Panel (b): Time evolution of transverse density span on 400x20 & 800x20
    # =========================================================================
    ax_b = fig.add_subplot(outer[0, 1])
    curves_b = [
        ("400x20_dy1e-06_ES_Roe_M6", r"ES-Roe ($400\times 20,\ \delta_y=10^{-6}$)", C_PURP, "-", 1.6),
        ("400x20_dy1e-06_Roe_HH", r"Roe-HH ($400\times 20,\ \delta_y=10^{-6}$)", C_VERM, "--", 1.5),
        ("800x20_dy1e-03_HLLEMCC", r"HLLEMCC ($800\times 20,\ 10^{-3}$)", C_AMBER, "-.", 1.5),
        ("400x20_dy1e-06_HLLEMCC", r"HLLEMCC ($400\times 20,\ 10^{-6}$)", C_AMBER, ":", 1.3),
        ("800x20_dy1e-03_D_u", r"$D_u$ ($800\times 20,\ 10^{-3}$)", C_BLUE, "-", 1.8),
        ("800x20_dy1e-03_HLLE", r"HLLE ($800\times 20,\ 10^{-3}$)", C_GRAY, "--", 1.25),
        ("400x20_dy1e-06_D_u", r"$D_u$ ($400\times 20,\ 10^{-6}$)", C_TEAL, "-", 1.6),
    ]
    for key, lbl, col, ls, lw in curves_b:
        t_arr = traces[f"{key}__t"]
        y_arr = np.maximum(traces[f"{key}__yspan_rho"], 1.0e-12)
        mask = t_arr > 0.0
        ax_b.semilogy(t_arr[mask], y_arr[mask], color=col, ls=ls, lw=lw, label=lbl)

    ax_b.axvline(55.0, color=C_DARK, ls=":", lw=0.8, alpha=0.65)
    ax_b.text(57.2, 4.2, r"$T=55$" + "\n(330 cells)", fontsize=6.4, color=C_DARK, alpha=0.85, va="top")
    ax_b.set_xlim(0.0, 118.0)
    ax_b.set_ylim(2.0e-7, 2.8e3)
    ax_b.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1])
    ax_b.set_xlabel(r"Time $t$ ($x_s = 20 + 6t$)")
    ax_b.set_ylabel(r"Max transverse density span $\max_x\,\mathrm{ptp}_y(\rho)$")
    ax_b.set_title(r"$\mathbf{(b)}$  Odd-even perturbation growth (330 vs. 690 cells)", loc="left", pad=6)
    ax_b.grid(True, which="major", alpha=0.25, ls="--")
    leg_b = ax_b.legend(
        frameon=True, facecolor="white", framealpha=0.95, edgecolor="#D0D7DE",
        loc="upper center", bbox_to_anchor=(0.50, 0.99),
        fontsize=5.65, ncol=2, columnspacing=0.9, labelspacing=0.25,
        handlelength=1.65, handletextpad=0.42, borderpad=0.32,
    )
    leg_b.get_frame().set_linewidth(0.6)

    # =========================================================================
    # Panel (c): Shock sharpness vs. front distortion Pareto frontier (400x20, dy=1e-3)
    # =========================================================================
    ax_c = fig.add_subplot(outer[1, 0])
    qaa_pts = [
        ("qaa0.5_qat0.396", r"$q_{aa}=0.5$"),
        ("qaa1_qat0.396", r"$1.0$"),
        ("qaa2_qat0.396", r"$2.0$"),
        ("D_u", r"$D_u\ (3.96)$"),
        ("A_u", r"$A_u\ (13.2)$"),
    ]
    ws_ours = [float(by_key[("400x20", 1e-3, k)]["shock_width_10_90_cells"]) for k, _ in qaa_pts]
    rms_ours = [float(by_key[("400x20", 1e-3, k)]["front_rms_cells"]) for k, _ in qaa_pts]
    ax_c.semilogy(ws_ours[:-1], rms_ours[:-1], "-o", color=C_BLUE, lw=1.6, ms=5.2, label=r"Acoustic ES ($q_{at}=0.396$)")
    ax_c.semilogy([ws_ours[-1]], [rms_ours[-1]], "s", color=C_SKY, mec=C_DARK, mew=0.6, ms=5.8, label=r"$A_u\ (q_{aa}=13.2,\,0)$")

    # External baselines with clean non-overlapping callouts
    ext_specs = [
        ("HLLE", "HLLE", C_GRAY, "D", (8.2, 1.3e-4)),
        ("HLLEMCC", "HLLEMCC", C_AMBER, "^", (8.2, 1.1e-2)),
        ("ES_Roe_M6", "ES-Roe\n(strictly ES)", C_PURP, "X", (16.5, 0.90)),
        ("Roe_HH", "Roe-HH", C_VERM, "P", (33.5, 0.16)),
    ]
    for k, lbl, col, mk, (tx, ty) in ext_specs:
        r = by_key[("400x20", 1e-3, k)]
        w_val = float(r["shock_width_10_90_cells"])
        rms_val = float(r["front_rms_cells"])
        ax_c.semilogy([w_val], [rms_val], marker=mk, color=col, mec=C_DARK, mew=0.55, ms=6.8, ls="none")
        ax_c.annotate(
            lbl, xy=(w_val, rms_val), xytext=(tx, ty),
            fontsize=6.7, color=col, fontweight="bold", va="center",
            arrowprops=dict(arrowstyle="->", color=col, lw=0.7, alpha=0.8),
        )

    ax_c.annotate(
        r"$q_{aa}=0.5$" + "\n" + r"($W_s=3.67$)",
        xy=(ws_ours[0], rms_ours[0]), xytext=(2.72, 1.5e-3),
        fontsize=6.5, color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.7),
    )
    ax_c.annotate(
        r"$A_u$", xy=(ws_ours[-1], rms_ours[-1]), xytext=(8.2, 2.6e-5),
        fontsize=6.5, color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_SKY, lw=0.7),
    )
    ax_c.annotate(
        r"$D_u$ ($W_s=4.79$, $\mathrm{RMS}=1.8\times 10^{-6}$)",
        xy=(ws_ours[3], rms_ours[3]), xytext=(8.5, 1.7e-6),
        fontsize=6.5, color=C_BLUE, fontweight="bold", va="center",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.75),
    )
    ax_c.set_xscale("log")
    ax_c.set_xticks([3, 4, 5, 6, 10, 20, 40, 60])
    ax_c.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_c.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_c.set_xlim(2.55, 74.0)
    ax_c.set_ylim(5.5e-7, 28.0)
    ax_c.set_xlabel(r"Mean 10–90% shock width $W_s$ (cells, log scale)")
    ax_c.set_ylabel(r"Shock-front position RMS (cells)")
    ax_c.set_title(r"$\mathbf{(c)}$  Sharpness vs. front flatness ($400\times 20,\ \delta_y=10^{-3}$)", loc="left", pad=6)
    ax_c.grid(True, which="major", alpha=0.25, ls="--")
    ax_c.legend(frameon=True, facecolor="white", framealpha=0.9, edgecolor="#cccccc", loc="upper left", fontsize=6.6)

    # =========================================================================
    # Panel (d): Monotonic max|v| damping by q_at across q_aa (shaded suppression envelope + drop arrows)
    # =========================================================================
    ax_d = fig.add_subplot(outer[1, 1])
    B_NAVY = "#2B5B84"
    B_SLATE = "#5B8DB8"
    B_MIST_LINE = "#8FA6BC"
    B_CORAL_TXT = "#C05736"

    qaa_groups = [
        ("0.5", "qaa0.5_qat0", "qaa0.5_qat0.396", "qaa0.5_qat1.188"),
        ("1.0", "qaa1_qat0", "qaa1_qat0.396", "qaa1_qat1.188"),
        ("2.0", "qaa2_qat0", "qaa2_qat0.396", "qaa2_qat1.188"),
        ("3.96\n($B_u/D_u$)", "B_u", "D_u", "D_u_3x"),
    ]
    x_g = np.arange(len(qaa_groups))
    v_q0 = np.array([1e5 * float(by_key[("400x20", 1e-3, g[1])]["max_abs_v"]) for g in qaa_groups])
    v_q1 = np.array([1e5 * float(by_key[("400x20", 1e-3, g[2])]["max_abs_v"]) for g in qaa_groups])
    v_q3 = np.array([1e5 * float(by_key[("400x20", 1e-3, g[3])]["max_abs_v"]) for g in qaa_groups])

    # Shaded monotonic suppression ribbon between q_at=0 and q_at=1.188 (3x)
    ax_d.fill_between(x_g, v_q3, v_q0, color="#D8E8F4", alpha=0.58, zorder=1)
    ax_d.plot(x_g, v_q0, "--o", color=B_MIST_LINE, mfc="white", mew=1.35, ms=5.8, lw=1.45, zorder=3, label=r"$q_{at}=0$")
    ax_d.plot(x_g, v_q1, "-s", color=B_SLATE, mfc=B_SLATE, ms=5.4, lw=1.55, zorder=4, label=r"$q_{at}=0.396$")
    ax_d.plot(x_g, v_q3, "-o", color=B_NAVY, mfc=B_NAVY, ms=5.8, lw=1.75, zorder=5, label=r"$q_{at}=1.188$ (3×)")

    for i in range(len(qaa_groups)):
        pct = 100.0 * (v_q3[i] - v_q0[i]) / v_q0[i]
        # Crisp vertical drop indicator slightly offset to right of each q_aa column
        ax_d.annotate(
            "", xy=(x_g[i] + 0.13, v_q3[i] + 0.03), xytext=(x_g[i] + 0.13, v_q0[i] - 0.03),
            arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.18", color=B_CORAL_TXT, lw=1.05),
            zorder=4,
        )
        ax_d.text(
            x_g[i], v_q3[i] - 0.14, f"{pct:.1f}%",
            ha="center", va="top", fontsize=6.4, color=B_CORAL_TXT, fontweight="bold",
        )

    ax_d.set_xticks(x_g)
    ax_d.set_xticklabels([g[0] for g in qaa_groups], fontsize=7.4)
    ax_d.set_xlabel(r"Normal acoustic coefficient $q_{aa}$")
    ax_d.set_ylabel(r"Peak transverse velocity $\max|v|\times 10^{5}$")
    ax_d.set_xlim(-0.38, 3.45)
    ax_d.set_ylim(3.05, 6.45)
    ax_d.set_title(r"$\mathbf{(d)}$  Cross-modal $q_{at}$ damping & self-silencing ($\delta_y=10^{-3}$)", loc="left", pad=6)
    ax_d.grid(True, axis="y", alpha=0.25, ls="--", zorder=0)
    ax_d.legend(frameon=False, loc="upper right", fontsize=6.6, ncol=1)

    e_at_1e6 = float(by_key[("400x20", 1e-6, "D_u")]["E_at"])
    e_at_1e3 = float(by_key[("400x20", 1e-3, "D_u")]["E_at"])
    ratio = e_at_1e3 / e_at_1e6
    lam_du = 100.0 * float(by_key[("400x20", 1e-3, "D_u")]["front_localization_Lambda_s"])
    lam_m4b = 100.0 * float(by_key[("400x20", 1e-3, "M4b_Beccantini")]["front_localization_Lambda_s"])
    ax_d.text(
        0.025, 0.96,
        f"$D_u$ exact $O(\\delta_y^2)$ scaling:\n"
        f"$E_{{at}}(10^{{-3}})/E_{{at}}(10^{{-6}}) = {ratio/1e6:.4f}\\times 10^6$\n"
        f"$\\Lambda_s(D_u) = {lam_du:.3f}\\%$ vs. M4b ${lam_m4b:.3f}\\%$",
        transform=ax_d.transAxes, va="top", ha="left", fontsize=6.3, color="#2B3440",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F8FC", edgecolor=B_SLATE, lw=0.65),
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig_wp3a_quirk1994_odd_even"
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"[PLOT] Saved {FIG_DIR / (stem + '.png')} and .pdf", flush=True)


if __name__ == "__main__":
    setup_jcp_style()
    plot_wp3a()
