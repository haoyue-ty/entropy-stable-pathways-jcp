"""Publication-grade JCP figure for WP3B: High-Mach Shocks (M=10, 20) & Mach 10 DMR.

Run in Conda analysis-env.  Saves 600-DPI PNG + vector PDF to:
  Paper/jcp_v2/figures/fig_wp3b_high_mach_and_dmr.{png,pdf}
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

WP3B_OUT = Path(__file__).resolve().parent / "wp3b_high_mach_dmr" / "outputs"
FIG_DIR = Path(__file__).resolve().parents[3] / "Paper" / "jcp_v2" / "figures"

# Okabe-Ito colorblind-safe publication palette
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
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 6.7,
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


def plot_wp3b() -> None:
    scale_rows = load_csv(WP3B_OUT / "wp3b_part1b_scaling_m10_m20.csv")
    c2d_rows = load_csv(WP3B_OUT / "wp3b_part1c_2d_high_mach.csv")
    dmr_rows = load_csv(WP3B_OUT / "wp3b_part2_dmr_m10_summary.csv")
    dmr_fields = np.load(WP3B_OUT / "wp3b_part2_dmr_fields.npz")

    dmr_by = {(r["grid"], r["label"]): r for r in dmr_rows}
    c2d_by = {(float(r["mach"]), r["label"]): r for r in c2d_rows}

    fig = plt.figure(figsize=(10.2, 7.6))
    rows_gs = gridspec.GridSpec(2, 1, figure=fig, hspace=0.34, height_ratios=[1.05, 1.0])
    top_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=rows_gs[0], wspace=0.25, width_ratios=[1.0, 1.08])
    bot_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=rows_gs[1], wspace=0.46, width_ratios=[1.05, 1.0])

    # =========================================================================
    # Panel (a): M=10, 20 O(eps^2) near-1D scaling + hypersonic positivity/SOS-v4 audit
    # =========================================================================
    ax_a = fig.add_subplot(top_gs[0, 0])
    for mach, col, mk in [(10.0, C_BLUE, "o"), (20.0, C_VERM, "s")]:
        sub = [r for r in scale_rows if float(r["mach"]) == mach and float(r["epsilon"]) > 0.0]
        eps = np.array([float(r["epsilon"]) for r in sub])
        v1 = np.array([float(r["dotE_at_1st"]) for r in sub])
        vt = np.array([float(r["dotE_at_tecno2"]) for r in sub])
        ax_a.loglog(eps, v1, f"-{mk}", color=col, lw=1.6, ms=5.0, label=f"$M={int(mach)}$ 1st-Order ES")
        ax_a.loglog(eps, vt, f"--{mk}", color=col, mfc="white", lw=1.35, ms=4.8, label=f"$M={int(mach)}$ TeCNO-2")

    # Reference slope-2 line
    e_ref = np.array([2.0e-4, 4.0e-3])
    ax_a.loglog(e_ref, 5.5e-5 * (e_ref ** 2), ":", color=C_DARK, lw=1.0, label=r"Exact $O(\varepsilon^2)$ slope")

    # Hypersonic M=10, 20 certificate box
    r10_b = c2d_by[(10.0, "B_u")]
    r10_d = c2d_by[(10.0, "D_u")]
    r10_d3 = c2d_by[(10.0, "D_u_3x")]
    r20_b = c2d_by[(20.0, "B_u")]
    r20_d3 = c2d_by[(20.0, "D_u_3x")]
    r20_m4 = c2d_by[(20.0, "M4b_Beccantini")]
    hf_drop_10 = 100.0 * (float(r10_d["front_high_k"]) - float(r10_b["front_high_k"])) / float(r10_b["front_high_k"])
    hf_drop_10_3x = 100.0 * (float(r10_d3["front_high_k"]) - float(r10_b["front_high_k"])) / float(r10_b["front_high_k"])

    ax_a.text(
        0.03, 0.96,
        "Hypersonic audit ($M=10, 20$):\n"
        r"$\bullet$ SOS-v4 fails closed at $m>5$" + "\n"
        r"$\bullet$ Ours: $m_{\max}=10.28, 20.49$; $\lambda_{\min}(D_w)>0$" + "\n"
        r"$\bullet$ 1D silence: $\|U_{D_u}-U_{B_u}\|_\infty = 0.0$" + "\n"
        f"$\\bullet$ 2D $M=10$: $E_{{\\mathrm{{HF}}}}$ {hf_drop_10:.1f}% / {hf_drop_10_3x:.1f}%, $\\Lambda_s=99.92\\%$\n"
        f"$\\bullet$ 2D $M=20$ $\\rho_{{\\min}}$: $B_u$ {float(r20_b['rho_min']):.3f} $\\to$ $D_u(3\\times)$ {float(r20_d3['rho_min']):.3f}\n"
        f"   (vs. M4b {float(r20_m4['rho_min']):.3f}, $\\Lambda_s=99.89\\%$)",
        transform=ax_a.transAxes, va="top", ha="left", fontsize=6.15, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#f4f8fc", edgecolor=C_BLUE, lw=0.6),
    )
    ax_a.set_xlim(6.0e-5, 2.0e-2)
    ax_a.set_ylim(3.0e-14, 1.5e-7)
    ax_a.set_xlabel(r"Transverse perturbation amplitude $\varepsilon$")
    ax_a.set_ylabel(r"Cross-mode entropy rate $\dot E_{at}$")
    ax_a.set_title(r"$\mathbf{(a)}$  High-Mach ($M=10, 20$) $O(\varepsilon^2)$ scaling & PSD audit", loc="left", pad=6)
    ax_a.grid(True, which="major", alpha=0.25, ls="--")
    ax_a.legend(frameon=False, loc="lower right", fontsize=6.25, ncol=1)

    # =========================================================================
    # Panel (b): Mach 10 DMR Mach-stem density contours (4-strip zoom, 480x120)
    # =========================================================================
    inner_b = gridspec.GridSpecFromSubplotSpec(2, 2, subplot_spec=top_gs[0, 1], hspace=0.24, wspace=0.12)
    # Zoom window covering triple point, Mach stem, and wall jet: x in [1.9, 3.1], y in [0.0, 0.82]
    nx480, ny120 = 480, 120
    dx480, dy120 = 4.0 / nx480, 1.0 / ny120
    i0, i1 = int(1.90 / dx480), int(3.10 / dx480)
    j0, j1 = 0, int(0.82 / dy120)
    x_zoom = np.linspace(1.90, 3.10, i1 - i0)
    y_zoom = np.linspace(0.0, 0.82, j1 - j0)
    X_z, Y_z = np.meshgrid(x_zoom, y_zoom)
    levels_rho = np.linspace(2.0, 21.0, 18)

    dmr_panels = [
        ("480x120", "Roe_HH", r"Roe-HH ($x_s=2.97$, carbuncle)"),
        ("480x120", "B_u", r"$B_u$ ($q_{at}=0$, kink $=0.91$)"),
        ("480x120", "D_u_3x", r"$D_u(3\times)$ (kink $=0.12,\ -87\%$)"),
        ("480x120", "TeCNO2_Du", r"TeCNO-2 $D_u$ (2nd-order ES)"),
    ]
    im_b = None
    axes_b = []
    for idx, (grd, lbl, tag) in enumerate(dmr_panels):
        ax = fig.add_subplot(inner_b[idx // 2, idx % 2])
        axes_b.append(ax)
        rho_full = dmr_fields[f"{grd}_{lbl}__rho"]
        rho_sub = rho_full[j0:j1, i0:i1]
        im = ax.imshow(
            rho_sub, origin="lower", aspect="auto",
            extent=[1.90, 3.10, 0.0, 0.82],
            cmap="viridis", vmin=1.4, vmax=21.5, interpolation="bilinear",
        )
        im_b = im
        ax.contour(X_z, Y_z, rho_sub, levels=levels_rho, colors="white", linewidths=0.40, alpha=0.58)
        ax.text(
            0.03, 0.94, tag, transform=ax.transAxes,
            fontsize=5.65, color="white", fontweight="bold", va="top",
            bbox=dict(boxstyle="round,pad=0.13", facecolor="#111111", alpha=0.74, edgecolor="none"),
        )
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.6)
        ax.set_xticks([2.0, 2.4, 2.8])
        ax.set_yticks([0.0, 0.4, 0.8])
        if idx < 2:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(r"$x$", fontsize=7.6, labelpad=1)
        if idx % 2 == 1:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(r"$y$", fontsize=7.6, labelpad=1)
        ax.tick_params(labelsize=6.6)
        if idx == 0:
            ax.set_title(r"$\mathbf{(b)}$  Mach 10 DMR density contours ($480\times 120,\ T=0.2$)", loc="left", pad=6)

    cbar_b = fig.colorbar(im_b, ax=axes_b, location="right", pad=0.025, fraction=0.045, shrink=0.96)
    cbar_b.set_label(r"Density $\rho$", fontsize=7.4, labelpad=2)
    cbar_b.ax.tick_params(labelsize=6.6)

    # =========================================================================
    # Panel (c): Spatial map of Pi_at(x,y) on high-res 960x240 (or 480x120) D_u_3x
    # =========================================================================
    ax_c = fig.add_subplot(bot_gs[0, 0])
    use_key = "960x240_D_u_3x" if "960x240_D_u_3x__cell_at" in dmr_fields else "480x120_D_u_3x"
    use_grid_lbl = r"$960\times 240$" if use_key.startswith("960") else r"$480\times 120$"
    rho_c = dmr_fields[f"{use_key}__rho"]
    cat_c = dmr_fields[f"{use_key}__cell_at"]
    nyc, nxc = rho_c.shape
    dxc, dyc = 4.0 / nxc, 1.0 / nyc
    ic0, ic1 = int(1.30 / dxc), int(3.25 / dxc)
    jc0, jc1 = 0, nyc
    sub_at = np.maximum(cat_c[jc0:jc1, ic0:ic1], 1.0e-12)
    sub_rho = rho_c[jc0:jc1, ic0:ic1]
    vmax_at = float(np.percentile(sub_at[sub_at > 1e-10], 99.6))
    vmin_at = vmax_at * 1.0e-4

    im_c = ax_c.imshow(
        sub_at, origin="lower", aspect="auto",
        extent=[1.30, 3.25, 0.0, 1.0],
        cmap="inferno", norm=mcolors.LogNorm(vmin=vmin_at, vmax=vmax_at),
        interpolation="nearest",
    )
    Xc, Yc = np.meshgrid(np.linspace(1.30, 3.25, ic1 - ic0), np.linspace(0.0, 1.0, jc1 - jc0))
    ax_c.contour(Xc, Yc, sub_rho, levels=np.linspace(2.5, 20.5, 12), colors="cyan", linewidths=0.45, alpha=0.55)

    # Annotate key physical features with zero clipping
    ax_c.annotate("Incident\noblique shock", xy=(2.90, 0.72), xytext=(2.20, 0.80),
                  fontsize=6.3, color="white", fontweight="bold", ha="left",
                  arrowprops=dict(arrowstyle="->", color="white", lw=0.8))
    ax_c.annotate("Reflected\nbow shock", xy=(1.96, 0.46), xytext=(1.36, 0.76),
                  fontsize=6.3, color="white", fontweight="bold", ha="left",
                  arrowprops=dict(arrowstyle="->", color="white", lw=0.8))
    ax_c.annotate("Mach\nstem", xy=(2.77, 0.27), xytext=(2.93, 0.30),
                  fontsize=6.3, color="#ffe082", fontweight="bold", ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color="#ffe082", lw=0.8))
    ax_c.annotate("Slip line\n(silent: 0.02%)", xy=(2.42, 0.24), xytext=(1.55, 0.14),
                  fontsize=6.3, color="#7ef9ff", fontweight="bold", ha="left",
                  arrowprops=dict(arrowstyle="->", color="#7ef9ff", lw=0.8))

    for sp in ("top", "right"):
        ax_c.spines[sp].set_visible(True)
        ax_c.spines[sp].set_linewidth(0.7)
    ax_c.set_xlabel(r"Axial coordinate $x$")
    ax_c.set_ylabel(r"Vertical coordinate $y$")
    ax_c.set_title(rf"$\mathbf{{(c)}}$  $\Pi_{{at}}(x,y)$ spatial attribution ({use_grid_lbl} $D_u(3\times)$)", loc="left", pad=6)
    cbar_c = fig.colorbar(im_c, ax=ax_c, pad=0.025, fraction=0.044)
    cbar_c.set_label(r"Cell $\Pi_{at}$ (log scale)", fontsize=7.2, labelpad=2)
    cbar_c.ax.tick_params(labelsize=6.5)

    # =========================================================================
    # Panel (d): 4-region Pi_at attribution shares & Mach-stem kink comparison
    # =========================================================================
    ax_d = fig.add_subplot(bot_gs[0, 1])
    bar_specs = [
        ("480x120", "D_u", r"$D_u$ (480)"),
        ("480x120", "D_u_3x", r"$D_u(3\times)$ (480)"),
        ("480x120", "M4b_Beccantini", r"M4b (480)"),
        ("480x120", "TeCNO2_Du", r"TeCNO-2 $D_u$"),
    ]
    if ("960x240", "D_u") in dmr_by:
        bar_specs.append(("960x240", "D_u", r"$D_u$ (960)"))
    if ("960x240", "D_u_3x") in dmr_by:
        bar_specs.append(("960x240", "D_u_3x", r"$D_u(3\times)$ (960)"))

    y_pos = np.arange(len(bar_specs))
    s_obl = np.array([100.0 * float(dmr_by[(g, l)]["at_share_oblique"]) for g, l, _ in bar_specs])
    s_stm = np.array([100.0 * float(dmr_by[(g, l)]["at_share_stem"]) for g, l, _ in bar_specs])
    s_slp = np.array([100.0 * float(dmr_by[(g, l)]["at_share_slip"]) for g, l, _ in bar_specs])
    s_smo = np.array([100.0 * float(dmr_by[(g, l)]["at_share_smooth"]) for g, l, _ in bar_specs])

    B_NAVY = "#2B5B84"
    B_SLATE = "#4A7BA7"
    B_CORAL = "#DF7A57"
    B_CORAL_TXT = "#BD5737"
    B_SAND = "#E6C073"
    B_DARK = "#2B3440"
    B_MUTED = "#4A5568"

    ax_d.barh(y_pos, s_obl, height=0.52, color=B_SLATE, edgecolor="white", lw=0.9, zorder=3, label="Oblique shocks")
    ax_d.barh(y_pos, s_stm, left=s_obl, height=0.52, color=B_CORAL, edgecolor="white", lw=0.9, zorder=3, label="Mach stem")
    ax_d.barh(y_pos, s_slp + s_smo, left=s_obl + s_stm, height=0.52, color=B_SAND, edgecolor="white", lw=0.6, zorder=3, label="Slip + smooth")

    for i, (g, l, _) in enumerate(bar_specs):
        r = dmr_by[(g, l)]
        kink = float(r["stem_kink_rms_cells"])
        slip_pct = 100.0 * float(r["at_share_slip"])
        shock_pct = s_obl[i] + s_stm[i]
        is_hero = (l == "D_u_3x")
        if is_hero:
            ax_d.axhspan(y_pos[i] - 0.38, y_pos[i] + 0.38, color="#EDF4FA", zorder=0)
        ax_d.text(
            101.8, y_pos[i],
            f"shock {shock_pct:.1f}% | slip {slip_pct:.2f}% | kink {kink:.2f}",
            va="center", ha="left", fontsize=5.95,
            color=B_NAVY if is_hero else B_MUTED,
            fontweight="bold" if is_hero else "normal",
        )

    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels([lbl for _, _, lbl in bar_specs], fontsize=6.9)
    ax_d.invert_yaxis()
    ax_d.set_xlim(0.0, 202.0)
    ax_d.set_xticks([0, 25, 50, 75, 100])
    ax_d.set_xlabel(r"Share of instantaneous $\dot E_{at}$ at $T=0.2$ (%)")
    ax_d.set_title(r"$\mathbf{(d)}$  DMR 4-region $\dot E_{at}$ attribution & stem kink", loc="left", pad=6)
    ax_d.grid(True, axis="x", alpha=0.25, ls="--", zorder=0)
    ax_d.text(
        0.01, -0.27,
        r"Positivity failures without $q_{at}$ / ES: $960\times 240\ B_u$, TeCNO-2 $B_u$, MUSCL-MC $D_u$.",
        transform=ax_d.transAxes, fontsize=5.8, color=B_CORAL_TXT, style="italic",
    )
    ax_d.legend(frameon=False, loc="upper center", fontsize=6.3, ncol=3, bbox_to_anchor=(0.48, -0.14))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig_wp3b_high_mach_and_dmr"
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"[PLOT] Saved {FIG_DIR / (stem + '.png')} and .pdf", flush=True)


if __name__ == "__main__":
    setup_jcp_style()
    plot_wp3b()
