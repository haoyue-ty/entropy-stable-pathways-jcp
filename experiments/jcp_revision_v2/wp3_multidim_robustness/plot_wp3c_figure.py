"""Publication-grade JCP figure for WP3C: Refined Curved Cylinder Three-Zone Attribution.

Run in Conda analysis-env.  Saves 600-DPI PNG + vector PDF to:
  Paper/jcp_v2/figures/fig_wp3c_curved_cylinder_attribution.{png,pdf}
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

from solver.core.curvilinear_mesh import OGridMesh

WP3C_OUT = Path(__file__).resolve().parent / "wp3c_curved_cylinder" / "outputs"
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


def _ogrid_xy_vertices(nr: int, ntheta: int) -> tuple[np.ndarray, np.ndarray]:
    mesh = OGridMesh(nr=nr, ntheta=ntheta)
    return mesh.vertices[..., 0], mesh.vertices[..., 1]


def plot_wp3c() -> None:
    rows = load_csv(WP3C_OUT / "wp3c_curved_cylinder_summary.csv")
    fields = np.load(WP3C_OUT / "wp3c_cylinder_fields.npz")
    by_key = {(r["grid"], int(float(r["mach"])), r["label"]): r for r in rows}

    fig = plt.figure(figsize=(9.5, 7.3))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.36, wspace=0.32, height_ratios=[1.05, 1.0])

    # =========================================================================
    # Panel (a): Split Mach-6 cylinder density comparison (64x256: top D_u vs bottom Roe-HH)
    # =========================================================================
    ax_a = fig.add_subplot(outer[0, 0])
    nr, nth = 64, 256
    X, Y = _ogrid_xy_vertices(nr, nth)
    rho_du = fields["64x256_M6_D_u__rho"]
    rho_roe = fields["64x256_M6_Roe_HH__rho"]
    # Upper half y >= 0: D_u; Lower half y < 0: Roe_HH
    yc = 0.25 * (Y[:-1, :-1] + Y[1:, :-1] + Y[1:, 1:] + Y[:-1, 1:])
    rho_split = np.where(yc >= 0.0, rho_du, rho_roe)

    pcm_a = ax_a.pcolormesh(X, Y, rho_split, cmap="viridis", vmin=0.5, vmax=6.2, shading="flat", rasterized=True)
    # Overlay tracked bow-shock locus r_s(phi) on upper half (D_u)
    r_s = fields["64x256_M6_D_u__r_s"]
    phi = fields["64x256_M6_D_u__phi"]
    # theta = pi + phi
    theta_s = np.pi + phi
    valid_top = np.isfinite(r_s) & (np.sin(theta_s) >= -0.02)
    ord_t = np.argsort(phi[valid_top])
    xs_t = r_s[valid_top][ord_t] * np.cos(theta_s[valid_top][ord_t])
    ys_t = r_s[valid_top][ord_t] * np.sin(theta_s[valid_top][ord_t])
    ax_a.plot(xs_t, ys_t, color="white", lw=1.1, ls="--", alpha=0.90, label=r"Tracked bow $r_s(\phi)$")

    # Draw +/- 15 deg stagnation-subband ray on upper half
    ang15 = np.pi - np.deg2rad(15.0)
    ax_a.plot([0.5 * np.cos(ang15), 2.1 * np.cos(ang15)], [0.5 * np.sin(ang15), 2.1 * np.sin(ang15)],
              color="#7ef9ff", lw=0.95, ls=":")
    ax_a.axhline(0.0, color="white", lw=0.9, ls="-", alpha=0.9)

    cyl = plt.Circle((0.0, 0.0), 0.5, facecolor="#dcdcdc", edgecolor=C_DARK, lw=0.9, zorder=5)
    ax_a.add_patch(cyl)
    ax_a.text(-1.55, 1.38, r"Top: $D_u$ ($M=6,\ 64\times 256$)" + "\n" + r"sym $=3.8\times 10^{-14}$, $T=1.0$ clean bow",
              fontsize=6.2, color="white", fontweight="bold", va="top",
              bbox=dict(boxstyle="round,pad=0.18", facecolor="#111111", alpha=0.72, edgecolor="none"))
    ax_a.text(-1.55, -1.38, r"Bottom: Roe-HH ($M=6,\ 64\times 256$)" + "\n" + r"stalled at $t=0.115$ ($p_{\min}=7\times 10^{-22}$)",
              fontsize=6.2, color="#ffd1b3", fontweight="bold", va="bottom",
              bbox=dict(boxstyle="round,pad=0.18", facecolor="#3a1000", alpha=0.78, edgecolor="none"))
    ax_a.text(-1.54, 0.50, r"$\Omega_{\mathrm{stag}}$ ($|\phi|\leq 15^\circ$)",
              fontsize=6.1, color="#7ef9ff", fontweight="bold", va="bottom")
    ax_a.set_xlim(-1.65, 1.15)
    ax_a.set_ylim(-1.55, 1.55)
    ax_a.set_aspect("equal")
    ax_a.set_xlabel(r"$x$")
    ax_a.set_ylabel(r"$y$")
    for sp in ("top", "right"):
        ax_a.spines[sp].set_visible(True)
        ax_a.spines[sp].set_linewidth(0.7)
    ax_a.set_title(r"$\mathbf{(a)}$  Mach-6 bow shock ($D_u$ vs. Roe-HH, $64\times 256$)", loc="left", pad=6)
    cbar_a = fig.colorbar(pcm_a, ax=ax_a, pad=0.02, fraction=0.046)
    cbar_a.set_label(r"Density $\rho$", fontsize=7.4, labelpad=2)
    cbar_a.ax.tick_params(labelsize=6.6)

    # =========================================================================
    # Panel (b): Spatial map of steady-state Pi_at(x,y) on 64x256 M=6 D_u
    # =========================================================================
    ax_b = fig.add_subplot(outer[0, 1])
    cat_m6 = np.maximum(fields["64x256_M6_D_u__cell_inst_at"], 1.0e-12)
    vmax_b = float(np.percentile(cat_m6[cat_m6 > 1e-10], 99.6))
    vmin_b = vmax_b * 1.0e-4

    pcm_b = ax_b.pcolormesh(
        X, Y, cat_m6, cmap="inferno",
        norm=mcolors.LogNorm(vmin=vmin_b, vmax=vmax_b),
        shading="flat", rasterized=True,
    )
    # Overlay full tracked bow shock and +/- 15 deg stagnation sector rays
    valid_all = np.isfinite(r_s)
    ord_a = np.argsort(phi[valid_all])
    ax_b.plot(
        r_s[valid_all][ord_a] * np.cos(theta_s[valid_all][ord_a]),
        r_s[valid_all][ord_a] * np.sin(theta_s[valid_all][ord_a]),
        color="cyan", lw=0.8, ls="--", alpha=0.75,
    )
    for sign in (+1.0, -1.0):
        ang = np.pi + sign * np.deg2rad(15.0)
        ax_b.plot([0.5 * np.cos(ang), 2.3 * np.cos(ang)], [0.5 * np.sin(ang), 2.3 * np.sin(ang)],
                  color="#7ef9ff", lw=0.85, ls=":")
    cyl_b = plt.Circle((0.0, 0.0), 0.5, facecolor="#dcdcdc", edgecolor=C_DARK, lw=0.9, zorder=5)
    ax_b.add_patch(cyl_b)

    ax_b.annotate(r"$\Omega_{\mathrm{stag}}$ ($0.48\%$)" + "\n" + r"($u_t\approx 0$, normal)",
                  xy=(-0.73, 0.0), xytext=(-1.98, 0.0),
                  fontsize=6.2, color="#7ef9ff", fontweight="bold", va="center",
                  arrowprops=dict(arrowstyle="->", color="#7ef9ff", lw=0.75))
    ax_b.annotate(r"$\Omega_{\mathrm{oblique}}$ ($99.1\%$)" + "\nfull bow wings",
                  xy=(-0.20, 1.38), xytext=(-1.98, 1.55),
                  fontsize=6.3, color="#ffe082", fontweight="bold", ha="left",
                  arrowprops=dict(arrowstyle="->", color="#ffe082", lw=0.85))
    ax_b.annotate(r"$\Omega_{\mathrm{post}}$ ($0.4\%$)" + "\npost-shock / wake",
                  xy=(1.20, 0.35), xytext=(0.68, -1.52),
                  fontsize=6.2, color="white", fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color="white", lw=0.75))

    ax_b.set_xlim(-2.1, 2.3)
    ax_b.set_ylim(-2.2, 2.2)
    ax_b.set_aspect("equal")
    ax_b.set_xlabel(r"$x$")
    ax_b.set_ylabel(r"$y$")
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(True)
        ax_b.spines[sp].set_linewidth(0.7)
    ax_b.set_title(r"$\mathbf{(b)}$  Three-zone $\Pi_{at}(x,y)$ map ($M=6,\ 64\times 256\ D_u$)", loc="left", pad=6)
    cbar_b = fig.colorbar(pcm_b, ax=ax_b, pad=0.02, fraction=0.046)
    cbar_b.set_label(r"Cell $\Pi_{at}$ (log scale)", fontsize=7.4, labelpad=2)
    cbar_b.ax.tick_params(labelsize=6.6)

    # =========================================================================
    # Panel (c): Complementary 3-zone attribution — unclipped 0-5.5% off-oblique
    # breakdown (Omega_stag + Omega_post = 100% - Omega_oblique) + full bow share
    # =========================================================================
    ax_c = fig.add_subplot(outer[1, 0])
    B_NAVY = "#2B5B84"
    B_MIST = "#84B5D7"
    B_CORAL = "#DF7A57"
    B_CORAL_TXT = "#BD5737"
    B_DARK = "#2B3440"

    bar_items = [
        ("32x128", 3, "D_u", r"$M=3\ D_u$ ($32\times 128$)"),
        ("64x256", 3, "D_u", r"$M=3\ D_u$ ($64\times 256$)"),
        ("64x256", 3, "M4b_Beccantini", r"$M=3$ M4b ($64\times 256$)"),
        ("64x256", 6, "D_u", r"$M=6\ D_u$ ($64\times 256$)"),
        ("64x256", 6, "M4b_Beccantini", r"$M=6$ M4b ($64\times 256$)"),
        ("64x256", 10, "D_u", r"$M=10\ D_u$ ($64\times 256$)"),
        ("64x256", 10, "M4b_Beccantini", r"$M=10$ M4b ($64\times 256$)"),
    ]
    if ("96x384", 6, "D_u") in by_key:
        bar_items.append(("96x384", 6, "D_u", r"$M=6\ D_u$ ($96\times 384$)"))
    if ("96x384", 10, "D_u") in by_key:
        bar_items.append(("96x384", 10, "D_u", r"$M=10\ D_u$ ($96\times 384$)"))

    y_c = np.arange(len(bar_items))
    sh_stag = np.array([100.0 * float(by_key[(g, m, l)]["inst_at_stag_share"]) for g, m, l, _ in bar_items])
    sh_obl = np.array([100.0 * float(by_key[(g, m, l)]["inst_at_oblique_share"]) for g, m, l, _ in bar_items])
    sh_post = np.array([100.0 * float(by_key[(g, m, l)]["inst_at_post_share"]) for g, m, l, _ in bar_items])

    # Subtle warm highlight tint behind M4b comparison rows so D_u vs M4b pairs read instantly
    for i, (_, _, l, _) in enumerate(bar_items):
        if l == "M4b_Beccantini":
            ax_c.axhspan(y_c[i] - 0.40, y_c[i] + 0.40, color="#FDF3EF", zorder=0)

    ax_c.barh(y_c, sh_stag, height=0.56, color=B_MIST, edgecolor="white", lw=0.8, zorder=3, label=r"$\Omega_{\mathrm{stag}}$ ($|\phi|\leq 15^\circ$, normal)")
    ax_c.barh(y_c, sh_post, left=sh_stag, height=0.56, color=B_CORAL, edgecolor="white", lw=0.8, zorder=3, label=r"$\Omega_{\mathrm{post}}$ (wake/off-bow)")

    # Reference lookup for M4b / D_u wake-leakage ratio at matched 64x256 grid
    du_post_64 = {m: 100.0 * float(by_key[("64x256", m, "D_u")]["inst_at_post_share"]) for m in (3, 6, 10)}

    for i, (g, m, l, _) in enumerate(bar_items):
        bow_tot = sh_stag[i] + sh_obl[i]
        x_end = sh_stag[i] + sh_post[i]
        if l == "M4b_Beccantini":
            mult = sh_post[i] / max(du_post_64[m], 1e-12)
            txt = f"stag {sh_stag[i]:.2f}% | post {sh_post[i]:.1f}% ({mult:.1f}×) | bow {bow_tot:.1f}%"
            txt_col = B_CORAL_TXT
            fw = "bold"
        else:
            txt = f"stag {sh_stag[i]:.2f}% | post {sh_post[i]:.1f}% | bow {bow_tot:.1f}%"
            txt_col = B_NAVY if g != "32x128" else B_DARK
            fw = "normal"
        ax_c.text(
            x_end + 0.14, y_c[i], txt,
            va="center", ha="left", fontsize=5.45, color=txt_col, fontweight=fw,
        )

    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([lbl for _, _, _, lbl in bar_items], fontsize=6.7)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 11.4)
    ax_c.set_xticks([0, 1, 2, 3, 4, 5])
    ax_c.set_xlabel(r"Non-wing $\dot E_{at}$ share: $\Omega_{\mathrm{stag}}+\Omega_{\mathrm{post}}$ (%, $\Omega_{\mathrm{oblique}}=100\%-\mathrm{sum}$)")
    ax_c.set_title(r"$\mathbf{(c)}$  Off-oblique spillover vs. full bow-shock share ($M=3\text{–}10$)", loc="left", pad=6)
    ax_c.grid(True, axis="x", alpha=0.25, ls="--", zorder=0)
    ax_c.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.22), fontsize=6.2, ncol=2)

    # =========================================================================
    # Panel (d): Angular profile of normalized Pi_at vs |phi| from stagnation
    # =========================================================================
    ax_d = fig.add_subplot(outer[1, 1])
    n_bins = 36
    phi_edges_deg = np.linspace(-180.0, 180.0, n_bins + 1)
    phi_centers_deg = 0.5 * (phi_edges_deg[:-1] + phi_edges_deg[1:])
    # Fold symmetric +/- phi into [0, 180] deg (18 bins of 10 deg each)
    half = n_bins // 2
    abs_deg = phi_centers_deg[half:]  # 5, 15, ..., 175 deg

    def _folded_pdf(key_name: str) -> np.ndarray:
        sec = fields[f"{key_name}__sector_inst"]
        folded = sec[half:] + sec[:half][::-1]
        return 100.0 * folded / max(float(np.sum(folded)), 1.0e-30)

    curves_d = [
        ("64x256_M3_D_u", r"$M=3\ D_u$ ($64\times 256$)", C_TEAL, "-", "o"),
        ("64x256_M6_D_u", r"$M=6\ D_u$ ($64\times 256$)", C_BLUE, "-", "s"),
        ("64x256_M10_D_u", r"$M=10\ D_u$ ($64\times 256$)", C_VERM, "-", "^"),
        ("64x256_M3_M4b_Beccantini", r"$M=3$ M4b (wake tail)", C_DARK, "--", "none"),
        ("64x256_M6_M4b_Beccantini", r"$M=6$ M4b (wake tail)", C_AMBER, ":", "none"),
    ]
    for k, lbl, col, ls, mk in curves_d:
        vals = _folded_pdf(k)
        lw_use = 1.75 if "M4b" in k else 1.45
        ax_d.semilogy(abs_deg, np.maximum(vals, 1.0e-4), color=col, ls=ls, marker=mk, ms=3.8, lw=lw_use, label=lbl)

    ax_d.axvspan(0.0, 15.0, color="#e6f5fc", alpha=0.7, zorder=0)
    ax_d.axvline(15.0, color=C_BLUE, ls=":", lw=0.8)
    ax_d.text(7.5, 42.0, r"$\Omega_{\mathrm{stag}}$" + "\n(<1%)", ha="center", va="top", fontsize=6.0, color=C_BLUE, fontweight="bold")
    ax_d.axvspan(130.0, 180.0, color="#fff3e6", alpha=0.6, zorder=0)
    ax_d.text(155.0, 42.0, "Lee wake\n(M4b leaks\n2.6–4.9×)", ha="center", va="top", fontsize=6.0, color=C_VERM)

    ax_d.set_xlim(0.0, 180.0)
    ax_d.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax_d.set_ylim(1.5e-3, 60.0)
    ax_d.set_xlabel(r"Angular distance from stagnation nose $|\phi|$ (deg)")
    ax_d.set_ylabel(r"Angular $\dot E_{at}$ share per $10^\circ$ bin (%, log)")
    ax_d.set_title(r"$\mathbf{(d)}$  Angular $\dot E_{at}$ distribution & wake suppression", loc="left", pad=6)
    ax_d.grid(True, which="major", alpha=0.25, ls="--")
    ax_d.legend(frameon=True, facecolor="white", framealpha=0.88, edgecolor="#cccccc", loc="lower left", fontsize=6.2)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    stem = "fig_wp3c_curved_cylinder_attribution"
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"[PLOT] Saved {FIG_DIR / (stem + '.png')} and .pdf", flush=True)


if __name__ == "__main__":
    setup_jcp_style()
    plot_wp3c()
