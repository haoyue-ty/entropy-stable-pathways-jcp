"""Generate v5 Fig. 9 (Curved Cylinder Bow Shock & Three-Zone Attribution) using shared jcp_pub_style.py.

Satisfies Track B B5.2 requirements:
  - Uses unified jcp_pub_style.py sans-serif typography, bold left-aligned (a)-(d) labels,
    and semantic labels (D_u / ES-Ac, TAV-Pr, Roe-HH; zero legacy M1-M6 codes).
  - Unifies Omega_bow = Omega_stag + Omega_oblique notation consistently across (b) and (c).
  - Adds the missing M=10 TAV-Pr curve in panel (d) so the 2.6-4.9x lee-wake leakage callout
    is directly visible on the plot.
  - Clarifies Roe-HH M=6 stall as leeward wake positivity-loss stall (p_min = 6.8e-22).

Saves 600-DPI PNG + vector PDF to:
  Paper/jcp_v2/figures/fig9_v5_curved_cylinder.{png,pdf}
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.jcp_revision_v2.jcp_pub_style import (
    C_AMBER,
    C_BLUE,
    C_DARK,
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
from solver.core.curvilinear_mesh import OGridMesh


WP3C_OUT = Path(__file__).resolve().parent / "wp3c_curved_cylinder" / "outputs"
FIG_DIR = ROOT / "Paper" / "jcp_v2" / "figures"


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _ogrid_xy_vertices(nr: int, ntheta: int) -> tuple[np.ndarray, np.ndarray]:
    mesh = OGridMesh(nr=nr, ntheta=ntheta)
    return mesh.vertices[..., 0], mesh.vertices[..., 1]


def plot_fig9_v5() -> None:
    setup_jcp_style(base_size=8.4)
    rows = _load_csv(WP3C_OUT / "wp3c_curved_cylinder_summary.csv")
    fields = np.load(WP3C_OUT / "wp3c_cylinder_fields.npz")
    by_key = {(r["grid"], int(float(r["mach"])), r["label"]): r for r in rows}

    fig = plt.figure(figsize=(9.8, 7.5))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.30, height_ratios=[1.05, 1.0])

    # =========================================================================
    # Panel (a): Split Mach-6 cylinder density comparison (64x256: top D_u vs bottom Roe-HH)
    # =========================================================================
    ax_a = fig.add_subplot(outer[0, 0])
    nr, nth = 64, 256
    X, Y = _ogrid_xy_vertices(nr, nth)
    rho_du = fields["64x256_M6_D_u__rho"]
    rho_roe = fields["64x256_M6_Roe_HH__rho"]
    yc = 0.25 * (Y[:-1, :-1] + Y[1:, :-1] + Y[1:, 1:] + Y[:-1, 1:])
    rho_split = np.where(yc >= 0.0, rho_du, rho_roe)

    pcm_a = ax_a.pcolormesh(X, Y, rho_split, cmap="viridis", vmin=0.5, vmax=6.2, shading="flat", rasterized=True)
    r_s = fields["64x256_M6_D_u__r_s"]
    phi = fields["64x256_M6_D_u__phi"]
    theta_s = np.pi + phi
    valid_top = np.isfinite(r_s) & (np.sin(theta_s) >= -0.02)
    ord_t = np.argsort(phi[valid_top])
    ax_a.plot(
        r_s[valid_top][ord_t] * np.cos(theta_s[valid_top][ord_t]),
        r_s[valid_top][ord_t] * np.sin(theta_s[valid_top][ord_t]),
        color="white", lw=1.1, ls="--", alpha=0.92,
    )

    ang15 = np.pi - np.deg2rad(15.0)
    ax_a.plot(
        [0.5 * np.cos(ang15), 2.1 * np.cos(ang15)],
        [0.5 * np.sin(ang15), 2.1 * np.sin(ang15)],
        color="#7ef9ff", lw=0.95, ls=":",
    )
    ax_a.axhline(0.0, color="white", lw=0.9, ls="-", alpha=0.9)
    ax_a.add_patch(plt.Circle((0.0, 0.0), 0.5, facecolor="#dcdcdc", edgecolor=C_DARK, lw=0.9, zorder=5))

    ax_a.text(
        -1.56, 1.40,
        r"Top: $D_u$ (ES-Ac, $M=6,\ 64\times 256$)" + "\n" + r"sym $=3.8\times 10^{-14}$, $T=1.0$ clean bow",
        fontsize=6.1, color="white", fontweight="bold", va="top",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#111111", alpha=0.75, edgecolor="none"),
    )
    ax_a.text(
        -1.56, -1.40,
        r"Bottom: Roe-HH ($M=6,\ 64\times 256$)" + "\n" + r"lee-wake positivity stall $t=0.115$ ($p_{\min}=6.8\times 10^{-22}$)",
        fontsize=5.9, color="#ffd1b3", fontweight="bold", va="bottom",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="#3a1000", alpha=0.80, edgecolor="none"),
    )
    ax_a.text(-1.54, 0.50, r"$\Omega_{\mathrm{stag}}$ ($|\phi|\leq 15$°)",
              fontsize=6.1, color="#A8F9FF", fontweight="bold", va="bottom",
              bbox=dict(boxstyle="round,pad=0.12", facecolor="#111111", alpha=0.55, edgecolor="none"))
    ax_a.set_xlim(-1.65, 1.15)
    ax_a.set_ylim(-1.55, 1.55)
    ax_a.set_aspect("equal")
    ax_a.set_xlabel(r"$x$")
    ax_a.set_ylabel(r"$y$")
    for sp in ("top", "right"):
        ax_a.spines[sp].set_visible(True)
        ax_a.spines[sp].set_linewidth(0.7)
    set_panel_title(ax_a, "a", r"Mach-6 bow shock ($D_u$ vs. Roe-HH, $64\times 256$)")
    cbar_a = fig.colorbar(pcm_a, ax=ax_a, pad=0.02, fraction=0.046)
    cbar_a.set_label(r"Density $\rho$", fontsize=7.6, labelpad=2)
    cbar_a.ax.tick_params(labelsize=6.8)

    # =========================================================================
    # Panel (b): Three-zone Pi_at(x,y) map (M=6, 64x256 D_u)
    # Unified notation: Omega_bow = Omega_stag + Omega_oblique (99.58%)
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
    valid_all = np.isfinite(r_s)
    ord_a = np.argsort(phi[valid_all])
    ax_b.plot(
        r_s[valid_all][ord_a] * np.cos(theta_s[valid_all][ord_a]),
        r_s[valid_all][ord_a] * np.sin(theta_s[valid_all][ord_a]),
        color="cyan", lw=0.8, ls="--", alpha=0.78,
    )
    for sign in (+1.0, -1.0):
        ang = np.pi + sign * np.deg2rad(15.0)
        ax_b.plot([0.5 * np.cos(ang), 2.3 * np.cos(ang)], [0.5 * np.sin(ang), 2.3 * np.sin(ang)],
                  color="#7ef9ff", lw=0.85, ls=":")
    ax_b.add_patch(plt.Circle((0.0, 0.0), 0.5, facecolor="#dcdcdc", edgecolor=C_DARK, lw=0.9, zorder=5))

    m6_du = by_key[("64x256", 6, "D_u")]
    s_stag = 100.0 * float(m6_du["inst_at_stag_share"])
    s_obl = 100.0 * float(m6_du["inst_at_oblique_share"])
    s_bow = 100.0 * float(m6_du["inst_at_bow_total_share"])
    s_post = 100.0 * float(m6_du["inst_at_post_share"])

    ax_b.annotate(
        rf"$\Omega_{{\mathrm{{stag}}}}$ ({s_stag:.2f}%)" + "\n" + r"($u_t\approx 0$, normal)",
        xy=(-0.73, 0.0), xytext=(-2.00, 0.0),
        fontsize=6.1, color="#7ef9ff", fontweight="bold", va="center",
        arrowprops=dict(arrowstyle="->", color="#7ef9ff", lw=0.75),
    )
    ax_b.annotate(
        rf"$\Omega_{{\mathrm{{oblique}}}}$ ({s_obl:.1f}%)" + "\n"
        + rf"$\Omega_{{\mathrm{{bow}}}}=\Omega_{{\mathrm{{stag}}}}+\Omega_{{\mathrm{{oblique}}}}$" + "\n"
        + rf"$={s_bow:.2f}\%$",
        xy=(-0.18, 1.38), xytext=(-2.04, 1.48),
        fontsize=5.8, color="#ffe082", fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.16", facecolor="#111111", alpha=0.70, edgecolor="none"),
        arrowprops=dict(arrowstyle="->", color="#ffe082", lw=0.85),
    )
    ax_b.annotate(
        rf"$\Omega_{{\mathrm{{post}}}}$ ({s_post:.2f}%)" + "\npost-shock / wake",
        xy=(1.20, 0.35), xytext=(0.90, -1.56),
        fontsize=6.1, color="white", fontweight="bold",
        arrowprops=dict(arrowstyle="->", color="white", lw=0.75),
    )

    ax_b.set_xlim(-2.1, 2.3)
    ax_b.set_ylim(-2.2, 2.2)
    ax_b.set_aspect("equal")
    ax_b.set_xlabel(r"$x$")
    ax_b.set_ylabel(r"$y$")
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(True)
        ax_b.spines[sp].set_linewidth(0.7)
    set_panel_title(ax_b, "b", r"Three-zone $\Pi_{at}(x,y)$ map ($M=6,\ 64\times 256\ D_u$)")
    cbar_b = fig.colorbar(pcm_b, ax=ax_b, pad=0.02, fraction=0.046)
    cbar_b.set_label(r"Cell $\Pi_{at}$ (log scale)", fontsize=7.6, labelpad=2)
    cbar_b.ax.tick_params(labelsize=6.8)

    # =========================================================================
    # Panel (c): Off-oblique breakdown with unified Omega_bow = Omega_stag + Omega_oblique
    # =========================================================================
    ax_c = fig.add_subplot(outer[1, 0])
    bar_items = [
        ("32x128", 3, "D_u", r"$M=3\ D_u$ ($32\times 128$)"),
        ("64x256", 3, "D_u", r"$M=3\ D_u$ ($64\times 256$)"),
        ("64x256", 3, "M4b_Beccantini", r"$M=3$ TAV-Pr ($64\times 256$)"),
        ("64x256", 6, "D_u", r"$M=6\ D_u$ ($64\times 256$)"),
        ("64x256", 6, "M4b_Beccantini", r"$M=6$ TAV-Pr ($64\times 256$)"),
        ("64x256", 10, "D_u", r"$M=10\ D_u$ ($64\times 256$)"),
        ("64x256", 10, "M4b_Beccantini", r"$M=10$ TAV-Pr ($64\times 256$)"),
        ("96x384", 6, "D_u", r"$M=6\ D_u$ ($96\times 384$)"),
        ("96x384", 10, "D_u", r"$M=10\ D_u$ ($96\times 384$)"),
    ]
    y_c = np.arange(len(bar_items))
    sh_stag = np.array([100.0 * float(by_key[(g, m, l)]["inst_at_stag_share"]) for g, m, l, _ in bar_items])
    sh_obl = np.array([100.0 * float(by_key[(g, m, l)]["inst_at_oblique_share"]) for g, m, l, _ in bar_items])
    sh_post = np.array([100.0 * float(by_key[(g, m, l)]["inst_at_post_share"]) for g, m, l, _ in bar_items])
    du_post_64 = {m: 100.0 * float(by_key[("64x256", m, "D_u")]["inst_at_post_share"]) for m in (3, 6, 10)}

    for i, (_, _, l, _) in enumerate(bar_items):
        if l == "M4b_Beccantini":
            ax_c.axhspan(y_c[i] - 0.40, y_c[i] + 0.40, color="#FDF3EF", zorder=0)

    ax_c.barh(y_c, sh_stag, height=0.56, color=C_SLATE, edgecolor="white", lw=0.8, zorder=3,
              label=r"$\Omega_{\mathrm{stag}}$ ($\subset \Omega_{\mathrm{bow}}$)")
    ax_c.barh(y_c, sh_post, left=sh_stag, height=0.56, color=C_VERM, edgecolor="white", lw=0.8, zorder=3,
              label=r"$\Omega_{\mathrm{post}}$ ($=100\%-\Omega_{\mathrm{bow}}$)")

    for i, (g, m, l, _) in enumerate(bar_items):
        bow_tot = sh_stag[i] + sh_obl[i]
        x_end = sh_stag[i] + sh_post[i]
        if l == "M4b_Beccantini":
            mult = sh_post[i] / max(du_post_64[m], 1e-12)
            txt = f"stag {sh_stag[i]:.2f}% | post {sh_post[i]:.2f}% ({mult:.1f}×) | bow {bow_tot:.2f}%"
            txt_col, fw = C_VERM, "bold"
        else:
            txt = f"stag {sh_stag[i]:.2f}% | post {sh_post[i]:.2f}% | bow {bow_tot:.2f}%"
            txt_col, fw = (C_NAVY if g != "32x128" else C_DARK), "normal"
        ax_c.text(x_end + 0.14, y_c[i], txt, va="center", ha="left", fontsize=5.35, color=txt_col, fontweight=fw)

    ax_c.set_yticks(y_c)
    ax_c.set_yticklabels([lbl for _, _, _, lbl in bar_items], fontsize=6.6)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 12.2)
    ax_c.set_xticks([0, 1, 2, 3, 4, 5])
    ax_c.set_xlabel(r"$\Omega_{\mathrm{stag}}+\Omega_{\mathrm{post}}$ share (%; $\Omega_{\mathrm{bow}}=\Omega_{\mathrm{stag}}+\Omega_{\mathrm{oblique}}$)")
    set_panel_title(ax_c, "c", r"Off-oblique spillover & full $\Omega_{\mathrm{bow}}$ share ($M=3\text{–}10$)")
    ax_c.grid(True, axis="x", alpha=0.30, ls="--", zorder=0)
    leg_c = ax_c.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.48, -0.22), fontsize=6.2, ncol=2)
    style_legend(leg_c)

    # =========================================================================
    # Panel (d): Angular profile of normalized Pi_at vs |phi| — INCLUDING M=10 TAV-Pr!
    # =========================================================================
    ax_d = fig.add_subplot(outer[1, 1])
    n_bins = 36
    phi_edges_deg = np.linspace(-180.0, 180.0, n_bins + 1)
    phi_centers_deg = 0.5 * (phi_edges_deg[:-1] + phi_edges_deg[1:])
    half = n_bins // 2
    abs_deg = phi_centers_deg[half:]

    def _folded_pdf(key_name: str) -> np.ndarray:
        sec = fields[f"{key_name}__sector_inst"]
        folded = sec[half:] + sec[:half][::-1]
        return 100.0 * folded / max(float(np.sum(folded)), 1.0e-30)

    curves_d = [
        ("64x256_M3_D_u", r"$M=3\ D_u$ (ES-Ac)", C_TEAL, "-", "o", "filled"),
        ("64x256_M6_D_u", r"$M=6\ D_u$ (ES-Ac)", C_BLUE, "-", "s", "filled"),
        ("64x256_M10_D_u", r"$M=10\ D_u$ (ES-Ac)", C_NAVY, "-", "^", "filled"),
        ("64x256_M3_M4b_Beccantini", r"$M=3$ TAV-Pr", C_AMBER, "--", "o", "open"),
        ("64x256_M6_M4b_Beccantini", r"$M=6$ TAV-Pr", C_VERM, "--", "s", "open"),
        ("64x256_M10_M4b_Beccantini", r"$M=10$ TAV-Pr", C_RED, ":", "^", "open"),
    ]
    for k, lbl, col, ls, mk, fill in curves_d:
        vals = _folded_pdf(k)
        is_tav = "M4b" in k
        ax_d.semilogy(
            abs_deg, np.maximum(vals, 1.0e-4),
            color=col, ls=ls, marker=mk,
            ms=3.6 if not is_tav else 3.3,
            mfc=col if fill == "filled" else "white",
            mew=0.9, lw=1.55 if is_tav else 1.45,
            label=lbl,
        )

    ax_d.axvspan(0.0, 15.0, color="#E6F5FC", alpha=0.75, zorder=0)
    ax_d.axvline(15.0, color=C_BLUE, ls=":", lw=0.8)
    ax_d.text(7.5, 44.0, r"$\Omega_{\mathrm{stag}}$" + "\n(<1%)", ha="center", va="top",
              fontsize=6.0, color=C_BLUE, fontweight="bold")
    ax_d.axvspan(130.0, 180.0, color="#FFF2E8", alpha=0.65, zorder=0)
    ax_d.text(155.0, 44.0, "Lee wake\n(TAV-Pr leaks\n2.6–4.9×)", ha="center", va="top",
              fontsize=6.0, color=C_VERM, fontweight="bold")

    ax_d.set_xlim(0.0, 180.0)
    ax_d.set_xticks([0, 30, 60, 90, 120, 150, 180])
    ax_d.set_ylim(1.5e-3, 62.0)
    ax_d.set_xlabel(r"Angular distance from stagnation nose $|\phi|$ (deg)")
    ax_d.set_ylabel(r"Angular $\dot E_{at}$ share per 10° bin (%, log)")
    set_panel_title(ax_d, "d", r"Angular $\dot E_{at}$ distribution & wake suppression ($64\times 256$)")
    ax_d.grid(True, which="major", alpha=0.30, ls="--")
    leg_d = ax_d.legend(loc="lower left", bbox_to_anchor=(0.10, 0.01), fontsize=5.9, ncol=2, columnspacing=0.8, handlelength=1.8)
    style_legend(leg_d)
    leg_d.get_frame().set_alpha(0.95)

    save_pub_figure(fig, FIG_DIR, "fig9_v5_curved_cylinder")


if __name__ == "__main__":
    plot_fig9_v5()
