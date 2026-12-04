"""Generate v5 Fig. 2 and Fig. 3 (WP2 controlled ablation & spatial maps) using jcp_pub_style.py.

Satisfies Track B B5.2 requirements:
  - New Fig. 2 (fig2_v5_matched_budget_and_leakage.{png,pdf}):
      * Incorporates TAV-Ac (M4-J) across panels (a), (b), and (c).
      * Fixes old Fig. 4(b) ES-CPr (M2b) marker/legend mismatch (every point matches legend).
      * Uses strictly semantic A0.2 names (ES-Ac, TAV-Ac, ES-Pr, ES-CPr, ES-Un, TAV-Pr,
        TAV-Un, TAV-Cons, TAV-Mom, Normal-Only, KEP-ES(Rus), Matrix ES-Roe) and MCS-6.
  - New Fig. 3 (fig3_v5_spatial_maps_and_negativity.{png,pdf}):
      * Compressed to 1x3: (a) ES-Ac, (b) TAV-Pr, (c) TAV-Cons.
      * Clearly labels time-integrated cell budget E_{tan,ij} (actual TAV-Cons cell min =
        -7.50e-6, fully inside [-1e-4, 1e-4] without clipping) while distinguishing
        instantaneous face peak min Pi_tan = -0.72, eliminating colorbar truncation ambiguity.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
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
    C_LIGHT,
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

OUT_DATA = Path(__file__).resolve().parent / "outputs"
FIG_DIR = ROOT / "Paper" / "jcp_v2" / "figures"


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_fig2_v5() -> None:
    setup_jcp_style(base_size=8.4)
    r1 = {r["label"]: r for r in _load_csv(OUT_DATA / "partA1_regime1_case8_matched_budget.csv")}
    r2 = {r["label"]: r for r in _load_csv(OUT_DATA / "partA2_regime2_case8_3x_budget.csv")}
    vtx = {r["label"]: r for r in _load_csv(OUT_DATA / "partB_vortex_leakage_audit.csv")}
    mach = _load_csv(OUT_DATA / "partC_mach_scaling_audit.csv")
    m6 = {r["scheme"]: r for r in _load_csv(OUT_DATA / "partD_m6_gouasmi_case8.csv")}

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.7), constrained_layout=True)

    # =========================================================================
    # Panel (a): MCS-6 High-k ripple energy (% of B_u) under matched E_tan / E_total
    # =========================================================================
    ax = axes[0, 0]
    hf_bu = float(r1["B_u"]["front_high_k"])
    keys_a = [
        ("normal_acoustic_only", "Normal-\nOnly"),
        ("compression_pressure_es", "ES-CPr"),
        ("acoustic_es", "ES-Ac\n(ours)"),
        ("classical_tav_ns_acoustic", "TAV-Ac\n(mech. J)"),
        ("pressure_es", "ES-Pr"),
        ("classical_tav_ns_pressure", "TAV-Pr"),
        ("classical_tav_cons", "TAV-\nCons*"),
        ("ungated_es", "ES-Un"),
    ]
    x_pos = np.arange(len(keys_a))
    w = 0.36
    v1 = [100.0 * float(r1[k]["front_high_k"]) / hf_bu for k, _ in keys_a]
    v2 = [100.0 * float(r2[k]["front_high_k"]) / hf_bu for k, _ in keys_a]

    # Highlight ES-Ac and TAV-Ac pair sharing identical quadratic gate J
    ax.axvspan(1.52, 3.48, color="#EDF4FA", zorder=0)
    ax.axhline(100.0, color=C_GRAY, ls="--", lw=0.85, zorder=1, label=r"$B_u$ baseline ($100\%$)")
    b1 = ax.bar(x_pos - w / 2, v1, width=w, color=C_SLATE, edgecolor="none", zorder=3, label=r"Regime I (1× budget)")
    b2 = ax.bar(x_pos + w / 2, v2, width=w, color=C_VERM, edgecolor="none", zorder=3, label=r"Regime II (3× budget)")
    for idx_b, (rect, val) in enumerate(zip(b1, v1)):
        y_off = 3.2 if idx_b == 0 else 1.8
        x_off = -0.04 if idx_b == 0 else 0.0
        ax.text(rect.get_x() + rect.get_width() / 2 + x_off, val + y_off, f"{val:.0f}", ha="center", va="bottom", fontsize=6.0, color=C_NAVY)
    for idx_b, (rect, val) in enumerate(zip(b2, v2)):
        y_off = 3.2 if idx_b == 0 else 1.8
        x_off = 0.04 if idx_b == 0 else 0.0
        ax.text(rect.get_x() + rect.get_width() / 2 + x_off, val + y_off, f"{val:.0f}", ha="center", va="bottom", fontsize=6.0, color=C_RED)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in keys_a], fontsize=6.5)
    ax.set_ylabel(r"Front high-mode $E_{\mathrm{HF}}$ (% of $B_u$)")
    ax.set_ylim(0, 140)
    set_panel_title(ax, "a", r"MCS-6 matched-budget ripple response")
    ax.grid(True, axis="y", alpha=0.30, ls="--", zorder=0)
    leg_a = ax.legend(loc="upper right", fontsize=6.5)
    style_legend(leg_a)

    # =========================================================================
    # Panel (b): Zero-recalibration smooth-vortex leakage (TAV-Ac added, legend 100% matched!)
    # =========================================================================
    ax = axes[0, 1]
    keys_b = [
        ("acoustic_es", "ES-Ac (ours)", "ours"),
        ("compression_pressure_es", "ES-CPr", "quad_es"),
        ("classical_tav_ns_acoustic", "TAV-Ac (mech. J)", "tav_j"),
        ("pressure_es", "ES-Pr", "lin_psd"),
        ("classical_tav_mom_only", "TAV-Mom*", "non_psd"),
        ("classical_tav_ns_pressure", "TAV-Pr (surrogate)", "lin_psd"),
        ("classical_tav_cons", "TAV-Cons*", "non_psd"),
        ("ungated_es", "ES-Un", "ungated"),
        ("classical_tav_ns_ungated", "TAV-Un", "ungated"),
    ]
    y_pos = np.arange(len(keys_b))
    ratios = [float(vtx[k]["leakage_ratio_vs_acoustic"]) for k, _, _ in keys_b]

    for yi in y_pos:
        if yi in (0, 2):
            ax.axhspan(yi - 0.42, yi + 0.42, color="#EDF4FA" if yi == 0 else "#ECF8F3", zorder=0)
        elif yi % 2 == 0:
            ax.axhspan(yi - 0.42, yi + 0.42, color="#F7F9FB", zorder=0)
    ax.axvline(1.0, color=C_NAVY, ls=":", lw=1.0, zorder=1)

    # Strict 1-to-1 tier styling matching legend handles
    tier_style = {
        "ours":    (C_BLUE, C_NAVY, C_BLUE, "o", 6.5),
        "quad_es": (C_BLUE, C_BLUE, "white", "o", 5.8),
        "tav_j":   (C_TEAL, C_TEAL, C_TEAL, "^", 6.0),
        "lin_psd": (C_AMBER, "#9A6700", C_AMBER, "s", 5.2),
        "non_psd": (C_RED, C_RED, "#FFF0EE", "D", 5.2),
        "ungated": (C_GRAY, C_DARK, C_GRAY, "v", 5.2),
    }

    for yi, (k, _, tier), val in zip(y_pos, keys_b, ratios):
        stem_c, edge_c, mfc, mk, ms = tier_style[tier]
        ax.hlines(yi, 1.0, val, color=stem_c, lw=2.1, alpha=0.85, zorder=2)
        ax.plot(val, yi, marker=mk, ms=ms, color=edge_c, mfc=mfc, mew=1.15, zorder=4)

        neg_pct = 100.0 * float(vtx[k]["neg_face_fraction"])
        tag = f"{val:.1f}×" if val >= 2.0 else f"{val:.2f}×"
        if neg_pct > 0.0:
            tag += f" ({neg_pct:.1f}% neg)"
        txt_col = C_NAVY if tier == "ours" else (C_TEAL if tier == "tav_j" else (C_RED if tier == "non_psd" else C_DARK))
        x_txt = max(val, 1.0) * 1.26
        ax.text(
            x_txt, yi, tag, va="center", ha="left", fontsize=6.4,
            color=txt_col, fontweight="bold" if tier in ("ours", "tav_j", "non_psd") else "normal",
        )

    handles_b = [
        mpl.lines.Line2D([], [], color=C_NAVY, mfc=C_BLUE, marker="o", ms=5.4, lw=1.5, label="ES-Ac (ours)"),
        mpl.lines.Line2D([], [], color=C_BLUE, mfc="white", marker="o", ms=5.0, lw=1.5, label="ES-CPr (comp. PSD)"),
        mpl.lines.Line2D([], [], color=C_TEAL, mfc=C_TEAL, marker="^", ms=5.2, lw=1.5, label="TAV-Ac (mech. J)"),
        mpl.lines.Line2D([], [], color="#9A6700", mfc=C_AMBER, marker="s", ms=4.8, lw=1.5, label="Linear-p PSD"),
        mpl.lines.Line2D([], [], color=C_RED, mfc="#FFF0EE", marker="D", ms=4.8, lw=1.5, label="Non-PSD*"),
        mpl.lines.Line2D([], [], color=C_DARK, mfc=C_GRAY, marker="v", ms=4.8, lw=1.5, label="Ungated"),
    ]
    leg_b = ax.legend(handles=handles_b, loc="upper right", fontsize=5.7, ncol=2, columnspacing=0.7, handlelength=1.4)
    style_legend(leg_b)

    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _ in keys_b], fontsize=6.9)
    ax.invert_yaxis()
    ax.set_xlim(0.55, 2400.0)
    ax.set_ylim(len(keys_b) - 0.35, -0.65)
    ax.set_xlabel(r"Smooth-vortex leakage $E_{\mathrm{tan}}^{\mathrm{vortex}} / E_{\mathrm{tan}}^{\mathrm{vortex}}(\mathrm{ES\text{-}Ac})$")
    set_panel_title(ax, "b", r"Zero-recalibration vortex leakage ($64^2,\ T=10$)")
    ax.grid(True, axis="x", which="major", alpha=0.30, ls="--", zorder=0)

    # =========================================================================
    # Panel (c): High-Mach thermodynamic vs mechanical weight (ES-Ac / TAV-Ac == 2*beta*p/rho!)
    # =========================================================================
    ax = axes[1, 0]
    m_vals = np.array([float(r["mach"]) for r in mach])
    w_rat = np.array([float(r["thermo_to_mech_ratio"]) for r in mach])
    pi_ac = np.array([float(r["pi_tan_acoustic_es"]) for r in mach])
    pi_ns = np.array([float(r["pi_tan_classical_tav_ns_pressure"]) for r in mach])

    ax.semilogy(
        m_vals, w_rat, "-o", color=C_BLUE, lw=1.6,
        label=r"Exact $2\bar\beta\bar p/\bar\rho = \Pi_{\mathrm{tan}}(\mathrm{ES\text{-}Ac})/\Pi_{\mathrm{tan}}(\mathrm{TAV\text{-}Ac})$",
    )
    ax.semilogy(
        m_vals, pi_ac / pi_ns, "--s", color=C_VERM, mfc="white", lw=1.5,
        label=r"$\Pi_{\mathrm{tan}}(\mathrm{ES\text{-}Ac})/\Pi_{\mathrm{tan}}(\mathrm{TAV\text{-}Pr})$ (equal coeff.)",
    )
    m_ref = np.linspace(3.0, 20.0, 50)
    ax.semilogy(m_ref, 0.088 * m_ref**2, ":", color=C_DARK, lw=1.0, label=r"$O(M^2)$ reference")
    ax.annotate(
        f"$M=6$: {w_rat[2]:.2f}×\n$M=20$: {w_rat[-1]:.1f}×",
        xy=(20.0, w_rat[-1]),
        xytext=(12.2, 4.4),
        fontsize=6.9,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8),
        color=C_BLUE,
        fontweight="bold",
    )
    ax.text(
        0.31, 0.05,
        r"TAV-Cons $\Pi_{\mathrm{tan}}<0$ at all $M\in[2,20]$" + "\nMCS-6: 9.51% neg; TAV-Mom: 0.97%",
        transform=ax.transAxes,
        fontsize=6.3,
        color=C_RED,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF5F3", edgecolor=C_RED, lw=0.6),
    )
    ax.set_xlabel(r"Upstream Mach number $M$")
    ax.set_ylabel("Congruence / mechanical ratio")
    ax.set_xlim(1.5, 21.0)
    ax.set_ylim(0.22, 1300.0)
    set_panel_title(ax, "c", r"High-Mach thermodynamic vs. mechanical weight")
    ax.grid(True, which="major", alpha=0.30, ls="--")
    leg_c = ax.legend(loc="upper left", fontsize=6.3)
    style_legend(leg_c)

    # =========================================================================
    # Panel (d): A posteriori eigenfamily shares vs constructive ES-Ac pathways
    # =========================================================================
    ax = axes[1, 1]
    labels_d = [
        "KEP-ES(Rus)\n(monolithic)",
        "Matrix ES-Roe\n(monolithic)",
        "ES-Ac (ours)\n(constructive)",
    ]
    y_d = np.arange(3)
    s1 = [
        100.0 * float(m6["kep_es_rus"]["share_acoustic"]),
        100.0 * float(m6["es_roe"]["share_acoustic"]),
        100.0 * float(r1["acoustic_es"]["E_aa"]) / float(r1["acoustic_es"]["E_total"]),
    ]
    s2 = [
        100.0 * float(m6["kep_es_rus"]["share_contact"]),
        100.0 * float(m6["es_roe"]["share_contact"]),
        100.0 * float(r1["acoustic_es"]["E_bg"]) / float(r1["acoustic_es"]["E_total"]),
    ]
    s3 = [
        100.0 * float(m6["kep_es_rus"]["share_shear"]),
        100.0 * float(m6["es_roe"]["share_shear"]),
        100.0 * float(r1["acoustic_es"]["E_tan"]) / float(r1["acoustic_es"]["E_total"]),
    ]
    ax.barh(y_d, s1, height=0.38, color=C_SLATE, edgecolor="white", lw=0.9, zorder=3, label=r"Acoustic / $E_{aa}$")
    ax.barh(y_d, s2, left=s1, height=0.38, color=C_LIGHT, edgecolor="white", lw=0.9, zorder=3, label=r"Contact / $E_{\mathrm{bg}}$")
    ax.barh(y_d, s3, left=np.array(s1) + np.array(s2), height=0.38, color=C_VERM, edgecolor="none", zorder=3, label=r"Shear / $E_{at}$")

    annots = [
        f"$E_{{\\mathrm{{tot}}}}=2.067$, $W_s=0.0370$, shear = {s3[0]:.2f}%",
        f"$E_{{\\mathrm{{tot}}}}=1.925$, $W_s=0.0105$, $E_{{\\mathrm{{HF}}}}=6.16\\times 10^{{-6}}$ (5.1×)",
        f"$E_{{\\mathrm{{tot}}}}=2.017$, $W_s=0.0258$, $E_{{\\mathrm{{HF}}}}=1.21\\times 10^{{-6}}$, $E_{{at}} = {s3[2]:.2f}\\%$",
    ]
    for yi, txt in zip(y_d, annots):
        ax.text(1.0, yi + 0.35, txt, fontsize=6.4, color=C_DARK, va="top")

    ax.set_yticks(y_d)
    ax.set_yticklabels(labels_d, fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 102)
    ax.set_ylim(2.72, -0.78)
    ax.set_xlabel("Share of total MCS-6 entropy production (%)")
    set_panel_title(ax, "d", r"A posteriori modal vs. constructive pathways")
    leg_d = ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.6, columnspacing=0.9)
    style_legend(leg_d)
    ax.grid(True, axis="x", alpha=0.30, ls="--")

    save_pub_figure(fig, FIG_DIR, "fig2_v5_matched_budget_and_leakage")


def plot_fig3_v5() -> None:
    setup_jcp_style(base_size=8.4)
    maps = np.load(OUT_DATA / "partA1_cell_maps.npz")

    nx, ny = 128, 32
    x_c = (np.arange(nx) + 0.5) / nx
    y_c = (np.arange(ny) + 0.5) * (0.25 / ny)
    ix = (x_c >= 0.30) & (x_c <= 0.70)
    xs = x_c[ix]

    fig = plt.figure(figsize=(11.2, 3.15), constrained_layout=True)
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 0.048, 1.0, 0.048])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    cax_pos = fig.add_subplot(gs[0, 2])
    ax_c = fig.add_subplot(gs[0, 3])
    cax_div = fig.add_subplot(gs[0, 4])

    norm_pos = mcolors.LogNorm(vmin=1.0e-9, vmax=1.0e-4)
    im_pos = None
    for ax, letter, key, title in [
        (ax_a, "a", "acoustic_es", r"ES-Ac ($\Lambda_s=99.81\%$, $0\%$ neg)"),
        (ax_b, "b", "classical_tav_ns_pressure", r"TAV-Pr ($\Lambda_s=99.01\%$, $0\%$ neg)"),
    ]:
        field = np.maximum(maps[f"pi_tan_{key}"][:, ix], 1.0e-12)
        im_pos = ax.pcolormesh(xs, y_c, field, cmap="viridis", norm=norm_pos, shading="auto")
        ax.axvline(0.42, color="white", ls="--", lw=0.75, alpha=0.85)
        ax.axvline(0.58, color="white", ls="--", lw=0.75, alpha=0.85)
        set_panel_title(ax, letter, title, fontsize=8.0)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.6)

    cbar_pos = fig.colorbar(im_pos, cax=cax_pos, extend="min")
    cbar_pos.set_label(r"Cell-integrated $E_{\mathrm{tan},ij} \geq 0$ [(a)–(b)]", fontsize=7.6)
    cbar_pos.ax.tick_params(labelsize=6.8)

    # Panel (c): TAV-Cons cell-integrated signed map (actual range [-7.50e-6, +4.73e-5], unclipped!)
    field_cons = maps["pi_tan_classical_tav_cons"][:, ix]
    norm_div = mcolors.SymLogNorm(linthresh=1.0e-7, linscale=0.6, vmin=-1.0e-4, vmax=1.0e-4)
    im_div = ax_c.pcolormesh(xs, y_c, field_cons, cmap="RdBu_r", norm=norm_div, shading="auto")
    ax_c.axvline(0.42, color=C_DARK, ls="--", lw=0.75, alpha=0.85)
    ax_c.axvline(0.58, color=C_DARK, ls="--", lw=0.75, alpha=0.85)
    set_panel_title(ax_c, "c", r"TAV-Cons ($9.51\%$ neg faces)", fontsize=8.0)
    ax_c.text(
        0.018, 0.04,
        r"Cell $\min\,E_{\mathrm{tan},ij}$" + "\n" + r"$=-7.5\times 10^{-6}$" + "\n" + r"(face peak: $-0.72$)",
        transform=ax_c.transAxes, fontsize=4.85, color=C_DARK, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.13", facecolor="white", alpha=0.96, edgecolor="#888888", lw=0.5),
    )
    ax_c.set_xlabel(r"$x$")
    ax_c.set_ylabel(r"$y$")
    for sp in ("top", "right"):
        ax_c.spines[sp].set_visible(True)
        ax_c.spines[sp].set_linewidth(0.6)

    cbar_div = fig.colorbar(im_div, cax=cax_div, extend="both")
    cbar_div.set_label(r"Signed $E_{\mathrm{tan},ij}$ (blue $<0$)", fontsize=7.6)
    cbar_div.ax.tick_params(labelsize=6.8)

    save_pub_figure(fig, FIG_DIR, "fig3_v5_spatial_maps_and_negativity")


def main() -> None:
    plot_fig2_v5()
    plot_fig3_v5()


if __name__ == "__main__":
    main()
