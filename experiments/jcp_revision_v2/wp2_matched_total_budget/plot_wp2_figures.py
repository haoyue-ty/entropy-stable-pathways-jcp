"""Publication-grade JCP figures for WP2 (run in Conda analysis-env).

Generates two 600-DPI PNG + vector PDF figures under Paper/jcp_v2/figures/:
  - fig_wp2a_matched_budget_and_leakage
  - fig_wp2b_spatial_maps_and_negativity
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np


OUT_DATA = Path(__file__).resolve().parent / "outputs"
FIG_DIR = Path(__file__).resolve().parents[3] / "Paper" / "jcp_v2" / "figures"

# Okabe-Ito colorblind-safe publication palette (retained unchanged for non-bar panels)
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_PURP = "#CC79A7"
C_AMBER = "#E69F00"
C_SKY = "#56B4E9"
C_DARK = "#222222"
C_GRAY = "#777777"

# Refined low-saturation JCP editorial palette for bar / lollipop panels
B_NAVY = "#2B5B84"      # Proposed / primary hero accent
B_SLATE = "#4A7BA7"     # Primary calm slate-blue (Regime I / Acoustic E_aa)
B_MIST = "#9EC4DE"      # Soft powder-blue (Contact E_bg / secondary tier)
B_CORAL = "#DF7A57"     # Warm muted coral-terracotta (Regime II / Shear E_at / non-PSD flag)
B_CORAL_TXT = "#BD5737" # Darker coral for crisp legible text labels
B_SAGE = "#5B9A8B"      # Muted sage-teal
B_NEUT = "#8E9EAE"      # Neutral cool slate-gray for external baselines
B_DARK = "#2B3440"      # Clean charcoal ink


def setup_jcp_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.6,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.2,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.5,
        "lines.markersize": 4.8,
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


def save_fig(fig: plt.Figure, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=600)
    fig.savefig(FIG_DIR / f"{stem}.pdf")
    plt.close(fig)
    print(f"[PLOT] Saved {FIG_DIR / (stem + '.png')}", flush=True)


def plot_wp2a() -> None:
    r1 = {r["label"]: r for r in load_csv(OUT_DATA / "partA1_regime1_case8_matched_budget.csv")}
    r2 = {r["label"]: r for r in load_csv(OUT_DATA / "partA2_regime2_case8_3x_budget.csv")}
    vtx = {r["label"]: r for r in load_csv(OUT_DATA / "partB_vortex_leakage_audit.csv")}
    mach = load_csv(OUT_DATA / "partC_mach_scaling_audit.csv")
    m6 = {r["scheme"]: r for r in load_csv(OUT_DATA / "partD_m6_gouasmi_case8.csv")}

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.4), constrained_layout=True)

    # Panel (a): Case 8 High-k ripple energy (% of B_u) under matched total/tangential budget
    ax = axes[0, 0]
    hf_bu = float(r1["B_u"]["front_high_k"])
    keys_a = [
        ("normal_acoustic_only", "M5\nNormal"),
        ("compression_pressure_es", "M2b\nComp-P"),
        ("acoustic_es", "M1\nAcoustic"),
        ("pressure_es", "M2a\nPress-ES"),
        ("classical_tav_ns_pressure", "M4b\nNS-TAV"),
        ("classical_tav_cons", "M4a\nCons.*"),
        ("ungated_es", "M3\nUngated"),
    ]
    x_pos = np.arange(len(keys_a))
    w = 0.35
    v1 = [100.0 * float(r1[k]["front_high_k"]) / hf_bu for k, _ in keys_a]
    v2 = [100.0 * float(r2[k]["front_high_k"]) / hf_bu for k, _ in keys_a]
    ax.axvspan(1.52, 2.48, color="#EDF4FA", zorder=0)
    ax.axhline(100.0, color="#64748B", ls="--", lw=0.85, zorder=1, label=r"$B_u$ baseline ($100\%$)")
    b1 = ax.bar(x_pos - w / 2, v1, width=w, color=B_SLATE, edgecolor="none", zorder=3, label=r"Regime I ($1\times$ coeff.)")
    b2 = ax.bar(x_pos + w / 2, v2, width=w, color=B_CORAL, edgecolor="none", zorder=3, label=r"Regime II ($3\times$ coeff.)")
    for rect, val in zip(b1, v1):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 2.0, f"{val:.0f}", ha="center", va="bottom", fontsize=6.5, color=B_NAVY)
    for rect, val in zip(b2, v2):
        ax.text(rect.get_x() + rect.get_width() / 2, val + 2.0, f"{val:.0f}", ha="center", va="bottom", fontsize=6.5, color=B_CORAL_TXT)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in keys_a], fontsize=6.9)
    ax.set_ylabel(r"Front high-$k$ energy (% of $B_u$)")
    ax.set_ylim(0, 138)
    ax.set_title(r"$\mathbf{(a)}$  Case 8 matched-$E_{\mathrm{total}}$ ripple response", loc="left", pad=6)
    ax.grid(True, axis="y", alpha=0.25, ls="--", zorder=0)
    ax.legend(frameon=False, loc="upper right", fontsize=7.0)

    # Panel (b): Zero-recalibration smooth-vortex parasitic tangential leakage (log-scale Cleveland lollipop)
    ax = axes[0, 1]
    keys_b = [
        ("acoustic_es", "M1: Acoustic ES (ours)", "ours"),
        ("compression_pressure_es", "M2b: Comp. pressure", "psd_low"),
        ("pressure_es", "M2a: Pressure ES", "psd_mid"),
        ("classical_tav_mom_only", "M4c: Mom-only TAV*", "non_psd"),
        ("classical_tav_ns_pressure", "M4b: NS-TAV (surrogate)", "psd_mid"),
        ("classical_tav_cons", "M4a: Cons. TAV*", "non_psd"),
        ("ungated_es", "M3: Ungated ES", "ungated"),
        ("classical_tav_ns_ungated", "M4b': Ungated NS-TAV", "ungated"),
    ]
    y_pos = np.arange(len(keys_b))
    ratios = [float(vtx[k]["leakage_ratio_vs_acoustic"]) for k, _, _ in keys_b]
    # Soft subtle zebra striping for effortless horizontal tracking
    for yi in y_pos:
        if yi == 0:
            ax.axhspan(yi - 0.42, yi + 0.42, color="#EDF4FA", zorder=0)
        elif yi % 2 == 0:
            ax.axhspan(yi - 0.42, yi + 0.42, color="#F7F9FB", zorder=0)
    ax.axvline(1.0, color=B_NAVY, ls=":", lw=1.0, zorder=1)

    for yi, (k, _, tier), val in zip(y_pos, keys_b, ratios):
        if tier == "ours":
            stem_c, dot_c, mfc, mk, ms = B_NAVY, B_NAVY, B_NAVY, "o", 6.8
        elif tier == "psd_low":
            stem_c, dot_c, mfc, mk, ms = B_SLATE, B_SLATE, B_MIST, "o", 5.8
        elif tier == "psd_mid":
            stem_c, dot_c, mfc, mk, ms = B_SAGE, B_SAGE, B_SAGE, "s", 5.4
        elif tier == "non_psd":
            stem_c, dot_c, mfc, mk, ms = B_CORAL, B_CORAL_TXT, "#FFF3EE", "D", 5.4
        else:
            stem_c, dot_c, mfc, mk, ms = B_NEUT, "#52606D", "#6C7A89", "o", 5.6

        ax.hlines(yi, 1.0, val, color=stem_c, lw=2.2, alpha=0.85, zorder=2)
        ax.plot(val, yi, marker=mk, ms=ms, color=dot_c, mfc=mfc, mew=1.15, zorder=4)

        neg_pct = 100.0 * float(vtx[k]["neg_face_fraction"])
        tag = f"{val:.1f}×" if val >= 2.0 else f"{val:.2f}×"
        if neg_pct > 0.0:
            tag += f" ({neg_pct:.1f}% neg)"
        txt_col = B_NAVY if tier == "ours" else (B_CORAL_TXT if tier == "non_psd" else B_DARK)
        x_txt = max(val, 1.0) * 1.24 if tier != "psd_low" else 1.24
        ax.text(
            x_txt, yi, tag, va="center", ha="left", fontsize=6.7,
            color=txt_col, fontweight="bold" if tier in ("ours", "non_psd") else "normal",
        )

    # Compact legend explaining marker semantics (PSD vs non-PSD negative faces)
    h_ours = mpl.lines.Line2D([], [], color=B_NAVY, marker="o", ms=5.5, lw=1.6, label="Ours (M1)")
    h_psd = mpl.lines.Line2D([], [], color=B_SAGE, marker="s", ms=4.8, lw=1.6, label="PSD gated")
    h_non = mpl.lines.Line2D([], [], color=B_CORAL_TXT, mfc="#FFF3EE", marker="D", ms=4.8, lw=1.6, label="Non-PSD*")
    h_ung = mpl.lines.Line2D([], [], color="#52606D", mfc="#6C7A89", marker="o", ms=4.8, lw=1.6, label="Ungated")
    ax.legend(handles=[h_ours, h_psd, h_non, h_ung], frameon=False, loc="upper right", fontsize=6.2, ncol=2, columnspacing=0.8, handlelength=1.4)

    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl, _ in keys_b], fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlim(0.55, 1600.0)
    ax.set_ylim(7.6, -0.65)
    ax.set_xlabel(r"Smooth-vortex leakage $E_{\mathrm{tan}}^{\mathrm{vortex}} / E_{\mathrm{tan}}^{\mathrm{vortex}}(\mathrm{M1})$")
    ax.set_title(r"$\mathbf{(b)}$  Zero-recalibration vortex leakage ($64\times 64,\ T=10$)", loc="left", pad=6)
    ax.grid(True, axis="x", which="major", alpha=0.25, ls="--", zorder=0)

    # Panel (c): Mach scaling of entropy-metric thermodynamic weight vs NS mechanical weight
    ax = axes[1, 0]
    m_vals = np.array([float(r["mach"]) for r in mach])
    w_rat = np.array([float(r["thermo_to_mech_ratio"]) for r in mach])
    pi_ac = np.array([float(r["pi_tan_acoustic_es"]) for r in mach])
    pi_ns = np.array([float(r["pi_tan_classical_tav_ns_pressure"]) for r in mach])

    ax.semilogy(m_vals, w_rat, "-o", color=C_BLUE, label=r"Weight ratio $(2\bar\beta\bar p a)/(\bar\rho a)$")
    ax.semilogy(m_vals, pi_ac / pi_ns, "--s", color=C_VERM, mfc="white", label=r"$\Pi_{\mathrm{tan}}(\mathrm{M1})/\Pi_{\mathrm{tan}}(\mathrm{M4b})$ (equal $c$)")
    m_ref = np.linspace(3.0, 20.0, 50)
    ax.semilogy(m_ref, 0.088 * m_ref**2, ":", color=C_DARK, lw=1.0, label=r"$\propto M^2$ scaling")
    ax.annotate(
        f"$M=6$: {w_rat[2]:.2f}×\n$M=20$: {w_rat[-1]:.1f}×",
        xy=(20.0, w_rat[-1]),
        xytext=(12.0, 4.8),
        fontsize=7.1,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.8),
        color=C_BLUE,
    )
    ax.text(
        0.31, 0.05,
        r"Cons-TAV $\Pi_{\mathrm{tan}}<0$ at all $M\in[2,20]$" + "\nCase 8: 9.51% neg; Mom-only: 0.97%",
        transform=ax.transAxes,
        fontsize=6.6,
        color=C_VERM,
        bbox=dict(boxstyle="round,pad=0.26", facecolor="#fff5f0", edgecolor=C_VERM, lw=0.6),
    )
    ax.set_xlabel(r"Upstream Mach number $M$")
    ax.set_ylabel("Entropy-metric / mechanical ratio")
    ax.set_xlim(1.5, 21.0)
    ax.set_ylim(0.22, 1200.0)
    ax.set_title(r"$\mathbf{(c)}$  High-Mach thermodynamic vs. mechanical weight", loc="left", pad=6)
    ax.grid(True, which="major", alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)

    # Panel (d): M6 Gouasmi (2022) a posteriori eigenfamily shares vs constructive M1 pathway budget
    ax = axes[1, 1]
    labels_d = [
        "KEP-ES(Rus)\n(Gouasmi M6)",
        "Matrix ES-Roe\n(Gouasmi M6)",
        "M1: Acoustic ES\n(Constructive)",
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
    ax.barh(y_d, s1, height=0.38, color=B_SLATE, edgecolor="white", lw=0.9, zorder=3, label=r"Acoustic / $E_{aa}$")
    ax.barh(y_d, s2, left=s1, height=0.38, color=B_MIST, edgecolor="white", lw=0.9, zorder=3, label=r"Contact / $E_{\mathrm{bg}}$")
    ax.barh(y_d, s3, left=np.array(s1) + np.array(s2), height=0.38, color=B_CORAL, edgecolor="none", zorder=3, label=r"Shear / $E_{at}$")

    annots = [
        f"$E_{{\\mathrm{{tot}}}}=2.067$, $W_s=0.0370$, shear={s3[0]:.2f}%",
        f"$E_{{\\mathrm{{tot}}}}=1.925$, $W_s=0.0105$, HF=$6.16\\times 10^{{-6}}$ (5.1×)",
        f"$E_{{\\mathrm{{tot}}}}=2.017$, $W_s=0.0258$, HF=$1.21\\times 10^{{-6}}$, $E_{{at}}$={s3[2]:.2f}%",
    ]
    for yi, txt in zip(y_d, annots):
        ax.text(1.0, yi + 0.36, txt, fontsize=6.7, color=B_DARK, va="top")

    ax.set_yticks(y_d)
    ax.set_yticklabels(labels_d, fontsize=7.2)
    ax.invert_yaxis()
    ax.set_xlim(0, 102)
    ax.set_ylim(2.72, -0.78)
    ax.set_xlabel("Share of total Case-8 entropy production (%)")
    ax.set_title(r"$\mathbf{(d)}$  A posteriori modal vs. constructive pathways", loc="left", pad=6)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.8, columnspacing=0.9)
    ax.grid(True, axis="x", alpha=0.25, ls="--")

    save_fig(fig, "fig_wp2a_matched_budget_and_leakage")


def plot_wp2b() -> None:
    maps = np.load(OUT_DATA / "partA1_cell_maps.npz")

    nx, ny = 128, 32
    x_c = (np.arange(nx) + 0.5) / nx
    y_c = (np.arange(ny) + 0.5) * (0.25 / ny)
    ix = (x_c >= 0.30) & (x_c <= 0.70)
    xs = x_c[ix]

    fig = plt.figure(figsize=(8.0, 5.1), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 0.045])
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    cax_top = fig.add_subplot(gs[0, 2])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])
    cax_bot = fig.add_subplot(gs[1, 2])

    pos_panels = [
        (ax_a, "acoustic_es", r"$\mathbf{(a)}$  M1: Acoustic ES ($\Lambda_s=99.81\%$, $0\%$ neg)"),
        (ax_b, "classical_tav_ns_pressure", r"$\mathbf{(b)}$  M4b: NS-TAV surrogate ($\Lambda_s=99.01\%$, $0\%$ neg)"),
        (ax_c, "ungated_es", r"$\mathbf{(c)}$  M3: Ungated ES ($\Lambda_s=88.14\%$, $0\%$ neg)"),
    ]
    norm_pos = mcolors.LogNorm(vmin=1.0e-9, vmax=1.0e-4)
    im_pos = None
    for ax, key, title in pos_panels:
        field = np.maximum(maps[f"pi_tan_{key}"][:, ix], 1.0e-12)
        im_pos = ax.pcolormesh(xs, y_c, field, cmap="viridis", norm=norm_pos, shading="auto")
        ax.axvline(0.42, color="white", ls="--", lw=0.75, alpha=0.8)
        ax.axvline(0.58, color="white", ls="--", lw=0.75, alpha=0.8)
        ax.set_title(title, loc="left", pad=5, fontsize=8.1)
        ax.set_xlabel(r"$x$")
        ax.set_ylabel(r"$y$")

    cbar_pos = fig.colorbar(im_pos, cax=cax_top)
    cbar_pos.set_label(r"$\Pi_{\mathrm{tan}} \geq 0$  [(a)–(c)]", fontsize=8.0)

    # Panel (d): Signed diverging symlog map for M4a classical_tav_cons
    field_cons = maps["pi_tan_classical_tav_cons"][:, ix]
    norm_div = mcolors.SymLogNorm(linthresh=1.0e-7, linscale=0.6, vmin=-1.0e-4, vmax=1.0e-4)
    im_div = ax_d.pcolormesh(xs, y_c, field_cons, cmap="RdBu_r", norm=norm_div, shading="auto")
    ax_d.axvline(0.42, color=C_DARK, ls="--", lw=0.75, alpha=0.8)
    ax_d.axvline(0.58, color=C_DARK, ls="--", lw=0.75, alpha=0.8)
    ax_d.set_title(r"$\mathbf{(d)}$  M4a: Cons. TAV ($9.51\%$ neg faces, $\min=-0.72$)", loc="left", pad=5, fontsize=8.0)
    ax_d.set_xlabel(r"$x$")
    ax_d.set_ylabel(r"$y$")
    cbar_div = fig.colorbar(im_div, cax=cax_bot)
    cbar_div.set_label(r"Signed $\Pi_{\mathrm{tan}}$ (blue $<0$)", fontsize=8.0)

    save_fig(fig, "fig_wp2b_spatial_maps_and_negativity")


def main() -> None:
    setup_jcp_style()
    plot_wp2a()
    plot_wp2b()


if __name__ == "__main__":
    main()
