"""Publication-grade JCP figures for WP4 (run in Conda analysis-env).

Generates two 600-DPI PNG + vector PDF figures under Paper/jcp_v2/figures/:
  - fig_wp4a_muscl_boundary_and_tecno2_case8
  - fig_wp4b_vortex_convergence_and_closure
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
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
B_NAVY = "#2B5B84"
B_SLATE = "#4A7BA7"
B_MIST = "#9EC4DE"
B_CORAL = "#DF7A57"
B_CORAL_TXT = "#BD5737"
B_SAGE = "#559685"
B_SAGE_TXT = "#3B7566"
B_DARK = "#2B3440"


def setup_jcp_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.6,
        "axes.titlesize": 9.0,
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.1,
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


def plot_wp4a() -> None:
    c8 = {(r["scheme"], r["config"]): r for r in load_csv(OUT_DATA / "partB_case8_three_way.csv")}
    traces = json.loads((OUT_DATA / "partB_muscl_defect_traces.json").read_text(encoding="utf-8"))
    fields = np.load(OUT_DATA / "partB_case8_fields.npz")

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.3), constrained_layout=True)

    # Panel (a): MUSCL-MC semi-discrete defect trace vs strict TeCNO-2 / 1st-order closure
    ax = axes[0, 0]
    tr_d = traces["muscl_mc_D_u"]
    n_pts = len(tr_d)
    t_trace = np.linspace(0.0, 0.08, n_pts)
    rel_def = np.array([s["relative_defect_vs_D_rec"] for s in tr_d])
    r_ec_rat = np.array([abs(s["R_EC"]) / max(s["D_rec"], 1e-30) for s in tr_d])
    r_diss_rat = np.array([abs(s["R_diss"]) / max(s["D_rec"], 1e-30) for s in tr_d])
    id_res = np.array([max(s["identity_check_rel"], 1e-16) for s in tr_d])

    ax.semilogy(t_trace, rel_def, "-", color=C_VERM, lw=1.7, label=r"MUSCL-MC $|\Delta_{\mathrm{rec}}|/D_{\mathrm{rec}}$")
    ax.semilogy(t_trace, r_diss_rat, "--", color=C_AMBER, lw=1.2, label=r"MUSCL-MC $|R_{\mathrm{diss}}|/D_{\mathrm{rec}}$")
    ax.semilogy(t_trace, r_ec_rat, ":", color=C_PURP, lw=1.2, label=r"MUSCL-MC $|R_{\mathrm{EC}}|/D_{\mathrm{rec}}$")
    ax.axhline(float(c8[("tecno2_minmod", "D_u")]["max_closure_rel"]), color=C_BLUE, ls="-", lw=1.5, label=r"TeCNO-2 (minmod) $\max\,\epsilon_{\mathrm{SD}}$")
    ax.axhline(float(c8[("tecno2_eno2", "D_u")]["max_closure_rel"]), color=C_TEAL, ls="--", lw=1.3, label=r"TeCNO-2 (eno2) $\max\,\epsilon_{\mathrm{SD}}$")
    ax.semilogy(t_trace, id_res, ":", color=C_DARK, lw=1.0, label=r"MUSCL-MC identity residual")
    ax.set_xlabel(r"Time $t$ (Case 8)")
    ax.set_ylabel(r"Relative entropy-balance error / defect")
    ax.set_xlim(0.0, 0.08)
    ax.set_ylim(1.0e-16, 40.0)
    ax.set_title(r"$\mathbf{(a)}$  MUSCL-MC defect vs. strict TeCNO-2 closure", loc="left", pad=6)
    ax.grid(True, which="major", alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="center right", fontsize=6.7)

    # Panel (b): Case 8 total observable entropy budget & negative actual-face count (D_u)
    ax = axes[0, 1]
    schemes_b = [
        ("first_order", "1st-Order\nES"),
        ("tecno2_minmod", "TeCNO-2\n(minmod)"),
        ("tecno2_eno2", "TeCNO-2\n(eno2)"),
        ("muscl_mc", "Primitive\nMUSCL-MC"),
    ]
    x_b = np.arange(len(schemes_b))
    ebg = np.array([float(c8[(s, "D_u")]["E_bg"]) for s, _ in schemes_b])
    eaa = np.array([float(c8[(s, "D_u")]["E_aa"]) for s, _ in schemes_b])
    eat = np.array([float(c8[(s, "D_u")]["E_at"]) for s, _ in schemes_b])
    ax.bar(x_b, ebg, width=0.50, color=B_MIST, edgecolor="white", lw=0.85, zorder=3, label=r"$E_{\mathrm{bg}}$")
    ax.bar(x_b, eaa, bottom=ebg, width=0.50, color=B_SLATE, edgecolor="white", lw=0.85, zorder=3, label=r"$E_{aa}$")
    ax.bar(x_b, eat, bottom=ebg + eaa, width=0.50, color=B_CORAL, edgecolor="none", zorder=3, label=r"$E_{at}$")
    # Annotate total and negative actual faces
    totals = ebg + eaa + eat
    neg_counts = [float(c8[(s, "D_u")]["muscl_mean_neg_actual_faces"]) for s, _ in schemes_b]
    for xi, tot, nc in zip(x_b, totals, neg_counts):
        if nc == 0.0:
            lbl = f"{tot:.3f}\n(0 neg faces)"
            col = B_DARK
        else:
            lbl = f"{tot:.3f} (rec only)\n{nc:.0f} neg faces\n(151% rel. defect)"
            col = B_CORAL_TXT
        ax.text(xi, tot + 0.045, lbl, ha="center", va="bottom", fontsize=6.6, color=col, fontweight="bold" if nc > 0 else "normal")
    ax.set_xticks(x_b)
    ax.set_xticklabels([lbl for _, lbl in schemes_b], fontsize=7.3)
    ax.set_ylabel(r"Integrated Case-8 budget ($D_u$)")
    ax.set_ylim(0.0, 2.58)
    ax.set_title(r"$\mathbf{(b)}$  Closed RH budget vs. truncated $D_{\mathrm{rec}}$", loc="left", pad=6)
    ax.grid(True, axis="y", alpha=0.25, ls="--", zorder=0)
    ax.legend(frameon=False, loc="upper right", ncol=3, fontsize=7.0)

    # Panel (c): Cross-mode physical response (D_u vs B_u) across all 4 spatial discretizations (paired vertical lollipop)
    ax = axes[1, 0]
    dx = 0.16
    hf_drop = [
        100.0 * (1.0 - float(c8[(s, "D_u")]["front_high_k"]) / float(c8[(s, "B_u")]["front_high_k"]))
        for s, _ in schemes_b
    ]
    ws_drop = [
        100.0 * (1.0 - float(c8[(s, "D_u")]["shock_width"]) / float(c8[(s, "B_u")]["shock_width"]))
        for s, _ in schemes_b
    ]
    # Soft vertical grouping bands behind each scheme for clear visual pairing
    for xi in x_b:
        ax.axvspan(xi - 0.30, xi + 0.30, color="#F4F7FA" if xi % 2 == 0 else "#FFFFFF", zorder=0)
    ax.vlines(x_b - dx, 0.0, hf_drop, color=B_SLATE, lw=2.6, alpha=0.82, zorder=2)
    ax.vlines(x_b + dx, 0.0, ws_drop, color=B_SAGE, lw=2.6, alpha=0.82, zorder=2)
    ax.plot(x_b - dx, hf_drop, "o", color=B_NAVY, mfc=B_SLATE, ms=7.2, mew=1.2, zorder=4, label=r"High-$k$ energy drop (%)")
    ax.plot(x_b + dx, ws_drop, "D", color=B_SAGE_TXT, mfc=B_SAGE, ms=6.2, mew=1.1, zorder=4, label=r"Shock width reduction (%)")
    for xi, val in zip(x_b - dx, hf_drop):
        ax.text(xi, val + 2.3, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.7, color=B_NAVY, fontweight="bold")
    for xi, val in zip(x_b + dx, ws_drop):
        ax.text(xi, val + 2.3, f"{val:.1f}%", ha="center", va="bottom", fontsize=6.7, color=B_SAGE_TXT, fontweight="bold")
    ax.set_xticks(x_b)
    ax.set_xticklabels([lbl for _, lbl in schemes_b], fontsize=7.3)
    ax.set_xlim(-0.55, 3.55)
    ax.set_ylabel(r"Relative reduction ($D_u$ vs. $B_u$, %)")
    ax.set_ylim(0.0, 64.0)
    ax.set_title(r"$\mathbf{(c)}$  Cross-mode $q_{at}$ suppression across orders", loc="left", pad=6)
    ax.grid(True, axis="y", alpha=0.25, ls="--", zorder=0)
    ax.legend(frameon=False, loc="upper left", fontsize=7.0)

    # Panel (d): Case 8 final density slice at y = L_y/4 (j=8) across schemes
    ax = axes[1, 1]
    nx = 128
    x_c = (np.arange(nx) + 0.5) / nx
    ix = (x_c >= 0.36) & (x_c <= 0.64)
    xs = x_c[ix]
    j_row = 8
    ax.plot(xs, fields["rho_first_order_D_u"][j_row, ix], "-", color=C_DARK, lw=1.4, label=r"1st-Order ES ($D_u$, $\Lambda_s=99.81\%$)")
    ax.plot(xs, fields["rho_tecno2_minmod_B_u"][j_row, ix], ":", color=C_AMBER, lw=1.4, label=r"TeCNO-2 minmod ($B_u$)")
    ax.plot(xs, fields["rho_tecno2_minmod_D_u"][j_row, ix], "-", color=C_BLUE, lw=1.6, label=r"TeCNO-2 minmod ($D_u$, $\Lambda_s=99.93\%$)")
    ax.plot(xs, fields["rho_muscl_mc_D_u"][j_row, ix], "--", color=C_VERM, lw=1.3, label=r"MUSCL-MC ($D_u$, $\Lambda_s=99.87\%$)")
    ax.set_xlabel(r"Shock-normal coordinate $x$ ($y = L_y/4$)")
    ax.set_ylabel(r"Density $\rho$")
    ax.set_xlim(0.36, 0.64)
    ax.set_ylim(0.4, 6.4)
    ax.set_title(r"$\mathbf{(d)}$  Case 8 final density profile ($T=0.08$)", loc="left", pad=6)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="upper left", fontsize=6.7)

    save_fig(fig, "fig_wp4a_muscl_boundary_and_tecno2_case8")


def plot_wp4b() -> None:
    vrows = load_csv(OUT_DATA / "partC_vortex_convergence_T10.csv")
    v256 = {r["scheme"]: r for r in load_csv(OUT_DATA / "partC2_vortex256_closure_audit.csv")}
    bd = load_csv(OUT_DATA / "partC_vortex_BD_field_diff.csv")

    def _series(sch: str, cfg: str, col: str) -> tuple[np.ndarray, np.ndarray]:
        sub = [r for r in vrows if r["scheme"] == sch and r["config"] == cfg]
        sub.sort(key=lambda r: int(r["n"]))
        return np.array([int(r["n"]) for r in sub]), np.array([float(r[col]) for r in sub])

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.3), constrained_layout=True)

    styles = [
        ("first_order", "1st-Order ES", C_GRAY, "-^"),
        ("tecno2_minmod", "TeCNO-2 (minmod)", C_BLUE, "-o"),
        ("tecno2_eno2", "TeCNO-2 (eno2)", C_TEAL, "--s"),
        ("muscl_mc", "Primitive MUSCL-MC", C_VERM, "-.d"),
    ]

    # Panel (a): L1 density error convergence
    ax = axes[0, 0]
    for sch, lbl, col, sty in styles:
        ns, err_d = _series(sch, "D_u", "L1_density")
        _, err_b = _series(sch, "B_u", "L1_density")
        slope = np.log(err_d[-2] / err_d[-1]) / np.log(2.0)
        ax.loglog(ns, err_d, sty, color=col, mfc="white" if "eno2" in sch else col, label=f"{lbl} (p={slope:.2f})")
        ax.loglog(ns, err_b, ":", color=col, lw=0.8, alpha=0.5)
    n_ref = np.array([32.0, 128.0])
    ax.loglog(n_ref, 0.045 * (n_ref / 32.0) ** (-1.0), ":", color=C_DARK, lw=0.9, label=r"$O(h)$ / $O(h^2)$ ref")
    ax.loglog(n_ref, 0.008 * (n_ref / 32.0) ** (-2.0), ":", color=C_DARK, lw=0.9)
    ax.set_xticks([32, 64, 128])
    ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlabel(r"Grid size $N$ ($N\times N$, $T=10$)")
    ax.set_ylabel(r"$L_1$ density error")
    ax.set_title(r"$\mathbf{(a)}$  Isentropic vortex $L_1(\rho)$ convergence", loc="left", pad=6)
    ax.grid(True, which="both", alpha=0.22, ls="--")
    ax.legend(frameon=False, loc="lower left", fontsize=6.7)

    # Panel (b): L2 velocity error convergence
    ax = axes[0, 1]
    for sch, lbl, col, sty in styles:
        ns, err_d = _series(sch, "D_u", "L2_velocity")
        slope = np.log(err_d[-2] / err_d[-1]) / np.log(2.0)
        ax.loglog(ns, err_d, sty, color=col, mfc="white" if "eno2" in sch else col, label=f"{lbl} (p={slope:.2f})")
    ax.loglog(n_ref, 0.30 * (n_ref / 32.0) ** (-1.0), ":", color=C_DARK, lw=0.9)
    ax.loglog(n_ref, 0.065 * (n_ref / 32.0) ** (-2.0), ":", color=C_DARK, lw=0.9)
    ax.set_xticks([32, 64, 128])
    ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlabel(r"Grid size $N$ ($N\times N$, $T=10$)")
    ax.set_ylabel(r"$L_2$ velocity error")
    ax.set_title(r"$\mathbf{(b)}$  Isentropic vortex $L_2(\mathbf{u})$ convergence", loc="left", pad=6)
    ax.grid(True, which="both", alpha=0.22, ls="--")
    ax.legend(frameon=False, loc="lower left", fontsize=6.7)

    # Panel (c): Semi-discrete closure error vs MUSCL-MC defect across N = 32, 64, 128, 256
    ax = axes[1, 0]
    ns_all = np.array([32, 64, 128, 256])
    for sch, lbl, col, sty in [
        ("first_order", r"1st-Order ES ($\max\epsilon_{\mathrm{SD}}$)", C_GRAY, "-^"),
        ("tecno2_minmod", r"TeCNO-2 minmod ($\max\epsilon_{\mathrm{SD}}$)", C_BLUE, "-o"),
        ("tecno2_eno2", r"TeCNO-2 eno2 ($\max\epsilon_{\mathrm{SD}}$)", C_TEAL, "--s"),
    ]:
        _, cl = _series(sch, "D_u", "max_closure_rel")
        vals = np.append(cl, float(v256[sch]["max_closure_rel"]))
        ax.semilogy(ns_all, vals, sty, color=col, mfc="white" if "eno2" in sch else col, label=lbl)
    _, m_def = _series("muscl_mc", "D_u", "muscl_mean_rel_defect")
    m_def_all = np.append(m_def, float(v256["muscl_mc"]["muscl_mean_rel_defect"]))
    ax.semilogy(ns_all, m_def_all, "-.d", color=C_VERM, lw=1.7, label=r"MUSCL-MC ($|\Delta_{\mathrm{rec}}|/D_{\mathrm{rec}}$)")
    ax.annotate(
        r"$1142\%$ rel. defect" + "\n(abs. $O(h^{2.5\\mathrm{-}3.1})$, 58k neg)",
        xy=(256, m_def_all[-1]),
        xytext=(78, 0.004),
        fontsize=6.6,
        color=C_VERM,
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.8),
    )
    ax.set_xscale("log", base=2)
    ax.set_xticks([32, 64, 128, 256])
    ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_ylim(1.0e-16, 80.0)
    ax.set_xlabel(r"Grid size $N$ ($N\times N$)")
    ax.set_ylabel(r"Semi-discrete closure error / defect")
    ax.set_title(r"$\mathbf{(c)}$  Strict semi-discrete closure across meshes", loc="left", pad=6)
    ax.grid(True, which="major", alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="center left", fontsize=6.6)

    # Panel (d): Smooth-flow cross-mode inactivity E_at(D_u)
    ax = axes[1, 1]
    for sch, lbl, col, sty in styles:
        sub = [r for r in bd if r["scheme"] == sch]
        sub.sort(key=lambda r: int(r["n"]))
        ns_b = np.array([int(r["n"]) for r in sub])
        eat_v = np.array([float(r["E_at_D_u"]) for r in sub])
        p_eat = np.log(eat_v[-2] / eat_v[-1]) / np.log(2.0)
        ax.loglog(ns_b, eat_v, sty, color=col, mfc="white" if "eno2" in sch else col, label=f"{lbl} $E_{{at}}$ ($h^{{{p_eat:.1f}}}$)")
    ax.set_xticks([32, 64, 128])
    ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_xlabel(r"Grid size $N$ ($N\times N$, $T=10$)")
    ax.set_ylabel(r"Smooth-flow tangential entropy $E_{at}(D_u)$")
    ax.set_title(r"$\mathbf{(d)}$  Asymptotic smooth-flow $E_{at}$ decay", loc="left", pad=6)
    ax.grid(True, which="both", alpha=0.22, ls="--")
    ax.legend(frameon=False, loc="lower left", fontsize=6.7)

    save_fig(fig, "fig_wp4b_vortex_convergence_and_closure")


def main() -> None:
    setup_jcp_style()
    plot_wp4a()
    plot_wp4b()


if __name__ == "__main__":
    main()
