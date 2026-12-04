"""Publication-grade JCP figures for WP5 (run in Conda analysis-env).

Generates three 600-DPI PNG + vector PDF figures under Paper/jcp_v2/figures/:
  - fig_wp5a_nonnormality_condition_pseudospectra
  - fig_wp5b_finite_time_growth
  - fig_wp5c_grid_and_phase_sensitivity
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


OUT_DATA = Path(__file__).resolve().parent / "outputs"
FIG_DIR = Path(__file__).resolve().parents[3] / "Paper" / "jcp_v2" / "figures"

# Okabe-Ito colorblind-safe publication palette
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_PURP = "#CC79A7"
C_AMBER = "#E69F00"
C_DARK = "#222222"
C_GRAY = "#777777"


def setup_jcp_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 9.0,
        "axes.titlesize": 9.5,
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.2,
        "legend.fontsize": 7.8,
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


def plot_wp5a() -> None:
    cond = load_csv(OUT_DATA / "condition_and_nonnormality.csv")
    sens = load_csv(OUT_DATA / "sensitivity_audit.csv")
    ps = np.load(OUT_DATA / "pseudospectra.npz")

    c0 = [r for r in cond if abs(float(r["q_at"])) < 1e-12]
    cd = [r for r in cond if abs(float(r["q_at"]) - 0.396) < 1e-12]

    ls = np.array([int(r["l"]) for r in c0])
    k_prim_0 = np.array([float(r["kappa_bf_prim"]) for r in c0])
    k_prim_d = np.array([float(r["kappa_bf_prim"]) for r in cd])
    k_h_0 = np.array([float(r["kappa_bf_H"]) for r in c0])
    henrici_rel = np.array([float(r["henrici_rel_prim"]) for r in c0])

    ls_s = np.array([int(r["l"]) for r in sens])
    dalpha_exact = np.array([float(r["dalpha_dq_exact"]) for r in sens])
    fd_0132 = np.array([float(r["fd_slope_0132"]) for r in sens])
    ray_ke = np.array([float(r["rayleigh_ke_v"]) for r in sens])
    ray_m_prim = np.array([float(r["rayleigh_m_prim"]) for r in sens])

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.8), constrained_layout=True)

    # Panel (a): Bauer-Fike condition numbers vs mode l
    ax = axes[0, 0]
    ax.semilogy(ls, k_prim_0, "-o", color=C_BLUE, label=r"$\kappa_{\mathrm{prim}}(\lambda_0),\ q_{at}=0$")
    ax.semilogy(ls, k_prim_d, "--s", color=C_VERM, mfc="white", label=r"$\kappa_{\mathrm{prim}}(\lambda_0),\ q_{at}=0.396$")
    ax.semilogy(ls, k_h_0, ":^", color=C_TEAL, label=r"$\kappa_{\bar H}(\lambda_0),\ q_{at}=0$")
    ax.axvspan(6.5, 9.5, color="#f0e442", alpha=0.18, zorder=0)
    ax.set_xlabel(r"Transverse Fourier mode $\ell$")
    ax.set_ylabel(r"Bauer–Fike condition number $\kappa(\lambda_0)$")
    ax.set_xticks(range(0, 17, 2))
    ax.grid(True, which="major", alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="upper right")
    ax.text(-0.14, 1.05, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=10)
    ax.set_title("Leading-eigenvalue sensitivity & non-normality", pad=6)

    # Panel (b): First-order sensitivity vs strictly non-positive KE Rayleigh quotient
    ax = axes[0, 1]
    ax.axhline(0.0, color=C_DARK, lw=0.8, ls="--")
    ax.plot(ls_s, dalpha_exact, "-o", color=C_VERM, label=r"Exact $\partial\mathrm{Re}\lambda_0/\partial q_{at}$")
    ax.plot(ls_s, fd_0132, "s", color=C_DARK, mfc="none", ms=5.5, label=r"FD $\Delta\alpha/\Delta q_{at}$ ($0.132$)")
    ax.plot(ls_s, ray_m_prim, "-.^", color=C_BLUE, label=r"Rayleigh $\mathcal{R}_{\mathrm{prim}}(M,r_0)$")
    ax.axvspan(6.5, 9.5, color="#f0e442", alpha=0.18, zorder=0)
    ax.set_xlabel(r"Transverse Fourier mode $\ell$")
    ax.set_ylabel(r"Modal shift rate / Rayleigh quotient")
    ax.set_xticks(range(0, 17, 2))
    ax.set_ylim(-0.46, 1.32)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="upper left", fontsize=7.4)
    ax.text(-0.14, 1.05, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=10)
    ax.set_title("Non-normal sign reversal vs. dissipative $M$", pad=6)

    # Panels (c) and (d): Pseudospectra for l=4 and l=8
    levels = [-2.5, -2.0, -1.5, -1.0, -0.5, 0.0]
    for panel_idx, (l_mode, panel_lbl, title_txt) in enumerate([
        (4, "(c)", r"$\varepsilon$-pseudospectrum: $\ell=4$ (leftward shift)"),
        (8, "(d)", r"$\varepsilon$-pseudospectrum: $\ell=8$ (rightward shift, high $\kappa$)"),
    ]):
        ax = axes[1, panel_idx]
        re_g = ps[f"l{l_mode}_re"]
        im_g = ps[f"l{l_mode}_im"]
        s0 = np.log10(np.maximum(ps[f"l{l_mode}_q0_smin"], 1e-12))
        sd = np.log10(np.maximum(ps[f"l{l_mode}_q1_smin"], 1e-12))
        e0 = ps[f"l{l_mode}_q0_eigs"]
        ed = ps[f"l{l_mode}_q1_eigs"]

        cs0 = ax.contour(re_g, im_g, s0, levels=levels, colors=C_BLUE, linewidths=1.1, linestyles="-")
        csd = ax.contour(re_g, im_g, sd, levels=levels, colors=C_VERM, linewidths=1.0, linestyles="--")
        ax.clabel(cs0, levels=[-2.0, -1.0, 0.0], fmt=lambda v: f"$10^{{{v:.0f}}}$", fontsize=7.0, inline=True)
        ax.axvline(0.0, color=C_DARK, lw=0.8, ls=":")
        in_box0 = (e0.real >= re_g[0]) & (e0.real <= re_g[-1]) & (np.abs(e0.imag) <= im_g[-1])
        in_boxd = (ed.real >= re_g[0]) & (ed.real <= re_g[-1]) & (np.abs(ed.imag) <= im_g[-1])
        ax.scatter(e0[in_box0].real, e0[in_box0].imag, s=14, color=C_BLUE, zorder=4, label=r"$q_{at}=0$")
        ax.scatter(ed[in_boxd].real, ed[in_boxd].imag, s=18, facecolors="none", edgecolors=C_VERM, lw=0.9, zorder=5, label=r"$q_{at}=0.396$")
        ax.set_xlabel(r"$\mathrm{Re}(z)$")
        ax.set_ylabel(r"$\mathrm{Im}(z)$")
        ax.set_title(title_txt, pad=6)
        ax.legend(frameon=False, loc="upper left")
        ax.text(-0.14, 1.05, panel_lbl, transform=ax.transAxes, fontweight="bold", fontsize=10)

    save_fig(fig, "fig_wp5a_nonnormality_condition_pseudospectra")


def plot_wp5b() -> None:
    ft = np.load(OUT_DATA / "finite_time_growth.npz")
    ratios = load_csv(OUT_DATA / "finite_time_ratios.csv")
    cond = load_csv(OUT_DATA / "condition_and_nonnormality.csv")
    alpha_map = {(int(r["l"]), float(r["q_at"])): float(r["alpha"]) for r in cond}

    t_grid = ft["t_grid"]
    modes = ft["modes"]
    g_prim = ft["G_prim"]
    g_h = ft["G_H"]
    x_c = ft["x_centers"]
    mask = ft["shock_mask"]

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.8), constrained_layout=True)

    # Panel (a): G_prim(t) vs asymptotic exp(alpha t) for l=4, 8, 12
    ax = axes[0, 0]
    mode_colors = {4: C_BLUE, 8: C_VERM, 12: C_TEAL}
    for l_m, col in mode_colors.items():
        mi = int(np.where(modes == l_m)[0][0])
        ax.semilogy(t_grid, g_prim[0, mi], "-", color=col, label=rf"$\ell={l_m},\ q_{{at}}=0$")
        ax.semilogy(t_grid, g_prim[1, mi], "--", color=col, lw=1.3, label=rf"$\ell={l_m},\ q_{{at}}=0.396$")
        ax.semilogy(t_grid, np.exp(alpha_map[(l_m, 0.0)] * t_grid), ":", color=col, alpha=0.65, lw=1.0)
    ax.axvline(0.08, color=C_DARK, ls=":", lw=0.9, zorder=1)
    ax.text(0.083, 0.05, "$T=0.08$", transform=ax.get_xaxis_transform(), fontsize=7.6, color=C_DARK)
    ax.set_xlim(0.0, 0.25)
    ax.set_ylim(0.08, 6.0e3)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Transient growth $G_{\ell,\mathrm{prim}}(t)$")
    ax.set_title("Scaled-primitive finite-time amplification", pad=6)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", ncol=2, fontsize=6.9, loc="upper left", columnspacing=0.9)
    ax.text(-0.14, 1.05, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=10)

    # Panel (b): Entropy-Hessian norm G_H(t) for l=4, 8, 12
    ax = axes[0, 1]
    for l_m, col in mode_colors.items():
        mi = int(np.where(modes == l_m)[0][0])
        ax.semilogy(t_grid, g_h[0, mi], "-", color=col, label=rf"$\ell={l_m},\ q_{{at}}=0$")
        ax.semilogy(t_grid, g_h[1, mi], "--", color=col, lw=1.3, label=rf"$\ell={l_m},\ q_{{at}}=0.396$")
        ax.semilogy(t_grid, np.exp(alpha_map[(l_m, 0.0)] * t_grid), ":", color=col, alpha=0.65, lw=1.0)
    ax.axvline(0.08, color=C_DARK, ls=":", lw=0.9, zorder=1)
    ax.text(0.083, 0.05, "$T=0.08$", transform=ax.get_xaxis_transform(), fontsize=7.6, color=C_DARK)
    ax.set_xlim(0.0, 0.25)
    ax.set_ylim(0.08, 6.0e2)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Entropy-norm growth $G_{\ell,\bar H}(t)$")
    ax.set_title("Entropy-Hessian finite-time amplification", pad=6)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="none", ncol=2, fontsize=6.9, loc="upper left", columnspacing=0.9)
    ax.text(-0.14, 1.05, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=10)

    # Panel (c): Finite-time response ratios at T=0.08 across l=1..16 vs asymptotic exp(Delta_alpha * 0.08)
    ax = axes[1, 0]
    ls_r = np.array([int(r["l"]) for r in ratios])
    g_p_rat = np.array([float(r["G_prim_008_ratio"]) for r in ratios])
    g_h_rat = np.array([float(r["G_H_008_ratio"]) for r in ratios])
    seed_rat = np.array([float(r["seed_v_prim_008_ratio"]) for r in ratios])
    asymp_rat = np.array([np.exp(float(r["delta_alpha_0396"]) * 0.08) for r in ratios])

    ax.axhline(1.0, color=C_DARK, ls="--", lw=0.8)
    ax.plot(ls_r, asymp_rat, ":d", color=C_GRAY, label=r"Asymptotic $e^{\Delta\alpha_\ell T}$")
    ax.plot(ls_r, g_p_rat, "-o", color=C_BLUE, label=r"Optimal $G_{\mathrm{prim}}(T)$ ratio")
    ax.plot(ls_r, g_h_rat, "--s", color=C_TEAL, mfc="white", label=r"Optimal $G_{\bar H}(T)$ ratio")
    ax.plot(ls_r, seed_rat, "-^", color=C_VERM, label=r"Shock $v$-seed ratio at $T=0.08$")
    ax.set_xlabel(r"Transverse Fourier mode $\ell$")
    ax.set_ylabel(r"Amplitude ratio ($q_{at}=0.396\ /\ q_{at}=0$)")
    ax.set_xticks(range(2, 17, 2))
    ax.set_ylim(0.991, 1.043)
    ax.set_title(r"Finite-time ($T=0.08$) vs. asymptotic response", pad=6)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=6.9, columnspacing=0.8)
    ax.text(-0.14, 1.05, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=10)

    # Panel (d): Optimal initial perturbation vs optimal response spatial profile for l=8 at T=0.08
    ax = axes[1, 1]
    shock_x_lo, shock_x_hi = x_c[mask][0], x_c[mask][-1]
    ax.axvspan(shock_x_lo, shock_x_hi, color="#cccccc", alpha=0.35, label="Shock mask")
    ax.plot(x_c, ft["l8_q0"], "-", color=C_BLUE, label=r"$v_1(x),\ q_{at}=0$")
    ax.plot(x_c, ft["l8_q1"], "--", color=C_VERM, label=r"$v_1(x),\ q_{at}=0.396$")
    ax.plot(x_c, ft["resp_l8_q0"], ":", color=C_DARK, lw=1.4, label=r"$u_1(x),\ q_{at}=0$")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.015, 0.37)
    ax.set_xlabel(r"Shock-normal coordinate $x$")
    ax.set_ylabel(r"Normalized mode amplitude")
    ax.set_title(r"Optimal transient structure at $\ell=8,\ T=0.08$", pad=6)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="upper left", fontsize=7.1, handlelength=1.5)
    ax.text(-0.14, 1.05, "(d)", transform=ax.transAxes, fontweight="bold", fontsize=10)

    save_fig(fig, "fig_wp5b_finite_time_growth")


def plot_wp5c() -> None:
    grows = load_csv(OUT_DATA / "grid_sensitivity.csv")
    prows = load_csv(OUT_DATA / "subcell_phase_sensitivity.csv")

    def _subset(rows: list[dict[str, str]], tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sub = [r for r in rows if r["tag"] == tag]
        sub.sort(key=lambda r: int(r["l"]))
        return (
            np.array([int(r["l"]) for r in sub]),
            np.array([float(r["kappa"]) for r in sub]),
            np.array([float(r["kappa_dy"]) for r in sub]),
            np.array([float(r["alpha_q0"]) for r in sub]),
            np.array([float(r["delta_alpha"]) for r in sub]),
        )

    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.8), constrained_layout=True)

    # Panel (a): Normal refinement Nx in {64, 128, 256} at Ny=32
    ax = axes[0, 0]
    ax.axhline(0.0, color=C_DARK, ls="--", lw=0.8)
    for tag, lbl, col, sty in [
        ("normal_64x32", r"$64\times 32$", C_TEAL, "-^"),
        ("ref_128x32", r"$128\times 32$ (ref)", C_BLUE, "-o"),
        ("normal_256x32", r"$256\times 32$", C_VERM, "--s"),
    ]:
        l, _, _, _, da = _subset(grows, tag)
        ax.plot(l, da, sty, color=col, mfc="white" if "256" in tag else col, label=lbl)
    ax.set_xlabel(r"Transverse mode $\ell$ ($N_y=32$)")
    ax.set_ylabel(r"Spectral shift $\Delta\alpha_\ell$")
    ax.set_title(r"Normal grid refinement ($N_x \in \{64,128,256\}$)", pad=6)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="upper left")
    ax.text(-0.14, 1.05, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=10)

    # Panel (b): Transverse refinement Ny in {16, 32, 64} at Nx=128 vs physical wavenumber kappa / (2pi) = l
    ax = axes[0, 1]
    ax.axhline(0.0, color=C_DARK, ls="--", lw=0.8)
    for tag, lbl, col, sty in [
        ("transverse_128x16", r"$128\times 16$", C_AMBER, "-^"),
        ("ref_128x32", r"$128\times 32$ (ref)", C_BLUE, "-o"),
        ("transverse_128x64", r"$128\times 64$", C_VERM, "--s"),
    ]:
        l, _, _, _, da = _subset(grows, tag)
        ax.plot(l, da, sty, color=col, mfc="white" if "64" in tag else col, label=lbl)
    ax.set_xlabel(r"Physical wavenumber $\kappa/(2\pi) = \ell / L_y$")
    ax.set_ylabel(r"Spectral shift $\Delta\alpha$")
    ax.set_title(r"Transverse refinement ($N_x=128,\ N_y\in\{16,32,64\}$)", pad=6)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="upper right")
    ax.text(-0.14, 1.05, "(b)", transform=ax.transAxes, fontweight="bold", fontsize=10)

    # Panel (c): Isotropic refinement (64x16, 128x32, 256x64) self-similar collapse: Delta_alpha * dx vs kappa*dy / pi
    ax = axes[1, 0]
    ax.axhline(0.0, color=C_DARK, ls="--", lw=0.8)
    for tag, lbl, col, sty, dx_val in [
        ("iso_64x16", r"$64\times 16$", C_TEAL, "-^", 1.0 / 64.0),
        ("ref_128x32", r"$128\times 32$", C_BLUE, "-o", 1.0 / 128.0),
        ("iso_256x64", r"$256\times 64$", C_VERM, "--s", 1.0 / 256.0),
    ]:
        _, _, kdy, _, da = _subset(grows, tag)
        ax.plot(kdy / np.pi, da * dx_val * 1.0e3, sty, color=col, mfc="white" if "256" in tag else col, label=lbl)
    ax.set_xlabel(r"Normalized grid wavenumber $\kappa\Delta y / \pi$")
    ax.set_ylabel(r"Scaled shift $\Delta\alpha\,\Delta x\ (\times 10^{-3})$")
    ax.set_title(r"Isotropic collapse ($\Delta x/\Delta y=1/4$)", pad=6)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="upper left")
    ax.text(-0.14, 1.05, "(c)", transform=ax.transAxes, fontweight="bold", fontsize=10)

    # Panel (d): Bauer-Fike condition-number scaling across normal & isotropic refinement
    ax = axes[1, 1]
    for tag, lbl, col, sty in [
        ("normal_64x32", r"$64\times 32$", C_TEAL, "-^"),
        ("ref_128x32", r"$128\times 32$", C_BLUE, "-o"),
        ("normal_256x32", r"$256\times 32$", C_AMBER, "-.d"),
        ("iso_256x64", r"$256\times 64$", C_VERM, "--s"),
    ]:
        sub = [r for r in grows if r["tag"] == tag and int(r["l"]) > 0]
        sub.sort(key=lambda r: float(r["kappa_dy"]))
        kdy_v = np.array([float(r["kappa_dy"]) / np.pi for r in sub])
        kbf_v = np.array([float(r["kappa_bf_prim_q0"]) for r in sub])
        ax.semilogy(kdy_v, kbf_v, sty, color=col, mfc="white" if "256" in tag else col, label=lbl)
    ax.axvspan(1.25 / np.pi, 1.75 / np.pi, color="#f0e442", alpha=0.18, zorder=0)
    ax.set_xlabel(r"Normalized grid wavenumber $\kappa\Delta y / \pi$")
    ax.set_ylabel(r"Condition number $\kappa_{\mathrm{prim}}(\lambda_0)$")
    ax.set_title(r"Non-normal resonance growth under refinement", pad=6)
    ax.grid(True, which="major", alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="upper right", fontsize=7.5)
    ax.text(-0.14, 1.05, "(d)", transform=ax.transAxes, fontweight="bold", fontsize=10)

    save_fig(fig, "fig_wp5c_grid_and_phase_sensitivity")


def main() -> None:
    setup_jcp_style()
    plot_wp5a()
    plot_wp5b()
    plot_wp5c()


if __name__ == "__main__":
    main()
