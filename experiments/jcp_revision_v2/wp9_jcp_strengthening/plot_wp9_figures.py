"""Generate JCP publication figures (Figs. 11-13) for WP9 strengthening dimensions.

Outputs 600-DPI PNG and vector PDF directly into:
    Paper/jcp_v2/figures_v6_jcp_style/
using the shared style sheet experiments/jcp_revision_v2/jcp_pub_style.py.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Rectangle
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

WP9_OUT = Path(__file__).resolve().parent / "outputs"
FIG_DIR = ROOT / "Paper" / "jcp_v2" / "figures_v6_jcp_style"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# =============================================================================
# FIGURE 11: External Baselines, Long-Duct Quirk, Slip Line, and 2D KH
# =============================================================================

def make_fig11() -> None:
    setup_jcp_style(base_size=8.2)
    d1 = WP9_OUT / "dim1_external_baselines"
    d2 = WP9_OUT / "dim2_shear_kh"

    p1a = {r["scheme"]: r for r in _read_csv(d1 / "part1a_mcs6_and_vortex.csv")}
    p1b_rows = _read_csv(d1 / "part1b_quirk_baselines.csv")
    p2a_rows = _read_csv(d2 / "part2a_isolated_slip_contact.csv")
    p2b_rows = _read_csv(d2 / "part2b_kelvin_helmholtz.csv")

    fig = plt.figure(figsize=(7.5, 5.75))
    gs = gridspec.GridSpec(2, 2, wspace=0.32, hspace=0.38)

    # Palette harmonized with Main Fig. 6 (fig8_v6_hybrid.pdf):
    # Steel blues (proposed / gate-J), cool grays (neutral refs), ochre/terracotta (warnings/failures)
    F6_NAVY = "#1D3E5E"
    F6_BLUE = "#3B6998"
    F6_LBLUE = "#89A9C7"
    F6_GRAY_LT = "#ADB6BF"
    F6_GRAY_MD = "#6E7781"
    F6_CHARCOAL = "#2B3440"
    F6_AMBER = "#E69F00"
    F6_TERRA = "#C85A32"
    F6_RUST = "#9E3B22"

    # (a) Smooth-vortex tangential leakage vs ES-Ac (log horizontal bars)
    ax = fig.add_subplot(gs[0, 0])
    leak_items = [
        ("ES-Ac (gate $J$)", float(p1a["ES-Ac"]["vortex_leak_vs_ESAc"]), F6_BLUE),
        ("TAV-Ac (gate $J$)", float(p1a["TAV-Ac"]["vortex_leak_vs_ESAc"]), F6_LBLUE),
        ("HLLC-TAV2 (S2)", float(p1a["HLLC-TAV2"]["vortex_leak_vs_ESAc"]), F6_GRAY_LT),
        ("TAV-Pr (lin. $|\\delta_p|$)", float(p1a["TAV-LinP"]["vortex_leak_vs_ESAc"]), F6_AMBER),
        ("HLLC-TAV (orig. S2)", float(p1a["HLLC-TAV"]["vortex_leak_vs_ESAc"]), F6_TERRA),
        ("HLLC-TAV (orig. S3)", float(p1a["HLLC-TAV-S3"]["vortex_leak_vs_ESAc"]), F6_RUST),
    ]
    y_pos = np.arange(len(leak_items))
    vals = [x[1] for x in leak_items]
    cols = [x[2] for x in leak_items]
    bars = ax.barh(y_pos, vals, color=cols, height=0.62, edgecolor=F6_CHARCOAL, linewidth=0.55)
    ax.set_xscale("log")
    ax.set_xlim(0.7, 320.0)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([x[0] for x in leak_items], fontsize=7.2)
    ax.invert_yaxis()
    ax.axvline(1.0, color=F6_NAVY, ls="--", lw=0.85, alpha=0.75)
    for bar, v in zip(bars, vals):
        lbl = f"{v:.1f}" if v >= 10 else f"{v:.2f}"
        ax.text(v * 1.15, bar.get_y() + bar.get_height() / 2.0, rf"${lbl}\times$",
                va="center", ha="left", fontsize=7.0, color="#18202A", fontweight="bold" if v in (1.0, vals[-2], vals[-1]) else "normal")
    ax.set_xlabel(r"Smooth-vortex tangential leakage $E_{\mathrm{tan}} / E_{\mathrm{tan}}(\mathrm{ES\text{-}Ac})$")
    ax.grid(True, axis="x")
    set_panel_title(ax, "a", r"Smooth-vortex leakage: $O(h^2)$ gate $J$ vs. Vevek $O(1)$")

    # (b) Quirk 800x20 long-duct odd-even span Delta_y rho (log bars)
    ax = fig.add_subplot(gs[0, 1])
    q800 = {r["scheme"]: float(r["delta_y_rho"]) for r in p1b_rows if r["grid"] == "800x20"}
    quirk_items = [
        ("ES-Ac ($D_u$)", 1.020e-3, F6_BLUE),
        ("TAV-Ac", q800.get("TAV-Ac", 1.020e-3), F6_LBLUE),
        ("HLLEMCC", 0.3119, F6_GRAY_LT),
        ("HLLC-TAV (S3)", q800.get("HLLC-TAV-S3", 1.400), F6_AMBER),
        ("SLAU2", q800.get("SLAU2", 1.413), F6_GRAY_MD),
        ("HLLC-TAV (S2)", q800.get("HLLC-TAV", 3.492), F6_TERRA),
        ("Matrix ES-Roe", 7.405, F6_RUST),
    ]
    yp2 = np.arange(len(quirk_items))
    v2 = [x[1] for x in quirk_items]
    c2 = [x[2] for x in quirk_items]
    bars2 = ax.barh(yp2, v2, color=c2, height=0.62, edgecolor=F6_CHARCOAL, linewidth=0.55)
    ax.set_xscale("log")
    ax.set_xlim(4e-4, 65.0)
    ax.set_yticks(yp2)
    ax.set_yticklabels([x[0] for x in quirk_items], fontsize=7.2)
    ax.invert_yaxis()
    ax.axvline(1e-3, color=F6_NAVY, ls=":", lw=0.95, label=r"Input $\delta_y = 10^{-3}$")
    for bar, v in zip(bars2, v2):
        lbl = f"{v:.2e}" if v < 0.01 else f"{v:.2f}"
        ax.text(v * 1.18, bar.get_y() + bar.get_height() / 2.0, lbl, va="center", ha="left", fontsize=7.0)
    ax.set_xlabel(r"Long-duct Quirk ($800\times 20$) density span $\Delta_y\rho$")
    ax.grid(True, axis="x")
    style_legend(ax.legend(loc="upper right", fontsize=6.8))
    set_panel_title(ax, "b", r"Long-duct Quirk ($800\times 20$, $\delta_y=10^{-3}$)")

    # (c) Isolated slip-line width W_u (cells) vs Mach + KH enstrophy inset
    ax = fig.add_subplot(gs[1, 0])
    machs = [0.5, 3.0, 6.0]
    slip_schemes = [
        ("HLLC / HLLC-TAV / SLAU2", "HLLC", F6_GRAY_MD, "--", "s"),
        ("Matrix ES-Roe", "Matrix ES-Roe", F6_CHARCOAL, "-.", "^"),
        ("TeCNO-2-SG", "TeCNO-2-SG", F6_NAVY, "-", "o"),
        ("HLLEMCC", "HLLEMCC", F6_AMBER, "-", "D"),
        ("ES-Ac (1st-ord.)", "ES-Ac", F6_BLUE, "-", "v"),
        ("KEP-ES(Rus)", "KEP-ES(Rus)", F6_TERRA, ":", "x"),
    ]
    p2a_map = {(float(r["mach"]), r["scheme"]): float(r["width_u_cells"]) for r in p2a_rows}
    for disp, key, col, ls, mk in slip_schemes:
        ys = [p2a_map[(m, key)] for m in machs]
        ax.plot(machs, ys, color=col, ls=ls, marker=mk, lw=1.45, ms=4.5, label=disp)
    ax.set_xticks(machs)
    ax.set_xticklabels(["0.5", "3.0", "6.0"])
    ax.set_xlabel(r"Shear Mach number $M_s$ (isolated slip line, $a_1 t_f = 0.5$)")
    ax.set_ylabel(r"Velocity layer width $W_u$ (cells)")
    ax.set_ylim(0.0, 22.8)
    ax.grid(True)
    style_legend(ax.legend(loc="upper left", ncol=2, fontsize=6.2, columnspacing=0.75, handlelength=1.7))
    set_panel_title(ax, "c", "Isolated slip-line width vs. shear Mach")

    # (d) Well-posed 2D Kelvin-Helmholtz (McNally 2012, 256^2, tf=2.0): split TeCNO-2-SG vs HLLC-TAV
    ax = fig.add_subplot(gs[1, 1])
    z_t2 = np.load(d2 / "kh_256_TeCNO_2_SG.npz")
    rho_t2 = z_t2["rho"]
    kh_256 = {r["scheme"]: r for r in p2b_rows if r["grid"] == "256x256"}
    # Show upper half TeCNO-2-SG, lower half HLLC-TAV (or KEP-ES if present)
    alt_path = d2 / "kh_256_HLLC_TAV.npz"
    if not alt_path.exists():
        alt_path = d2 / "kh_256_KEP_ES_Rus.npz"
    if alt_path.exists():
        rho_alt = np.load(alt_path)["rho"]
        alt_name = "HLLC-TAV" if "HLLC_TAV" in alt_path.name else "KEP-ES(Rus)"
        ny, nx = rho_t2.shape
        comp = np.vstack([rho_alt[: ny // 2, :], rho_t2[ny // 2 :, :]])
        im = ax.imshow(comp, origin="lower", extent=[0, 1, 0, 1], cmap="RdYlBu_r", vmin=0.95, vmax=2.05, aspect="auto")
        ax.axhline(0.5, color="white", ls="--", lw=1.1)
        ax.text(0.03, 0.91, rf"TeCNO-2-SG (top): $\mathcal{{Z}}={float(kh_256['TeCNO-2-SG']['enstrophy']):.1f}$, $E_{{at}}/E_{{tot}}=0.006\%$",
                fontsize=6.1, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc=F6_NAVY, ec="none", alpha=0.84))
        alt_eat = float(kh_256[alt_name]["E_at_share_pct"])
        alt_lbl = rf"{alt_name} (bot): $\mathcal{{Z}}={float(kh_256[alt_name]['enstrophy']):.1f}$, $E_{{at}}/E_{{tot}}={alt_eat:.2f}\%$" if alt_eat > 0 else rf"{alt_name} (bot): $\mathcal{{Z}}={float(kh_256[alt_name]['enstrophy']):.1f}$"
        ax.text(0.03, 0.05, alt_lbl,
                fontsize=6.1, color="white", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc=F6_RUST, ec="none", alpha=0.84))
    else:
        im = ax.imshow(rho_t2, origin="lower", extent=[0, 1, 0, 1], cmap="RdYlBu_r", vmin=0.95, vmax=2.05, aspect="auto")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"Density $\rho$", fontsize=7.2)
    cb.ax.tick_params(labelsize=6.6)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    set_panel_title(ax, "d", r"McNally KH ($256^2$, $t_f=2.0$): roll-up split")

    save_pub_figure(fig, FIG_DIR, "fig11_wp9_ext_baselines_shear_kh")


# =============================================================================
# FIGURE 12: TeCNO-2-SG, DMR Rescue, Exact RRK3, and 1:1 / q_aa=2 / M=10 Spectra
# =============================================================================

def make_fig12() -> None:
    setup_jcp_style(base_size=8.2)
    d4 = WP9_OUT / "dim4_tecno2sg_diff_rrk_spec"
    v_rows = _read_csv(d4 / "part4a_tecno2sg_vortex.csv")
    m_rows = _read_csv(d4 / "part4a_tecno2sg_mcs6.csv")
    r_rows = _read_csv(d4 / "part4c_relaxation_rk3.csv")
    s_rows = _read_csv(d4 / "part4d_nonnormal_spectra_ext.csv")

    fig = plt.figure(figsize=(7.5, 5.75))
    gs = gridspec.GridSpec(2, 2, wspace=0.33, hspace=0.38)

    # (a) TeCNO-2-SG smooth-vortex O(h^2) convergence + inset MCS-6 shock width collapse
    ax = fig.add_subplot(gs[0, 0])
    ns = np.array([32.0, 64.0, 128.0])
    for lim, asg, col, ls, mk, lbl in [
        ("minmod", 0.0, C_GRAY, "--", "s", r"TeCNO-2 ($\alpha_{\mathrm{SG}}=0$)"),
        ("minmod", 10.0, C_TEAL, "-", "^", r"TeCNO-2-SG ($\alpha_{\mathrm{SG}}=10$)"),
        ("minmod", 25.0, C_BLUE, "-", "o", r"TeCNO-2-SG ($\alpha_{\mathrm{SG}}=25$)"),
        ("minabs", 25.0, C_NAVY, ":", "D", r"TeCNO-2-SG minabs ($25$)"),
    ]:
        pts = [float(r["L1_rho"]) for r in v_rows if r["limiter"] == lim and float(r["alpha_sg"]) == asg]
        p_ord = [float(r["p_L1"]) for r in v_rows if r["limiter"] == lim and float(r["alpha_sg"]) == asg][-1]
        ax.loglog(ns, pts, color=col, ls=ls, marker=mk, lw=1.45, ms=4.6, label=f"{lbl}, $p={p_ord:.2f}$")
    ref_line = 0.015 * (ns / 32.0) ** (-2.0)
    ax.loglog(ns, ref_line, color=C_DARK, ls=":", lw=0.9, label=r"$O(h^2)$ slope")
    from matplotlib.ticker import NullFormatter
    ax.set_xticks(ns)
    ax.set_xticklabels(["32", "64", "128"])
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(28.0, 145.0)
    ax.set_ylim(7.2e-4, 2.3e-2)
    ax.set_xlabel(r"Grid resolution $N$ (periodic vortex, $t_f=10$)")
    ax.set_ylabel(r"Density error $L_1(\rho)$")
    ax.grid(True, which="major", alpha=0.35)
    style_legend(ax.legend(loc="lower left", fontsize=6.1))
    # Inset showing MCS-6 shock width collapse
    ins = ax.inset_axes([0.58, 0.56, 0.40, 0.40])
    ins.patch.set_alpha(0.95)
    w_mm0 = next(float(r["Ws_cells"]) for r in m_rows if r["limiter"] == "minmod" and float(r["alpha_sg"]) == 0.0 and r["config"] == "Du")
    w_mm25 = next(float(r["Ws_cells"]) for r in m_rows if r["limiter"] == "minmod" and float(r["alpha_sg"]) == 25.0 and r["config"] == "Du")
    w_ma0 = next(float(r["Ws_cells"]) for r in m_rows if r["limiter"] == "minabs" and float(r["alpha_sg"]) == 0.0 and r["config"] == "Du")
    w_ma25 = next(float(r["Ws_cells"]) for r in m_rows if r["limiter"] == "minabs" and float(r["alpha_sg"]) == 25.0 and r["config"] == "Du")
    xb = np.arange(2)
    ins.bar(xb - 0.17, [w_mm0, w_ma0], width=0.32, color=C_GRAY, label=r"$\alpha=0$")
    ins.bar(xb + 0.17, [w_mm25, w_ma25], width=0.32, color=C_BLUE, label=r"$\alpha=25$")
    ins.set_xticks(xb)
    ins.set_xticklabels(["minmod", "minabs"], fontsize=6.0)
    ins.set_ylabel(r"MCS-6 $W_s$ (c)", fontsize=5.9, labelpad=1.5)
    ins.set_ylim(0, 16.5)
    ins.tick_params(labelsize=5.8)
    ins.text(0.17, w_mm25 + 0.6, f"{w_mm25:.1f}c", ha="center", fontsize=5.8, color=C_BLUE, fontweight="bold")
    ins.text(1.17, w_ma25 + 0.6, f"{w_ma25:.1f}c", ha="center", fontsize=5.8, color=C_BLUE, fontweight="bold")
    ins.legend(fontsize=5.4, loc="upper left", frameon=False)
    set_panel_title(ax, "a", r"TeCNO-2-SG: $O(h^2)$ vortex & MCS-6 $W_s$ collapse")

    # (b) Mach-10 DMR density contours of TeCNO-2-SG(Du3x)
    ax = fig.add_subplot(gs[0, 1])
    dmr_npz = d4 / "dmr_960x240_TeCNO_2_SG_Du3x.npz"
    grid_lbl = "960×240"
    if not dmr_npz.exists():
        dmr_npz = d4 / "dmr_480x120_TeCNO_2_SG_Du3x.npz"
        grid_lbl = "480×120"
    if not dmr_npz.exists():
        dmr_npz = d4 / "dmr_480x120_TeCNO_2_SG_Du.npz"
        grid_lbl = "480×120 (1×)"
    zd = np.load(dmr_npz)
    rho_d = zd["rho"]
    ny_d, nx_d = rho_d.shape
    x_d = np.linspace(0.0, 4.0, nx_d)
    y_d = np.linspace(0.0, 1.0, ny_d)
    # Focus on Mach stem & slip-line roll-up region x in [1.7, 3.05], y in [0, 0.95]
    ix0, ix1 = int(1.7 / 4.0 * nx_d), int(3.05 / 4.0 * nx_d)
    iy1 = int(0.95 * ny_d)
    sub = rho_d[:iy1, ix0:ix1]
    im = ax.imshow(sub, origin="lower", extent=[x_d[ix0], x_d[ix1 - 1], y_d[0], y_d[iy1 - 1]],
                   cmap="viridis", vmin=1.4, vmax=22.0, aspect="auto")
    ax.contour(x_d[ix0:ix1], y_d[:iy1], sub, levels=np.linspace(2.0, 21.0, 16), colors="white", linewidths=0.45, alpha=0.65)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"Density $\rho$", fontsize=7.2)
    cb.ax.tick_params(labelsize=6.6)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    # Annotate metrics from part4a_tecno2sg_dmr.csv if present
    dmr_csv = d4 / "part4a_tecno2sg_dmr.csv"
    if dmr_csv.exists():
        d_rows = _read_csv(dmr_csv)
        match = [r for r in d_rows if r["scheme"] == "TeCNO-2-SG(Du3x)"]
        if match:
            r_use = match[-1]
            ax.text(1.74, 0.84, f"kink={float(r_use['kink_cells']):.3f} c, $\\rho_{{\\min}}$={float(r_use['rho_min']):.3f}\nshock={float(r_use['shock_pct']):.2f}%, slip={float(r_use['slip_pct']):.3f}%",
                    fontsize=6.3, color="white", fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.22", fc="#18202A", ec="none", alpha=0.78))
    set_panel_title(ax, "b", f"Mach-10 DMR ({grid_lbl}): TeCNO-2-SG (3×)")

    # (c) Exact Relaxation SSP-RK3 fully discrete entropy remainder (log grouped bars)
    ax = fig.add_subplot(gs[1, 0])
    cases_rrk = [
        ("Vortex\nES-Ac\n(0.20)", "Vortex_64x64", "1st-order ES-Ac", 0.2),
        ("Vortex\nES-Ac\n(0.05)", "Vortex_64x64", "1st-order ES-Ac", 0.05),
        ("Vortex\nTeCNO2-SG\n(0.20)", "Vortex_64x64", "TeCNO-2-SG", 0.2),
        ("MCS-6\nES-Ac\n(0.20)", "MCS6_128x32", "1st-order ES-Ac", 0.2),
        ("MCS-6\nTeCNO2-SG\n(0.20)", "MCS6_128x32", "TeCNO-2-SG", 0.2),
    ]
    ssp_vals, rrk_vals = [], []
    for _, c_k, s_k, cfl_k in cases_rrk:
        v_ssp = next(float(r["rel_R"]) for r in r_rows if r["case"] == c_k and r["scheme"] == s_k and r["integrator"] == "SSP-RK3" and abs(float(r["cfl"]) - cfl_k) < 1e-6)
        v_rrk = next(float(r["rel_R"]) for r in r_rows if r["case"] == c_k and r["scheme"] == s_k and r["integrator"] == "RRK3" and abs(float(r["cfl"]) - cfl_k) < 1e-6)
        ssp_vals.append(v_ssp)
        rrk_vals.append(v_rrk)
    xc = np.arange(len(cases_rrk))
    ax.bar(xc - 0.18, ssp_vals, width=0.34, color=C_VERM, edgecolor="#1F2933", lw=0.5, label="Standard SSP-RK3")
    ax.bar(xc + 0.18, rrk_vals, width=0.34, color=C_BLUE, edgecolor="#1F2933", lw=0.5, label="Relaxation RRK3")
    ax.set_yscale("log")
    ax.set_ylim(1e-15, 5e-3)
    ax.set_xticks(xc)
    ax.set_xticklabels([x[0] for x in cases_rrk], fontsize=6.4)
    ax.set_ylabel(r"Fully discrete remainder $|R| / E_{\mathrm{obs}}$")
    ax.axhline(1e-12, color=C_GRAY, ls=":", lw=0.8)
    ax.grid(True, axis="y")
    style_legend(ax.legend(loc="upper left", fontsize=6.8))
    set_panel_title(ax, "c", "Exact fully discrete balance via Relaxation RRK3")

    # (d) Non-normal spectra extension: 1:1 isotropic vs 1:4 q_aa=2.0 vs M=10
    ax = fig.add_subplot(gs[1, 1])
    for tag, disp, col, ls, mk in [
        ("M6_iso_1to1", r"$M=6,\ 1{:}1$ isotropic ($q_{aa}=3.96$)", C_BLUE, "-", "o"),
        ("M6_qaa2_1to4", r"$M=6,\ 1{:}4$ Pareto ($q_{aa}=2.0$)", C_TEAL, "--", "s"),
        ("M10_qaa396_1to4", r"$M=10,\ 1{:}4$ ($q_{aa}=3.96$)", C_VERM, "-.", "^"),
    ]:
        sub_r = [r for r in s_rows if r["case"] == tag and int(r["ell"]) >= 1]
        xs = [float(r["ky_dy"]) / np.pi for r in sub_r]
        y_du = [float(r["alpha_Du"]) for r in sub_r]
        ax.plot(xs, y_du, color=col, ls=ls, marker=mk, lw=1.45, ms=4.2, label=disp)
    ax.axhline(0.0, color=C_DARK, ls=":", lw=1.0)
    ax.fill_between([0.0, 1.03], -17.0, 0.0, color="#EBF4FB", alpha=0.55, zorder=0)
    ax.text(0.55, -14.8, r"Linearly stable ($\alpha_{D_u} < 0$)", fontsize=6.5, color=C_NAVY, fontweight="bold")
    ax.set_xlim(0.0, 1.03)
    ax.set_ylim(-16.8, 48.0)
    ax.set_xlabel(r"Normalized transverse wavenumber $k_y\Delta y / \pi$")
    ax.set_ylabel(r"Leading spectral abscissa $\alpha_{D_u}(\ell)$")
    ax.grid(True)
    style_legend(ax.legend(loc="upper left", fontsize=6.5))
    set_panel_title(ax, "d", r"Non-normal spectra: $1{:}1$ stability, $q_{aa}=2$, $M=10$")

    save_pub_figure(fig, FIG_DIR, "fig12_wp9_tecno2sg_rrk_spectra")


# =============================================================================
# FIGURE 13: 2D Unstructured Cylinder, 3D Exact-GCL Quirk, & 90-deg Diffraction
# =============================================================================

def make_fig13() -> None:
    setup_jcp_style(base_size=8.2)
    d3 = WP9_OUT / "dim3_unstructured_3d"
    d4 = WP9_OUT / "dim4_tecno2sg_diff_rrk_spec"

    z_uc = np.load(d3 / "unstruct_cyl_m6_ES_Ac_3x.npz")
    pts = z_uc["pts"]
    simplices = z_uc["simplices"]
    rho_uc = z_uc["rho"]
    pi_uc = z_uc["cell_pi_at"]
    triang = mtri.Triangulation(pts[:, 0], pts[:, 1], simplices)

    fig = plt.figure(figsize=(7.5, 5.9))
    gs = gridspec.GridSpec(2, 2, wspace=0.28, hspace=0.35)

    # (a) 2D unstructured triangular Mach-6 cylinder density (ES-Ac 3x)
    ax = fig.add_subplot(gs[0, 0])
    tpc = ax.tripcolor(triang, facecolors=rho_uc, shading="flat", cmap="viridis", vmin=0.05, vmax=5.8, edgecolors="none", rasterized=True)
    ax.add_patch(Circle((0.0, 0.0), 0.5, facecolor="#D0D7DE", edgecolor="#18202A", lw=0.9, zorder=5))
    ax.set_xlim(-1.45, 1.35)
    ax.set_ylim(-1.40, 1.40)
    ax.set_aspect("equal")
    cb = fig.colorbar(tpc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(r"Density $\rho$", fontsize=7.2)
    cb.ax.tick_params(labelsize=6.6)
    ax.text(-1.38, 1.34, r"$13{,}760$ tris, $\mathrm{GCL}=3.1\times 10^{-17}$" + "\n" + r"$d_{\mathrm{stag}}=0.2153$, $\rho_{\min}=0.0222$",
            va="top", ha="left", fontsize=6.2, color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="#18202A", ec="none", alpha=0.82))
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    set_panel_title(ax, "a", r"Unstruct. tri cylinder ($M=6$): ES-Ac($3\times$) $\rho$")

    # (b) 2D unstructured triangular cylinder Pi_at spatial focusing
    ax = fig.add_subplot(gs[0, 1])
    pi_pos = np.maximum(pi_uc, 1.0e-9)
    tpc2 = ax.tripcolor(triang, facecolors=pi_pos, shading="flat", cmap="inferno",
                        norm=LogNorm(vmin=1.0e-5, vmax=max(1.0, float(np.percentile(pi_pos, 99.8)))),
                        edgecolors="none", rasterized=True)
    ax.add_patch(Circle((0.0, 0.0), 0.5, facecolor="#D0D7DE", edgecolor="#18202A", lw=0.9, zorder=5))
    ax.set_xlim(-1.45, 1.35)
    ax.set_ylim(-1.40, 1.40)
    ax.set_aspect("equal")
    cb2 = fig.colorbar(tpc2, ax=ax, fraction=0.046, pad=0.03)
    cb2.set_label(r"Cellwise $\Pi_{at}$", fontsize=7.2)
    cb2.ax.tick_params(labelsize=6.6)
    ax.text(-1.38, 1.34, r"$\Omega_{\mathrm{bow}} = 99.30\%$ ($\Omega_{\mathrm{stag}} = 6.22\%$)" + "\n" + r"$\Omega_{\mathrm{post}} = 0.70\%$ ($1/8.3$ vs. HLLC-TAV)",
            va="top", ha="left", fontsize=6.1, color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="#18202A", ec="none", alpha=0.84))
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    set_panel_title(ax, "b", r"Unstruct. tri $\Pi_{at}$ focusing ($0\%$ neg. faces)")

    # (c) 3D exact-GCL Quirk duct (200x12x12, delta=1e-3): 4 stacked mid-plane strips
    sub_gs = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=gs[1, 0], hspace=0.26)
    strips = [
        ("Roe-HH", d3 / "quirk_3d_Roe_HH.npz", r"3D Roe-HH ($\Delta_{yz}\rho=3.68$)", C_RED),
        ("Matrix ES-Roe", d3 / "quirk_3d_Matrix_ES_Roe.npz", r"3D Matrix ES-Roe ($\Delta_{yz}\rho=5.13$)", "#8E3B6E"),
        ("HLLEMCC", d3 / "quirk_3d_HLLEMCC.npz", r"3D HLLEMCC ($\Delta_{yz}\rho=4.3\times 10^{-2}$)", "#B57600"),
        ("ES-Ac", d3 / "quirk_3d_ES_Ac.npz", r"3D ES-Ac ($\Delta_{yz}\rho=4.4\times 10^{-4}$)", C_BLUE),
    ]
    im_q = None
    for idx_s, (_, path_s, lbl_s, col_s) in enumerate(strips):
        ax_s = fig.add_subplot(sub_gs[idx_s, 0])
        rm = np.load(path_s)["rho_mid_z"]  # (200, 12)
        im_q = ax_s.imshow(rm[130:195, :].T, origin="lower", extent=[130, 195, 0, 12],
                           cmap="RdYlBu_r", vmin=1.2, vmax=7.8, aspect="auto")
        ax_s.set_yticks([0, 12])
        ax_s.tick_params(labelsize=6.2)
        if idx_s < 3:
            ax_s.set_xticklabels([])
        else:
            ax_s.set_xlabel(r"Streamwise cell $x$ (mid-plane $z=6$, $200\times 12\times 12$)", fontsize=7.5)
        ax_s.text(131.5, 6.0, lbl_s, va="center", ha="left", fontsize=6.3, color="white", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.18", fc=col_s, ec="none", alpha=0.90))
        if idx_s == 0:
            set_panel_title(ax_s, "c", r"3D exact-GCL Quirk duct ($\delta=10^{-3}$, $\mathrm{GCL}=0$)")
    # Shared slender colorbar on right of 4 strips
    pos_top = fig.axes[-4].get_position()
    pos_bot = fig.axes[-1].get_position()
    cax_q = fig.add_axes([pos_bot.x1 + 0.008, pos_bot.y0, 0.011, pos_top.y1 - pos_bot.y0])
    cb_q = fig.colorbar(im_q, cax=cax_q)
    cb_q.set_label(r"$\rho$", fontsize=7.0)
    cb_q.ax.tick_params(labelsize=6.2)

    # (d) Quirk Mach-5.09 90-deg shock diffraction (240x240, tf=0.1561): TeCNO-2-SG
    ax = fig.add_subplot(gs[1, 1])
    z_df = np.load(d4 / "diffraction_240_TeCNO_2_SG.npz")
    rho_df = np.ma.masked_where(z_df["solid"], z_df["rho"])
    im_d = ax.imshow(rho_df, origin="lower", extent=[0, 1, 0, 1], cmap="cividis", vmin=0.05, vmax=7.4, aspect="equal")
    xg = np.linspace(0.0, 1.0, 240)
    ax.contour(xg, xg, rho_df, levels=np.linspace(0.3, 6.8, 18), colors="white", linewidths=0.42, alpha=0.65)
    ax.add_patch(Rectangle((0.0, 0.0), 0.05, 0.625, facecolor="#4B5563", edgecolor="#18202A", lw=0.8, zorder=5))
    cb_d = fig.colorbar(im_d, ax=ax, fraction=0.046, pad=0.03)
    cb_d.set_label(r"Density $\rho$", fontsize=7.2)
    cb_d.ax.tick_params(labelsize=6.6)
    ax.text(0.08, 0.06, "TeCNO-2-SG (0 rej., 0% neg.)\n" + r"$\rho_{\min}=0.0794$, $p_{\min}=0.2531$",
            fontsize=6.3, color="white", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc="#18202A", ec="none", alpha=0.82))
    ax.set_xlabel("$x$")
    ax.set_ylabel("$y$")
    set_panel_title(ax, "d", r"Mach-5.09 90° diffraction ($240^2$, $t_f=0.1561$)")

    save_pub_figure(fig, FIG_DIR, "fig13_wp9_unstruct_3d_diffraction")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fig", type=str, default="all", choices=("11", "12", "13", "all"))
    args = parser.parse_args()
    if args.fig in ("11", "all"):
        make_fig11()
    if args.fig in ("12", "all"):
        make_fig12()
    if args.fig in ("13", "all"):
        make_fig13()


if __name__ == "__main__":
    main()
