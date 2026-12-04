"""Generate v5 Fig. 4 (Merged 2x2 Second-Order Entropy-Stability Boundary) using jcp_pub_style.py.

Satisfies Track B B5.2 requirements:
  - Merges old Fig. 6 (MCS-6 closure) + old Fig. 7 (smooth-vortex convergence & closure) into 2x2:
      (a) MCS-6 semi-discrete closure vs MUSCL-MC defect with BROKEN y-axis (eliminating
          the 12-decade empty void and preventing bottom-spine clipping).
      (b) Smooth-vortex L1(rho) 2nd-order convergence (N=32, 64, 128 at t_f=10) with
          horizontally offset & open markers so TeCNO-2 (eno2) never occludes minmod.
      (c) Mesh-wise closure vs MUSCL-MC relative defect across N=32..128 (t_f=10) and
          explicitly labeled 256 (t_f=0.25), also with BROKEN y-axis and offset markers.
      (d) Asymptotic smooth-flow E_at(D_u) decay with offset/open markers and concise
          B4.1 annotation on MUSCL-MC 128^2 non-ES limiter-switch amplification.

Saves 600-DPI PNG + vector PDF to:
  Paper/jcp_v2/figures/fig4_v5_second_order_boundary.{png,pdf}
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl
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
    C_GRAY,
    C_PURP,
    C_RED,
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


def _draw_break_marks(ax_top: plt.Axes, ax_bot: plt.Axes, d: float = 0.014) -> None:
    kwargs = dict(transform=ax_top.transAxes, color="#2B3440", clip_on=False, lw=0.85)
    ax_top.plot((-d, +d), (-d * 1.4, +d * 1.4), **kwargs)
    kwargs["transform"] = ax_bot.transAxes
    ax_bot.plot((-d, +d), (1 - d * 1.4, 1 + d * 1.4), **kwargs)


def plot_fig4_v5() -> None:
    setup_jcp_style(base_size=8.4)
    c8 = {(r["scheme"], r["config"]): r for r in _load_csv(OUT_DATA / "partB_case8_three_way.csv")}
    traces = json.loads((OUT_DATA / "partB_muscl_defect_traces.json").read_text(encoding="utf-8"))
    vrows = _load_csv(OUT_DATA / "partC_vortex_convergence_T10.csv")
    v256 = {r["scheme"]: r for r in _load_csv(OUT_DATA / "partC2_vortex256_closure_audit.csv")}
    bd = _load_csv(OUT_DATA / "partC_vortex_BD_field_diff.csv")

    def _series(sch: str, cfg: str, col: str) -> tuple[np.ndarray, np.ndarray]:
        sub = [r for r in vrows if r["scheme"] == sch and r["config"] == cfg]
        sub.sort(key=lambda r: int(r["n"]))
        return np.array([int(r["n"]) for r in sub]), np.array([float(r[col]) for r in sub])

    fig = plt.figure(figsize=(9.6, 6.8))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.28)

    # =========================================================================
    # Panel (a): MCS-6 MUSCL-MC defect vs strict TeCNO-2 closure (BROKEN Y-AXIS!)
    # =========================================================================
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], height_ratios=[1.15, 1.0], hspace=0.09)
    ax_a_top = fig.add_subplot(gs_a[0])
    ax_a_bot = fig.add_subplot(gs_a[1], sharex=ax_a_top)

    tr_d = traces["muscl_mc_D_u"]
    t_trace = np.linspace(0.0, 0.08, len(tr_d))
    rel_def = np.array([s["relative_defect_vs_D_rec"] for s in tr_d])
    r_ec_rat = np.array([abs(s["R_EC"]) / max(s["D_rec"], 1e-30) for s in tr_d])
    r_diss_rat = np.array([abs(s["R_diss"]) / max(s["D_rec"], 1e-30) for s in tr_d])
    id_res = np.array([max(s["identity_check_rel"], 2.0e-17) for s in tr_d])

    ax_a_top.semilogy(t_trace, rel_def, "-", color=C_RED, lw=1.65, label=r"MUSCL-MC $|\Delta_{\mathrm{rec}}|/D_{\mathrm{rec}}$")
    ax_a_top.semilogy(t_trace, r_diss_rat, "--", color=C_AMBER, lw=1.25, label=r"MUSCL-MC $|R_{\mathrm{diss}}|/D_{\mathrm{rec}}$")
    ax_a_top.semilogy(t_trace, r_ec_rat, ":", color=C_PURP, lw=1.35, label=r"MUSCL-MC $|R_{\mathrm{EC}}|/D_{\mathrm{rec}}$")
    ax_a_top.set_ylim(3.0e-2, 25.0)
    ax_a_top.set_yticks([1e-1, 1e0, 1e1])
    ax_a_top.spines["bottom"].set_visible(False)
    ax_a_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_a_top.grid(True, which="major", alpha=0.30, ls="--")
    leg_at = ax_a_top.legend(loc="upper right", fontsize=6.0, handlelength=1.8)
    style_legend(leg_at)
    set_panel_title(ax_a_top, "a", r"MCS-6 closure vs. MUSCL-MC defect (broken $y$-axis)")

    cl_minmod = float(c8[("tecno2_minmod", "D_u")]["max_closure_rel"])
    cl_eno2 = float(c8[("tecno2_eno2", "D_u")]["max_closure_rel"])
    ax_a_bot.axhline(cl_minmod, color=C_BLUE, ls="-", lw=1.55, label=r"TeCNO-2 (minmod) $\max\,\epsilon_{\mathrm{SD}}$")
    ax_a_bot.axhline(cl_eno2, color=C_TEAL, ls="--", lw=1.45, label=r"TeCNO-2 (eno2) $\max\,\epsilon_{\mathrm{SD}}$")
    ax_a_bot.semilogy(t_trace, id_res, ":", color=C_DARK, lw=1.15, label=r"MUSCL-MC identity residual")
    ax_a_bot.set_yscale("log")
    ax_a_bot.set_ylim(1.2e-17, 5.0e-14)
    ax_a_bot.set_yticks([1e-16, 1e-15, 1e-14])
    ax_a_bot.spines["top"].set_visible(False)
    ax_a_bot.set_xlim(0.0, 0.08)
    ax_a_bot.set_xlabel(r"Time $t$ (MCS-6)")
    ax_a_bot.grid(True, which="major", alpha=0.30, ls="--")
    leg_ab = ax_a_bot.legend(loc="lower right", fontsize=5.9, handlelength=1.8)
    style_legend(leg_ab)
    _draw_break_marks(ax_a_top, ax_a_bot)
    # Shared centered y-label spanning the broken axes
    ax_a_top.text(-0.18, -0.08, r"Relative entropy error / defect", transform=ax_a_top.transAxes,
                  rotation=90, va="center", ha="center", fontsize=8.4, color="#18202A")

    # =========================================================================
    # Panel (b): Smooth periodic isentropic vortex L1(rho) 2nd-order convergence
    #            (offset + open markers prevent TeCNO-2 eno2 / minmod overlap!)
    # =========================================================================
    ax_b = fig.add_subplot(outer[0, 1])
    styles_b = [
        ("first_order", "1st-Order ES", C_GRAY, "-^", 1.00, True, 4.8),
        ("tecno2_minmod", "TeCNO-2 (minmod)", C_BLUE, "-o", 0.965, True, 5.2),
        ("tecno2_eno2", "TeCNO-2 (eno2)", C_TEAL, "--s", 1.038, False, 5.4),
        ("muscl_mc", "Primitive MUSCL-MC", C_VERM, "-.D", 1.00, True, 4.6),
    ]
    for sch, lbl, col, sty, xmul, filled, ms in styles_b:
        ns, err_d = _series(sch, "D_u", "L1_density")
        slope = np.log(err_d[-2] / err_d[-1]) / np.log(2.0)
        ax_b.loglog(
            ns * xmul, err_d, sty, color=col,
            mfc=col if filled else "white", mew=1.25, ms=ms, lw=1.5,
            label=f"{lbl} ($p={slope:.2f}$)",
        )
    n_ref = np.array([32.0, 128.0])
    ax_b.loglog(n_ref, 0.044 * (n_ref / 32.0) ** (-1.0), ":", color=C_DARK, lw=0.95, label=r"$O(h)$ / $O(h^2)$ slope")
    ax_b.loglog(n_ref, 0.0075 * (n_ref / 32.0) ** (-2.0), ":", color=C_DARK, lw=0.95)
    ax_b.set_xlim(27.0, 152.0)
    ax_b.set_ylim(2.2e-5, 0.075)
    ax_b.set_xticks([32, 64, 128])
    ax_b.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_b.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_b.set_xlabel(r"Grid size $N$ ($N\times N,\ t_f=10$)")
    ax_b.set_ylabel(r"$L_1$ density error")
    set_panel_title(ax_b, "b", r"Smooth-vortex $L_1(\rho)$ convergence ($t_f=10$)")
    ax_b.grid(True, which="both", alpha=0.25, ls="--")
    leg_b = ax_b.legend(loc="lower left", fontsize=6.0)
    style_legend(leg_b)

    # =========================================================================
    # Panel (c): Mesh-wise semi-discrete closure vs MUSCL-MC defect (BROKEN Y-AXIS + 256 t_f=0.25!)
    # =========================================================================
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 0], height_ratios=[1.05, 1.05], hspace=0.09)
    ax_c_top = fig.add_subplot(gs_c[0])
    ax_c_bot = fig.add_subplot(gs_c[1], sharex=ax_c_top)

    ns_all = np.array([32.0, 64.0, 128.0, 256.0])
    _, m_def = _series("muscl_mc", "D_u", "muscl_mean_rel_defect")
    m_def_all = np.append(m_def, float(v256["muscl_mc"]["muscl_mean_rel_defect"]))

    # Vertical separation before 256 (t_f=0.25) short-horizon audit
    for ax_sub in (ax_c_top, ax_c_bot):
        ax_sub.axvline(181.0, color="#9AA5B1", ls=":", lw=0.9, zorder=0)
        ax_sub.axvspan(181.0, 320.0, color="#F7F9FB", zorder=0)

    ax_c_top.semilogy(ns_all, m_def_all, "-.D", color=C_RED, lw=1.65, ms=5.0,
                      label=r"MUSCL-MC $|\Delta_{\mathrm{rec}}|/D_{\mathrm{rec}}$")
    ax_c_top.annotate(
        r"$1142\%$ rel. defect" + "\n(58.1k neg faces/step)",
        xy=(256.0, m_def_all[-1]), xytext=(76.0, 4.5),
        fontsize=6.1, color=C_RED, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8),
    )
    ax_c_top.set_ylim(0.12, 30.0)
    ax_c_top.set_yticks([1e0, 1e1])
    ax_c_top.spines["bottom"].set_visible(False)
    ax_c_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
    ax_c_top.grid(True, which="major", alpha=0.30, ls="--")
    leg_ct = ax_c_top.legend(loc="lower left", fontsize=6.0)
    style_legend(leg_ct)
    set_panel_title(ax_c_top, "c", r"Closure vs. defect ($256^2$ at $t_f=0.25$)")

    for sch, lbl, col, sty, xmul, filled, ms in [
        ("first_order", r"1st-Order ES ($\max\,\epsilon_{\mathrm{SD}}$)", C_GRAY, "-^", 0.94, True, 4.8),
        ("tecno2_minmod", r"TeCNO-2 minmod ($\max\,\epsilon_{\mathrm{SD}}$)", C_BLUE, "-o", 1.00, True, 5.0),
        ("tecno2_eno2", r"TeCNO-2 eno2 ($\max\,\epsilon_{\mathrm{SD}}$)", C_TEAL, "--s", 1.065, False, 5.2),
    ]:
        _, cl = _series(sch, "D_u", "max_closure_rel")
        vals = np.append(cl, float(v256[sch]["max_closure_rel"]))
        ax_c_bot.semilogy(
            ns_all * xmul, vals, sty, color=col,
            mfc=col if filled else "white", mew=1.2, ms=ms, lw=1.45, label=lbl,
        )

    ax_c_bot.set_xscale("log", base=2)
    ax_c_bot.set_xlim(25.0, 315.0)
    ax_c_bot.set_xticks([32, 64, 128, 256])
    ax_c_bot.set_xticklabels(["32", "64", "128", "256\n($t_f=0.25$)"])
    ax_c_bot.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_c_bot.set_ylim(1.5e-15, 1.5e-12)
    ax_c_bot.set_yticks([1e-14, 1e-13, 1e-12])
    ax_c_bot.spines["top"].set_visible(False)
    ax_c_bot.set_xlabel(r"Grid size $N$ ($N\times N$)")
    ax_c_bot.grid(True, which="major", alpha=0.30, ls="--")
    leg_cb = ax_c_bot.legend(loc="upper left", fontsize=5.6, ncol=1)
    style_legend(leg_cb)
    _draw_break_marks(ax_c_top, ax_c_bot)
    ax_c_top.text(-0.18, -0.05, r"Semi-discrete error / defect", transform=ax_c_top.transAxes,
                  rotation=90, va="center", ha="center", fontsize=8.4, color="#18202A")

    # =========================================================================
    # Panel (d): Smooth-flow cross-mode inactivity E_at(D_u) (offset/open markers!)
    # =========================================================================
    ax_d = fig.add_subplot(outer[1, 1])
    for sch, lbl, col, sty, xmul, filled, ms in styles_b:
        sub = [r for r in bd if r["scheme"] == sch]
        sub.sort(key=lambda r: int(r["n"]))
        ns_b = np.array([int(r["n"]) for r in sub], dtype=float)
        eat_v = np.array([float(r["E_at_D_u"]) for r in sub])
        p_eat = np.log(eat_v[-2] / eat_v[-1]) / np.log(2.0)
        ax_d.loglog(
            ns_b * xmul, eat_v, sty, color=col,
            mfc=col if filled else "white", mew=1.25, ms=ms, lw=1.5,
            label=f"{lbl} ($h^{{{p_eat:.1f}}}$)",
        )
    ax_d.annotate(
        r"MUSCL-MC $128^2$: $E_{at}=3.2\times 10^{-9}$" + "\n"
        r"yet $\|\rho_D-\rho_B\|_\infty=1.57\times 10^{-3}$" + "\n"
        r"(non-ES limiter-switch $k\geq 32$ growth)",
        xy=(128.0, 3.224e-9), xytext=(72.0, 4.2e-6),
        fontsize=5.6, color=C_RED, ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.85, connectionstyle="arc3,rad=-0.10"),
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#FFF5F3", edgecolor=C_RED, lw=0.55),
    )
    ax_d.set_xlim(27.0, 152.0)
    ax_d.set_xticks([32, 64, 128])
    ax_d.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_d.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_d.set_ylim(1.0e-9, 1.5e-2)
    ax_d.set_xlabel(r"Grid size $N$ ($N\times N,\ t_f=10$)")
    ax_d.set_ylabel(r"Smooth-flow tangential entropy $E_{at}(D_u)$")
    set_panel_title(ax_d, "d", r"Asymptotic smooth-flow $E_{at}$ decay ($t_f=10$)")
    ax_d.grid(True, which="both", alpha=0.25, ls="--")
    leg_d = ax_d.legend(loc="lower left", fontsize=6.3)
    style_legend(leg_d)

    save_pub_figure(fig, FIG_DIR, "fig4_v5_second_order_boundary")


if __name__ == "__main__":
    plot_fig4_v5()
