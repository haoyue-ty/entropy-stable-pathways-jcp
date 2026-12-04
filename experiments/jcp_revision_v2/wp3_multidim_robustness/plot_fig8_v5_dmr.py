"""Publication-grade JCP v5 Fig. 8: Woodward-Colella Mach-10 Double Mach Reflection (DMR).

Dedicated DMR figure (M=10, 20 1D/2D scaling moved to SM Fig. S11) adhering to jcp_pub_style.py:
  (a) 2x3 density contour zoom (480x120, t_f=0.2): Roe-HH, HLLEMCC, B_u, TAV-Ac (3x),
      ES-Ac D_u(3x), and TeCNO-2 (D_u) with explicit kink=2.02 cells annotation.
  (b) Spatial attribution map of instantaneous Pi_at(x,y) on 960x240 D_u(3x).
  (c) 4-region dot{E}_tan attribution stacked bars (0-100%, boundary-corrected adaptive mask,
      all 4 regions explicitly listed in legend: Oblique shocks, Mach stem, Slip line, Smooth).
  (d) Mach-stem kink RMS (cells) across 480x120 and 960x240 (including TeCNO-2 3x & HLLEMCC).
  (e) Off-shock leakage (Slip line + Smooth, % of dot{E}_tan, log scale) contrasting quadratic
      acoustic gate (ES-Ac, TAV-Ac) against linear pressure gate (TAV-Pr) at matched budgets.

Saves 600-DPI PNG + vector PDF to:
  Paper/jcp_v2/figures/fig8_v5_dmr_mach10.{png,pdf}
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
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

WP3B_OUT = Path(__file__).resolve().parent / "wp3b_high_mach_dmr" / "outputs"
FIG_DIR = ROOT / "Paper" / "jcp_v2" / "figures"


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def plot_fig8_v5_dmr() -> None:
    setup_jcp_style(base_size=8.3)

    dmr_rows = _load_csv(WP3B_OUT / "wp3b_part2_dmr_m10_summary.csv")
    dmr_by = {(r["grid"], r["label"]): r for r in dmr_rows}
    dmr_fields = np.load(WP3B_OUT / "wp3b_part2_dmr_fields.npz")

    adap_path = WP3B_OUT / "b4_2_dmr_adaptive_mask_audit.csv"
    adap_by: dict[str, dict[str, str]] = {}
    if adap_path.exists():
        for r in _load_csv(adap_path):
            adap_by[r["key"]] = r

    def _get_shares(grid: str, label: str) -> tuple[float, float, float, float]:
        ck = f"{grid}_{label}"
        if ck in adap_by:
            ra = adap_by[ck]
            return (
                100.0 * float(ra["adap3dx_at_oblique"]),
                100.0 * float(ra["adap3dx_at_stem"]),
                100.0 * float(ra["adap3dx_at_slip"]),
                100.0 * float(ra["adap3dx_at_smooth"]),
            )
        r = dmr_by[(grid, label)]
        return (
            100.0 * float(r["at_share_oblique"]),
            100.0 * float(r["at_share_stem"]),
            100.0 * float(r["at_share_slip"]),
            100.0 * float(r["at_share_smooth"]),
        )

    fig = plt.figure(figsize=(11.2, 10.3))
    outer = gridspec.GridSpec(3, 1, figure=fig, height_ratios=[1.18, 1.12, 0.96], hspace=0.44)
    # Row 2 uses explicit dedicated column for (b)'s colorbar + wide clean spacer before (c)
    row2 = gridspec.GridSpecFromSubplotSpec(
        1, 4, subplot_spec=outer[1], width_ratios=[0.94, 0.030, 0.42, 1.02], wspace=0.05
    )
    row3 = gridspec.GridSpecFromSubplotSpec(
        1, 2, subplot_spec=outer[2], width_ratios=[1.14, 1.02], wspace=0.26
    )

    # =========================================================================
    # Panel (a): 2x3 Mach-10 DMR density contours (480x120, t_f=0.2)
    # =========================================================================
    gs_a_wrap = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.0, 0.022], wspace=0.025)
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=gs_a_wrap[0, 0], hspace=0.14, wspace=0.07)

    nx480, ny120 = 480, 120
    dx480, dy120 = 4.0 / nx480, 1.0 / ny120
    i0, i1 = int(1.90 / dx480), int(3.10 / dx480)
    j0, j1 = 0, int(0.82 / dy120)
    x_zoom = np.linspace(1.90, 3.10, i1 - i0)
    y_zoom = np.linspace(0.0, 0.82, j1 - j0)
    X_z, Y_z = np.meshgrid(x_zoom, y_zoom)
    levels_rho = np.linspace(2.0, 21.0, 18)

    def _kink(g: str, l: str) -> float:
        return float(dmr_by[(g, l)]["stem_kink_rms_cells"])

    def _xstem(g: str, l: str) -> float:
        return float(dmr_by[(g, l)]["x_stem_foot"])

    contour_specs = [
        ("480x120", "Roe_HH", f"Roe-HH ($x_s={_xstem('480x120','Roe_HH'):.2f}$, carbuncle)"),
        ("480x120", "HLLEMCC", f"HLLEMCC (kink = {_kink('480x120','HLLEMCC'):.2f} cells)"),
        ("480x120", "B_u", f"$B_u$ ($q_{{at}}=0$, kink = {_kink('480x120','B_u'):.2f} cells)"),
        ("480x120", "TAV_Ac_3x", f"TAV-Ac (3×, kink = {_kink('480x120','TAV_Ac_3x'):.2f} cells)"),
        ("480x120", "D_u_3x", f"ES-Ac $D_u$(3×) (kink = {_kink('480x120','D_u_3x'):.2f} cells)"),
        ("480x120", "TeCNO2_Du", f"TeCNO-2 ($D_u$, kink = {_kink('480x120','TeCNO2_Du'):.2f} cells)"),
    ]

    im_last = None
    for idx, (grd, lbl, tag) in enumerate(contour_specs):
        ax = fig.add_subplot(gs_a[idx // 3, idx % 3])
        rho_sub = dmr_fields[f"{grd}_{lbl}__rho"][j0:j1, i0:i1]
        im = ax.imshow(
            rho_sub,
            origin="lower",
            aspect="auto",
            extent=[1.90, 3.10, 0.0, 0.82],
            cmap="viridis",
            vmin=1.4,
            vmax=21.5,
            interpolation="bilinear",
        )
        im_last = im
        ax.contour(X_z, Y_z, rho_sub, levels=levels_rho, colors="white", linewidths=0.38, alpha=0.58)
        badge_bg = "#13293D" if lbl == "D_u_3x" else ("#3B1A1A" if lbl == "Roe_HH" else "#161B22")
        ax.text(
            0.025, 0.94, tag,
            transform=ax.transAxes,
            fontsize=6.6, color="white", fontweight="bold", va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.16", facecolor=badge_bg, alpha=0.80, edgecolor="none"),
        )
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.6)
        ax.set_xticks([2.0, 2.4, 2.8])
        ax.set_yticks([0.0, 0.4, 0.8])
        if idx < 3:
            ax.set_xticklabels([])
        else:
            ax.set_xlabel(r"$x$", fontsize=7.8, labelpad=1.5)
        if idx % 3 != 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel(r"$y$", fontsize=7.8, labelpad=1.5)
        ax.tick_params(labelsize=7.0)
        if idx == 0:
            set_panel_title(ax, "a", r"Mach-10 DMR density contours ($480{\times}120,\ t_f=0.2$)", pad=6.5)

    cax_a = fig.add_subplot(gs_a_wrap[0, 1])
    cbar_a = fig.colorbar(im_last, cax=cax_a)
    cbar_a.set_label(r"Density $\rho$", fontsize=7.6, labelpad=3)
    cbar_a.ax.tick_params(labelsize=7.0)

    # =========================================================================
    # Panel (b): 960x240 D_u(3x) spatial Pi_at(x,y) attribution map
    # =========================================================================
    ax_b = fig.add_subplot(row2[0, 0])
    cax_b = fig.add_subplot(row2[0, 1])
    key_b = "960x240_D_u_3x"
    rho_b = dmr_fields[f"{key_b}__rho"]
    cat_b = dmr_fields[f"{key_b}__cell_at"]
    nyb, nxb = rho_b.shape
    dxb, dyb = 4.0 / nxb, 1.0 / nyb
    ib0, ib1 = int(1.30 / dxb), int(3.25 / dxb)
    sub_at = np.maximum(cat_b[:, ib0:ib1], 1.0e-12)
    sub_rho = rho_b[:, ib0:ib1]
    vmax_at = float(np.percentile(sub_at[sub_at > 1e-10], 99.6))
    vmin_at = vmax_at * 1.0e-4

    im_b = ax_b.imshow(
        sub_at,
        origin="lower",
        aspect="auto",
        extent=[1.30, 3.25, 0.0, 1.0],
        cmap="inferno",
        norm=mcolors.LogNorm(vmin=vmin_at, vmax=vmax_at),
        interpolation="nearest",
    )
    Xb, Yb = np.meshgrid(np.linspace(1.30, 3.25, ib1 - ib0), np.linspace(0.0, 1.0, nyb))
    ax_b.contour(Xb, Yb, sub_rho, levels=np.linspace(2.5, 20.5, 12), colors="#5CE1E6", linewidths=0.45, alpha=0.58)

    slip_960_pct = _get_shares("960x240", "D_u_3x")[2]
    ax_b.annotate(
        "Incident\noblique shock", xy=(2.90, 0.72), xytext=(2.16, 0.80),
        fontsize=6.5, color="white", fontweight="bold", ha="left",
        arrowprops=dict(arrowstyle="->", color="white", lw=0.85),
    )
    ax_b.annotate(
        "Reflected\nbow shock", xy=(1.96, 0.46), xytext=(1.35, 0.76),
        fontsize=6.5, color="white", fontweight="bold", ha="left",
        arrowprops=dict(arrowstyle="->", color="white", lw=0.85),
    )
    ax_b.annotate(
        "Mach\nstem", xy=(2.77, 0.27), xytext=(2.94, 0.30),
        fontsize=6.5, color="#FFE082", fontweight="bold", ha="left", va="center",
        arrowprops=dict(arrowstyle="->", color="#FFE082", lw=0.85),
    )
    ax_b.annotate(
        f"Slip line\n({slip_960_pct:.3f}%)", xy=(2.42, 0.24), xytext=(1.46, 0.13),
        fontsize=6.5, color="#7EF9FF", fontweight="bold", ha="left",
        arrowprops=dict(arrowstyle="->", color="#7EF9FF", lw=0.85),
    )
    for sp in ("top", "right"):
        ax_b.spines[sp].set_visible(True)
        ax_b.spines[sp].set_linewidth(0.7)
    ax_b.set_xlabel(r"Axial coordinate $x$")
    ax_b.set_ylabel(r"Vertical coordinate $y$")
    set_panel_title(ax_b, "b", r"Spatial $\Pi_{at}(x,y)$ map ($960{\times}240$, ES-Ac $D_u$(3×))", pad=6.5)
    cbar_b = fig.colorbar(im_b, cax=cax_b)
    cbar_b.set_label(r"Cell $\Pi_{at}$ (log)", fontsize=7.0, labelpad=1.5)
    cbar_b.ax.tick_params(labelsize=6.6)

    # =========================================================================
    # Panel (c): 4-region dot{E}_tan attribution (0-100%, ALL 4 regions in legend ABOVE bars)
    # =========================================================================
    ax_c = fig.add_subplot(row2[0, 3])
    bar_specs_all = [
        ("480x120", "D_u", "ES-Ac 1× (480)"),
        ("480x120", "TAV_Ac_1x", "TAV-Ac 1× (480)"),
        ("480x120", "M4b_Beccantini", "TAV-Pr 1× (480)"),
        ("480x120", "D_u_3x", "ES-Ac 3× (480)"),
        ("480x120", "TAV_Ac_3x", "TAV-Ac 3× (480)"),
        ("480x120", "M4b_3x", "TAV-Pr 3× (480)"),
        ("480x120", "TeCNO2_Du", r"TeCNO-2 $D_u$ (480)"),
        ("480x120", "TeCNO2_Du_3x", "TeCNO-2 3× (480)"),
        ("960x240", "D_u", "ES-Ac 1× (960)"),
        ("960x240", "M4b_Beccantini", "TAV-Pr 1× (960)"),
        ("960x240", "D_u_3x", "ES-Ac 3× (960)"),
        ("960x240", "TAV_Ac_3x", "TAV-Ac 3× (960)"),
    ]
    bar_specs = [s for s in bar_specs_all if (s[0], s[1]) in dmr_by]
    n_480 = sum(1 for g, _, _ in bar_specs if g == "480x120")

    y_pos = np.arange(len(bar_specs), dtype=float)
    y_pos[n_480:] += 0.45

    shares = [_get_shares(g, l) for g, l, _ in bar_specs]
    s_obl = np.array([s[0] for s in shares])
    s_stm = np.array([s[1] for s in shares])
    s_slp = np.array([s[2] for s in shares])
    s_smo = np.array([s[3] for s in shares])

    ax_c.barh(y_pos, s_obl, height=0.62, color=C_BLUE, edgecolor="white", lw=0.6, zorder=3, label="Oblique shocks")
    ax_c.barh(y_pos, s_stm, left=s_obl, height=0.62, color=C_VERM, edgecolor="white", lw=0.6, zorder=3, label="Mach stem")
    ax_c.barh(y_pos, s_slp, left=s_obl + s_stm, height=0.62, color=C_AMBER, edgecolor="white", lw=0.5, zorder=3, label="Slip line")
    ax_c.barh(y_pos, s_smo, left=s_obl + s_stm + s_slp, height=0.62, color=C_GRAY, edgecolor="white", lw=0.5, zorder=3, label="Smooth")

    if 0 < n_480 < len(bar_specs):
        ax_c.axhline(n_480 - 0.275, color="#8C98A4", ls=":", lw=0.8, zorder=1)

    for i, (g, l, _) in enumerate(bar_specs):
        shock_pct = s_obl[i] + s_stm[i]
        is_hero = (l == "D_u_3x")
        if is_hero:
            ax_c.axhspan(y_pos[i] - 0.42, y_pos[i] + 0.42, color="#EDF4FA", zorder=0)
        ax_c.text(
            101.2, y_pos[i],
            f"{shock_pct:.2f}%",
            va="center", ha="left", fontsize=6.4,
            color=C_NAVY if is_hero else C_DARK,
            fontweight="bold" if is_hero else "normal",
        )

    ax_c.set_yticks(y_pos)
    ax_c.set_yticklabels([lbl for _, _, lbl in bar_specs], fontsize=6.7)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.0, 114.5)
    ax_c.set_xticks([0, 25, 50, 75, 100])
    ax_c.set_xlabel(r"Adaptive 4-zone share of $\dot E_{\mathrm{tan}}$ at $t_f=0.2$ (%)")
    # Place 4-region legend cleanly ABOVE bars (zero collision with Panel (e) below!)
    leg_c = ax_c.legend(
        loc="lower center", bbox_to_anchor=(0.46, 1.005),
        ncol=4, fontsize=6.1, columnspacing=0.65, handlelength=1.0, handletextpad=0.35,
    )
    style_legend(leg_c)
    set_panel_title(ax_c, "c", r"Disjoint 4-region $\dot E_{\mathrm{tan}}$ attribution (shock total at right)", pad=22.0)
    ax_c.grid(True, axis="x", alpha=0.35, ls="--", zorder=0)

    # =========================================================================
    # Panel (d): Mach-stem kink RMS (cells) across 480x120 and 960x240
    # =========================================================================
    ax_d = fig.add_subplot(row3[0, 0])
    kink_groups = [
        ("Roe_HH", "Roe-HH", C_RED),
        ("B_u", r"$B_u$", C_DARK),
        ("D_u", "ES-Ac 1×", C_SLATE),
        ("TAV_Ac_1x", "TAV-Ac 1×", C_SKY),
        ("M4b_Beccantini", "TAV-Pr 1×", C_VERM),
        ("D_u_3x", "ES-Ac 3×", C_NAVY),
        ("TAV_Ac_3x", "TAV-Ac 3×", C_TEAL),
        ("M4b_3x", "TAV-Pr 3×", "#E08B55"),
        ("HLLEMCC", "HLLEMCC", C_AMBER),
        ("TeCNO2_Du", r"TeCNO-2 $D_u$", C_PURP),
        ("TeCNO2_Du_3x", "TeCNO-2 3×", "#8E44AD"),
    ]
    kink_groups = [g for g in kink_groups if ("480x120", g[0]) in dmr_by]
    xg = np.arange(len(kink_groups), dtype=float)
    w_bar = 0.36

    for i, (lbl_key, _, col) in enumerate(kink_groups):
        v480 = float(dmr_by[("480x120", lbl_key)]["stem_kink_rms_cells"])
        has_960 = ("960x240", lbl_key) in dmr_by and dmr_by[("960x240", lbl_key)]["status"] == "COMPLETED"
        if has_960:
            v960 = float(dmr_by[("960x240", lbl_key)]["stem_kink_rms_cells"])
            ax_d.bar(xg[i] - w_bar / 2, v480, width=w_bar, color=col, edgecolor=C_DARK, lw=0.45, alpha=0.88, zorder=3)
            ax_d.bar(xg[i] + w_bar / 2, v960, width=w_bar, color=col, edgecolor=C_DARK, lw=0.65, hatch="///", alpha=0.60, zorder=3)
            # Stagger very low/close pairs vertically so paired numbers never touch
            close_low = (abs(v480 - v960) < 0.14) and (max(v480, v960) < 0.25)
            y_left = v480 + (0.14 if close_low else 0.04)
            y_right = v960 + 0.03
            ax_d.text(xg[i] - w_bar * 0.56, y_left, f"{v480:.2f}", ha="center", va="bottom", fontsize=5.35, color=C_DARK)
            ax_d.text(xg[i] + w_bar * 0.56, y_right, f"{v960:.2f}", ha="center", va="bottom", fontsize=5.35, color=C_NAVY, fontweight="bold")
        else:
            ax_d.bar(xg[i], v480, width=w_bar * 1.15, color=col, edgecolor=C_DARK, lw=0.45, alpha=0.88, zorder=3)
            ax_d.text(xg[i], v480 + 0.04, f"{v480:.2f}", ha="center", va="bottom", fontsize=5.6, color=C_DARK)
            if ("960x240", lbl_key) in dmr_by and dmr_by[("960x240", lbl_key)]["status"] != "COMPLETED":
                ax_d.text(xg[i], v480 + 0.17, "960: fail", ha="center", va="bottom", fontsize=5.3, color=C_RED, fontweight="bold")

    ax_d.set_xticks(xg)
    ax_d.set_xticklabels([disp for _, disp, _ in kink_groups], fontsize=6.5, rotation=28, ha="right", rotation_mode="anchor")
    ax_d.set_xlim(-0.6, len(kink_groups) - 0.35)
    ax_d.set_ylim(0.0, 2.38)
    ax_d.set_ylabel("Mach-stem kink RMS (cells)")
    set_panel_title(ax_d, "d", r"Mach-stem flatness across $480{\times}120$ and $960{\times}240$", pad=6.0)
    ax_d.grid(True, axis="y", alpha=0.35, ls="--", zorder=0)

    leg_d = ax_d.legend(
        handles=[
            Patch(facecolor="#6B8EAE", edgecolor=C_DARK, lw=0.5, label=r"$480{\times}120$"),
            Patch(facecolor="#6B8EAE", edgecolor=C_DARK, lw=0.6, hatch="///", alpha=0.6, label=r"$960{\times}240$"),
        ],
        loc="upper left", fontsize=6.5, frameon=True,
    )
    style_legend(leg_d)

    # =========================================================================
    # Panel (e): Off-shock leakage (Slip + Smooth, %, log scale) at 1x & 3x
    # =========================================================================
    ax_e = fig.add_subplot(row3[0, 1])
    leak_specs_all = [
        ("480x120", "D_u", "ES-Ac 1× (480)", C_BLUE),
        ("480x120", "TAV_Ac_1x", "TAV-Ac 1× (480)", C_TEAL),
        ("480x120", "M4b_Beccantini", "TAV-Pr 1× (480)", C_VERM),
        ("480x120", "D_u_3x", "ES-Ac 3× (480)", C_NAVY),
        ("480x120", "TAV_Ac_3x", "TAV-Ac 3× (480)", C_TEAL),
        ("480x120", "M4b_3x", "TAV-Pr 3× (480)", C_VERM),
        ("960x240", "D_u_3x", "ES-Ac 3× (960)", C_NAVY),
        ("960x240", "TAV_Ac_3x", "TAV-Ac 3× (960)", C_TEAL),
        ("960x240", "M4b_Beccantini", "TAV-Pr 1× (960)", C_VERM),
    ]
    leak_specs = [s for s in leak_specs_all if (s[0], s[1]) in dmr_by]
    xe = np.arange(len(leak_specs), dtype=float)
    w_e = 0.34

    slp_vals = np.array([_get_shares(g, l)[2] for g, l, _, _ in leak_specs])
    smo_vals = np.array([_get_shares(g, l)[3] for g, l, _, _ in leak_specs])
    off_vals = slp_vals + smo_vals

    ax_e.bar(xe - w_e / 2, np.maximum(slp_vals, 1e-4), width=w_e, color=C_AMBER, edgecolor=C_DARK, lw=0.45, zorder=3, label="Slip line")
    ax_e.bar(xe + w_e / 2, np.maximum(smo_vals, 1e-4), width=w_e, color=C_GRAY, edgecolor=C_DARK, lw=0.45, zorder=3, label="Smooth")
    ax_e.plot(xe, off_vals, "D", color=C_NAVY, mfc="white", mew=1.2, ms=4.5, zorder=5, label="Total off-shock")

    for i, tot in enumerate(off_vals):
        is_pr = leak_specs[i][1].startswith("M4b")
        ax_e.text(
            xe[i], tot * 1.24, f"{tot:.2f}%",
            ha="center", va="bottom", fontsize=5.8,
            color=C_VERM if is_pr else C_NAVY,
            fontweight="bold" if is_pr or leak_specs[i][1] == "D_u_3x" else "normal",
        )

    ax_e.axvline(2.5, color="#B0BAC5", ls=":", lw=0.8)
    ax_e.axvline(5.5, color="#B0BAC5", ls=":", lw=0.8)
    ax_e.set_yscale("log")
    ax_e.set_ylim(0.01, 2.2)
    ax_e.set_xlim(-0.6, len(leak_specs) - 0.35)
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels([disp for _, _, disp, _ in leak_specs], fontsize=6.4, rotation=28, ha="right", rotation_mode="anchor")
    ax_e.set_ylabel(r"Off-shock share of $\dot E_{\mathrm{tan}}$ (%)")
    set_panel_title(ax_e, "e", r"Off-shock leakage (slip vs. smooth, adaptive mask)", pad=6.0)
    ax_e.grid(True, axis="y", which="major", alpha=0.35, ls="--", zorder=0)
    leg_e = ax_e.legend(loc="upper right", fontsize=6.1, ncol=3, columnspacing=0.65, handlelength=1.0)
    style_legend(leg_e)

    save_pub_figure(fig, FIG_DIR, "fig8_v5_dmr_mach10", dpi=600)


if __name__ == "__main__":
    plot_fig8_v5_dmr()
