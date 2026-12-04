"""Generate all 4 Track-A publication-grade JCP v5 main figures (run in Conda analysis-env).

Outputs under Paper/jcp_v2/figures/:
  1. fig1_v5_architecture.{svg,pdf,png}              (New Fig. 1)
  2. fig5_v5_linear_nonnormal_dynamics.{pdf,png}     (New Fig. 5: old 8a, 8b, 10c, 9c)
  3. fig6_v5_nonlinear_ablation_and_scaling.{pdf,png}(New Fig. 6: old 11b, 11d, 12a, 12d)
  4. fig7_v5_quirk1994_odd_even.{pdf,png}            (New Fig. 7: upgraded Quirk with full 800x20)
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import fitz
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from jcp_pub_style import (
    C_AMBER,
    C_BAND_BLU,
    C_BAND_YLW,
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

ROOT = THIS_DIR.parents[1]
FIG_DIR = ROOT / "Paper" / "jcp_v2" / "figures"
WP5_OUT = THIS_DIR / "wp5_fourier_dynamics" / "outputs"
WP7_OUT = THIS_DIR / "wp7_advisor_revision" / "outputs"
WP3A_OUT = THIS_DIR / "wp3_multidim_robustness" / "wp3a_quirk" / "outputs"


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


# =============================================================================
# New Fig. 1: Architecture schematic (sans-serif typography + bold (a)-(c))
# =============================================================================

def build_fig1_architecture() -> None:
    src_svg = FIG_DIR / "fig1_architecture.svg"
    raw = src_svg.read_text(encoding="utf-8")

    # 1. Switch CSS font families to unified sans-serif matching matplotlib figures
    old_style = """      .panel-title { font-family: "Times New Roman", Cambria, Georgia, serif; font-size: 16.5px; fill: #18202A; font-weight: 400; }
      .math { font-family: "Times New Roman", "STIX Two Math", Cambria, Georgia, serif; fill: #18202A; }
      .math-it { font-family: "Times New Roman", "STIX Two Math", Cambria, Georgia, serif; font-style: italic; fill: #18202A; }
      .vec { font-family: "Times New Roman", "STIX Two Math", Cambria, Georgia, serif; font-style: italic; font-weight: 700; }"""

    new_style = """      .panel-title { font-family: "DejaVu Sans", Arial, Helvetica, sans-serif; font-size: 15.2px; fill: #18202A; font-weight: 400; }
      .panel-lbl { font-family: "DejaVu Sans", Arial, Helvetica, sans-serif; font-size: 15.2px; fill: #18202A; font-weight: 700; }
      .math { font-family: "DejaVu Sans", Arial, Helvetica, sans-serif; fill: #18202A; }
      .math-it { font-family: "DejaVu Sans", Arial, Helvetica, sans-serif; font-style: italic; fill: #18202A; }
      .vec { font-family: "DejaVu Sans", Arial, Helvetica, sans-serif; font-style: italic; font-weight: 700; }"""

    raw_norm = raw.replace("\r\n", "\n")
    assert old_style in raw_norm, "Expected style block not found in fig1_architecture.svg"
    updated = raw_norm.replace(old_style, new_style)

    # 2. Upgrade panel labels to uniform bold (a), (b), (c)
    title_replacements = [
        (
            '<text id="title-a" class="panel-title" x="12" y="26">(a) Physical interface</text>',
            '<text id="title-a" class="panel-title" x="12" y="26"><tspan class="panel-lbl">(a)</tspan>  Physical interface</text>',
        ),
        (
            '<text id="title-b" class="panel-title" x="302" y="26">(b) Trigger–output decoupled</text>',
            '<text id="title-b" class="panel-title" x="302" y="26"><tspan class="panel-lbl">(b)</tspan>  Trigger–output decoupled</text>',
        ),
        (
            '<text id="title-c" class="panel-title" x="774" y="26">(c) Orthogonal projection</text>',
            '<text id="title-c" class="panel-title" x="774" y="26"><tspan class="panel-lbl">(c)</tspan>  Orthogonal projection</text>',
        ),
    ]
    for old_t, new_t in title_replacements:
        assert old_t in updated, f"Missing title line: {old_t}"
        updated = updated.replace(old_t, new_t)

    # Slightly tighten panel-c bottom math font sizes so DejaVu Sans fits inside right margin cleanly
    updated = updated.replace(
        '<text class="math" x="956" y="196" font-size="13.5" text-anchor="middle"',
        '<text class="math" x="946" y="196" font-size="12.5" text-anchor="middle"',
    )
    updated = updated.replace(
        '<text class="math" x="894" y="395" font-size="14.5" text-anchor="middle">',
        '<text class="math" x="890" y="395" font-size="13.2" text-anchor="middle">',
    )
    updated = updated.replace(
        '<text class="math" x="894" y="419" font-size="14.5" text-anchor="middle">',
        '<text class="math" x="890" y="419" font-size="13.2" text-anchor="middle">',
    )
    # Align hand-drawn hat carets cleanly over DejaVu Sans italic D
    updated = updated.replace(
        '<path d="M -38.8 -11.8 L -35.8 -14.4 L -32.8 -11.8"',
        '<path d="M -39.0 -12.8 L -36.0 -15.4 L -33.0 -12.8"',
    )
    updated = updated.replace(
        '<path d="M 49.8 -12.3 L 52.9 -14.8 L 56.0 -12.3"',
        '<path d="M 55.2 -13.2 L 58.3 -15.7 L 61.4 -13.2"',
    )

    out_svg = FIG_DIR / "fig1_v5_architecture.svg"
    out_pdf = FIG_DIR / "fig1_v5_architecture.pdf"
    out_png = FIG_DIR / "fig1_v5_architecture.png"
    out_svg.write_text(updated, encoding="utf-8")

    # Render SVG -> exact-bounds vector PDF via headless Microsoft Edge (perfect SVG text/tspan metrics)
    edge_exe = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "fig1_render.html"
        html = (
            "<!doctype html><html><head><meta charset='utf-8'><style>"
            "@page { size: 1024px 434px; margin: 0; }"
            "html, body { margin: 0; padding: 0; width: 1024px; height: 434px; overflow: hidden; background: #fff; }"
            "svg { display: block; width: 1024px; height: 434px; }"
            "</style></head><body>"
            + updated
            + "</body></html>"
        )
        html_path.write_text(html, encoding="utf-8")
        cmd = [
            str(edge_exe),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={out_pdf}",
            html_path.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        if res.returncode != 0 or not out_pdf.exists():
            raise RuntimeError(f"Edge PDF render failed: {res.stderr}")

    # Render vector PDF -> crisp 600-DPI PNG (~4200 px wide) via PyMuPDF
    pdf_doc = fitz.open(str(out_pdf))
    page = pdf_doc[0]
    zoom = 4200.0 / float(page.rect.width)
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    pix.save(str(out_png))
    pdf_doc.close()
    print(f"[JCP-FIG] Saved {out_svg.name}, {out_pdf.name}, {out_png.name} ({pix.width}x{pix.height})", flush=True)


# =============================================================================
# New Fig. 5: §5 Linear non-normal dynamics (old Fig. 8a, 8b, 10c, 9c)
# =============================================================================

def plot_fig5_linear_nonnormal() -> None:
    cond = load_csv(WP5_OUT / "condition_and_nonnormality.csv")
    sens = load_csv(WP5_OUT / "sensitivity_audit.csv")
    grows = load_csv(WP5_OUT / "grid_sensitivity.csv")
    ratios = load_csv(WP5_OUT / "finite_time_ratios.csv")

    c0 = [r for r in cond if abs(float(r["q_at"])) < 1e-12]
    cd = [r for r in cond if abs(float(r["q_at"]) - 0.396) < 1e-12]

    ls = np.array([int(r["l"]) for r in c0])
    k_prim_0 = np.array([float(r["kappa_bf_prim"]) for r in c0])
    k_prim_d = np.array([float(r["kappa_bf_prim"]) for r in cd])
    k_h_0 = np.array([float(r["kappa_bf_H"]) for r in c0])

    ls_s = np.array([int(r["l"]) for r in sens])
    dalpha_exact = np.array([float(r["dalpha_dq_exact"]) for r in sens])
    fd_0132 = np.array([float(r["fd_slope_0132"]) for r in sens])
    ray_m_prim = np.array([float(r["rayleigh_m_prim"]) for r in sens])

    def _grid_subset(tag: str) -> tuple[np.ndarray, np.ndarray]:
        sub = [r for r in grows if r["tag"] == tag]
        sub.sort(key=lambda r: int(r["l"]))
        return (
            np.array([float(r["kappa_dy"]) / np.pi for r in sub]),
            np.array([float(r["delta_alpha"]) for r in sub]),
        )

    ls_r = np.array([int(r["l"]) for r in ratios])
    g_p_rat = np.array([float(r["G_prim_008_ratio"]) for r in ratios])
    g_h_rat = np.array([float(r["G_H_008_ratio"]) for r in ratios])
    seed_rat = np.array([float(r["seed_v_prim_008_ratio"]) for r in ratios])
    asymp_rat = np.array([np.exp(float(r["delta_alpha_0396"]) * 0.08) for r in ratios])

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.1), constrained_layout=True)

    # Panel (a): Leading-eigenvalue condition number spike at near-degeneracy l=7
    ax = axes[0, 0]
    ax.axvspan(6.5, 9.5, color=C_BAND_YLW, alpha=0.45, zorder=0)
    ax.semilogy(ls, k_prim_0, "-o", color=C_BLUE, ms=4.5, label=r"$\kappa_{\mathrm{prim}}(\lambda_0),\ q_{at}=0$")
    ax.semilogy(ls, k_prim_d, "--s", color=C_VERM, mfc="white", ms=4.4, label=r"$\kappa_{\mathrm{prim}}(\lambda_0),\ q_{at}=0.396$")
    ax.semilogy(ls, k_h_0, ":^", color=C_TEAL, ms=4.5, label=r"$\kappa_{\bar H}(\lambda_0),\ q_{at}=0$")
    ax.annotate(
        r"$208\times$ spike ($\ell=7$)" + "\n" + r"$\kappa_{\mathrm{prim}}=2083$",
        xy=(7, k_prim_0[7]), xytext=(9.6, 1.3e3),
        fontsize=6.9, color=C_DARK, fontweight="bold", va="center",
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.75),
    )
    ax.set_xlim(-0.4, 16.4)
    ax.set_ylim(1.2, 8.0e3)
    ax.set_xticks(range(0, 17, 2))
    ax.set_xlabel(r"Transverse Fourier mode $\ell$")
    ax.set_ylabel(r"Eigenvalue condition number $\kappa(\lambda_0)$")
    set_panel_title(ax, "a", "Near-degeneracy condition-number spike")
    ax.grid(True, which="major")
    leg = ax.legend(loc="lower right", fontsize=6.9, handlelength=2.0)
    style_legend(leg)

    # Panel (b): Non-normal sign reversal vs dissipative operator M
    ax = axes[0, 1]
    ax.axvspan(6.5, 9.5, color=C_BAND_YLW, alpha=0.45, zorder=0)
    ax.axhline(0.0, color=C_DARK, lw=0.85, ls="--", zorder=1)
    ax.plot(ls_s, dalpha_exact, "-o", color=C_VERM, ms=4.5, label=r"Exact $\partial\mathrm{Re}\,\lambda_0/\partial q_{at}$")
    ax.plot(ls_s, fd_0132, "s", color=C_DARK, mfc="none", mew=1.0, ms=5.2, label=r"FD $\Delta\alpha/\Delta q_{at}$ ($0.132$)")
    ax.plot(ls_s, ray_m_prim, "-.^", color=C_BLUE, ms=4.4, label=r"Rayleigh $\mathcal{R}_{\mathrm{prim}}(M,r_0)\leq 0$")
    ax.annotate(
        "Sign reversal\n" + r"($\ell=7\mathrm{-}15$)",
        xy=(8, dalpha_exact[8]), xytext=(11.3, 0.72),
        fontsize=6.9, color=C_VERM, fontweight="bold", ha="left",
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.75),
    )
    ax.annotate(
        r"Nyquist $\Delta\alpha=0$",
        xy=(16, 0.0), xytext=(11.8, -0.34),
        fontsize=6.8, color=C_DARK,
        arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.7),
    )
    ax.set_xlim(-0.4, 16.4)
    ax.set_ylim(-0.46, 1.38)
    ax.set_xticks(range(0, 17, 2))
    ax.set_xlabel(r"Transverse Fourier mode $\ell$")
    ax.set_ylabel("Modal shift rate / Rayleigh quotient")
    set_panel_title(ax, "b", "Non-normal sign reversal vs. dissipative $M$")
    ax.grid(True, which="major")
    leg = ax.legend(loc="upper left", fontsize=6.9, handlelength=2.0)
    style_legend(leg)

    # Panel (c): Constant-aspect-ratio collapse (strictly k_y * dy / pi on x-axis!)
    ax = axes[1, 0]
    ax.axhline(0.0, color=C_DARK, ls="--", lw=0.85, zorder=1)
    for tag, lbl, col, sty, dx_val, ms_v in [
        ("iso_64x16", r"$64\times 16$", C_TEAL, "-^", 1.0 / 64.0, 5.2),
        ("ref_128x32", r"$128\times 32$ (ref)", C_BLUE, "-o", 1.0 / 128.0, 4.6),
        ("iso_256x64", r"$256\times 64$", C_VERM, "--s", 1.0 / 256.0, 4.0),
    ]:
        kdy_pi, da = _grid_subset(tag)
        ax.plot(
            kdy_pi, da * dx_val * 1.0e3, sty, color=col,
            mfc="white" if "256" in tag else col, ms=ms_v, lw=1.45, label=lbl,
        )
    ax.annotate(
        r"4-digit collapse ($k_y\Delta y=\pi/2$):" + "\n" + r"$\Delta\alpha\,\Delta x = 2.847\times 10^{-3}$",
        xy=(0.5, 2.847), xytext=(0.015, 2.55),
        fontsize=6.35, color=C_DARK,
        bbox=dict(boxstyle="round,pad=0.22", fc="#F7FAFC", ec="#B8C7D6", lw=0.65),
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.75, connectionstyle="arc3,rad=-0.12"),
    )
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.65, 3.65)
    ax.set_xlabel(r"Normalized grid wavenumber $k_y\Delta y / \pi$")
    ax.set_ylabel(r"Scaled shift $\Delta\alpha\,\Delta x\ (\times 10^{-3})$")
    set_panel_title(ax, "c", r"Constant-aspect-ratio collapse ($\Delta x/\Delta y=1/4$)")
    ax.grid(True, which="major")
    leg = ax.legend(loc="upper right", fontsize=7.0, handlelength=2.0)
    style_legend(leg)

    # Panel (d): Finite-time (t_f=0.08) vs asymptotic response (fixed legend & line clipping)
    ax = axes[1, 1]
    ax.axhline(1.0, color=C_DARK, ls="--", lw=0.85, zorder=1)
    ax.plot(ls_r, asymp_rat, ":d", color=C_GRAY, ms=4.4, label=r"Asymptotic $e^{\Delta\alpha_\ell t_f}$")
    ax.plot(ls_r, g_p_rat, "-o", color=C_BLUE, ms=4.4, label=r"Optimal $G_{\ell,\mathrm{prim}}(t_f)$ ratio")
    ax.plot(ls_r, g_h_rat, "--s", color=C_TEAL, mfc="white", ms=4.4, label=r"Optimal $G_{\ell,\bar H}(t_f)$ ratio")
    ax.plot(ls_r, seed_rat, "-^", color=C_VERM, ms=4.6, label=r"Shock $v$-seed ratio ($t_f=0.08$)")
    ax.annotate(
        r"Net damping ($\ell=14\mathrm{-}16$)",
        xy=(16, seed_rat[-1]), xytext=(10.2, 0.9922),
        fontsize=6.8, color=C_VERM, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.75),
    )
    ax.set_xlim(0.5, 16.5)
    ax.set_ylim(0.9895, 1.0495)
    ax.set_xticks(range(2, 17, 2))
    ax.set_xlabel(r"Transverse Fourier mode $\ell$")
    ax.set_ylabel(r"Amplitude ratio ($q_{at}=0.396\ /\ 0$)")
    set_panel_title(ax, "d", r"Finite-time ($t_f=0.08$) vs. asymptotic response")
    ax.grid(True, which="major")
    leg = ax.legend(
        loc="upper center", ncol=2, fontsize=6.5,
        columnspacing=0.85, handlelength=1.7, handletextpad=0.4, borderpad=0.35,
    )
    style_legend(leg)

    save_pub_figure(fig, FIG_DIR, "fig5_v5_linear_nonnormal_dynamics")


# =============================================================================
# New Fig. 6: §5 Nonlinear directional ablation & O(eps^2)/O(eps^4) scaling
#             (old Fig. 11b, 11d, 12a, 12d)
# =============================================================================

def plot_fig6_nonlinear_ablation_and_scaling() -> None:
    ab_dir = WP5_OUT / "directional_ablation"
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with (ab_dir / "directional_ablation_timeseries.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            grouped[row["case"]].append(row)
    ts: dict[str, dict[str, np.ndarray]] = {}
    for case, rows in grouped.items():
        cols = [k for k in rows[0].keys() if k != "case"]
        ts[case] = {col: np.array([float(r[col]) for r in rows]) for col in cols}

    sm: dict[str, dict[str, float]] = {}
    with (ab_dir / "directional_ablation_summary.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            name = row["case"]
            sm[name] = {k: float(v) for k, v in row.items() if k != "case"}

    scale_rows = load_csv(WP7_OUT / "directional_asymptotic_scaling.csv")
    scale_summary = json.loads((WP7_OUT / "directional_asymptotic_scaling_summary.json").read_text(encoding="utf-8"))
    fits = scale_summary["fits"]

    def _sel(family: str, k_mode: int, q_at: float, t_approx: float) -> list[dict[str, str]]:
        sub = [
            r for r in scale_rows
            if r["family"] == family and int(r["k_mode"]) == k_mode
            and abs(float(r["q_at"]) - q_at) < 1e-9
            and abs(float(r["T"]) - t_approx) < 1e-3
            and float(r["eps"]) > 0.0
        ]
        sub.sort(key=lambda r: float(r["eps"]))
        return sub

    prim_t02 = _sel("coupled_smooth", 4, 0.396, 0.02)
    prim_t08 = _sel("coupled_smooth", 4, 0.396, 0.08)
    k8_t02 = _sel("coupled_smooth", 8, 0.396, 0.02)

    eps = np.array([float(r["eps"]) for r in prim_t02])
    ex = np.array([float(r["E_at_x"]) for r in prim_t02])
    ey = np.array([float(r["E_at_y"]) for r in prim_t02])
    ey_cf = np.array([float(r["E_at_y_cf"]) for r in prim_t02])
    yshare_2 = np.array([float(r["y_share_pct"]) for r in prim_t02])

    eps_8 = np.array([float(r["eps"]) for r in prim_t08])
    yshare_8 = np.array([float(r["y_share_pct"]) for r in prim_t08])

    eps_k8 = np.array([float(r["eps"]) for r in k8_t02])
    yshare_k8 = np.array([float(r["y_share_pct"]) for r in k8_t02])

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.2), constrained_layout=True)

    # Panel (a): Nonlinear l=8 harmonic split (MCS-6, x-face vs y-face)
    ax = axes[0, 0]
    styles_a = [
        ("Bu", C_DARK, "-", 1.85, r"$B_u$ ($q_{at}=0$)"),
        ("Du_xonly", C_VERM, "--", 1.55, r"$D_u$ $x$-only ($+7.2\%$)"),
        ("Du3x_xonly", C_AMBER, ":", 1.80, r"$D_u(3{\times})$ $x$-only ($+21.5\%$)"),
        ("Du_both", C_BLUE, "-", 1.65, r"$D_u$ both ($-41.9\%$)"),
        ("Du_yonly", C_TEAL, "-.", 1.55, r"$D_u$ $y$-only ($-46.6\%$)"),
        ("Du3x_both", C_NAVY, "-", 1.65, r"$D_u(3{\times})$ both ($-77.8\%$)"),
        ("Du3x_yonly", C_PURP, "--", 1.50, r"$D_u(3{\times})$ $y$-only ($-84.2\%$)"),
    ]
    for cname, col, ls_s, lw, lbl in styles_a:
        t = ts[cname]["time"]
        ax.plot(t, ts[cname]["E_k8"] * 1e6, color=col, linestyle=ls_s, linewidth=lw, label=lbl)
    ax.set_xlim(0.0, 0.08)
    ax.set_ylim(0.0, 3.05)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Harmonic energy $E_{\ell=8}(t)\ (\times 10^{-6})$")
    set_panel_title(ax, "a", r"Nonlinear $\ell=8$ harmonic: $x$- vs. $y$-face split")
    ax.grid(True, which="major")
    leg = ax.legend(loc="upper left", fontsize=6.4, handlelength=1.9, labelspacing=0.28)
    style_legend(leg)

    # Panel (b): Terminal modal & high-mode energy shift vs Bu
    ax = axes[0, 1]
    case_order = ["Du_xonly", "Du_yonly", "Du_both", "Du3x_xonly", "Du3x_yonly", "Du3x_both"]
    xlabels = [
        "$x$-only\n(1×)", "$y$-only\n(1×)", "both\n(1×)",
        "$x$-only\n(3×)", "$y$-only\n(3×)", "both\n(3×)",
    ]
    x = np.arange(len(case_order))
    w = 0.25
    v_k4 = [sm[c]["dE_k4_pct"] for c in case_order]
    v_k8 = [sm[c]["dE_k8_pct"] for c in case_order]
    v_hf = [sm[c]["dE_HF_pct"] for c in case_order]

    ax.bar(x - w, v_k4, width=w, color=C_AMBER, edgecolor=C_DARK, linewidth=0.5, label=r"$\Delta E_{\ell=4}$")
    ax.bar(x, v_k8, width=w, color=C_BLUE, edgecolor=C_DARK, linewidth=0.5, label=r"$\Delta E_{\ell=8}$")
    b3 = ax.bar(x + w, v_hf, width=w, color=C_TEAL, edgecolor=C_DARK, linewidth=0.5, label=r"$\Delta E_{\mathrm{HF}}$")
    ax.axhline(0.0, color=C_DARK, linewidth=0.9)
    ax.axvline(2.5, color=C_GRAY, linestyle="--", linewidth=0.8)

    for bar in b3:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 2.2 if h >= 0 else -2.5
        ax.text(
            bar.get_x() + bar.get_width() * 0.5,
            h + dy,
            f"{h:+.1f}%",
            ha="center", va=va, fontsize=6.5, fontweight="bold",
            color=C_VERM if h > 0 else C_DARK,
        )

    ax.text(
        0.98, 0.96,
        "Non-additive buffering:\n" + r"$I_{\mathrm{HF}}=-16.78\;\mathrm{pp}$ (3×)",
        transform=ax.transAxes, ha="right", va="top", fontsize=6.5, color=C_NAVY,
        bbox=dict(boxstyle="round,pad=0.25", fc="#F4F8FC", ec=C_SLATE, lw=0.65),
    )
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=7.2)
    ax.set_ylim(-106, 40)
    ax.set_ylabel(r"Relative change vs. $B_u$ (%)")
    set_panel_title(ax, "b", r"Terminal modal & high-mode shift ($t_f=0.08$)")
    ax.grid(True, axis="y")
    leg = ax.legend(loc="lower left", ncol=3, fontsize=6.7, columnspacing=0.75, handlelength=1.3)
    style_legend(leg)

    # Panel (c): Log-log O(eps^2) / O(eps^4) directional asymptotic scaling
    ax = axes[1, 0]
    ax.axvspan(1e-7, 1e-2, color=C_BAND_BLU, alpha=0.9, zorder=0, label="5-decade fit window")
    ax.loglog(
        eps, ex, "-o", color=C_BLUE, lw=1.55, ms=4.3,
        label=rf"$E_{{at}}^{{(x)}}$ ($p_x = {fits['coupled_k4_T002']['x_fit']['slope']:.4f}$)",
    )
    ax.loglog(
        eps, ey, "-s", color=C_VERM, lw=1.55, ms=4.3,
        label=rf"$E_{{at}}^{{(y)}}$ ($p_y = {fits['coupled_k4_T002']['y_fit']['slope']:.4f}$)",
    )
    ax.loglog(eps, ey_cf, ":", color=C_TEAL, lw=1.35, label=r"$E_{at}^{(y)}$ (cancel-free)")

    e_guide = np.array([3e-7, 1e-2])
    idx_ref = int(np.argmin(np.abs(eps - 1e-4)))
    ax.loglog(e_guide, ex[idx_ref] * (e_guide / eps[idx_ref]) ** 2 * 4.5, "--", color=C_DARK, lw=0.9, alpha=0.8)
    ax.loglog(e_guide, ey[idx_ref] * (e_guide / eps[idx_ref]) ** 4 * 0.18, "--", color=C_DARK, lw=0.9, alpha=0.8)
    ax.text(2.5e-5, ex[idx_ref] * 22.0, r"$\propto \varepsilon^2$", fontsize=7.6, color=C_BLUE, fontweight="bold")
    ax.text(2.5e-5, ey[idx_ref] * 1.2e-5, r"$\propto \varepsilon^4$", fontsize=7.6, color=C_VERM, fontweight="bold")

    ax.set_xlim(4e-10, 4e-1)
    ax.set_ylim(5e-42, 2e-2)
    ax.set_xlabel(r"Transverse perturbation amplitude $\varepsilon$")
    ax.set_ylabel(r"Cross-mode entropy $E_{at}^{(\alpha)}(t_f)$")
    set_panel_title(ax, "c", r"Directional scaling ($\ell=4,\ t_f=0.02$)")
    ax.grid(True, which="major")
    leg = ax.legend(loc="lower right", fontsize=6.4, handlelength=1.8)
    style_legend(leg)

    # Panel (d): Finite-amplitude growth of y-face share
    ax = axes[1, 1]
    ax.semilogx(eps, yshare_2, "-o", color=C_BLUE, lw=1.55, ms=4.3, label=r"$\ell=4$, coupled ($t_f=0.02$)")
    ax.semilogx(eps_8, yshare_8, "-s", color=C_VERM, lw=1.65, ms=4.4, label=r"$\ell=4$, coupled ($t_f=0.08$)")
    ax.semilogx(eps_k8, yshare_k8, "-.v", color=C_PURP, lw=1.5, ms=4.2, mfc="white", label=r"$\ell=8$, coupled ($t_f=0.02$)")
    ax.axhline(50.0, color=C_GRAY, ls=":", lw=1.0)
    ax.text(1.4e-5, 51.8, "50% parity line", fontsize=6.7, color=C_GRAY, va="bottom")
    ax.axhline(79.66, color=C_TEAL, ls="--", lw=1.35, label=r"MCS-6 $D_u$ finite-amp. ($79.7\%$)")
    ax.annotate(
        r"$27.8\%$", xy=(eps_k8[-1], yshare_k8[-1]), xytext=(0.045, 34.0),
        fontsize=6.7, color=C_PURP, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_PURP, lw=0.7),
    )
    ax.annotate(
        r"$20.6\%$", xy=(eps_8[-1], yshare_8[-1]), xytext=(0.025, 16.0),
        fontsize=6.7, color=C_VERM, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.7),
    )
    ax.set_xlim(1e-5, 3.2e-1)
    ax.set_ylim(-3.0, 90.0)
    ax.set_xlabel(r"Transverse perturbation amplitude $\varepsilon$")
    ax.set_ylabel(r"Transverse $y$-face share $E_{at}^{(y)} / E_{at}$ (%)")
    set_panel_title(ax, "d", r"Finite-amplitude growth of $y$-face share")
    ax.grid(True, which="major")
    leg = ax.legend(loc="center left", bbox_to_anchor=(0.015, 0.30), fontsize=6.45, handlelength=1.85)
    style_legend(leg)

    save_pub_figure(fig, FIG_DIR, "fig6_v5_nonlinear_ablation_and_scaling")


# =============================================================================
# New Fig. 7: §6.1 Quirk (1994) benchmark (fixes panel (a) occlusion & ticks,
#             adds complete 800x20 baselines & delta_y annotation in (b))
# =============================================================================

def plot_fig7_quirk() -> None:
    rows = load_csv(WP3A_OUT / "wp3a_quirk1994_summary.csv")
    traces = np.load(WP3A_OUT / "wp3a_traces.npz")
    fields = np.load(WP3A_OUT / "wp3a_fields.npz")

    by_key = {(r["grid"], float(r["delta_y"]), r["label"]): r for r in rows}

    fig = plt.figure(figsize=(9.4, 7.2))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.34, wspace=0.33, height_ratios=[1.22, 1.0])

    # Panel (a): 4-strip 2D density contours — labels cleanly ABOVE strips, ALL strips keep 0/10/20 ticks
    inner_a = gridspec.GridSpecFromSubplotSpec(4, 1, subplot_spec=outer[0, 0], hspace=0.58)
    strip_specs = [
        ("Roe_HH", r"Roe-HH ($W_s=56.2$, odd-even breakup)", "400x20_dy1e-03_Roe_HH__rho"),
        ("ES_Roe_M6", r"Matrix ES-Roe (strictly ES; collapse, $W_s=41.4$)", "400x20_dy1e-03_ES_Roe_M6__rho"),
        ("HLLEMCC", r"HLLEMCC ($\Delta_y\rho=0.124$, $W_s=5.80$)", "400x20_dy1e-03_HLLEMCC__rho"),
        ("D_u", r"$D_u$ / ES-Ac ($\Delta_y\rho=1.02\times 10^{-3}$, $W_s=4.79$)", "400x20_dy1e-03_D_u__rho"),
    ]
    x_lo, x_hi = 305, 375
    im_ref = None
    axes_a = []
    for idx, (lbl, title_txt, fkey) in enumerate(strip_specs):
        ax = fig.add_subplot(inner_a[idx, 0])
        axes_a.append(ax)
        rho = fields[fkey][:, x_lo:x_hi]
        im = ax.imshow(
            rho, origin="lower", aspect="auto",
            extent=[x_lo, x_hi, 0, 20],
            cmap="viridis", vmin=1.2, vmax=7.8, interpolation="nearest",
        )
        im_ref = im
        ax.axhline(10.0, color="white", ls=":", lw=0.65, alpha=0.8)
        ax.set_yticks([0, 10, 20])
        ax.set_yticklabels(["0", "10", "20"], fontsize=6.6)
        ax.tick_params(axis="y", pad=2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.6)
        if idx < 3:
            ax.set_xticklabels([])
            ax.tick_params(axis="x", length=2.2)
        else:
            ax.set_xlabel(r"Axial coordinate $x$ (cells)")
        if idx == 0:
            ax.text(
                0.0, 1.48,
                r"$\mathbf{(a)}$  Mach-6 shock density ($400\times 20,\ \delta_y=10^{-3},\ t_f=55$)",
                transform=ax.transAxes, fontsize=8.8, ha="left", va="bottom", color="#18202A",
            )
        ax.set_title(title_txt, loc="left", fontsize=6.9, pad=2.0, color="#1F2933")
        if idx == 2:
            ax.set_ylabel(r"$y$ (cells)", labelpad=3)

    cbar = fig.colorbar(im_ref, ax=axes_a, location="right", pad=0.024, fraction=0.044, shrink=0.97)
    cbar.set_label(r"Density $\rho$", fontsize=7.5, labelpad=2)
    cbar.ax.tick_params(labelsize=6.7)

    # Panel (b): Time evolution across 400x20 (dy=1e-6) and full 800x20 (dy=1e-3) baselines
    ax_b = fig.add_subplot(outer[0, 1])
    curves_b = [
        ("800x20_dy1e-03_ES_Roe_M6", r"Matrix ES-Roe ($800\times 20,\ 10^{-3}$)", C_PURP, "-", 1.55),
        ("800x20_dy1e-03_Roe_HH", r"Roe-HH ($800\times 20,\ 10^{-3}$)", C_RED, "--", 1.40),
        ("800x20_dy1e-03_HLLEMCC", r"HLLEMCC ($800\times 20,\ 10^{-3}$)", C_AMBER, "-.", 1.55),
        ("800x20_dy1e-03_D_u", r"$D_u$ / $B_u$ / TAV-Pr ($800\times 20,\ 10^{-3}$)", C_BLUE, "-", 1.80),
        ("800x20_dy1e-03_HLLE", r"HLLE ($800\times 20,\ 10^{-3}$)", C_GRAY, "--", 1.25),
        ("400x20_dy1e-06_ES_Roe_M6", r"Matrix ES-Roe ($400\times 20,\ 10^{-6}$)", C_PURP, ":", 1.35),
        ("400x20_dy1e-06_HLLEMCC", r"HLLEMCC ($400\times 20,\ 10^{-6}$)", C_AMBER, ":", 1.30),
        ("400x20_dy1e-06_D_u", r"$D_u$ ($400\times 20,\ 10^{-6}$)", C_TEAL, "-", 1.65),
    ]
    for key, lbl, col, ls_s, lw in curves_b:
        t_arr = traces[f"{key}__t"]
        y_arr = np.maximum(traces[f"{key}__yspan_rho"], 1.0e-12)
        mask = t_arr > 0.0
        ax_b.semilogy(t_arr[mask], y_arr[mask], color=col, ls=ls_s, lw=lw, label=lbl)

    # Also subtly overlay 800x20 TAV-Pr dashed dots to confirm exact coincidence at ~1.02e-3
    t_m4b = traces["800x20_dy1e-03_M4b_Beccantini__t"]
    y_m4b = np.maximum(traces["800x20_dy1e-03_M4b_Beccantini__yspan_rho"], 1.0e-12)
    m_m4b = t_m4b > 0.0
    ax_b.semilogy(t_m4b[m_m4b], y_m4b[m_m4b], color=C_VERM, ls=":", lw=1.0, alpha=0.85)

    ax_b.axvline(55.0, color=C_DARK, ls=":", lw=0.85, alpha=0.65)
    ax_b.text(56.8, 2.2e-2, r"$t_f=55$" + "\n(330 cells)", fontsize=6.4, color=C_DARK, va="top")

    # Explicit delta_y level switch annotations
    ax_b.annotate(
        r"$\delta_y = 10^{-3}$ plateau ($800\times 20$)",
        xy=(88.0, 1.02e-3), xytext=(59.5, 4.5e-5),
        fontsize=6.4, color=C_BLUE, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.7),
    )
    ax_b.annotate(
        r"$\delta_y = 10^{-6}$ plateau ($400\times 20$)",
        xy=(42.0, 1.02e-6), xytext=(59.5, 5.8e-7),
        fontsize=6.4, color=C_TEAL, fontweight="bold", va="center",
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.7),
    )

    ax_b.set_xlim(0.0, 118.0)
    ax_b.set_ylim(2.2e-7, 1.4e4)
    ax_b.set_yticks([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1])
    ax_b.set_xlabel(r"Time $t$ ($x_s = 20 + 6t$)")
    ax_b.set_ylabel(r"Max transverse density span $\Delta_y\rho(t)$")
    set_panel_title(ax_b, "b", "Odd-even growth: $400\\times 20$ vs. $800\\times 20$")
    ax_b.grid(True, which="major")
    leg_b = ax_b.legend(
        loc="upper center", bbox_to_anchor=(0.50, 0.995),
        fontsize=5.65, ncol=2, columnspacing=0.75, labelspacing=0.22,
        handlelength=1.55, handletextpad=0.38, borderpad=0.30,
    )
    style_legend(leg_b)

    # Panel (c): Sharpness vs front flatness Pareto frontier (400x20, dy=1e-3)
    ax_c = fig.add_subplot(outer[1, 0])
    qaa_pts = [
        ("qaa0.5_qat0.396", r"$q_{aa}=0.5$"),
        ("qaa1_qat0.396", r"$1.0$"),
        ("qaa2_qat0.396", r"$2.0$"),
        ("D_u", r"$D_u\ (3.96)$"),
        ("A_u", r"$A_u\ (13.2)$"),
    ]
    ws_ours = [float(by_key[("400x20", 1e-3, k)]["shock_width_10_90_cells"]) for k, _ in qaa_pts]
    rms_ours = [float(by_key[("400x20", 1e-3, k)]["front_rms_cells"]) for k, _ in qaa_pts]
    ax_c.semilogy(ws_ours[:-1], rms_ours[:-1], "-o", color=C_BLUE, lw=1.6, ms=5.0, label=r"ES-Ac ($q_{at}=0.396$)")
    ax_c.semilogy([ws_ours[-1]], [rms_ours[-1]], "s", color=C_SKY, mec=C_DARK, mew=0.6, ms=5.6, label=r"$A_u\ (q_{aa}=13.2,\,0)$")

    ext_specs = [
        ("HLLE", "HLLE", C_GRAY, "D", (8.4, 1.4e-4)),
        ("HLLEMCC", "HLLEMCC", C_AMBER, "^", (8.4, 1.3e-2)),
        ("ES_Roe_M6", "Matrix ES-Roe\n(strictly ES)", C_PURP, "X", (14.5, 0.85)),
        ("Roe_HH", "Roe-HH", C_RED, "P", (31.0, 0.14)),
    ]
    for k, lbl, col, mk, (tx, ty) in ext_specs:
        r = by_key[("400x20", 1e-3, k)]
        w_val = float(r["shock_width_10_90_cells"])
        rms_val = float(r["front_rms_cells"])
        ax_c.semilogy([w_val], [rms_val], marker=mk, color=col, mec=C_DARK, mew=0.55, ms=6.6, ls="none")
        ax_c.annotate(
            lbl, xy=(w_val, rms_val), xytext=(tx, ty),
            fontsize=6.6, color=col, fontweight="bold", va="center",
            arrowprops=dict(arrowstyle="->", color=col, lw=0.72),
        )

    ax_c.annotate(
        r"$q_{aa}=0.5$" + "\n" + r"($W_s=3.67$)",
        xy=(ws_ours[0], rms_ours[0]), xytext=(2.70, 1.5e-3),
        fontsize=6.5, color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.7),
    )
    ax_c.annotate(
        r"$A_u$", xy=(ws_ours[-1], rms_ours[-1]), xytext=(8.4, 2.5e-5),
        fontsize=6.5, color=C_BLUE,
        arrowprops=dict(arrowstyle="->", color=C_SKY, lw=0.7),
    )
    ax_c.annotate(
        r"$D_u$ ($W_s=4.79$, $\mathrm{RMS}=1.8\times 10^{-6}$)",
        xy=(ws_ours[3], rms_ours[3]), xytext=(8.5, 1.7e-6),
        fontsize=6.5, color=C_BLUE, fontweight="bold", va="center",
        arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.75),
    )
    ax_c.set_xscale("log")
    ax_c.set_xticks([3, 4, 5, 6, 10, 20, 40, 60])
    ax_c.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_c.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_c.set_xlim(2.55, 74.0)
    ax_c.set_ylim(5.5e-7, 28.0)
    ax_c.set_xlabel(r"Mean 10–90% shock width $W_s$ (cells, log scale)")
    ax_c.set_ylabel("Shock-front position RMS (cells)")
    set_panel_title(ax_c, "c", r"Sharpness vs. front flatness ($400\times 20,\ \delta_y=10^{-3}$)")
    ax_c.grid(True, which="major")
    leg_c = ax_c.legend(loc="upper left", fontsize=6.6)
    style_legend(leg_c)

    # Panel (d): Monotonic cross-modal q_at damping & self-silencing (TAV-Pr naming)
    ax_d = fig.add_subplot(outer[1, 1])
    qaa_groups = [
        ("0.5", "qaa0.5_qat0", "qaa0.5_qat0.396", "qaa0.5_qat1.188"),
        ("1.0", "qaa1_qat0", "qaa1_qat0.396", "qaa1_qat1.188"),
        ("2.0", "qaa2_qat0", "qaa2_qat0.396", "qaa2_qat1.188"),
        ("3.96\n($B_u/D_u$)", "B_u", "D_u", "D_u_3x"),
    ]
    x_g = np.arange(len(qaa_groups))
    v_q0 = np.array([1e5 * float(by_key[("400x20", 1e-3, g[1])]["max_abs_v"]) for g in qaa_groups])
    v_q1 = np.array([1e5 * float(by_key[("400x20", 1e-3, g[2])]["max_abs_v"]) for g in qaa_groups])
    v_q3 = np.array([1e5 * float(by_key[("400x20", 1e-3, g[3])]["max_abs_v"]) for g in qaa_groups])

    ax_d.fill_between(x_g, v_q3, v_q0, color=C_LIGHT, alpha=0.65, zorder=1)
    ax_d.plot(x_g, v_q0, "--o", color=C_GRAY, mfc="white", mew=1.3, ms=5.5, lw=1.45, zorder=3, label=r"$q_{at}=0$")
    ax_d.plot(x_g, v_q1, "-s", color=C_SLATE, mfc=C_SLATE, ms=5.2, lw=1.55, zorder=4, label=r"$q_{at}=0.396$")
    ax_d.plot(x_g, v_q3, "-o", color=C_NAVY, mfc=C_NAVY, ms=5.5, lw=1.75, zorder=5, label=r"$q_{at}=1.188$ (3×)")

    for i in range(len(qaa_groups)):
        pct = 100.0 * (v_q3[i] - v_q0[i]) / v_q0[i]
        ax_d.annotate(
            "", xy=(x_g[i] + 0.14, v_q3[i] + 0.03), xytext=(x_g[i] + 0.14, v_q0[i] - 0.03),
            arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.18", color=C_VERM, lw=1.05),
            zorder=4,
        )
        ax_d.text(
            x_g[i], v_q3[i] - 0.14, f"{pct:.1f}%",
            ha="center", va="top", fontsize=6.5, color=C_VERM, fontweight="bold",
        )

    ax_d.set_xticks(x_g)
    ax_d.set_xticklabels([g[0] for g in qaa_groups], fontsize=7.4)
    ax_d.set_xlabel(r"Normal acoustic coefficient $q_{aa}$")
    ax_d.set_ylabel(r"Peak transverse velocity $\max|v|\times 10^{5}$")
    ax_d.set_xlim(-0.38, 3.48)
    ax_d.set_ylim(3.05, 6.55)
    set_panel_title(ax_d, "d", r"Cross-modal $q_{at}$ damping & self-silencing ($\delta_y=10^{-3}$)")
    ax_d.grid(True, axis="y", zorder=0)
    leg_d = ax_d.legend(frameon=False, loc="upper right", fontsize=6.6)
    style_legend(leg_d)

    e_at_1e6 = float(by_key[("400x20", 1e-6, "D_u")]["E_at"])
    e_at_1e3 = float(by_key[("400x20", 1e-3, "D_u")]["E_at"])
    ratio = e_at_1e3 / e_at_1e6
    lam_du = 100.0 * float(by_key[("400x20", 1e-3, "D_u")]["front_localization_Lambda_s"])
    lam_tav = 100.0 * float(by_key[("400x20", 1e-3, "M4b_Beccantini")]["front_localization_Lambda_s"])
    ax_d.text(
        0.025, 0.96,
        f"$D_u$ exact $O(\\delta_y^2)$ scaling:\n"
        f"$E_{{at}}(10^{{-3}})/E_{{at}}(10^{{-6}}) = {ratio/1e6:.4f}\\times 10^6$\n"
        f"$\\Lambda_s(D_u) = {lam_du:.3f}\\%$ vs. TAV-Pr ${lam_tav:.3f}\\%$",
        transform=ax_d.transAxes, va="top", ha="left", fontsize=6.3, color="#2B3440",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F4F8FC", edgecolor=C_SLATE, lw=0.65),
    )

    save_pub_figure(fig, FIG_DIR, "fig7_v5_quirk1994_odd_even")


def main() -> None:
    setup_jcp_style(base_size=8.4)
    build_fig1_architecture()
    plot_fig5_linear_nonnormal()
    plot_fig6_nonlinear_ablation_and_scaling()
    plot_fig7_quirk()


if __name__ == "__main__":
    main()
