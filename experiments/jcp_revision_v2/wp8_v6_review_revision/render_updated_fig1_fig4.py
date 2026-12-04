"""Render updated Fig. 1 (from SVG) and Fig. 4 (minabs labels, unified JCP master style).

Also exports the master JCP serif rcParams and muted Steel-Blue / Terracotta / Cool-Gray
palette matched directly to Figs. 2-9 in Paper/jcp_v2/figures_v6_jcp_style/.
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import fitz
import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

FIG_V6_DIR = ROOT / "Paper" / "jcp_v2" / "figures_v6_jcp_style"
WP4_DATA = ROOT / "experiments" / "jcp_revision_v2" / "wp4_muscl_es_boundary" / "outputs"

# ---------------------------------------------------------------------------
# Unified JCP Master Palette (extracted from Figs. 2, 3, 5, 6, 7, 8, 9)
# Muted Steel-Blue + Terracotta + Cool-Gray; no saturated Okabe-Ito neons.
# ---------------------------------------------------------------------------
JCP_NAVY = "#1D3E5E"       # Strongest cool accent: D_u(3x), deepest bar tier
JCP_STEEL = "#3B6998"      # Primary proposed ES-Ac / D_u, moving regime
JCP_ICE = "#8FB1CC"        # Soft steel tint: secondary cool bar / tuned moving / Last p50
JCP_TERRA = "#C85A32"      # Warm contrast: TAV-Pr, stationary regime, First p50, E_HF
JCP_BRICK = "#A63228"      # Sparingly reserved for severe failure / non-ES / breakup
JCP_APRICOT = "#E29E82"    # Light warm tint: tuned stationary / secondary warm
JCP_INK = "#1E1E1E"        # Primary spines, bar edges, B_u, dashed reference lines
JCP_SLATE = "#5C6670"      # Secondary curves, vertical dotted dividers, TAV-Ac
JCP_GRAY = "#ADB6BF"       # Neutral external baseline bars
JCP_PALE_GRAY = "#DCE2E8"  # Light neutral same-base mechanical proxy bars
JCP_BAND = "#EEF1F4"       # Ultra-faint neutral cool-gray physical band
JCP_GRID = "#D4D9DF"       # Subtle dotted grid
JCP_LEG_EDGE = "#B8C0C8"   # Sharp-cornered legend border


def setup_v6_serif_style(base_size: float = 8.6) -> None:
    """Apply classic JCP closed-box serif style matching Figs. 2-9."""
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base_size,
        "axes.titlesize": base_size + 0.3,
        "axes.labelsize": base_size,
        "xtick.labelsize": base_size - 1.1,
        "ytick.labelsize": base_size - 1.1,
        "legend.fontsize": base_size - 2.0,
        "axes.linewidth": 0.72,
        "axes.edgecolor": JCP_INK,
        "axes.labelcolor": JCP_INK,
        "xtick.color": JCP_INK,
        "ytick.color": JCP_INK,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.width": 0.65,
        "ytick.major.width": 0.65,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "xtick.major.size": 3.2,
        "ytick.major.size": 3.2,
        "xtick.minor.size": 1.8,
        "ytick.minor.size": 1.8,
        "lines.linewidth": 1.45,
        "lines.markersize": 4.4,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "grid.color": JCP_GRID,
        "grid.linestyle": ":",
        "grid.linewidth": 0.52,
        "grid.alpha": 0.85,
        "legend.frameon": True,
        "legend.fancybox": False,
        "legend.facecolor": "white",
        "legend.framealpha": 0.96,
        "legend.edgecolor": JCP_LEG_EDGE,
        "hatch.linewidth": 0.55,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def set_jcp_panel_title(
    ax: plt.Axes,
    panel_letter: str,
    title: str,
    *,
    pad: float = 5.0,
    fontsize: float | None = None,
) -> None:
    """Left-aligned bold panel label '(a)' followed by plain serif title."""
    kw: dict[str, Any] = {"loc": "left", "pad": pad, "color": JCP_INK}
    if fontsize is not None:
        kw["fontsize"] = fontsize
    ax.set_title(rf"$\mathbf{{({panel_letter})}}$  {title}", **kw)


def style_jcp_legend(leg: mpl.legend.Legend | None, lw: float = 0.55) -> None:
    """Ensure crisp sharp-cornered white legend box matching Figs. 2-9."""
    if leg is not None and leg.get_frame() is not None:
        fr = leg.get_frame()
        fr.set_linewidth(lw)
        fr.set_edgecolor(JCP_LEG_EDGE)
        fr.set_facecolor("white")
        fr.set_alpha(0.96)


def configure_bar_axes(ax: plt.Axes, *, has_twinx: bool = False) -> None:
    """Closed 4-sided box for categorical bar charts; disable x-axis ticks."""
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(JCP_INK)
        sp.set_linewidth(0.72)
    ax.tick_params(axis="x", which="both", top=False, bottom=False, pad=3.5)
    ax.tick_params(axis="y", which="both", direction="in", left=True, right=not has_twinx)


def configure_twinx(ax2: plt.Axes, *, color: str = JCP_INK) -> None:
    """Ensure twinx keeps a crisp closed right spine and inward ticks."""
    ax2.spines["top"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)
    ax2.spines["left"].set_visible(False)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(color)
    ax2.spines["right"].set_linewidth(0.72)
    ax2.tick_params(axis="y", which="both", direction="in", colors=color, right=True, left=False)
    ax2.yaxis.label.set_color(color)


def render_fig1_from_svg() -> None:
    svg_path = FIG_V6_DIR / "fig1_v6_jcp_preview.svg"
    pdf_out = FIG_V6_DIR / "fig1_v6_jcp_preview.pdf"
    png_out = FIG_V6_DIR / "fig1_v6_jcp_preview.png"

    chrome = Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
    if not chrome.exists():
        chrome = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")

    svg_text = svg_path.read_text(encoding="utf-8")
    with tempfile.TemporaryDirectory() as td:
        html_path = Path(td) / "fig1.html"
        raw_pdf = Path(td) / "fig1_raw.pdf"
        html_path.write_text(
            f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><style>
@page {{ size: 1024px 442px; margin: 0; }}
html, body {{ margin: 0; padding: 0; width: 1024px; height: 442px; overflow: hidden; background: #fff; }}
svg {{ display: block; width: 1024px; height: 442px; }}
</style></head><body>{svg_text}</body></html>""",
            encoding="utf-8",
        )
        cmd = [
            str(chrome),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={raw_pdf}",
            html_path.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        if not raw_pdf.exists():
            raise RuntimeError(f"Chrome PDF export failed: {res.stderr}")
        with fitz.open(raw_pdf) as doc, fitz.open() as out_doc:
            out_doc.insert_pdf(doc, from_page=0, to_page=0)
            out_doc.save(pdf_out)
            pg = out_doc[0]
            pix = pg.get_pixmap(dpi=600, alpha=False)
            pix.save(png_out)
            print(f"[Fig1] Exported {pdf_out.name} ({pg.rect.width/72:.2f}x{pg.rect.height/72:.2f} in) & {png_out.name} ({pix.width}x{pix.height}px)")


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _draw_break_marks(ax_top: plt.Axes, ax_bot: plt.Axes, d: float = 0.013) -> None:
    """Draw matching broken-axis diagonal marks on BOTH left and right spines."""
    kw_top = dict(transform=ax_top.transAxes, color=JCP_INK, clip_on=False, lw=0.78)
    ax_top.plot((-d, +d), (-d * 1.35, +d * 1.35), **kw_top)
    ax_top.plot((1 - d, 1 + d), (-d * 1.35, +d * 1.35), **kw_top)
    kw_bot = dict(transform=ax_bot.transAxes, color=JCP_INK, clip_on=False, lw=0.78)
    ax_bot.plot((-d, +d), (1 - d * 1.35, 1 + d * 1.35), **kw_bot)
    ax_bot.plot((1 - d, 1 + d), (1 - d * 1.35, 1 + d * 1.35), **kw_bot)


def render_fig4_minabs() -> None:
    setup_v6_serif_style(base_size=8.6)
    c8 = {(r["scheme"], r["config"]): r for r in _load_csv(WP4_DATA / "partB_case8_three_way.csv")}
    traces = json.loads((WP4_DATA / "partB_muscl_defect_traces.json").read_text(encoding="utf-8"))
    vrows = _load_csv(WP4_DATA / "partC_vortex_convergence_T10.csv")
    v256 = {r["scheme"]: r for r in _load_csv(WP4_DATA / "partC2_vortex256_closure_audit.csv")}
    bd = _load_csv(WP4_DATA / "partC_vortex_BD_field_diff.csv")

    def _series(sch: str, cfg: str, col: str) -> tuple[np.ndarray, np.ndarray]:
        sub = [r for r in vrows if r["scheme"] == sch and r["config"] == cfg]
        sub.sort(key=lambda r: int(r["n"]))
        return np.array([int(r["n"]) for r in sub]), np.array([float(r[col]) for r in sub])

    fig = plt.figure(figsize=(8.8, 6.4))
    outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.29)

    # Consistent semantic scheme styles across ALL four panels
    styles_4 = [
        ("first_order", "1st-Order ES", JCP_SLATE, "-^", 1.00, True, 4.5),
        ("tecno2_minmod", "TeCNO-2 (minmod)", JCP_STEEL, "-o", 0.965, True, 4.8),
        ("tecno2_eno2", "TeCNO-2 (minabs)", JCP_NAVY, "--s", 1.038, False, 5.0),
        ("muscl_mc", "Primitive MUSCL-MC", JCP_BRICK, "-.D", 1.00, True, 4.4),
    ]

    # -------------------------------------------------------------------------
    # Panel (a): MCS-6 semi-discrete closure vs. MUSCL-MC defect (broken y)
    # -------------------------------------------------------------------------
    gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 0], height_ratios=[1.15, 1.0], hspace=0.09)
    ax_a_top = fig.add_subplot(gs_a[0])
    ax_a_bot = fig.add_subplot(gs_a[1], sharex=ax_a_top)

    tr_d = traces["muscl_mc_D_u"]
    t_trace = np.linspace(0.0, 0.08, len(tr_d))
    rel_def = np.array([s["relative_defect_vs_D_rec"] for s in tr_d])
    r_ec_rat = np.array([abs(s["R_EC"]) / max(s["D_rec"], 1e-30) for s in tr_d])
    r_diss_rat = np.array([abs(s["R_diss"]) / max(s["D_rec"], 1e-30) for s in tr_d])
    id_res = np.array([max(s["identity_check_rel"], 2.0e-17) for s in tr_d])

    ax_a_top.semilogy(t_trace, rel_def, "-", color=JCP_BRICK, lw=1.55, label=r"MUSCL-MC $|\Delta_{\mathrm{rec}}|/D_{\mathrm{rec}}$")
    ax_a_top.semilogy(t_trace, r_diss_rat, "--", color=JCP_TERRA, lw=1.20, label=r"MUSCL-MC $|R_{\mathrm{diss}}|/D_{\mathrm{rec}}$")
    ax_a_top.semilogy(t_trace, r_ec_rat, ":", color=JCP_SLATE, lw=1.30, label=r"MUSCL-MC $|R_{\mathrm{EC}}|/D_{\mathrm{rec}}$")
    ax_a_top.set_ylim(3.0e-2, 28.0)
    ax_a_top.set_yticks([1e-1, 1e0, 1e1])
    ax_a_top.spines["bottom"].set_visible(False)
    ax_a_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False, top=True)
    ax_a_top.grid(True, which="major")
    style_jcp_legend(ax_a_top.legend(loc="upper right", fontsize=6.2, handlelength=1.8))
    set_jcp_panel_title(ax_a_top, "a", r"MCS-6 closure vs. MUSCL-MC defect (broken $y$-axis)")

    cl_minmod = float(c8[("tecno2_minmod", "D_u")]["max_closure_rel"])
    cl_minabs = float(c8[("tecno2_eno2", "D_u")]["max_closure_rel"])
    ax_a_bot.axhline(cl_minmod, color=JCP_STEEL, ls="-", lw=1.50, label=r"TeCNO-2 (minmod) $\max\,\epsilon_{\mathrm{SD}}$")
    ax_a_bot.axhline(cl_minabs, color=JCP_NAVY, ls="--", lw=1.40, label=r"TeCNO-2 (minabs) $\max\,\epsilon_{\mathrm{SD}}$")
    ax_a_bot.semilogy(t_trace, id_res, ":", color=JCP_INK, lw=1.10, label=r"MUSCL-MC identity residual")
    ax_a_bot.set_yscale("log")
    ax_a_bot.set_ylim(1.2e-17, 1.2e-12)
    ax_a_bot.set_yticks([1e-16, 1e-15, 1e-14, 1e-13])
    ax_a_bot.spines["top"].set_visible(False)
    ax_a_bot.tick_params(axis="x", which="both", top=False, bottom=True)
    ax_a_bot.set_xlim(0.0, 0.08)
    ax_a_bot.set_xlabel(r"Time $t$ (MCS-6)")
    ax_a_bot.grid(True, which="major")
    style_jcp_legend(ax_a_bot.legend(loc="upper right", fontsize=6.0, handlelength=1.7))
    _draw_break_marks(ax_a_top, ax_a_bot)
    ax_a_top.text(-0.20, -0.05, r"Relative entropy error / defect", transform=ax_a_top.transAxes,
                  rotation=90, va="center", ha="center", fontsize=8.6, color=JCP_INK)

    # -------------------------------------------------------------------------
    # Panel (b): Smooth-vortex L1(rho) convergence (t_f=10)
    # -------------------------------------------------------------------------
    ax_b = fig.add_subplot(outer[0, 1])
    for sch, lbl, col, sty, xmul, filled, ms in styles_4:
        ns, err_d = _series(sch, "D_u", "L1_density")
        slope = np.log(err_d[-2] / err_d[-1]) / np.log(2.0)
        ax_b.loglog(
            ns * xmul, err_d, sty, color=col,
            mfc=col if filled else "white", mew=1.20, ms=ms, lw=1.45,
            label=f"{lbl} ($p={slope:.2f}$)",
        )
    n_ref = np.array([32.0, 128.0])
    ax_b.loglog(n_ref, 0.044 * (n_ref / 32.0) ** (-1.0), ":", color=JCP_INK, lw=0.90, label=r"$O(h)$ / $O(h^2)$ slope")
    ax_b.loglog(n_ref, 0.0028 * (n_ref / 32.0) ** (-2.0), ":", color=JCP_INK, lw=0.90)
    ax_b.text(88.0, 0.022, r"$O(h)$", fontsize=6.6, color=JCP_INK, ha="center")
    ax_b.text(104.0, 0.000145, r"$O(h^2)$", fontsize=6.6, color=JCP_INK, ha="center")
    ax_b.set_xlim(27.0, 152.0)
    ax_b.set_ylim(2.2e-5, 0.080)
    ax_b.set_xticks([32, 64, 128])
    ax_b.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_b.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_b.set_xlabel(r"Grid size $N$ ($N\times N,\ t_f=10$)")
    ax_b.set_ylabel(r"$L_1$ density error")
    set_jcp_panel_title(ax_b, "b", r"Smooth-vortex $L_1(\rho)$ convergence ($t_f=10$)")
    ax_b.grid(True, which="major")
    style_jcp_legend(ax_b.legend(loc="lower left", fontsize=6.2))

    # -------------------------------------------------------------------------
    # Panel (c): Semi-discrete closure vs. MUSCL-MC defect across grids
    # -------------------------------------------------------------------------
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[1, 0], height_ratios=[1.05, 1.05], hspace=0.09)
    ax_c_top = fig.add_subplot(gs_c[0])
    ax_c_bot = fig.add_subplot(gs_c[1], sharex=ax_c_top)

    ns_all = np.array([32.0, 64.0, 128.0, 256.0])
    _, m_def = _series("muscl_mc", "D_u", "muscl_mean_rel_defect")
    m_def_all = np.append(m_def, float(v256["muscl_mc"]["muscl_mean_rel_defect"]))

    for ax_sub in (ax_c_top, ax_c_bot):
        ax_sub.axvline(181.0, color=JCP_SLATE, ls=":", lw=0.85, zorder=0)
        ax_sub.axvspan(181.0, 320.0, color=JCP_BAND, alpha=0.65, zorder=0)

    ax_c_top.semilogy(ns_all, m_def_all, "-.D", color=JCP_BRICK, lw=1.55, ms=4.8,
                      label=r"MUSCL-MC $|\Delta_{\mathrm{rec}}|/D_{\mathrm{rec}}$")
    ax_c_top.annotate(
        r"$1142\%$ rel. defect" + "\n(58.1k neg. faces/step)",
        xy=(256.0, m_def_all[-1]), xytext=(82.0, 4.8),
        fontsize=6.3, color=JCP_BRICK,
        arrowprops=dict(arrowstyle="->", color=JCP_BRICK, lw=0.78),
    )
    ax_c_top.set_ylim(0.12, 32.0)
    ax_c_top.set_yticks([1e0, 1e1])
    ax_c_top.spines["bottom"].set_visible(False)
    ax_c_top.tick_params(axis="x", which="both", bottom=False, labelbottom=False, top=True)
    ax_c_top.grid(True, which="major")
    style_jcp_legend(ax_c_top.legend(loc="lower left", fontsize=6.2))
    set_jcp_panel_title(ax_c_top, "c", r"Closure vs. defect ($256^2$ at $t_f=0.25$)")

    for sch, lbl, col, sty, xmul, filled, ms in [
        ("first_order", r"1st-Order ES ($\max\,\epsilon_{\mathrm{SD}}$)", JCP_SLATE, "-^", 0.94, True, 4.5),
        ("tecno2_minmod", r"TeCNO-2 (minmod) ($\max\,\epsilon_{\mathrm{SD}}$)", JCP_STEEL, "-o", 1.00, True, 4.8),
        ("tecno2_eno2", r"TeCNO-2 (minabs) ($\max\,\epsilon_{\mathrm{SD}}$)", JCP_NAVY, "--s", 1.065, False, 5.0),
    ]:
        _, cl = _series(sch, "D_u", "max_closure_rel")
        vals = np.append(cl, float(v256[sch]["max_closure_rel"]))
        ax_c_bot.semilogy(
            ns_all * xmul, vals, sty, color=col,
            mfc=col if filled else "white", mew=1.20, ms=ms, lw=1.40, label=lbl,
        )

    ax_c_bot.set_xscale("log", base=2)
    ax_c_bot.set_xlim(25.0, 315.0)
    ax_c_bot.set_xticks([32, 64, 128, 256])
    ax_c_bot.set_xticklabels(["32", "64", "128", "256\n($t_f=0.25$)"])
    ax_c_bot.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_c_bot.set_ylim(1.2e-15, 5.0e-12)
    ax_c_bot.set_yticks([1e-14, 1e-13, 1e-12])
    ax_c_bot.spines["top"].set_visible(False)
    ax_c_bot.tick_params(axis="x", which="both", top=False, bottom=True)
    ax_c_bot.set_xlabel(r"Grid size $N$ ($N\times N$)")
    ax_c_bot.grid(True, which="major")
    style_jcp_legend(ax_c_bot.legend(loc="upper left", fontsize=5.9, ncol=1))
    _draw_break_marks(ax_c_top, ax_c_bot)
    ax_c_top.text(-0.20, -0.05, r"Semi-discrete error / defect", transform=ax_c_top.transAxes,
                  rotation=90, va="center", ha="center", fontsize=8.6, color=JCP_INK)

    # -------------------------------------------------------------------------
    # Panel (d): Asymptotic smooth-flow E_at decay (t_f=10)
    # -------------------------------------------------------------------------
    ax_d = fig.add_subplot(outer[1, 1])
    for sch, lbl, col, sty, xmul, filled, ms in styles_4:
        sub = [r for r in bd if r["scheme"] == sch]
        sub.sort(key=lambda r: int(r["n"]))
        ns_b = np.array([int(r["n"]) for r in sub], dtype=float)
        eat_v = np.array([float(r["E_at_D_u"]) for r in sub])
        p_eat = np.log(eat_v[-2] / eat_v[-1]) / np.log(2.0)
        ax_d.loglog(
            ns_b * xmul, eat_v, sty, color=col,
            mfc=col if filled else "white", mew=1.20, ms=ms, lw=1.45,
            label=f"{lbl} ($h^{{{p_eat:.1f}}}$)",
        )
    ax_d.annotate(
        r"MUSCL-MC $128^2$: $E_{at}=3.2\times 10^{-9}$" + "\n"
        r"yet $\|\rho_D-\rho_B\|_\infty=1.57\times 10^{-3}$" + "\n"
        r"(non-ES limiter-switch $k\geq 32$ growth)",
        xy=(128.0, 3.224e-9), xytext=(150.0, 3.6e-6),
        fontsize=6.1, color=JCP_BRICK, ha="right", va="center",
        arrowprops=dict(arrowstyle="->", color=JCP_BRICK, lw=0.78, connectionstyle="arc3,rad=0.10"),
    )
    ax_d.set_xlim(27.0, 156.0)
    ax_d.set_xticks([32, 64, 128])
    ax_d.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_d.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_d.set_ylim(1.0e-9, 1.8e-2)
    ax_d.set_xlabel(r"Grid size $N$ ($N\times N,\ t_f=10$)")
    ax_d.set_ylabel(r"Smooth-flow tangential entropy $E_{at}(D_u)$")
    set_jcp_panel_title(ax_d, "d", r"Asymptotic smooth-flow $E_{at}$ decay ($t_f=10$)")
    ax_d.grid(True, which="major")
    style_jcp_legend(ax_d.legend(loc="lower left", fontsize=6.1))

    png_out = FIG_V6_DIR / "fig4_v6_jcp_preview.png"
    pdf_out = FIG_V6_DIR / "fig4_v6_jcp_preview.pdf"
    fig.savefig(png_out, dpi=600)
    fig.savefig(pdf_out)
    plt.close(fig)
    print(f"[Fig4] Exported {png_out.name} (600 dpi) & {pdf_out.name}")


if __name__ == "__main__":
    render_fig1_from_svg()
    render_fig4_minabs()
