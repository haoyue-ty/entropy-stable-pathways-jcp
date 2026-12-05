"""WP7-2: Quantitative nonlinear interaction-effect analysis for Case-8 directional face ablation.

Uses the existing 7-run Case-8 directional ablation outputs (121 time samples each):
  experiments/jcp_revision_v2/wp5_fourier_dynamics/outputs/directional_ablation/

Defines the directional nonlinear interaction effect:
    I_Q = Delta_Q(both) - Delta_Q(x-only) - Delta_Q(y-only)
both in relative percentage points (normalized by Bu baseline) and absolute physical units,
for both 1x (q_at = 0.396) and 3x (q_at = 1.188) pathway coefficients across:
    E_{k=4}, E_{k=8}, E_HF, front_rms, shock_width, v_HF, and E_at (budget coupling).

Also computes full time-series evolution I_Q(t) over t in [0, 0.08] and generates
a publication-grade 600 DPI figure (Paper/jcp_v2/figures/fig_wp5e_directional_interaction.{png,pdf}).
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
ABL_DIR = ROOT / "experiments" / "jcp_revision_v2" / "wp5_fourier_dynamics" / "outputs" / "directional_ablation"
OUT_DIR = Path(__file__).resolve().parent / "outputs"
FIG_DIR = ROOT / "Paper" / "jcp_v2" / "figures"

# Okabe-Ito colorblind-safe palette
C_DARK = "#222222"
C_BLUE = "#0072B2"
C_VERM = "#D55E00"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_PURP = "#CC79A7"
C_SKY = "#56B4E9"
C_GRAY = "#777777"


def load_summary() -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    with (ABL_DIR / "directional_ablation_summary.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[row["case"]] = {k: float(v) for k, v in row.items() if k != "case"}
    return out


def load_timeseries() -> dict[str, dict[str, np.ndarray]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    with (ABL_DIR / "directional_ablation_timeseries.csv").open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            grouped[row["case"]].append(row)
    out: dict[str, dict[str, np.ndarray]] = {}
    for case, rows in grouped.items():
        cols = [k for k in rows[0].keys() if k != "case"]
        out[case] = {c: np.array([float(r[c]) for r in rows]) for c in cols}
    return out


def compute_interactions() -> tuple[list[dict[str, object]], dict[str, dict[str, np.ndarray]], dict[str, object]]:
    sm = load_summary()
    ts = load_timeseries()
    bu = sm["Bu"]

    metrics = [
        ("E_k4", "Seeded k=4 energy"),
        ("E_k8", "Harmonic k=8 energy"),
        ("E_HF", "Total high-k energy E_HF"),
        ("front_rms", "Shock-front RMS"),
        ("shock_width", "Shock width W_s"),
        ("v_HF", "Transverse velocity v_HF"),
    ]
    regimes = [
        ("1x", 0.396, "Du_xonly", "Du_yonly", "Du_both"),
        ("3x", 1.188, "Du3x_xonly", "Du3x_yonly", "Du3x_both"),
    ]

    rows: list[dict[str, object]] = []
    for tag, qat, cx, cy, cb in regimes:
        for key, desc in metrics:
            q0 = bu[key]
            dx_abs = sm[cx][key] - q0
            dy_abs = sm[cy][key] - q0
            db_abs = sm[cb][key] - q0
            lin_abs = dx_abs + dy_abs
            inter_abs = db_abs - lin_abs

            dx_pct = 100.0 * dx_abs / q0
            dy_pct = 100.0 * dy_abs / q0
            db_pct = 100.0 * db_abs / q0
            lin_pct = dx_pct + dy_pct
            inter_pp = db_pct - lin_pct
            inter_share_of_both_pct = 100.0 * inter_abs / db_abs if abs(db_abs) > 1e-30 else 0.0

            rows.append({
                "regime": tag,
                "q_at": qat,
                "metric": key,
                "description": desc,
                "Bu_val": q0,
                "xonly_val": sm[cx][key],
                "yonly_val": sm[cy][key],
                "both_val": sm[cb][key],
                "d_xonly_abs": dx_abs,
                "d_yonly_abs": dy_abs,
                "d_both_abs": db_abs,
                "I_abs": inter_abs,
                "d_xonly_pct": dx_pct,
                "d_yonly_pct": dy_pct,
                "linear_sum_pct": lin_pct,
                "d_both_pct": db_pct,
                "I_pp": inter_pp,
                "I_over_dboth_pct": inter_share_of_both_pct,
            })

    # Entropy-budget directional coupling (how x-face and y-face budgets cross-modulate)
    budget_coupling = {}
    for tag, qat, cx, cy, cb in regimes:
        ex_only = sm[cx]["E_at_x"]
        ey_only = sm[cy]["E_at_y"]
        ex_both = sm[cb]["E_at_x"]
        ey_both = sm[cb]["E_at_y"]
        etot_both = sm[cb]["E_at"]
        i_eat = etot_both - ex_only - ey_only
        budget_coupling[tag] = {
            "q_at": qat,
            "E_at_x_only": ex_only,
            "E_at_x_in_both": ex_both,
            "delta_E_at_x_pct": 100.0 * (ex_both - ex_only) / ex_only,
            "E_at_y_only": ey_only,
            "E_at_y_in_both": ey_both,
            "delta_E_at_y_pct": 100.0 * (ey_both - ey_only) / ey_only,
            "E_at_both": etot_both,
            "E_at_sum_independent": ex_only + ey_only,
            "I_E_at_abs": i_eat,
            "I_E_at_rel_pct": 100.0 * i_eat / (ex_only + ey_only),
        }

    # Time-series interaction trajectories
    t = ts["Bu"]["time"]
    ts_inter: dict[str, dict[str, np.ndarray]] = {"time": {"t": t}}
    ts_stats: dict[str, object] = {}

    for tag, qat, cx, cy, cb in regimes:
        ts_inter[tag] = {}
        ts_stats[tag] = {}
        for key in ("E_k4", "E_k8", "E_HF", "front_rms", "E_at", "E_at_x", "E_at_y"):
            q0_t = ts["Bu"][key]
            dx_t = ts[cx][key] - q0_t
            dy_t = ts[cy][key] - q0_t
            db_t = ts[cb][key] - q0_t
            i_abs_t = db_t - dx_t - dy_t
            ts_inter[tag][f"{key}_I_abs"] = i_abs_t
            ts_inter[tag][f"{key}_dx_abs"] = dx_t
            ts_inter[tag][f"{key}_dy_abs"] = dy_t
            ts_inter[tag][f"{key}_db_abs"] = db_t
            if key in ("E_k4", "E_k8", "E_HF", "front_rms"):
                # Normalized by instantaneous Bu(t) where Bu(t) > 1% of terminal Bu(T) to avoid 0/0 at t=0
                thresh = 0.01 * float(q0_t[-1])
                valid = q0_t > max(thresh, 1e-18)
                i_pp_inst = np.full_like(t, np.nan)
                i_pp_inst[valid] = 100.0 * i_abs_t[valid] / q0_t[valid]
                # Also normalized by terminal Bu(T) (smooth over entire [0, 0.08], equals I_pp at t=T)
                i_pp_term = 100.0 * i_abs_t / float(q0_t[-1])
                ts_inter[tag][f"{key}_I_pp_inst"] = i_pp_inst
                ts_inter[tag][f"{key}_I_pp_term"] = i_pp_term

                idx_peak_abs = int(np.argmax(np.abs(i_abs_t)))
                ts_stats[tag][key] = {
                    "terminal_I_pp": float(i_pp_term[-1]),
                    "terminal_I_abs": float(i_abs_t[-1]),
                    "peak_abs_I_time": float(t[idx_peak_abs]),
                    "peak_abs_I_val": float(i_abs_t[idx_peak_abs]),
                    "peak_abs_I_pp_term": float(i_pp_term[idx_peak_abs]),
                    "I_pp_term_at_t002": float(i_pp_term[np.argmin(np.abs(t - 0.02))]),
                    "I_pp_term_at_t004": float(i_pp_term[np.argmin(np.abs(t - 0.04))]),
                    "I_pp_term_at_t006": float(i_pp_term[np.argmin(np.abs(t - 0.06))]),
                    "I_pp_term_at_t008": float(i_pp_term[-1]),
                }
        # Directional entropy-budget cross-modulation time series
        ts_inter[tag]["dE_at_x_in_both"] = ts[cb]["E_at_x"] - ts[cx]["E_at_x"]
        ts_inter[tag]["dE_at_y_in_both"] = ts[cb]["E_at_y"] - ts[cy]["E_at_y"]

    return rows, ts_inter, {"budget_coupling": budget_coupling, "timeseries_stats": ts_stats}


def plot_interaction_figure(
    rows: list[dict[str, object]],
    ts_inter: dict[str, dict[str, np.ndarray]],
    extra: dict[str, object],
) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial"],
        "font.size": 8.6,
        "axes.titlesize": 9.1,
        "axes.labelsize": 8.6,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 7.1,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.06,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    row_map = {(r["regime"], r["metric"]): r for r in rows}
    t = ts_inter["time"]["t"]

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.3), constrained_layout=True)

    # Panel (a): Decomposition into x-only, y-only, linear sum vs actual both, and nonlinear interaction I (pp)
    ax = axes[0, 0]
    m_keys = ["E_k4", "E_k8", "E_HF", "front_rms"]
    m_lbls = [r"$E_{\ell=4}$", r"$E_{\ell=8}$", r"$E_{\mathrm{HF}}$", "Front\nRMS"]
    x = np.arange(len(m_keys))
    w = 0.34
    i_1x = [float(row_map[("1x", m)]["I_pp"]) for m in m_keys]
    i_3x = [float(row_map[("3x", m)]["I_pp"]) for m in m_keys]
    b1 = ax.bar(x - w / 2, i_1x, width=w, color=C_BLUE, edgecolor=C_DARK, lw=0.6, label=r"$1\times$ coeff. ($q_{at}=0.396$)")
    b2 = ax.bar(x + w / 2, i_3x, width=w, color=C_VERM, edgecolor=C_DARK, lw=0.6, label=r"$3\times$ coeff. ($q_{at}=1.188$)")
    ax.axhline(0.0, color=C_DARK, lw=0.9)
    for bar, col in [(r, C_BLUE) for r in b1] + [(r, C_VERM) for r in b2]:
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        dy = 0.8 if h >= 0 else -1.0
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + dy,
            f"{h:+.2f}",
            ha="center",
            va=va,
            fontsize=6.7,
            fontweight="bold",
            color=col,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=8.0)
    ax.set_ylim(-23.0, 36.0)
    ax.set_ylabel("Nonlinear interaction $I$ (pp vs. $B_u$)")
    ax.set_title(r"$\mathbf{(a)}$  Terminal interaction $I = \Delta_{\mathrm{both}} - \Delta_x - \Delta_y$", loc="left", pad=6)
    ax.grid(True, axis="y", alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="upper right", fontsize=7.1)

    # Panel (b): Independent sum vs actual both for E_k4 and E_HF (highlighting non-superposition!)
    ax = axes[0, 1]
    groups = [
        ("1x", "E_HF", r"$E_{\mathrm{HF}}$" + "\n(1×)"),
        ("3x", "E_HF", r"$E_{\mathrm{HF}}$" + "\n(3×)"),
        ("1x", "E_k4", r"$E_{\ell=4}$" + "\n(1×)"),
        ("3x", "E_k4", r"$E_{\ell=4}$" + "\n(3×)"),
    ]
    xg = np.arange(len(groups))
    wb = 0.20
    dx_v = [float(row_map[(rg, mk)]["d_xonly_pct"]) for rg, mk, _ in groups]
    dy_v = [float(row_map[(rg, mk)]["d_yonly_pct"]) for rg, mk, _ in groups]
    ls_v = [float(row_map[(rg, mk)]["linear_sum_pct"]) for rg, mk, _ in groups]
    db_v = [float(row_map[(rg, mk)]["d_both_pct"]) for rg, mk, _ in groups]

    ax.bar(xg - 1.5 * wb, dx_v, width=wb, color=C_AMBER, edgecolor=C_DARK, lw=0.45, label=r"$\Delta_{x\text{-only}}$")
    ax.bar(xg - 0.5 * wb, dy_v, width=wb, color=C_TEAL, edgecolor=C_DARK, lw=0.45, label=r"$\Delta_{y\text{-only}}$")
    ax.bar(xg + 0.5 * wb, ls_v, width=wb, color=C_GRAY, edgecolor=C_DARK, lw=0.45, hatch="//", alpha=0.75, label=r"Linear sum $\Delta_x+\Delta_y$")
    ax.bar(xg + 1.5 * wb, db_v, width=wb, color=C_BLUE, edgecolor=C_DARK, lw=0.5, label=r"Actual $\Delta_{\mathrm{both}}$")
    ax.axhline(0.0, color=C_DARK, lw=0.9)
    ax.axvline(1.5, color="#999999", ls="--", lw=0.8)
    # Annotate sign-reversing coupling on 3x E_k4
    ax.annotate(
        r"Sign reversal:" + "\n" + r"$\Delta_x+\Delta_y=-21.2\%$" + "\n" + r"$\Delta_{\mathrm{both}}=+8.6\%$" + "\n" + r"($I=+29.8$ pp)",
        xy=(3 + 1.5 * wb, db_v[3]),
        xytext=(1.72, -74.0),
        fontsize=6.5,
        color=C_VERM,
        bbox=dict(boxstyle="round,pad=0.25", fc="#fff7f3", ec=C_VERM, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=C_VERM, lw=0.85, connectionstyle="arc3,rad=0.18"),
    )
    ax.set_xticks(xg)
    ax.set_xticklabels([lbl for _, _, lbl in groups], fontsize=7.8)
    ax.set_ylim(-96.0, 42.0)
    ax.set_ylabel(r"Relative change vs. $B_u$ (%)")
    ax.set_title(r"$\mathbf{(b)}$  Independent contributions vs. coupled response", loc="left", pad=6)
    ax.grid(True, axis="y", alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=6.7, columnspacing=0.7)

    # Panel (c): Time evolution of interaction I_HF(t), I_k8(t), and I_RMS(t) normalized by terminal Bu(T)
    ax = axes[1, 0]
    ax.axhline(0.0, color=C_DARK, lw=0.8)
    i1_hf = float(ts_inter["1x"]["E_HF_I_pp_term"][-1])
    i3_hf = float(ts_inter["3x"]["E_HF_I_pp_term"][-1])
    i3_k8 = float(ts_inter["3x"]["E_k8_I_pp_term"][-1])
    i1_rms = float(ts_inter["1x"]["front_rms_I_pp_term"][-1])
    i3_rms = float(ts_inter["3x"]["front_rms_I_pp_term"][-1])
    ax.plot(t, ts_inter["1x"]["E_HF_I_pp_term"], "-", color=C_BLUE, lw=1.7, label=rf"$I_{{\mathrm{{HF}}}}(t)$ ($1\times$: ${i1_hf:+.2f}$ pp)")
    ax.plot(t, ts_inter["3x"]["E_HF_I_pp_term"], "-", color=C_VERM, lw=1.8, label=rf"$I_{{\mathrm{{HF}}}}(t)$ ($3\times$: ${i3_hf:+.2f}$ pp)")
    ax.plot(t, ts_inter["3x"]["E_k8_I_pp_term"], "--", color=C_AMBER, lw=1.4, label=rf"$I_{{\ell=8}}(t)$ ($3\times$: ${i3_k8:+.2f}$ pp)")
    ax.plot(t, ts_inter["1x"]["front_rms_I_pp_term"], ":", color=C_TEAL, lw=1.5, label=rf"$I_{{\mathrm{{RMS}}}}(t)$ ($1\times$: ${i1_rms:+.2f}$ pp)")
    ax.plot(t, ts_inter["3x"]["front_rms_I_pp_term"], "-.", color=C_PURP, lw=1.5, label=rf"$I_{{\mathrm{{RMS}}}}(t)$ ($3\times$: ${i3_rms:+.2f}$ pp)")
    ax.set_xlim(0.0, 0.08)
    ax.set_ylim(-20.5, 4.5)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel(r"Normalized interaction $I_Q(t) / Q_{B_u}(t_f)$ (pp)")
    ax.set_title(r"$\mathbf{(c)}$  Temporal growth of high-$\ell$ & RMS coupling", loc="left", pad=6)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="lower left", fontsize=6.7)

    # Panel (d): Time evolution of I_k4(t) (abs) AND directional entropy-budget cross-modulation
    ax = axes[1, 1]
    ax.axhline(0.0, color=C_DARK, lw=0.8)
    i_k4_1x_inst = ts_inter["1x"]["E_k4_I_pp_inst"]
    i_k4_3x_inst = ts_inter["3x"]["E_k4_I_pp_inst"]
    i1_k4 = float(i_k4_1x_inst[-1])
    i3_k4 = float(i_k4_3x_inst[-1])
    m = t > 0.002
    ex_mod_3x = 100.0 * ts_inter["3x"]["dE_at_x_in_both"][m] / np.maximum(ts_inter["3x"]["E_at_x_dx_abs"][m], 1e-30)
    ey_mod_3x = 100.0 * ts_inter["3x"]["dE_at_y_in_both"][m] / np.maximum(ts_inter["3x"]["E_at_y_dy_abs"][m], 1e-30)
    ax.plot(t, i_k4_1x_inst, "-", color=C_BLUE, lw=1.6, label=rf"$I_{{\ell=4}}(t)/E_{{\ell=4,B_u}}(t)$ ($1\times$: ${i1_k4:+.2f}$ pp)")
    ax.plot(t, i_k4_3x_inst, "-", color=C_VERM, lw=1.8, label=rf"$I_{{\ell=4}}(t)/E_{{\ell=4,B_u}}(t)$ ($3\times$: ${i3_k4:+.2f}$ pp)")
    ax.plot(t[m], ex_mod_3x, "--", color=C_TEAL, lw=1.4, label=rf"$\delta E_{{at,x}}^{{\mathrm{{both}}}}$ ($3\times$: ${ex_mod_3x[-1]:+.1f}\%$)")
    ax.plot(t[m], ey_mod_3x, ":", color=C_AMBER, lw=1.6, label=rf"$\delta E_{{at,y}}^{{\mathrm{{both}}}}$ ($3\times$: ${ey_mod_3x[-1]:+.1f}\%$)")
    ax.set_xlim(0.0, 0.08)
    ax.set_ylim(-18.5, 36.0)
    ax.set_xlabel(r"Time $t$")
    ax.set_ylabel("Coupling / budget cross-modulation (pp or %)")
    ax.set_title(r"$\mathbf{(d)}$  Base-mode coupling & directional budget feedback", loc="left", pad=6)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(frameon=False, loc="upper left", fontsize=6.6)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    png_path = FIG_DIR / "fig_wp5e_directional_interaction.png"
    pdf_path = FIG_DIR / "fig_wp5e_directional_interaction.pdf"
    fig.savefig(png_path, dpi=600)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"[PLOT] Saved {png_path} and {pdf_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows, ts_inter, extra = compute_interactions()

    csv_path = OUT_DIR / "directional_interaction_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Save full interaction time series CSV
    t = ts_inter["time"]["t"]
    ts_csv = OUT_DIR / "directional_interaction_timeseries.csv"
    ts_rows = []
    for i in range(len(t)):
        item = {"time": float(t[i])}
        for tag in ("1x", "3x"):
            for key in ("E_k4", "E_k8", "E_HF", "front_rms"):
                item[f"{tag}_{key}_I_abs"] = float(ts_inter[tag][f"{key}_I_abs"][i])
                item[f"{tag}_{key}_I_pp_term"] = float(ts_inter[tag][f"{key}_I_pp_term"][i])
                val_inst = ts_inter[tag][f"{key}_I_pp_inst"][i]
                item[f"{tag}_{key}_I_pp_inst"] = "" if np.isnan(val_inst) else float(val_inst)
            item[f"{tag}_dE_at_x"] = float(ts_inter[tag]["dE_at_x_in_both"][i])
            item[f"{tag}_dE_at_y"] = float(ts_inter[tag]["dE_at_y_in_both"][i])
        ts_rows.append(item)
    with ts_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ts_rows[0].keys()))
        w.writeheader()
        w.writerows(ts_rows)

    json_path = OUT_DIR / "directional_interaction_summary.json"
    json_path.write_text(
        json.dumps({"terminal_interactions": rows, **extra}, indent=2) + "\n",
        encoding="utf-8",
    )

    plot_interaction_figure(rows, ts_inter, extra)

    print("\n=== Directional Nonlinear Interaction Summary (I = d_both - d_xonly - d_yonly) ===")
    for r in rows:
        print(
            f"{r['regime']:2s} | {r['metric']:11s} | x={r['d_xonly_pct']:+7.2f}% | y={r['d_yonly_pct']:+7.2f}% "
            f"| sum={r['linear_sum_pct']:+7.2f}% | both={r['d_both_pct']:+7.2f}% | I={r['I_pp']:+7.2f} pp (abs={r['I_abs']:+.3e})"
        )
    print("\n=== Directional Entropy-Budget Cross-Modulation ===")
    print(json.dumps(extra["budget_coupling"], indent=2))


if __name__ == "__main__":
    main()
