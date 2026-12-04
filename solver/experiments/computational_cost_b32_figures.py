"""Post-timing publication export for the immutable B3.2 timing tables.

This renderer consumes only `timing_raw.csv` and `timing_summary.csv`.  It
never dispatches a solver step, changes a timing row, or changes the frozen
timing driver referenced by `timing_manifest.json`.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from solver.experiments.computational_cost_b32 import BENCHMARKS, DISPLAY_NAMES, METHOD_IDS


SCOPE = "POST_TIMING_FIGURE_EXPORT"

matplotlib.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "font.size": 7,
    "axes.titlesize": 8,
    "axes.labelsize": 7,
    "xtick.labelsize": 6,
    "ytick.labelsize": 6,
    "legend.fontsize": 6,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.8,
    "legend.frameon": False,
})


def _load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _float_rows(rows: list[dict[str, Any]], fields: tuple[str, ...]) -> list[dict[str, Any]]:
    for row in rows:
        for field in fields:
            row[field] = float(row[field])
    return rows


def _save_bundle(figure: Any, output: Path) -> None:
    figure.savefig(output.with_suffix(".svg"), bbox_inches="tight")
    figure.savefig(output.with_suffix(".pdf"), bbox_inches="tight")
    figure.savefig(output.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    figure.savefig(output.with_suffix(".png"), dpi=600, bbox_inches="tight")


def render(root: Path | str) -> None:
    """Render the B3.2 figure bundle from existing, preserved CSV data."""

    root = Path(root)
    figures = root / "figures"
    figures.mkdir(exist_ok=True)
    summary = _float_rows(_load_rows(root / "timing_summary.csv"), (
        "median_us_per_cell_step", "std_us_per_cell_step", "relative_to_original",
    ))
    raw = _float_rows(_load_rows(root / "timing_raw.csv"), ("us_per_cell_step",))
    methods = list(METHOD_IDS)
    labels = [DISPLAY_NAMES[method] for method in methods]
    x = np.arange(len(methods))
    width = 0.38
    by_case = {case_id: {row["method"]: row for row in summary if row["benchmark_case"] == case_id} for case_id in BENCHMARKS}

    figure, axis = plt.subplots(figsize=(7.2, 3.4), constrained_layout=True)
    for shift, case_id in ((-width / 2, "case8"), (width / 2, "cylinder")):
        axis.bar(
            x + shift,
            [by_case[case_id][method]["median_us_per_cell_step"] for method in methods],
            width,
            yerr=[by_case[case_id][method]["std_us_per_cell_step"] for method in methods],
            capsize=3,
            label=BENCHMARKS[case_id].display_name,
        )
    axis.set(xticks=x, xticklabels=labels, ylabel="median us / (cell step)", title="FIG_COST_01 — Core numerical advancement cost")
    axis.tick_params(axis="x", rotation=24)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    _save_bundle(figure, figures / "FIG_COST_01_us_per_cell_step")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.2, 3.4), constrained_layout=True)
    for shift, case_id in ((-width / 2, "case8"), (width / 2, "cylinder")):
        axis.bar(x + shift, [by_case[case_id][method]["relative_to_original"] for method in methods], width, label=BENCHMARKS[case_id].display_name)
    axis.axhline(1.0, color="black", linewidth=1, linestyle="--", label="Original reference")
    axis.set(xticks=x, xticklabels=labels, ylabel="median time / Original median time", title="FIG_COST_02 — Relative core cost")
    axis.tick_params(axis="x", rotation=24)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    _save_bundle(figure, figures / "FIG_COST_02_relative_to_original")
    plt.close(figure)

    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.4), constrained_layout=True)
    for axis, case_id in zip(axes, BENCHMARKS):
        values = [[row["us_per_cell_step"] for row in raw if row["benchmark_case"] == case_id and row["method"] == method] for method in methods]
        axis.boxplot(values, tick_labels=labels, showmeans=True)
        axis.set(ylabel="us / (cell step)", title=f"FIG_COST_03 — {BENCHMARKS[case_id].display_name}")
        axis.tick_params(axis="x", rotation=35)
        axis.grid(axis="y", alpha=0.25)
    _save_bundle(figure, figures / "FIG_COST_03_repeat_distribution")
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render B3.2 figures from existing timing CSVs")
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args(argv)
    render(args.root)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
