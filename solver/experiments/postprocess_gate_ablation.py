"""Audit Case 8 gate-ablation raw data without generating figures."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from solver.cases.flagship_cross_modal_case8 import initial_setup


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GATES = ("acoustic", "ungated", "pressure")
FIELDS = (
    "Gate", "q_at", "E_at", "E_total", "f_at", "R_front",
    "E_at_outside/E_at", "shock_width", "front_RMS", "high_k_energy",
)
SUM_TOLERANCE = 1.0e-10


def _single_csv_row(path: Path, required: tuple[str, ...]) -> dict[str, str]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1 or any(name not in rows[0] for name in required):
        raise ValueError(f"expected one row with {required}: {path}")
    return rows[0]


def _finite(row: dict[str, str], field: str, path: Path) -> float:
    value = float(row[field])
    if not np.isfinite(value):
        raise ValueError(f"nonfinite {field}: {path}")
    return value


def _front_mask() -> np.ndarray:
    setup = initial_setup()
    mesh = setup.mesh
    x = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    return np.abs(x[None, :] - setup.shock_front(setup.y)[:, None]) <= 0.08


def audit(root: Path) -> tuple[list[dict[str, object]], dict[str, float]]:
    matched = json.loads((root / "calibration" / "matched_qat.json").read_text(encoding="utf-8"))
    mask = _front_mask()
    rows: list[dict[str, object]] = []
    errors: dict[str, float] = {}
    for gate in GATES:
        folder = root / "results" / gate
        entropy_path, metrics_path = folder / "entropy.csv", folder / "metrics.csv"
        entropy = _single_csv_row(entropy_path, ("E_bg", "E_aa", "E_at", "E_total", "f_at"))
        metrics = _single_csv_row(metrics_path, ("width", "RMS", "HF"))
        pi_at = np.load(folder / "Pi_at.npy", allow_pickle=False)
        if pi_at.shape != mask.shape or not np.issubdtype(pi_at.dtype, np.number):
            raise ValueError(f"invalid Pi_at shape or dtype for {gate}: {pi_at.shape}, {pi_at.dtype}")
        if not np.isfinite(pi_at).all() or np.min(pi_at) < -1.0e-14:
            raise ValueError(f"nonfinite or negative Pi_at values for {gate}")
        eat = _finite(entropy, "E_at", entropy_path)
        etotal = _finite(entropy, "E_total", entropy_path)
        f_at = _finite(entropy, "f_at", entropy_path)
        if eat <= 0.0 or etotal <= 0.0:
            raise ValueError(f"nonpositive entropy budget for {gate}")
        array_total = float(np.sum(pi_at, dtype=np.float64))
        error = abs(array_total - eat)
        if error >= SUM_TOLERANCE:
            raise ValueError(f"Pi_at sum mismatch for {gate}: {error:.17g} >= {SUM_TOLERANCE}")
        if abs(f_at - eat / etotal) >= SUM_TOLERANCE:
            raise ValueError(f"f_at mismatch for {gate}")
        if abs(sum(_finite(entropy, key, entropy_path) for key in ("E_bg", "E_aa", "E_at")) - etotal) >= SUM_TOLERANCE:
            raise ValueError(f"entropy channel additivity mismatch for {gate}")
        q_at = float(matched[gate]["qat"])
        if not np.isfinite(q_at) or q_at < 0.0 or abs(float(matched[gate]["Eat"]) - eat) >= SUM_TOLERANCE:
            raise ValueError(f"calibration metadata mismatch for {gate}")
        front = float(np.sum(pi_at[mask], dtype=np.float64))
        outside = float(np.sum(pi_at[~mask], dtype=np.float64))
        rows.append({
            "Gate": gate.capitalize(), "q_at": q_at, "E_at": eat, "E_total": etotal,
            "f_at": f_at, "R_front": front / eat, "E_at_outside/E_at": outside / eat,
            "shock_width": _finite(metrics, "width", metrics_path),
            "front_RMS": _finite(metrics, "RMS", metrics_path),
            "high_k_energy": _finite(metrics, "HF", metrics_path),
        })
        errors[gate] = error
    return rows, errors


def write_outputs(root: Path, rows: list[dict[str, object]], errors: dict[str, float]) -> None:
    with (root / "gate_ablation_analysis.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    checks = "\n".join(f"| {gate.capitalize()} | {errors[gate]:.3e} |" for gate in GATES)
    readme = f"""# Case 8 gate ablation: data audit

`gate_ablation_analysis.csv` reads the three formal-run folders in `results/`, `calibration/matched_qat.json` for the calibrated `q_at` values, and the frozen Case 8 setup for the front geometry. No flow state was advanced and no figure was generated during this postprocess.

## Spatial integration region and method

`Pi_at.npy` is a 32×128 array indexed `[y, x]`. Its values are **cumulative, stage-weighted channel entropy-production contributions allocated to cells**: the experiment split interior face contributions between neighboring cells, retained full x-boundary contributions, and summed across SSP-RK3 stages and all 1912 steps. Its values already include face measure and time weighting. Do not multiply the array by cell area or time step again.

The whole-domain integral is `numpy.sum(Pi_at)`. Cell centers are `x_i=(i+1/2)/128` and `y_j=(j+1/2)/32` on `[0,1]×[0,1]`. The fixed front window is `|x_i - x_s(y_j)| <= 0.08`, with the prescribed Case 8 front `x_s(y)=0.5+0.0125 sin(8πy)`. `R_front = sum(Pi_at[front window]) / E_at`; `E_at_outside/E_at = sum(Pi_at[outside window]) / E_at`. Thus “outside contamination” is the fraction of **this channel's cumulative budget** deposited outside that window, not a measure of solution error.

This is a cell-center classification of the saved cell-allocation array. It is not numerically identical to J2's native-face localization, which classifies x and y faces at their own coordinates. The window follows the prescribed front geometry and is not recentered on the evolved front.

## Metric definitions

`E_at`, `E_total`, and `f_at` come from each `entropy.csv`; `f_at = E_at/E_total` is checked. `q_at` comes from `matched_qat.json` and is cross-checked against its saved `Eat`. `shock_width`, `front_RMS`, and `high_k_energy` are copied without recomputation from each `metrics.csv` (`width`, `RMS`, `HF`). The existing Case 8 detector computes `width` as the mean row-local pressure p10–p90 crossing distance anchored to p50; `RMS` as the root-mean-square displacement of the detected front from its mean position; and `HF` as the normalized Fourier energy of front-displacement modes above the seeded mode 4.

## Audit checks

For every gate, `abs(numpy.sum(Pi_at) - entropy.csv:E_at) < 1e-10` is mandatory. Channel additivity and `f_at` consistency are also checked. The measured absolute sum errors are:

| Gate | Absolute sum error |
|---|---:|
{checks}

Reproduce with `python -m solver.experiments.postprocess_gate_ablation` from the project root.
"""
    (root / "README.md").write_text(readme, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT / "experiments" / "gate_ablation")
    root = parser.parse_args().root
    rows, errors = audit(root)
    write_outputs(root, rows, errors)
    print(f"PASS: 3 gates audited; max Pi_at sum error={max(errors.values()):.3e}")


if __name__ == "__main__":
    main()
