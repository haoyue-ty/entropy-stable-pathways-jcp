"""Read-only postprocessing for the immutable B3.1 C/M/F record."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def case8_row_from_completion(path: str | Path) -> dict[str, Any]:
    """Normalize one immutable Case-8 C/F completion sidecar without mutation."""

    record = _read_json(Path(path))
    result = record.get("result", {})
    final = result.get("final", {}) if isinstance(result, dict) else {}
    configuration = record["configuration"]
    return {
        "case": "case8",
        "grid_level": record["grid_level"],
        "grid_definition": record["grid"],
        "configuration": configuration["id"],
        "q_aa": configuration["q_aa"],
        "q_at": configuration["q_at"],
        "completion": record["completion"],
        "production_result": record["production_result"],
        "shock_width_physical": final.get("mean_shock_width"),
        "shock_width_cells": None,
        "seed_mode_initial": None,
        "seed_mode_final": final.get("tangential_seeded_mode"),
        "front_high_k": final.get("front_high_k_energy"),
        "transverse_high_k": final.get("tangential_high_k_energy"),
        "activation_max": final.get("A_at_max"),
        "activation_integrated": final.get("A_at_int"),
        "D_at": final.get("D_at"),
        "rho_min": record.get("rho_min"),
        "p_min": record.get("p_min"),
    }


def collect_completed_rows(root: str | Path, case: str) -> list[dict[str, Any]]:
    """Collect only completed, production C/F sidecars without altering evidence."""

    root_path = Path(root)
    case_root = root_path / case
    rows: list[dict[str, Any]] = []
    for path in sorted(case_root.glob("**/POST_RUN_COMPLETION_RECORD.json")):
        record = _read_json(path)
        if record.get("completion") != "COMPLETED" or record.get("production_result") is not True:
            continue
        if case == "case8":
            row = case8_row_from_completion(path)
        else:
            result = record.get("result", {})
            final = result.get("final", {}) if isinstance(result, dict) else {}
            configuration = record["configuration"]
            row = {
                "case": record["case"],
                "grid_level": record["grid_level"],
                "grid_definition": record["grid"],
                "configuration": configuration["id"],
                "q_aa": configuration["q_aa"],
                "q_at": configuration["q_at"],
                "completion": record["completion"],
                "production_result": record["production_result"],
                "rho_min": record.get("rho_min"),
                "p_min": record.get("p_min"),
                **final,
            }
        row["completion_record"] = path.relative_to(root_path).as_posix()
        rows.append(row)
    return rows


def completion_coverage(root: str | Path, case: str) -> dict[str, Any]:
    """Report C/F completion coverage against the immutable case contract."""

    root_path = Path(root)
    manifest = _read_json(root_path / case / "grid_manifest.json")
    variants = manifest["contract"]["variants"]
    expected = [f"{level}/{variant['id']}" for level in ("C", "F") for variant in variants]
    completed: set[str] = set()
    for path in (root_path / case).glob("**/POST_RUN_COMPLETION_RECORD.json"):
        record = _read_json(path)
        if record.get("completion") == "COMPLETED" and record.get("production_result") is True:
            completed.add(f"{record['grid_level']}/{record['configuration']['id']}")
    return {
        "case": case,
        "planned_count": len(expected),
        "completed_count": len(completed),
        "missing": [item for item in expected if item not in completed],
        "complete": set(expected) == completed,
    }


def relative_h(case: str, grid: dict[str, Any]) -> float:
    """Return the frozen refinement-direction cell scale used for C/M/F plots."""

    if case in {"case8", "case7"}:
        return 1.0 / float(grid["nx"])
    if case == "cylinder":
        # The polar family refines radial and angular directions together;
        # ntheta is a common, geometry-preserving scalar plotting proxy.
        return 1.0 / float(grid["ntheta"])
    raise ValueError(f"unsupported case for relative h: {case}")
