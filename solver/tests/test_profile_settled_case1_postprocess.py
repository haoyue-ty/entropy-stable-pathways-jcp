"""Contracts for the read-only PROFILE_SETTLED v2 derivation."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest


def _state(mach: float) -> tuple[np.ndarray, np.ndarray]:
    from solver.cases.normal_shock import normal_shock_states
    from solver.core.euler import IdealGas, primitive_to_conservative

    gas = IdealGas()
    upstream, downstream = normal_shock_states(mach, gas)
    x = (np.arange(200) + 0.5) / 200
    primitive = np.where((x < 0.5)[:, None], upstream, downstream)[None, ...]
    return primitive_to_conservative(primitive, gas), x


def _write_source_fixture(root: Path) -> None:
    from solver.experiments import profile_settled_case1_postprocess as postprocess

    candidates = root / "candidates"
    for mach, q_aa in postprocess.candidate_specs():
        is_not_settled = mach == 10.0 and np.isclose(q_aa, 7.92)
        case = candidates / f"mach_{int(mach)}_qaa_{postprocess.slug(q_aa)}"
        case.mkdir(parents=True)
        state, x = _state(mach)
        np.savez(case / "final_state.npz", state=state, x=x)
        (case / "checkpoint_states").mkdir()
        np.savez(case / "checkpoint_states" / "step_00000100.npz", state=state, x=x)
        (case / "checkpoints.jsonl").write_text('{"steps": 100}\n', encoding="utf-8")
        (case / "final_profile.csv").write_text(
            "x,density,pressure,normalized_density\n0.1,1.0,1.0,0.0\n0.9,2.0,2.0,1.0\n",
            encoding="utf-8",
        )
        row = {
            "mach": mach, "q_aa": q_aa, "r_aa": q_aa / 13.2,
            "profile_status": "NOT_PROFILE_SETTLED" if is_not_settled else "PROFILE_SETTLED",
            "settled": False if is_not_settled else True,
            "accepted_steps": 100, "steps": 100, "pseudo_time": 0.1,
            "shock_width_cells": 4.0, "pressure_tv": 1.0, "density_tv": 1.0,
            "pressure_overshoot": 0.0, "pressure_undershoot": 0.0,
            "density_overshoot": 0.0, "density_undershoot": 0.0,
            "rho_min": 1.0, "p_min": 1.0, "r_abs": None,
            "rejected_trials": 0, "minimum_effective_cfl": 0.05,
            "mean_effective_cfl": 0.05, "maximum_effective_cfl": 0.05,
            "scaled_state_rms_change": 0.0, "case_directory": str(case),
        }
        (case / "case_row.json").write_text(json.dumps(row), encoding="utf-8")

    references = []
    for mach in (3.0, 10.0):
        references.append({
            "mach": mach, "q_aa": 13.2, "r_aa": 1.0,
            "profile_status": "PROFILE_SETTLED", "settled": True,
            "accepted_steps": 100000, "steps": 100000, "pseudo_time": 1.0,
            "shock_width_cells": 5.0, "pressure_tv": 1.0, "density_tv": 1.0,
            "pressure_overshoot": 0.0, "pressure_undershoot": 0.0,
            "density_overshoot": 0.0, "density_undershoot": 0.0,
            "rho_min": 1.0, "p_min": 1.0, "r_abs": 1.0e-4,
            "rejected_trials": 0, "minimum_effective_cfl": 0.05,
            "mean_effective_cfl": 0.05, "maximum_effective_cfl": 0.05,
            "scaled_state_rms_change": 0.0,
            "case_directory": str(root / "historical" / f"mach_{int(mach)}"),
            "retrospective": True,
        })
    (root / "case1_profile_settled_manifest.json").write_text(
        json.dumps({"references": references}), encoding="utf-8",
    )


def test_saved_final_candidate_diagnostic_is_finite_and_evaluates_rhs_once():
    from solver.experiments import profile_settled_case1_postprocess as postprocess

    state, _ = _state(3.0)
    calls = 0

    def zero_residual(candidate):
        nonlocal calls
        calls += 1
        return np.zeros_like(candidate)

    # The public injectable RHS avoids solving and makes the one-evaluation contract explicit.
    values = postprocess.diagnose_saved_final_state(
        state, mach=3.0, q_aa=7.92, rhs_override=zero_residual,
    )

    assert calls == 1
    assert values["diagnostic_rhs_evaluations"] == 1
    assert np.isfinite(values["final_r_abs"])
    assert all(np.isfinite(values[field]) for field in postprocess.ENTROPY_FLOAT_FIELDS)
    assert isinstance(values["entropy_psd_passed"], bool)


def test_postprocess_writes_ten_v2_table_rows_and_required_diagnostic_fields(tmp_path):
    from solver.experiments import profile_settled_case1_postprocess as postprocess

    source = tmp_path / "source"
    _write_source_fixture(source)
    derived = source / "derived_v2"
    postprocess.postprocess(source_root=source, derived_root=derived)

    with (derived / "profile_settled_table_v2.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 10
    assert set(postprocess.REQUIRED_TABLE_FIELDS) <= set(rows[0])
    assert {"width_reduction", "density_overshoot", "density_undershoot"} <= set(rows[0])
    candidates = [row for row in rows if row["r_aa"] != "1.0"]
    assert all(row["final_r_abs"] for row in candidates)
    assert all(row["entropy_production"] for row in candidates)
    assert all(float(row["width_reduction"]) == 1.0 - float(row["W/Wref"]) for row in rows)
    assert all(row["density_overshoot"] and row["density_undershoot"] for row in candidates)
    machine = json.loads((derived / "profile_settled_table_v2.json").read_text(encoding="utf-8"))
    assert {"width_reduction", "density_overshoot", "density_undershoot"} <= set(machine["rows"][0])
    assert postprocess.EXTREMA_PLOT_SERIES == ("O_p+", "O_p-", "density_overshoot", "density_undershoot")
    assert "historical references have no alignment snapshots" in (derived / "profile_settled_table_v2.md").read_text(encoding="utf-8")


def test_manifest_v2_records_read_only_contract_and_complete_plot_inventory(tmp_path):
    from solver.experiments import profile_settled_case1_postprocess as postprocess

    source = tmp_path / "source"
    _write_source_fixture(source)
    source_case = source / "candidates" / "mach_3_qaa_7p92"
    before = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (source_case / "case_row.json", source_case / "final_state.npz", source_case / "checkpoints.jsonl", source_case / "checkpoint_states" / "step_00000100.npz")
    }
    derived = source / "derived_v2"
    postprocess.postprocess(source_root=source, derived_root=derived)

    manifest = json.loads((derived / "manifest_v2.json").read_text(encoding="utf-8"))
    assert manifest["read_only_postprocess"] is True
    assert manifest["candidate_runner_invoked"] is False
    assert manifest["candidate_specs"] == [[3.0, 7.92], [3.0, 3.96], [3.0, 1.32], [3.0, 0.0], [10.0, 7.92], [10.0, 3.96], [10.0, 1.32], [10.0, 0.0]]
    assert manifest["max_steps"] == 100000
    assert manifest["checkpoint_interval"] == 100
    assert manifest["profile_gate"]["finite"] is True
    assert manifest["profile_gate"]["rho_min"] == "> 0"
    assert manifest["profile_gate"]["p_min"] == "> 0"
    assert manifest["controller"] == {"nominal_cfl": 0.05, "backtrack_factor": 0.5, "accepted_step_growth": 1.25, "rejection_limit": 20}
    assert len(manifest["realized_rows"]) == 10
    assert "v1_staleness_clarification" in manifest
    assert any(row["profile_status"] == "NOT_PROFILE_SETTLED" and row["settled"] is False for row in manifest["realized_rows"])
    inventory = manifest["snapshot_inventory"][0]
    assert set((
        "source_case_row", "source_checkpoints_jsonl", "terminal_checkpoint_snapshot",
        "terminal_accepted_step", "terminal_state_sha256", "terminal_snapshot_state_sha256",
        "terminal_state_equals_checkpoint_snapshot", "source_file_inventory",
    )) <= set(inventory)
    assert inventory["terminal_accepted_step"] == 100
    assert inventory["terminal_state_equals_checkpoint_snapshot"] is True
    assert inventory["terminal_state_sha256"] == inventory["terminal_snapshot_state_sha256"]
    after = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (source_case / "case_row.json", source_case / "final_state.npz", source_case / "checkpoints.jsonl", source_case / "checkpoint_states" / "step_00000100.npz")
    }
    assert after == before
    for name in postprocess.REQUIRED_PLOTS:
        assert (derived / "plots" / name).is_file()


def test_postprocess_rejects_unrelated_derived_v2_before_deletion_and_replaces_only_owned_root(tmp_path):
    from solver.experiments import profile_settled_case1_postprocess as postprocess

    source = tmp_path / "source"
    _write_source_fixture(source)
    unrelated = tmp_path / "unrelated" / "derived_v2"
    unrelated.mkdir(parents=True)
    sentinel = unrelated / "sentinel.txt"
    sentinel.write_text("must survive", encoding="utf-8")

    with pytest.raises(ValueError, match="owned derived_v2"):
        postprocess.postprocess(source_root=source, derived_root=unrelated)
    assert sentinel.read_text(encoding="utf-8") == "must survive"

    owned = source / "derived_v2"
    owned.mkdir()
    stale = owned / "stale.txt"
    stale.write_text("replace me", encoding="utf-8")
    postprocess.postprocess(source_root=source, derived_root=owned)
    assert not stale.exists()
    assert (owned / "manifest_v2.json").is_file()
