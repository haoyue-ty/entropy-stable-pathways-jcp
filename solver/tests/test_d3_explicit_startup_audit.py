import json

import numpy as np

import solver.experiments.d3_explicit_startup_audit as d3
from solver.core.euler import IdealGas

from solver.experiments.d3_explicit_startup_audit import audit_startup_case


def test_m3_cfl_point_reports_first_stage_without_accepting_update():
    row = audit_startup_case(3.0, 0.1)

    assert row["first_failing_stage"] == 1
    assert row["accepted_steps"] == 0
    assert row["before_state"] != row["after_candidate_state"]
    assert row["failure"]["cell_index"] >= 0
    assert row["actual_dt"] > row["positivity_bound"]["alpha_max_estimate"]
    assert row["failure"]["cell_index"] == 100
    assert row["interfaces"]["left_flux"]["interface"] == "F[99.5]"
    assert row["interfaces"]["right_flux"]["interface"] == "F[100.5]"


def test_m3_cfl_point_brackets_initial_bound_and_fails_at_stage_two():
    row = audit_startup_case(3.0, 0.05)

    assert 0.05 < row["positivity_bound"]["equivalent_cfl"] < 0.1
    assert row["first_failing_stage"] == 2
    assert row["interfaces"]["left_flux"]["conservative"]
    assert len(row["local_residual"]) >= 2


def test_stage_two_local_wave_speed_is_taken_from_the_valid_pre_stage():
    row = audit_startup_case(3.0, 0.05)
    before = row["before_state"]["primitive"]
    local = next(item for item in row["local_wave_speeds"] if item["cell_index"] == 99)
    expected = abs(before["u"]) + (1.4 * before["p"] / before["rho"]) ** 0.5

    assert abs(local["lambda"] - expected) < 1.0e-12


def test_m10_fixed_cases_report_stage_one_and_both_failure_modes():
    for cfl in (0.1, 0.05):
        row = audit_startup_case(10.0, cfl)
        failure = row["failure"]
        assert row["first_failing_stage"] == 1
        assert row["accepted_steps"] == 0
        assert failure["failed_modes"] == ["density_nonpositive", "pressure_nonpositive"]
        assert failure["density"]["nonpositive"]
        assert failure["pressure"]["nonpositive"]


def test_initial_bound_has_exact_method_label_and_safe_invalid_serialization():
    gas = IdealGas()
    state = np.array([[[1.0, 0.0, 0.0, 2.5]]])
    rhs = np.array([[[-1.0, 0.0, 0.0, -1.0]]])
    bound = d3.initial_positivity_bound(state, rhs, gas, lambda_max=2.0, dx=1.0)
    assert bound["method_label"] == "initial_ray_bisection_not_cfl_scan"
    assert 0.0 < bound["alpha_max_estimate"] < 1.0
    assert bound["equivalent_cfl"] == 2.0 * bound["alpha_max_estimate"]

    assert d3._safe_primitive(np.array([-1.0, 2.0, 0.0, 3.0]), gas)["rho"] == -1.0
    assert d3._safe_primitive(np.array([0.0, 2.0, 0.0, 3.0]), gas) == {
        "rho": 0.0, "u": None, "v": None, "p": None
    }
    assert d3._safe_primitive(np.array([np.nan, 2.0, 0.0, 3.0]), gas) == {
        "rho": None, "u": None, "v": None, "p": None
    }


def test_main_writes_strict_json_and_markdown_for_all_fixed_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(d3, "OUTPUT_DIRECTORY", tmp_path)
    assert d3.main() == 0
    json_path = tmp_path / "d3_explicit_startup_audit.json"
    markdown_path = tmp_path / "d3_explicit_startup_audit.md"
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert [(row["mach"], row["cfl"]) for row in payload["cases"]] == list(d3.CASES)
    assert len(payload["cases"]) == 4
    assert "NaN" not in json_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")
    assert markdown.count("| 3 | 0.1 |") == 1
    assert markdown.count("| 3 | 0.05 |") == 1
    assert markdown.count("| 10 | 0.1 |") == 1
    assert markdown.count("| 10 | 0.05 |") == 1
