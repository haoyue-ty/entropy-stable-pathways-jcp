"""Regression tests for the isolated Solver Qualification Failure D1 audit."""

from __future__ import annotations

import numpy as np
import pytest

from solver.experiments.steady_ptc_failure_d1 import (
    build_steady_setup,
    direct_root_diagnostic,
    select_saturated_references,
    piecewise_rankine_hugoniot_state,
    residual_decomposition,
    scaled_spatial_residual,
    summarize_trajectory,
)


def test_summarize_trajectory_recovers_pseudotime_update_proxy_and_log_slope():
    records = [
        {
            "accepted": True,
            "accepted_step_index": index,
            "r_abs_out": 8.0 * 0.5**index,
            "cfl": 0.1 * (index + 1),
            "dtau": 0.25,
            "lambda_max": 2.0,
            "algebraic_audit": {
                "newton_iterations": index + 1,
                "gmres_inner_iterations": 2 * (index + 1),
            },
        }
        for index in range(8)
    ]

    result = summarize_trajectory(records, dimensionless_factor=0.5)

    assert result["accepted_steps"] == 8
    assert result["cumulative_dimensionless_pseudotime"] == pytest.approx(4.0)
    np.testing.assert_allclose(result["scaled_state_update_proxy"], [4.0 * 0.5**index for index in range(8)])
    assert result["log_slope_per_step"]["all"] == pytest.approx(np.log(0.5))
    assert result["newton_iterations"][0] == 1
    assert result["gmres_inner_iterations"][-1] == 16


def test_residual_decomposition_partitions_cells_and_components():
    scaled = np.array(
        [[[1.0, 2.0, 3.0, 4.0], [0.0, 2.0, 0.0, 0.0], [3.0, 0.0, 0.0, 0.0], [5.0, 0.0, 0.0, 0.0]]]
    )

    result = residual_decomposition(scaled, shock_cells=(1, 2))

    assert result["cell_partition"] == {
        "lower_boundary": [0],
        "shock": [1, 2],
        "constant_region": [],
        "upper_boundary": [3],
    }
    assert result["global_rms"] == pytest.approx(np.linalg.norm(scaled.ravel()) / np.sqrt(scaled.size))
    assert result["component_global_rms"][0] == pytest.approx(np.sqrt(35.0 / 16.0))
    contribution_squared = sum(
        value["global_rms_contribution"] ** 2
        for value in result["regions"].values()
    )
    assert contribution_squared == pytest.approx(result["global_rms"] ** 2)


def test_direct_root_diagnostic_solves_known_physical_root_without_mutating_input():
    endpoint = np.array([[[1.2, 0.1, 0.0, 3.2]]])
    target = np.array([[[1.0, 0.0, 0.0, 2.5]]])
    original = endpoint.copy()

    result = direct_root_diagnostic(
        endpoint,
        residual=lambda state: state - target,
        state_scale=np.ones_like(endpoint),
    )

    assert result["converged"] is True
    assert result["residual_after"] <= 1.0e-9
    np.testing.assert_array_equal(endpoint, original)
    np.testing.assert_allclose(result["state"], target, atol=1.0e-9)


def test_rankine_hugoniot_decomposition_has_only_shock_cells_away_from_boundaries():
    setup = build_steady_setup(mach=3.0, nx=20)
    state = piecewise_rankine_hugoniot_state(setup)
    scaled = scaled_spatial_residual(state, setup)
    decomposition = residual_decomposition(scaled, shock_cells=setup["shock_cells"])

    assert decomposition["regions"]["lower_boundary"]["global_rms_contribution"] <= 1.0e-13
    assert decomposition["regions"]["upper_boundary"]["global_rms_contribution"] <= 1.0e-13
    assert decomposition["regions"]["constant_region"]["global_rms_contribution"] <= 1.0e-13
    assert decomposition["regions"]["shock"]["global_rms_contribution"] > 0.0


def test_select_saturated_references_keeps_only_four_frozen_identity_rows():
    rows = [
        {"mach": mach, "ratio": 1.0, "q_aa": 13.2, "q_at": 0.0, "initial_cfl": cfl}
        for mach in (3.0, 10.0)
        for cfl in (0.05, 0.1)
    ] + [{"mach": 3.0, "ratio": 0.8, "q_aa": 10.56, "q_at": 0.0, "initial_cfl": 0.05}]

    selected = select_saturated_references(rows)

    assert [(item["mach"], item["initial_cfl"]) for item in selected] == [
        (3.0, 0.05), (3.0, 0.1), (10.0, 0.05), (10.0, 0.1)
    ]
