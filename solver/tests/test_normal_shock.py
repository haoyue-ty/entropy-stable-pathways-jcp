from functools import partial

import numpy as np
import pytest

from solver.cases.normal_shock import (
    NormalShockMethod,
    export_normal_shock_suite,
    normal_shock_states,
    profile_diagnostics,
    run_normal_shock,
    run_normal_shock_with_method,
    run_normal_shock_suite,
)
from solver.core.euler import IdealGas, normal_flux, primitive_to_conservative
from solver.fluxes.proposed_cross_mode import (
    proposed_cross_mode_dissipation,
    proposed_cross_mode_flux_with_diagnostics,
)


def test_normal_shock_states_satisfy_rankine_hugoniot_flux_balance():
    gas = IdealGas()

    for mach in (3.0, 10.0):
        upstream, downstream = normal_shock_states(mach, gas)
        conservative = primitive_to_conservative(np.stack((upstream, downstream)), gas)

        flux = normal_flux(conservative, np.array([1.0, 0.0]), gas)
        np.testing.assert_allclose(flux[0], flux[1], rtol=2.0e-14, atol=2.0e-13)
        assert upstream[1] / np.sqrt(gas.gamma * upstream[3] / upstream[0]) == pytest.approx(mach)
        assert downstream[0] > upstream[0]
        assert downstream[3] > upstream[3]


def test_profile_diagnostics_interpolates_10_to_90_width_and_reports_tv_excess():
    x = np.linspace(0.0, 1.0, 11)
    density = 1.0 + np.clip((x - 0.3) / 0.4, 0.0, 1.0)
    pressure = 1.0 + 2.0 * np.clip((x - 0.3) / 0.4, 0.0, 1.0)
    pressure[6] -= 0.7

    diagnostics = profile_diagnostics(
        x,
        density,
        pressure,
        upstream=np.array([1.0, 0.0, 0.0, 1.0]),
        downstream=np.array([2.0, 0.0, 0.0, 3.0]),
        dx=0.1,
    )

    assert diagnostics["shock_width_x"] == pytest.approx(0.32)
    assert diagnostics["shock_width_cells"] == pytest.approx(3.2)
    assert diagnostics["pressure_overshoot"] == pytest.approx(0.0)
    assert diagnostics["pressure_tv"] == pytest.approx(1.2)
    assert diagnostics["tv"] == diagnostics["pressure_tv"]
    assert diagnostics["tv_excess"] == pytest.approx(0.2)


def test_at_channel_is_inactive_for_the_evolved_one_dimensional_shock():
    original = run_normal_shock(mach=3.0, variant_name="original", nx=40, final_time=0.002, cfl=0.1)
    at_only = run_normal_shock(mach=3.0, variant_name="at_only", nx=40, final_time=0.002, cfl=0.1)

    np.testing.assert_allclose(at_only.state, original.state, rtol=0.0, atol=2.0e-13)
    assert original.metrics["transverse_velocity_max"] < 1.0e-14
    assert at_only.metrics["transverse_velocity_max"] < 1.0e-14


def test_legacy_runner_matches_the_explicit_finite_domain_method():
    legacy = run_normal_shock(
        mach=3.0,
        variant_name="original",
        nx=20,
        final_time=0.001,
        cfl=0.05,
    )
    explicit = run_normal_shock_with_method(
        NormalShockMethod(
            name="original",
            q_aa=13.2,
            q_at=0.0,
            flux_with_diagnostics=partial(
                proposed_cross_mode_flux_with_diagnostics,
                q_aa=13.2,
                q_at=0.0,
            ),
            dissipation=partial(
                proposed_cross_mode_dissipation,
                q_aa=13.2,
                q_at=0.0,
            ),
        ),
        3.0,
        nx=20,
        final_time=0.001,
        cfl=0.05,
    )

    np.testing.assert_array_equal(explicit.state, legacy.state)
    assert explicit.variant == legacy.variant
    assert explicit.metrics == legacy.metrics
    assert "acoustic_min_eigenvalue" not in legacy.metrics


def test_mach_10_fails_closed_outside_the_current_certified_domain():
    with pytest.raises(ValueError, match="M_star domain exceeded"):
        run_normal_shock(mach=10.0, variant_name="proposed", nx=40, final_time=0.001, cfl=0.05)


def test_suite_records_domain_rejection_without_losing_successful_runs():
    suite = run_normal_shock_suite(
        mach_values=(3.0, 10.0),
        variant_names=("original",),
        nx=20,
        final_time=0.001,
        cfl=0.05,
    )

    assert [entry.status for entry in suite] == ["completed", "failed"]
    assert suite[0].result is not None
    assert suite[1].result is None
    assert "M_star domain exceeded" in suite[1].error


def test_suite_export_writes_machine_readable_summary_profiles_and_figure(tmp_path):
    suite = run_normal_shock_suite(
        mach_values=(3.0,),
        variant_names=("original", "at_only"),
        nx=20,
        final_time=0.001,
        cfl=0.05,
    )

    paths = export_normal_shock_suite(suite, tmp_path)

    assert {path.name for path in paths} == {
        "normal_shock_summary.csv",
        "normal_shock_manifest.json",
        "normal_shock_M3_profiles.csv",
        "normal_shock_M3_profiles.png",
    }
    assert all(path.is_file() and path.stat().st_size > 0 for path in paths)
