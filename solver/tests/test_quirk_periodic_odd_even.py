"""Tests for the frozen Quirk-type periodic odd-even protocol v1.0."""

from __future__ import annotations

import numpy as np
import pytest

from solver.experiments import quirk_periodic_odd_even as quirk


def test_cartesian_odd_even_volume_fraction_perturbation_changes_discrete_state():
    gas = quirk.IdealGas()

    unperturbed = quirk.quirk_initial_state(gas, epsilon=0.0)
    perturbed = quirk.quirk_initial_state(gas, epsilon=quirk.EPSILON)
    fronts = quirk.initial_front_positions(epsilon=quirk.EPSILON)

    assert perturbed.shape == (quirk.NY, quirk.NX, 4)
    assert not np.array_equal(perturbed, unperturbed)
    assert float(np.max(np.abs(perturbed - unperturbed))) > 0.0
    assert np.mean(fronts) == quirk.SHOCK_POSITION
    assert np.array_equal(np.sign(fronts - quirk.SHOCK_POSITION), (-1.0) ** np.arange(quirk.NY))


def test_shock_front_diagnostics_detects_uniform_and_alternating_fronts():
    x = np.arange(4, dtype=float) + 0.5
    uniform_density = np.array([[6.0, 6.0, 3.5, 1.0]] * 4)
    uniform = quirk.shock_front_diagnostics(uniform_density, x, rho_pre=1.0, rho_post=6.0)

    assert uniform["shock_front_rms"] == 0.0
    assert uniform["odd_even_mode_amplitude"] == 0.0
    assert uniform["high_ky_power"] == 0.0

    alternating_density = np.array(
        [[6.0, 6.0, 3.0, 1.0], [6.0, 6.0, 4.0, 1.0]] * 2
    )
    alternating = quirk.shock_front_diagnostics(
        alternating_density, x, rho_pre=1.0, rho_post=6.0
    )

    assert alternating["shock_front_rms"] > 0.0
    assert alternating["odd_even_mode_amplitude"] > 0.0
    assert alternating["high_ky_power"] > 0.0
    assert alternating["mean_shock_position"] == 2.5


def test_fixed_shock_zone_transverse_energy_uses_same_geometry_for_each_method():
    state = np.zeros((2, 4, 4))
    state[..., 0] = 2.0
    state[..., 2] = 2.0
    state[..., 3] = 10.0
    energy = quirk.transverse_kinetic_energy(
        state, np.array([1.5, 1.5]), dx=1.0, dy=1.0
    )

    assert energy == 8.0


def test_variant_runner_writes_identical_physical_time_checkpoints(monkeypatch, tmp_path):
    monkeypatch.setattr(quirk, "FINAL_TIME", 0.1)
    monkeypatch.setattr(quirk, "CHECKPOINT_TIMES", (0.0, 0.05, 0.1))

    row = quirk.run_variant(
        "A_original", 13.2, tmp_path, rhs_override=lambda state: np.zeros_like(state)
    )

    assert row["status"] == "COMPLETED"
    assert row["q_aa"] == 13.2
    assert row["q_at"] == 0.0
    assert row["checkpoint_times"] == [0.0, 0.05, 0.1]
    assert row["maximum_effective_cfl"] <= quirk.NOMINAL_CFL
    assert (tmp_path / "A_original" / "density_t000.050.npz").exists()
    assert (tmp_path / "A_original" / "checkpoints.jsonl").exists()


def _series(*, factor: float, thickness: float) -> list[dict[str, float]]:
    return [
        {
            "time": time,
            "shock_thickness": thickness,
            "shock_front_rms": factor * 1.0e-4,
            "max_abs_transverse_velocity": factor * 1.0e-5,
            "transverse_kinetic_energy": factor * 1.0e-8,
            "odd_even_mode_amplitude": factor * 1.0e-4,
            "high_ky_power": factor * 1.0e-8,
        }
        for time in (0.0, 50.0, 100.0)
    ]


def test_pair_decision_passes_only_for_sharper_and_sustained_less_stable_b():
    decision = quirk.compare_variants(
        _series(factor=1.0, thickness=4.0), _series(factor=2.0, thickness=3.0)
    )

    assert decision["causal_gate_status"] == "CAUSAL_GATE_PASSED"
    assert decision["q_at_scan_permitted"] is False
    assert len(decision["sustained_degraded_metrics"]) >= 3


def test_pair_decision_stops_negative_or_ambiguous_without_stability_separation():
    decision = quirk.compare_variants(
        _series(factor=1.0, thickness=4.0), _series(factor=1.0, thickness=3.0)
    )

    assert decision["causal_gate_status"] == "NEGATIVE_OR_AMBIGUOUS_STOP"
    assert decision["q_at_scan_permitted"] is False
