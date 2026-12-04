"""Contract tests for the Double Shear Layer causal benchmark."""

from __future__ import annotations

import numpy as np
import pytest

from solver.core.euler import IdealGas, conservative_to_primitive
from solver.cases.double_shear_layer import (
    PRODUCTION_GRID,
    frozen_variants,
    initial_state,
    primitive_fields,
    protocol_manifest,
    validate_variant_lock,
)
from solver.diagnostics.double_shear_layer import (
    conserved_integrals,
    seeded_mode_amplitude,
    periodic_vorticity,
    vorticity_metrics,
)
from solver.experiments.double_shear_layer_causal import checkpoint_steps, launch_matrix


def test_initial_state_is_periodic_positive_and_finite() -> None:
    mesh, state = initial_state(n=PRODUCTION_GRID)
    primitive = conservative_to_primitive(state, IdealGas(gamma=1.4))
    assert mesh.shape == (128, 128)
    assert np.all(np.isfinite(state))
    assert float(np.min(primitive[..., 0])) > 0.0
    assert float(np.min(primitive[..., 3])) > 0.0
    edge = primitive_fields(np.array([0.0, 1.0]), np.array([0.25, 0.25]))
    assert np.allclose(edge[0], edge[1])


def test_recovered_shear_centres_and_perturbation_amplitude_are_correct() -> None:
    mesh, state = initial_state(n=128)
    primitive = conservative_to_primitive(state, IdealGas(gamma=1.4))
    y = mesh.ylim[0] + (np.arange(mesh.ny) + 0.5) * mesh.dy
    lower = int(np.argmin(np.abs(y - 0.25)))
    upper = int(np.argmin(np.abs(y - 0.75)))
    assert primitive[lower, 0, 1] == pytest.approx(0.0, abs=0.08)
    assert primitive[upper, 0, 1] == pytest.approx(0.0, abs=0.08)
    assert float(np.max(np.abs(primitive[..., 2]))) == pytest.approx(0.05, rel=2.0e-3)


def test_initial_mach_and_manifest_recover_historical_protocol() -> None:
    manifest = protocol_manifest()
    assert manifest["identity"] == "HISTORICAL_DOUBLE_SHEAR_LAYER_WITH_PROTOCOL_COMPLETION"
    assert manifest["initial_mach_max"] == pytest.approx(1.0e-3, rel=2.0e-3)
    assert manifest["time_integrator"] == "backward_euler_jfnk"
    assert manifest["frozen_variants"] == {
        "A_original": (13.2, 0.0),
        "B_reduced_qaa": (3.96, 0.0),
        "D_reduced_qaa_low_qat": (3.96, 0.396),
    }


def test_variant_lock_accepts_only_the_three_predeclared_runs() -> None:
    assert frozen_variants() == (
        ("A_original", 13.2, 0.0),
        ("B_reduced_qaa", 3.96, 0.0),
        ("D_reduced_qaa_low_qat", 3.96, 0.396),
    )
    validate_variant_lock("D_reduced_qaa_low_qat", 3.96, 0.396)
    with pytest.raises(ValueError, match="frozen"):
        validate_variant_lock("D_reduced_qaa_low_qat", 3.96, 1.188)


def test_integrals_vorticity_and_seeded_mode_are_finite_and_normalized() -> None:
    mesh, state = initial_state(n=32)
    gas = IdealGas(gamma=1.4)
    values = conserved_integrals(state, mesh, gas)
    primitive = conservative_to_primitive(state, gas)
    omega = periodic_vorticity(primitive[..., 1], primitive[..., 2], mesh)
    vort = vorticity_metrics(omega, mesh)
    mode = seeded_mode_amplitude(primitive[..., 2], mesh)
    assert values["mass"] == pytest.approx(1.0)
    assert values["kinetic_energy"] > 0.0
    assert values["transverse_kinetic_energy"] > 0.0
    assert vort["enstrophy"] > 0.0
    assert np.isfinite(vort["peak_abs_vorticity"])
    assert mode > 0.0


def test_runner_lock_has_one_common_clock_and_checkpoint_schedule() -> None:
    assert launch_matrix() == frozen_variants()
    assert checkpoint_steps(100) == (0, 10, 20, 40, 60, 80, 100)
