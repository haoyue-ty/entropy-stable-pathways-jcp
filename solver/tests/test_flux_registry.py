"""Focused API-lock tests for the existing external flux registry."""

from __future__ import annotations

import json

import numpy as np
import pytest

from solver.core.euler import IdealGas, normal_flux, primitive_to_conservative
from solver.fluxes.ausm_plus_up import AUSMPlusUpConfig
from solver.fluxes.chandrashekar_es import chandrashekar_ec_ev_llf_flux
from solver.fluxes.hllc import hllc_flux
from solver.fluxes.hlle import hlle_flux
from solver.fluxes.hllemcc import hllemcc_flux
from solver.fluxes.registry import available_method_ids, get_flux, get_metadata
from solver.fluxes.roe import roe_flux
from solver.fluxes.rusanov import rusanov_flux


EXPECTED_METHODS = (
    "roe_hh",
    "hlle",
    "hllc",
    "hllemcc",
    "ausm_plus_up",
    "chandrashekar_ec_ev_llf",
    "rusanov",
)
EXPECTED_FLUXES = {
    "roe_hh": roe_flux,
    "hlle": hlle_flux,
    "hllc": hllc_flux,
    "hllemcc": hllemcc_flux,
    "chandrashekar_ec_ev_llf": chandrashekar_ec_ev_llf_flux,
    "rusanov": rusanov_flux,
}


def _states(gas: IdealGas) -> tuple[np.ndarray, np.ndarray]:
    left = primitive_to_conservative(np.array([1.0, 0.75, -0.2, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.4, -0.25, 0.3, 0.35]), gas)
    return left, right


def _stationary_mach_three_shock(gas: IdealGas) -> tuple[np.ndarray, np.ndarray]:
    """Return a normal-shock pair whose physical x-fluxes satisfy RH exactly."""

    gamma = gas.gamma
    mach = 3.0
    rho_left, pressure_left = 1.0, 1.0
    sound_left = np.sqrt(gamma * pressure_left / rho_left)
    velocity_left = mach * sound_left
    density_ratio = ((gamma + 1.0) * mach * mach) / ((gamma - 1.0) * mach * mach + 2.0)
    pressure_ratio = 1.0 + 2.0 * gamma * (mach * mach - 1.0) / (gamma + 1.0)
    rho_right = rho_left * density_ratio
    pressure_right = pressure_left * pressure_ratio
    velocity_right = rho_left * velocity_left / rho_right
    return (
        primitive_to_conservative(np.array([rho_left, velocity_left, 0.0, pressure_left]), gas),
        primitive_to_conservative(np.array([rho_right, velocity_right, 0.0, pressure_right]), gas),
    )


def test_registry_exposes_only_registered_canonical_method_ids():
    assert available_method_ids() == EXPECTED_METHODS


@pytest.mark.parametrize(("method_id", "expected_flux"), EXPECTED_FLUXES.items())
def test_get_flux_returns_the_existing_implementation(method_id, expected_flux):
    assert get_flux(method_id) is expected_flux


def test_configured_ausm_plus_up_is_registered_without_a_global_reference_mach():
    gas = IdealGas()
    state, _ = _states(gas)

    with pytest.raises(ValueError, match="explicit AUSMPlusUpConfig"):
        get_flux("ausm_plus_up")
    flux = get_flux("ausm_plus_up", config=AUSMPlusUpConfig(reference_mach=0.3))

    np.testing.assert_allclose(flux(state, state, np.array([0.6, 0.8]), gas), normal_flux(state, np.array([0.6, 0.8]), gas))


@pytest.mark.parametrize("ambiguous_id", ("Roe-HH", "roe", "roe_hh ", "ausm_test", "HLLEMCC"))
def test_get_flux_rejects_aliases_and_unregistered_methods(ambiguous_id):
    with pytest.raises(KeyError, match="unknown flux method"):
        get_flux(ambiguous_id)


@pytest.mark.parametrize("method_id", EXPECTED_METHODS)
def test_metadata_is_frozen_and_json_serializable(method_id):
    metadata = get_metadata(method_id)

    assert metadata.method_id == method_id
    assert metadata.standard_settings
    assert json.loads(json.dumps(metadata.to_dict())) == metadata.to_dict()
    with pytest.raises((AttributeError, TypeError)):
        metadata.display_name = "mutated"  # type: ignore[misc]


@pytest.mark.parametrize("method_id", EXPECTED_METHODS)
def test_metadata_standard_settings_are_immutable(method_id):
    with pytest.raises(TypeError):
        get_metadata(method_id).standard_settings["new_setting"] = "forbidden"  # type: ignore[index]


def test_metadata_records_the_existing_variant_definitions():
    assert "Harten-Hyman" in get_metadata("roe_hh").standard_settings["entropy_fix"]
    assert "Davis left/right acoustic signal-speed bounds" == get_metadata("hlle").standard_settings["wave_speeds"]
    assert "Davis left/right acoustic signal-speed bounds" == get_metadata("hllc").standard_settings["wave_speeds"]
    assert "Einfeldt Roe-plus-endpoint acoustic bounds including zero" == get_metadata("hllemcc").standard_settings["wave_speeds"]
    assert "Kemm (2018) Eq. 15 original Einfeldt S_L/S_R coefficient" == get_metadata("hllemcc").standard_settings["hllem_correction"]
    assert "0.33" == get_metadata("hllemcc").standard_settings["alpha"]
    assert "0.33" == get_metadata("hllemcc").standard_settings["beta"]
    assert "0.01" == get_metadata("hllemcc").standard_settings["epsilon"]
    assert "project protocol: abs(Roe-averaged normal velocity) / Roe-averaged sound speed" == get_metadata("hllemcc").standard_settings["directional_mach"]
    assert get_metadata("ausm_plus_up").standard_settings["configuration"] == "explicit AUSMPlusUpConfig(reference_mach, mode); no registry default"
    assert get_metadata("ausm_plus_up").standard_settings["critical_speed"] == "Liou (2006) Eq. 30 one-sided max(a*_L,u_L), max(a*_R,-u_R)"
    entropy_metadata = get_metadata("chandrashekar_ec_ev_llf")
    assert entropy_metadata.display_name == "Chandrashekar EC+EV-LLF"
    assert entropy_metadata.canonical_source_name == "KEP-ES(Rus)"
    assert entropy_metadata.dissipation_family == "entropy-variable matrix Rusanov"
    assert entropy_metadata.conservative_variable_rusanov is False
    assert "Chandrashekar KEP-ES(Rus)" in entropy_metadata.manuscript_labels
    assert "local maximum acoustic speed" in get_metadata("rusanov").standard_settings["dissipation_speed"]


@pytest.mark.parametrize("method_id", EXPECTED_METHODS)
def test_registered_flux_matches_physical_flux_for_equal_states(method_id):
    gas = IdealGas()
    state, _ = _states(gas)
    normal = np.array([0.6, 0.8])

    config = AUSMPlusUpConfig(reference_mach=0.3) if method_id == "ausm_plus_up" else None
    np.testing.assert_allclose(get_flux(method_id, config=config)(state, state, normal, gas), normal_flux(state, normal, gas))


@pytest.mark.parametrize("method_id", EXPECTED_METHODS)
def test_registered_flux_is_antisymmetric_under_normal_reversal_and_state_swap(method_id):
    gas = IdealGas()
    left, right = _states(gas)
    normal = np.array([0.6, 0.8])
    config = AUSMPlusUpConfig(reference_mach=0.3) if method_id == "ausm_plus_up" else None
    flux = get_flux(method_id, config=config)

    np.testing.assert_allclose(flux(left, right, normal, gas), -flux(right, left, -normal, gas))


def test_rankine_hugoniot_shock_pair_has_matching_physical_fluxes():
    gas = IdealGas()
    left, right = _stationary_mach_three_shock(gas)

    np.testing.assert_allclose(normal_flux(left, np.array([1.0, 0.0]), gas), normal_flux(right, np.array([1.0, 0.0]), gas))


@pytest.mark.parametrize("method_id", EXPECTED_METHODS)
def test_registered_flux_is_finite_for_a_rankine_hugoniot_shock_pair(method_id):
    gas = IdealGas()
    left, right = _stationary_mach_three_shock(gas)

    config = AUSMPlusUpConfig(reference_mach=3.0) if method_id == "ausm_plus_up" else None
    assert np.all(np.isfinite(get_flux(method_id, config=config)(left, right, np.array([1.0, 0.0]), gas)))
