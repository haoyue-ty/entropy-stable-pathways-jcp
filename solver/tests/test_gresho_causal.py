import numpy as np
import pytest

from solver.core.entropy import entropy_variables
from solver.core.euler import IdealGas, assert_physical, pressure, primitive_to_conservative
from solver.core.mesh import CartesianMesh
from solver.diagnostics.gresho_causal import (
    activation_metrics,
    directional_anisotropy,
    exact_gresho_fields,
    gresho_initial_state,
    periodic_vorticity,
    preservation_metrics,
    pressure_profile,
    radial_profile,
    tangential_velocity,
    validate_variant_lock,
    vortex_center,
    vorticity_metrics,
    vorticity_spectrum,
)
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_dissipation


def test_pressure_profile_is_continuous_at_both_interfaces():
    epsilon = 1.0e-9

    for radius in (0.2, 0.4):
        left = pressure_profile(radius - epsilon)
        right = pressure_profile(radius + epsilon)
        assert left == pytest.approx(right, abs=2.0e-8)


def test_tangential_velocity_has_exact_interface_and_outer_values():
    radii = np.array([0.0, 0.2, 0.4, 0.6])

    assert tangential_velocity(radii) == pytest.approx([0.0, 1.0, 0.0, 0.0])


def test_zero_radius_field_is_finite_and_has_zero_radial_velocity():
    mesh = CartesianMesh(nx=3, ny=3)

    fields = exact_gresho_fields(mesh, mach=1.0e-3, gas=IdealGas())

    assert all(np.all(np.isfinite(values)) for values in fields.values())
    assert fields["r"][1, 1] == pytest.approx(0.0)
    assert fields["u"][1, 1] == pytest.approx(0.0)
    assert fields["v"][1, 1] == pytest.approx(0.0)
    assert np.max(np.abs(fields["u_r"])) < 1.0e-14


def test_initial_state_is_positive_and_has_expected_shape():
    gas = IdealGas()

    mesh, state = gresho_initial_state(n=8, mach=1.0e-3, gas=gas)

    assert mesh.shape == (8, 8)
    assert state.shape == (8, 8, 4)
    assert_physical(state, gas)
    assert np.min(state[..., 0]) > 0.0
    assert np.min(pressure(state, gas)) > 0.0


@pytest.mark.parametrize("radius", [0.05, 0.12, 0.27, 0.35, 0.45])
def test_pressure_profile_satisfies_radial_balance_away_from_interfaces(radius):
    step = 1.0e-6
    derivative = (
        pressure_profile(radius + step, mach=0.1) - pressure_profile(radius - step, mach=0.1)
    ) / (2.0 * step)
    expected = tangential_velocity(radius) ** 2 / radius

    assert derivative == pytest.approx(expected, rel=2.0e-7, abs=2.0e-8)


@pytest.mark.parametrize(
    ("name", "q_aa", "q_at"),
    [
        ("A_original", 13.2, 0.0),
        ("B_reduced_qaa", 3.96, 0.0),
        ("D_reduced_qaa_low_qat", 3.96, 0.396),
    ],
)
def test_variant_lock_accepts_exact_predeclared_variants(name, q_aa, q_at):
    assert validate_variant_lock(name, q_aa, q_at) is None


@pytest.mark.parametrize(
    ("name", "q_aa", "q_at"),
    [
        ("A", 13.2, 0.0),
        ("A_original", 13.2000000001, 0.0),
        ("B_reduced_qaa", 3.96, 0.396),
        ("C", 3.96, 1.188),
    ],
)
def test_variant_lock_rejects_every_alternative(name, q_aa, q_at):
    with pytest.raises(ValueError, match="frozen Gresho variant"):
        validate_variant_lock(name, q_aa, q_at)


def test_periodic_vorticity_uses_wrapped_central_differences_at_boundaries():
    mesh = CartesianMesh(nx=32, ny=32)
    x = (np.arange(mesh.nx) + 0.5) * mesh.dx
    y = (np.arange(mesh.ny) + 0.5) * mesh.dy
    xx, yy = np.meshgrid(x, y)
    u = np.sin(2.0 * np.pi * yy)
    v = np.sin(2.0 * np.pi * xx)
    discrete_wave_number = np.sin(2.0 * np.pi * mesh.dx) / mesh.dx
    expected = discrete_wave_number * (np.cos(2.0 * np.pi * xx) - np.cos(2.0 * np.pi * yy))

    assert periodic_vorticity(u, v, mesh) == pytest.approx(expected, abs=2.0e-13)


def test_preservation_profiles_convert_cartesian_velocity_to_radial_and_tangential():
    mesh = CartesianMesh(nx=2, ny=2)
    x = (np.arange(mesh.nx) + 0.5) * mesh.dx
    y = (np.arange(mesh.ny) + 0.5) * mesh.dy
    xx, yy = np.meshgrid(x, y)
    dx, dy = xx - 0.5, yy - 0.5
    radius = np.hypot(dx, dy)
    u = 2.0 * dx / radius - 3.0 * dy / radius
    v = 2.0 * dy / radius + 3.0 * dx / radius
    primitive = np.stack((np.ones_like(u), u, v, np.ones_like(u)), axis=-1)
    state = primitive_to_conservative(primitive, IdealGas())

    metrics = preservation_metrics(state, state, mesh, IdealGas())

    assert metrics["radius"] == pytest.approx(radius)
    assert metrics["u_r"] == pytest.approx(np.full(mesh.shape, 2.0))
    assert metrics["v_theta"] == pytest.approx(np.full(mesh.shape, 3.0))


def test_preservation_metrics_use_unit_area_cell_weighted_integrals_for_uniform_field():
    mesh = CartesianMesh(nx=4, ny=4)
    primitive = np.zeros(mesh.shape + (4,))
    primitive[..., 0] = 2.0
    primitive[..., 1] = 1.0
    primitive[..., 3] = 5.0
    state = primitive_to_conservative(primitive, IdealGas())

    metrics = preservation_metrics(state, state, mesh, IdealGas())

    assert metrics["kinetic_energy_global"] == pytest.approx(1.0)
    assert metrics["kinetic_energy_vortex"] == pytest.approx(0.75)
    assert metrics["kinetic_energy_global_normalized"] == pytest.approx(1.0)
    assert metrics["kinetic_energy_vortex_normalized"] == pytest.approx(1.0)
    assert metrics["angular_momentum_global"] == pytest.approx(0.0, abs=1.0e-15)
    assert metrics["angular_momentum_vortex"] == pytest.approx(0.0, abs=1.0e-15)
    assert metrics["velocity_l1"] == pytest.approx(0.0)
    assert metrics["velocity_l2"] == pytest.approx(0.0)
    assert metrics["velocity_linf"] == pytest.approx(0.0)
    assert metrics["pressure_l1"] == pytest.approx(0.0)
    assert metrics["pressure_l2"] == pytest.approx(0.0)
    assert metrics["pressure_linf"] == pytest.approx(0.0)
    assert metrics["pressure_max_drift"] == pytest.approx(0.0)
    assert metrics["rho_min"] == pytest.approx(2.0)
    assert metrics["p_min"] == pytest.approx(5.0)


def test_radial_profile_reports_counts_means_stds_and_safe_empty_bins():
    values = np.array([1.0, 3.0, 5.0, 7.0])
    radii = np.array([0.05, 0.15, 0.25, 0.35])
    edges = np.array([0.0, 0.2, 0.3, 0.5, 0.6])

    profile = radial_profile(values, radii, bin_edges=edges)

    assert profile["counts"].tolist() == [2, 1, 1, 0]
    assert profile["means"][:3] == pytest.approx([2.0, 5.0, 7.0])
    assert profile["standard_deviations"][:3] == pytest.approx([1.0, 0.0, 0.0])
    assert np.isnan(profile["means"][3])
    assert np.isnan(profile["standard_deviations"][3])
    assert profile["bin_centres"] == pytest.approx([0.1, 0.25, 0.4, 0.55])


def test_vorticity_metrics_use_unit_area_enstrophy_and_retain_profile_values():
    mesh = CartesianMesh(nx=32, ny=32)
    x = (np.arange(mesh.nx) + 0.5) * mesh.dx
    xx = np.broadcast_to(x, mesh.shape)
    u = np.zeros(mesh.shape)
    v = np.sin(2.0 * np.pi * xx)
    expected = periodic_vorticity(u, v, mesh)
    _, yy = np.meshgrid(x, x)
    radii = np.hypot(xx - 0.5, yy - 0.5)
    vortex = radii < 0.4

    metrics = vorticity_metrics(u, v, mesh)

    assert metrics["peak_abs_vorticity"] == pytest.approx(np.max(np.abs(expected)))
    assert metrics["vorticity_rms"] == pytest.approx(np.sqrt(np.mean(expected**2)))
    assert metrics["enstrophy_global"] == pytest.approx(0.5 * np.sum(expected**2) * mesh.dx * mesh.dy)
    assert metrics["enstrophy_vortex"] == pytest.approx(
        0.5 * np.sum(expected[vortex] ** 2) * mesh.dx * mesh.dy
    )
    assert metrics["vorticity"] == pytest.approx(expected)
    assert metrics["radius"] == pytest.approx(radii)


def test_vortex_center_is_vorticity_squared_centroid_inside_fixed_radius():
    mesh = CartesianMesh(nx=5, ny=5)
    vorticity = np.zeros(mesh.shape)
    vorticity[2, 2] = 1.0
    vorticity[2, 3] = 2.0
    vorticity[4, 4] = 100.0

    centre = vortex_center(vorticity, mesh)

    assert centre == pytest.approx([0.66, 0.5])


def test_vorticity_spectrum_is_normalized_and_parseval_consistent():
    mesh = CartesianMesh(nx=16, ny=16)
    x_index = np.arange(mesh.nx)
    field = np.broadcast_to(np.cos(2.0 * np.pi * 3.0 * x_index / mesh.nx), mesh.shape)

    result = vorticity_spectrum(field, mesh)

    assert np.sum(result["spectrum"]) == pytest.approx(1.0)
    assert result["total_power"] == pytest.approx(np.mean(field**2))
    assert result["spectrum"][0, 3] == pytest.approx(0.5)
    assert result["spectrum"][0, -3] == pytest.approx(0.5)


def test_directional_anisotropy_is_radial_bin_angular_variance():
    values = np.array([1.0, 3.0, 5.0, 5.0])
    radii = np.array([0.05, 0.15, 0.25, 0.27])

    result = directional_anisotropy(values, radii, bin_edges=np.array([0.0, 0.2, 0.3, 0.4]))

    assert result["counts"].tolist() == [2, 2, 0]
    assert result["angular_variance"][:2] == pytest.approx([1.0, 0.0])
    assert np.isnan(result["angular_variance"][2])
    assert result["mean_angular_variance"] == pytest.approx(0.5)
    assert result["anisotropy_rms"] == pytest.approx(np.sqrt(0.5))


def test_activation_metrics_match_real_cross_mode_psd_and_entropy_production():
    gas = IdealGas()
    left_primitive = np.array(
        [[1.0, 0.010, 0.020, 1.00], [0.98, -0.008, 0.012, 0.99]]
    )
    right_primitive = np.array(
        [[1.01, -0.005, -0.010, 1.02], [1.02, 0.006, -0.015, 1.01]]
    )
    left = primitive_to_conservative(left_primitive, gas)
    right = primitive_to_conservative(right_primitive, gas)
    normal = np.array([1.0, 0.0])
    q_aa, q_at = 3.96, 0.396
    full, info = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=q_aa, q_at=q_at)
    base, _ = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=0.0, q_at=0.0)
    acoustic, _ = proposed_cross_mode_dissipation(left, right, normal, gas, q_aa=q_aa, q_at=0.0)
    jump = entropy_variables(right, gas) - entropy_variables(left, gas)
    production = np.einsum("...i,...ij,...j->...", jump, full, jump)
    base_production = np.einsum("...i,...ij,...j->...", jump, base, jump)
    acoustic_production = np.einsum("...i,...ij,...j->...", jump, acoustic, jump)
    opportunity = np.asarray(info["chi_a"]) * np.asarray(info["j"][2]) ** 2

    metrics = activation_metrics(left, right, normal, gas, q_aa=q_aa, q_at=q_at)

    assert metrics["A_at_max"] == pytest.approx(np.max(opportunity))
    assert metrics["A_at_int"] == pytest.approx(np.sum(opportunity))
    assert metrics["D_at"] == pytest.approx(np.sum(production - acoustic_production))
    assert metrics["D_aa"] == pytest.approx(np.sum(acoustic_production - base_production))
    assert metrics["minimum_entropy_production"] == pytest.approx(np.min(production))
    assert metrics["minimum_psd_eigenvalue"] == pytest.approx(np.min(np.linalg.eigvalsh(full)))
    assert metrics["A_at_max"] > 0.0
    assert metrics["A_at_int"] > 0.0
    assert metrics["D_at"] > 0.0
    assert metrics["D_aa"] > 0.0
    assert metrics["minimum_entropy_production"] >= -1.0e-13
    assert metrics["minimum_psd_eigenvalue"] >= -1.0e-13
