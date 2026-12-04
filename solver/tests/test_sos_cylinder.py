import numpy as np
import pytest

from solver.cases.sos_mach3_cylinder import run_mach3_cylinder
from solver.core.curvilinear_mesh import OGridMesh
from solver.core.euler import IdealGas, primitive_to_conservative
from solver.diagnostics.cylinder import (
    bow_shock_front_diagnostics,
    centerline_bow_shock_metrics,
    historical_front_hf_rms_from_samples,
    local_bow_shock_crossing,
)


def test_centerline_bow_shock_metrics_return_nan_when_no_pressure_jump_exists():
    gas = IdealGas()
    mesh = OGridMesh(nr=4, ntheta=16)
    state = np.broadcast_to(primitive_to_conservative(np.array([1.0, 0.0, 0.0, 1.0]), gas), mesh.shape + (4,)).copy()

    metrics = centerline_bow_shock_metrics(state, mesh, gas)

    assert np.isnan(metrics["standoff_distance"])
    assert np.isnan(metrics["shock_width_10_90"])


def test_mach3_cylinder_short_run_is_physical_and_domain_compliant():
    result = run_mach3_cylinder(nr=4, ntheta=16, final_time=1.0e-3)

    assert result["rho_min"] > 0.0
    assert result["p_min"] > 0.0
    assert result["m_max"] <= 5.0


def test_local_bow_shock_selector_anchors_p50_and_rejects_remote_d5_crossing():
    radius = np.arange(12.0)
    # The physical front is the steep 10 -> 1 transition near r=3.  The
    # weak downstream excursion crosses p10 again; an independently chosen
    # last p10 crossing would therefore manufacture a large width.
    pressure = np.array([10.0, 10.0, 10.0, 5.5, 1.0, 2.0, 3.0, 4.0, 3.0, 2.0, 1.5, 2.0])

    selected = local_bow_shock_crossing(radius, pressure, far_pressure=1.0)

    assert selected["p50"] == 3.0
    assert selected["p90"] == 2.2
    assert selected["p10"] == 3.8
    assert selected["width"] == pytest.approx(1.6)
    assert len(selected["candidates"]["p10"]) > 1
    assert selected["selected_pair"] == {"p90": 2.2, "p10": 3.8}


def test_historical_front_hf_rms_removes_exact_quadratic_trend_before_three_point_high_pass():
    angles = np.linspace(np.pi - np.deg2rad(12.0), np.pi + np.deg2rad(12.0), 8)
    shifted = angles - np.pi
    fronts = 1.25 + 0.4 * shifted - 0.2 * shifted * shifted

    diagnostic = historical_front_hf_rms_from_samples(angles, fronts, np.full(8, 0.05))

    assert diagnostic["rms_local_radial_cells"] == 0.0
    np.testing.assert_allclose(diagnostic["high_pass_residual"], 0.0, atol=1.0e-14)


def test_historical_front_hf_rms_unwraps_the_upstream_pi_branch_before_quadratic_fit():
    unwrapped = np.linspace(np.pi - np.deg2rad(12.0), np.pi + np.deg2rad(12.0), 8)
    fronts = 1.25 + 0.4 * (unwrapped - np.pi) - 0.2 * (unwrapped - np.pi) ** 2
    wrapped = np.angle(np.exp(1j * unwrapped))

    diagnostic = historical_front_hf_rms_from_samples(wrapped, fronts, np.full(8, 0.05))

    assert diagnostic["rms_local_radial_cells"] == 0.0


def test_bow_shock_front_diagnostics_uses_eight_upstream_radial_rays():
    gas = IdealGas()
    mesh = OGridMesh(nr=16, ntheta=128)
    radius = np.linalg.norm(mesh.cell_centers, axis=-1)
    angle = np.arctan2(mesh.cell_centers[..., 1], mesh.cell_centers[..., 0])
    front_radius = 0.9 + 0.03 * (np.unwrap(angle, axis=1) - np.pi) ** 2
    primitive = np.zeros(mesh.shape + (4,))
    primitive[..., 0] = 1.0
    primitive[..., 3] = 1.0 + 9.0 / (1.0 + np.exp(30.0 * (radius - front_radius)))
    state = primitive_to_conservative(primitive, gas)

    diagnostic = bow_shock_front_diagnostics(state, mesh, gas, far_pressure=1.0)

    assert diagnostic["ray_angles"].shape == (8,)
    assert diagnostic["front_radii"].shape == (8,)
    assert np.all(np.isfinite(diagnostic["front_radii"]))
    assert diagnostic["rms_local_radial_cells"] >= 0.0
