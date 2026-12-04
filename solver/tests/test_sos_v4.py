import numpy as np
import pytest
from solver.core.euler import IdealGas, normal_flux, primitive_to_conservative
from solver.fluxes.sos_v4 import _sos_d0_square_root, sos_v4_dissipation, sos_v4_entropy_metric, sos_v4_flux, sos_v4_flux_with_diagnostics

def test_sos_v4_equals_physical_flux_for_equal_states():
    gas=IdealGas(); state=primitive_to_conservative(np.array([1.,.4,-.2,1.]),gas); n=np.array([.6,.8])
    np.testing.assert_allclose(sos_v4_flux(state,state,n,gas),normal_flux(state,n,gas))

def test_sos_v4_dissipation_is_symmetric_positive_semidefinite():
    gas=IdealGas(); l=primitive_to_conservative(np.array([1.,.2,0.,1.]),gas); r=primitive_to_conservative(np.array([.8,-.1,.1,.7]),gas)
    d,_=sos_v4_dissipation(l,r,np.array([1.,0.]),gas)
    np.testing.assert_allclose(d,d.T,atol=1e-13); assert np.linalg.eigvalsh(d).min() >= -1e-12

def test_sos_v4_rejects_states_outside_omega_5():
    gas=IdealGas(); l=primitive_to_conservative(np.array([1.,6.,0.,1.]),gas); r=l.copy()
    with pytest.raises(ValueError,match="M_star"): sos_v4_flux(l,r,np.array([1.,0.]),gas)


def test_sos_v4_entropy_metric_uses_square_root_density_prefactor():
    gas = IdealGas()
    state = primitive_to_conservative(np.array([4.0, 0.0, 0.0, 4.0 / gas.gamma]), gas)

    metric = sos_v4_entropy_metric(state, state, gas)

    np.testing.assert_allclose(metric[0, 0], np.sqrt(4.0 / gas.gamma))


def test_sos_d0_square_root_reconstructs_batched_noncommuting_kernel():
    m = np.array([0.0, 0.7, 3.0])
    mu = np.array([0.0, 0.2, -2.0])
    root = _sos_d0_square_root(m, mu)
    reconstructed = root @ np.swapaxes(root, -1, -2)
    theta = m * np.sqrt(1.0 + (1.0 - m) ** 2)
    d = 0.5 * m * (1.0 - m)
    expected = np.zeros((3, 4, 4))
    expected[:, 0, 0] = theta + d
    expected[:, 0, 1] = mu
    expected[:, 1, 0] = mu
    expected[:, 1, 1] = theta - d
    expected[:, 2, 2] = m
    expected[:, 3, 3] = m
    np.testing.assert_allclose(reconstructed, expected, atol=1e-12)


def test_sos_v4_flux_with_diagnostics_returns_the_same_flux_and_local_mach():
    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.2, 0.0, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.8, -0.1, 0.1, 0.7]), gas)

    flux, diagnostics = sos_v4_flux_with_diagnostics(left, right, np.array([1.0, 0.0]), gas)

    np.testing.assert_allclose(flux, sos_v4_flux(left, right, np.array([1.0, 0.0]), gas))
    assert diagnostics["m"] >= 0.0


def test_sos_v4_accepts_one_varying_unit_normal_per_face():
    gas = IdealGas()
    states = primitive_to_conservative(np.array([[1.0, 0.2, 0.0, 1.0], [1.0, 0.0, 0.2, 1.0]]), gas)
    normals = np.array([[1.0, 0.0], [0.0, 1.0]])

    flux = sos_v4_flux(states, states, normals, gas)

    np.testing.assert_allclose(flux[0], normal_flux(states[0], normals[0], gas))
    np.testing.assert_allclose(flux[1], normal_flux(states[1], normals[1], gas))
