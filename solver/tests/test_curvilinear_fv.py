import numpy as np

from solver.core.curvilinear_fv import curvilinear_rhs
from solver.core.curvilinear_mesh import OGridMesh
from solver.core.euler import IdealGas, primitive_to_conservative
from solver.core.time_integrator import advance_ssp_rk3_fixed_dt
from solver.fluxes.rusanov import rusanov_flux


def test_curvilinear_rhs_cancels_for_constant_state_with_matching_boundary_states():
    gas = IdealGas()
    mesh = OGridMesh(nr=3, ntheta=8)
    primitive = np.array([1.0, 0.3, -0.1, 1.0])
    state = np.broadcast_to(primitive_to_conservative(primitive, gas), mesh.shape + (4,)).copy()

    rhs = curvilinear_rhs(state, mesh, lambda u, n, g: u, primitive, rusanov_flux, gas)

    np.testing.assert_allclose(rhs, 0.0, atol=1e-12)


def test_fixed_step_ssp_rk3_reaches_exact_final_time_without_cfl_recomputation():
    gas = IdealGas()
    initial = primitive_to_conservative(np.array([[[1.0, 0.0, 0.0, 1.0]]]), gas)

    state, history = advance_ssp_rk3_fixed_dt(initial, 0.2, 0.1, lambda u: np.zeros_like(u), gas)

    np.testing.assert_allclose(state, initial)
    assert history.times == [0.0, 0.1, 0.2]
