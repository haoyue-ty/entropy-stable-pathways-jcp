import numpy as np
import pytest

from solver.core.boundary import Boundary, BoundarySet
from solver.core.euler import IdealGas, assert_physical, primitive_to_conservative
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.core.time_integrator import advance_ssp_rk3
from solver.fluxes.hllc import hllc_flux
from solver.fluxes.hlle import hlle_flux
from solver.fluxes.roe import roe_flux


FLUXES = [roe_flux, hlle_flux, hllc_flux]


@pytest.mark.parametrize("flux", FLUXES, ids=["roe", "hlle", "hllc"])
def test_classic_fluxes_have_zero_rhs_for_2d_periodic_constant_state(flux):
    gas = IdealGas()
    mesh = CartesianMesh(nx=8, ny=5)
    cell = primitive_to_conservative(np.array([1.0, 0.6, -0.4, 1.0]), gas)
    state = np.broadcast_to(cell, mesh.shape + (4,)).copy()

    np.testing.assert_allclose(finite_volume_rhs(state, mesh, BoundarySet.periodic(), flux, gas), 0.0, atol=1.0e-13)


@pytest.mark.parametrize("flux", FLUXES, ids=["roe", "hlle", "hllc"])
def test_classic_fluxes_keep_sod_state_physical_at_t_0_2(flux):
    gas = IdealGas()
    mesh = CartesianMesh(nx=200, ny=1)
    x = (np.arange(mesh.nx) + 0.5) * mesh.dx
    primitive = np.empty((1, mesh.nx, 4))
    primitive[..., 0] = np.where(x < 0.5, 1.0, 0.125)
    primitive[..., 1:3] = 0.0
    primitive[..., 3] = np.where(x < 0.5, 1.0, 0.1)
    boundaries = BoundarySet(Boundary("outflow"), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))

    final, _ = advance_ssp_rk3(primitive_to_conservative(primitive, gas), 0.2, mesh, boundaries, flux, gas, cfl=0.3)

    assert_physical(final, gas)


def test_hlle_completes_short_mach_3_normal_shock_without_fallback():
    gas = IdealGas()
    mesh = CartesianMesh(nx=100, ny=1)
    mach = 3.0
    rho_l, pressure_l = 1.0, 1.0
    sound_l = np.sqrt(gas.gamma * pressure_l / rho_l)
    velocity_l = mach * sound_l
    density_ratio = (gas.gamma + 1.0) * mach**2 / ((gas.gamma - 1.0) * mach**2 + 2.0)
    pressure_ratio = 1.0 + 2.0 * gas.gamma * (mach**2 - 1.0) / (gas.gamma + 1.0)
    x = (np.arange(mesh.nx) + 0.5) * mesh.dx
    primitive = np.empty((1, mesh.nx, 4))
    primitive[..., 0] = np.where(x < 0.5, rho_l, rho_l * density_ratio)
    primitive[..., 1] = np.where(x < 0.5, velocity_l, velocity_l / density_ratio)
    primitive[..., 2] = 0.0
    primitive[..., 3] = np.where(x < 0.5, pressure_l, pressure_l * pressure_ratio)
    boundaries = BoundarySet(Boundary("inflow", primitive[0, 0]), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))

    final, _ = advance_ssp_rk3(primitive_to_conservative(primitive, gas), 0.01, mesh, boundaries, hlle_flux, gas, cfl=0.2)

    assert_physical(final, gas)
