import numpy as np

from solver.core.boundary import Boundary, BoundarySet
from solver.core.euler import IdealGas, assert_physical, conservative_to_primitive, primitive_to_conservative
from solver.core.mesh import CartesianMesh
from solver.core.time_integrator import advance_ssp_rk3
from solver.fluxes.rusanov import rusanov_flux


def test_sod_wave_order_and_positive_state_at_t_0_2():
    gas = IdealGas()
    mesh = CartesianMesh(nx=200, ny=1)
    x = (np.arange(mesh.nx) + 0.5) * mesh.dx
    primitive = np.empty((1, mesh.nx, 4))
    primitive[..., 0] = np.where(x < 0.5, 1.0, 0.125)
    primitive[..., 1] = 0.0
    primitive[..., 2] = 0.0
    primitive[..., 3] = np.where(x < 0.5, 1.0, 0.1)
    initial = primitive_to_conservative(primitive, gas)
    boundaries = BoundarySet(
        x_lower=Boundary("outflow"),
        x_upper=Boundary("outflow"),
        y_lower=Boundary("periodic"),
        y_upper=Boundary("periodic"),
    )

    final, _ = advance_ssp_rk3(initial, 0.2, mesh, boundaries, rusanov_flux, gas, cfl=0.4)
    assert_physical(final, gas)
    solution = conservative_to_primitive(final, gas)[0]
    density, velocity, pressure = solution[:, 0], solution[:, 1], solution[:, 3]

    def at(position: float) -> int:
        return int(np.argmin(np.abs(x - position)))

    assert density[at(0.10)] > 0.99
    assert density[at(0.30)] < 0.95
    assert 0.25 < pressure[at(0.50)] < 0.40
    assert velocity[at(0.50)] > 0.5
    assert density[at(0.70)] > 0.20
    assert pressure[at(0.70)] > pressure[at(0.92)]
    assert density[at(0.92)] < 0.14
