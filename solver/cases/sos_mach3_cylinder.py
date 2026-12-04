"""Mach-3 inviscid cylinder on the paper's body-fitted O-grid protocol."""

from __future__ import annotations

import numpy as np

from solver.cases._sos import audited_flux
from solver.core.curvilinear_boundary import reflect_slip_state
from solver.core.curvilinear_fv import curvilinear_initial_timestep, curvilinear_rhs
from solver.core.curvilinear_mesh import OGridMesh
from solver.core.euler import IdealGas, pressure, primitive_to_conservative
from solver.core.time_integrator import advance_ssp_rk3_fixed_dt
from solver.diagnostics.cylinder import centerline_bow_shock_metrics, upper_lower_symmetry_error


def run_mach3_cylinder(nr: int = 32, ntheta: int = 128, final_time: float = 2.0) -> dict:
    """Run the fixed-initial-CFL Mach-3 cylinder protocol without state repair."""

    if final_time <= 0.0:
        raise ValueError("final_time must be positive")
    gas = IdealGas()
    mesh = OGridMesh(nr=nr, ntheta=ntheta)
    farfield = np.array([1.0, 3.0 * np.sqrt(gas.gamma), 0.0, 1.0])
    initial = np.broadcast_to(primitive_to_conservative(farfield, gas), mesh.shape + (4,)).copy()
    audit = [0.0]
    flux = audited_flux(audit)
    provisional_dt = curvilinear_initial_timestep(initial, mesh, gas, cfl=0.1)
    steps = int(np.ceil(final_time / provisional_dt))
    dt = final_time / steps

    def rhs(current: np.ndarray) -> np.ndarray:
        return curvilinear_rhs(current, mesh, reflect_slip_state, farfield, flux, gas)

    state, history = advance_ssp_rk3_fixed_dt(initial, final_time, dt, rhs, gas)
    return {
        "state": state,
        "history": history,
        "rho_min": float(state[..., 0].min()),
        "p_min": float(pressure(state, gas).min()),
        "m_max": float(audit[0]),
        "dt": float(dt),
        "steps": steps,
        "symmetry_error": upper_lower_symmetry_error(state),
        **centerline_bow_shock_metrics(state, mesh, gas),
    }
