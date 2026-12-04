import numpy as np
from typing import Callable
from solver.core.boundary import BoundarySet
from solver.core.euler import IdealGas,pressure,primitive_to_conservative
from solver.core.finite_volume import finite_volume_rhs
from solver.core.implicit_integrator import ImplicitHistory, advance_backward_euler_jfnk
from solver.core.mesh import CartesianMesh
from solver.core.time_integrator import advance_ssp_rk3
from solver.cases._sos import audited_flux,metrics
from solver.diagnostics.gresho import dynamic_pressure_amplitude,kinetic_energy


def gresho_initial_state(mach: float, n: int, gas: IdealGas) -> tuple[CartesianMesh, np.ndarray]:
    if mach <= 0.0:
        raise ValueError("mach must be positive")
    mesh=CartesianMesh(nx=n,ny=n); x=(np.arange(n)+.5)/n; X,Y=np.meshgrid(x,x); dx=X-.5;dy=Y-.5;r=np.hypot(dx,dy);s=r/.2; ut=np.where(s<1,s,np.where(s<2,2-s,0)); p=np.empty((n,n,4));p[...,0]=1;p[...,1]=np.where(r>0,-ut*dy/r,0);p[...,2]=np.where(r>0,ut*dx/r,0);p[...,3]=1/(gas.gamma*mach*mach)+.5*np.minimum(s,1)**2
    return mesh,primitive_to_conservative(p,gas)


def run_gresho(n=128,final_time=None,mach=1e-3):
 gas=IdealGas(); mesh,initial=gresho_initial_state(mach,n,gas); audit=[0.]; u,_=advance_ssp_rk3(initial,.4*np.pi if final_time is None else final_time,mesh,BoundarySet.periodic(),audited_flux(audit),gas,.1);return metrics(u,gas,audit)


def run_gresho_implicit(
    mach: float,
    n: int = 128,
    final_time: float = 0.4*np.pi,
    steps: int = 161,
    *,
    backend: str = "scipy",
    petsc_pc_type: str = "lu",
    petsc_newton_rtol: float = 5.0e-9,
    on_accepted_step: Callable[[np.ndarray, ImplicitHistory], None] | None = None,
) -> dict:
    gas = IdealGas()
    mesh, initial = gresho_initial_state(mach, n, gas)
    audit = [0.0]
    flux = audited_flux(audit)

    def rhs(current: np.ndarray) -> np.ndarray:
        return finite_volume_rhs(current, mesh, BoundarySet.periodic(), flux, gas)

    initial_energy = kinetic_energy(initial, gas)
    if backend == "scipy":
        state, history = advance_backward_euler_jfnk(
            initial, final_time, steps, rhs, gas, on_accepted_step=on_accepted_step
        )
    elif backend == "petsc":
        from solver.core.petsc_integrator import advance_backward_euler_petsc

        # GAMG is intended for the paper-scale grid.  PETSc's tiny-grid GAMG
        # hierarchy is not robust enough for the 8-by-8 unit smoke test.  The
        # default LU is the verified robust option for this single-rank
        # reimplementation; callers may request a different PETSc PC for
        # controlled performance studies.
        state, history = advance_backward_euler_petsc(
            initial,
            final_time,
            steps,
            rhs,
            gas,
            pc_type=petsc_pc_type,
            newton_rtol=petsc_newton_rtol,
            on_accepted_step=on_accepted_step,
        )
    else:
        raise ValueError("backend must be 'scipy' or 'petsc'")
    return {
        "state": state,
        "history": history,
        "metrics": {
            "rho_min": float(state[..., 0].min()),
            "p_min": float(pressure(state, gas).min()),
            "m_max": float(audit[0]),
            "kinetic_energy_ratio": kinetic_energy(state, gas) / initial_energy,
            "pressure_amplitude": dynamic_pressure_amplitude(state, gas),
        },
    }
