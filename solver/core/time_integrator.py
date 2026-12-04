"""CFL control and SSP-RK3 integration for Cartesian Euler finite volumes."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from solver.core.boundary import BoundarySet
from solver.core.euler import IdealGas, assert_physical, conservative_to_primitive, sound_speed
from solver.core.finite_volume import NumericalFlux, finite_volume_rhs
from solver.core.mesh import CartesianMesh


@dataclass
class IntegrationHistory:
    """Times and cell-summed conserved states recorded at complete time steps."""

    times: list[float] = field(default_factory=list)
    conserved: list[np.ndarray] = field(default_factory=list)

    def append(self, time: float, state: np.ndarray) -> None:
        self.times.append(float(time))
        self.conserved.append(np.sum(state, axis=(0, 1)))


def stable_timestep(state: np.ndarray, mesh: CartesianMesh, gas: IdealGas, cfl: float) -> float:
    """Return the explicit Euler CFL time step using local Cartesian wave speeds."""

    if not 0.0 < cfl <= 1.0:
        raise ValueError("cfl must lie in (0, 1]")
    assert_physical(state, gas)
    primitive = conservative_to_primitive(state, gas)
    sound = sound_speed(state, gas)
    rate = (np.abs(primitive[..., 1]) + sound) / mesh.dx
    if mesh.ny > 1:
        rate = rate + (np.abs(primitive[..., 2]) + sound) / mesh.dy
    maximum_rate = float(np.max(rate))
    if maximum_rate <= 0.0 or not np.isfinite(maximum_rate):
        raise ValueError("CFL wave-speed rate must be finite and positive")
    return cfl / maximum_rate


def _check_stage(state: np.ndarray, gas: IdealGas, time: float, stage: int) -> None:
    try:
        assert_physical(state, gas)
    except ValueError as error:
        raise ValueError(f"nonphysical state at time={time:.16g}, SSP-RK3 stage={stage}: {error}") from error


def advance_ssp_rk3(
    initial_state: np.ndarray,
    final_time: float,
    mesh: CartesianMesh,
    boundaries: BoundarySet,
    flux: NumericalFlux,
    gas: IdealGas,
    cfl: float,
) -> tuple[np.ndarray, IntegrationHistory]:
    """Advance a state to ``final_time`` with SSP-RK3 and stage-wise positivity checks."""

    if final_time < 0.0:
        raise ValueError("final_time must be non-negative")
    state = np.asarray(initial_state, dtype=float).copy()
    if state.shape != mesh.shape + (4,):
        raise ValueError(f"initial_state must have shape {mesh.shape + (4,)}, got {state.shape}")
    _check_stage(state, gas, time=0.0, stage=0)
    time = 0.0
    history = IntegrationHistory()
    history.append(time, state)
    while time < final_time:
        dt = min(stable_timestep(state, mesh, gas, cfl), final_time - time)
        rhs_0 = finite_volume_rhs(state, mesh, boundaries, flux, gas)
        stage_1 = state + dt * rhs_0
        _check_stage(stage_1, gas, time + dt, stage=1)
        rhs_1 = finite_volume_rhs(stage_1, mesh, boundaries, flux, gas)
        stage_2 = 0.75 * state + 0.25 * (stage_1 + dt * rhs_1)
        _check_stage(stage_2, gas, time + 0.5 * dt, stage=2)
        rhs_2 = finite_volume_rhs(stage_2, mesh, boundaries, flux, gas)
        state = (state + 2.0 * (stage_2 + dt * rhs_2)) / 3.0
        _check_stage(state, gas, time + dt, stage=3)
        time += dt
        history.append(time, state)
    return state, history


def advance_ssp_rk3_fixed_dt(
    initial_state: np.ndarray,
    final_time: float,
    dt: float,
    rhs: callable,
    gas: IdealGas,
) -> tuple[np.ndarray, IntegrationHistory]:
    """Advance with SSP-RK3 using one predeclared step size throughout."""

    if final_time < 0.0 or dt <= 0.0:
        raise ValueError("final_time must be non-negative and dt must be positive")
    steps = int(round(final_time / dt))
    if not np.isclose(steps * dt, final_time, rtol=0.0, atol=64.0 * np.finfo(float).eps * max(1.0, final_time)):
        raise ValueError("final_time must be an integer multiple of fixed dt")
    state = np.asarray(initial_state, dtype=float).copy()
    _check_stage(state, gas, time=0.0, stage=0)
    history = IntegrationHistory()
    history.append(0.0, state)
    for step in range(steps):
        time = step * dt
        rhs_0 = rhs(state)
        stage_1 = state + dt * rhs_0
        _check_stage(stage_1, gas, time + dt, stage=1)
        rhs_1 = rhs(stage_1)
        stage_2 = 0.75 * state + 0.25 * (stage_1 + dt * rhs_1)
        _check_stage(stage_2, gas, time + 0.5 * dt, stage=2)
        rhs_2 = rhs(stage_2)
        state = (state + 2.0 * (stage_2 + dt * rhs_2)) / 3.0
        _check_stage(state, gas, time + dt, stage=3)
        history.append(time + dt, state)
    return state, history
