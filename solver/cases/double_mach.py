"""Completed historical Mach-3 Double Mach Reflection protocol.

This is ``HISTORICAL_MACH3_DMR_WITH_GEOMETRY_COMPLETION``.  Its historical
Mach/grid/time-discretisation parameters are distinct from the completed
Woodward-Colella geometry and Rankine-Hugoniot state data below.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from solver.core.euler import IdealGas, assert_physical, conservative_to_primitive, primitive_to_conservative
from solver.core.mesh import CartesianMesh
from solver.core.time_integrator import stable_timestep
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_flux


PROTOCOL_ID = "HISTORICAL_MACH3_DMR_WITH_GEOMETRY_COMPLETION"
MACH = 3.0
X0 = 1.0 / 6.0
ANGLE_DEGREES = 60.0
FINAL_TIME = 0.2
HISTORICAL_CFL = 0.1
HISTORICAL_GRID = (360, 90)


@dataclass(frozen=True)
class DMRSetup:
    """All immutable data for the completed historical Mach-3 DMR case."""

    mesh: CartesianMesh
    gas: IdealGas
    pre: tuple[float, float, float, float]
    post: tuple[float, float, float, float]
    state: np.ndarray


def rankine_hugoniot_states() -> tuple[tuple[float, float, float, float], tuple[float, float, float, float]]:
    """Return the declared Mach-3 upstream and completed downstream primitives."""

    pre = (1.4, 0.0, 0.0, 1.0)
    post = (5.4, 10.0 * np.sqrt(3.0) / 9.0, -10.0 / 9.0, 31.0 / 3.0)
    return pre, post


def shock_position(y: np.ndarray | float, time: float) -> np.ndarray:
    """Return the completed 60-degree Mach-3 shock position ``x_s(y,t)``."""

    return X0 + (np.asarray(y, dtype=float) + 2.0 * MACH * float(time)) / np.sqrt(3.0)


def _centres(mesh: CartesianMesh) -> tuple[np.ndarray, np.ndarray]:
    x = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    y = mesh.ylim[0] + (np.arange(mesh.ny) + 0.5) * mesh.dy
    return x, y


def initial_setup(*, nx: int = HISTORICAL_GRID[0], ny: int = HISTORICAL_GRID[1]) -> DMRSetup:
    """Build the completed initial partition with post-shock state left of line."""

    mesh = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 4.0), ylim=(0.0, 1.0))
    gas = IdealGas(1.4)
    pre, post = rankine_hugoniot_states()
    x, y = _centres(mesh)
    primitive = np.broadcast_to(np.asarray(pre), mesh.shape + (4,)).copy()
    primitive[x[None, :] <= shock_position(y[:, None], 0.0)] = post
    return DMRSetup(mesh, gas, pre, post, primitive_to_conservative(primitive, gas))


def _exact_shock_row(x: np.ndarray, y: float, time: float, setup: DMRSetup) -> np.ndarray:
    primitive = np.broadcast_to(np.asarray(setup.pre), (x.size, 4)).copy()
    primitive[x <= shock_position(y, time)] = setup.post
    return primitive_to_conservative(primitive, setup.gas)


def dmr_ghost_cells(state: np.ndarray, setup: DMRSetup, *, time: float) -> np.ndarray:
    """Apply exact moving-shock inflow, outflow, and mixed lower wall ghosts."""

    state = np.asarray(state, dtype=float)
    if state.shape != setup.mesh.shape + (4,):
        raise ValueError(f"state must have shape {setup.mesh.shape + (4,)}")
    x, _ = _centres(setup.mesh)
    ghosted = np.empty((setup.mesh.ny + 2, setup.mesh.nx + 2, 4), dtype=float)
    ghosted[1:-1, 1:-1] = state
    post = primitive_to_conservative(np.asarray(setup.post), setup.gas)
    ghosted[1:-1, 0] = post
    ghosted[1:-1, -1] = state[:, -1]
    lower = state[0].copy()
    lower[x < X0] = post
    lower[x >= X0, 2] *= -1.0
    ghosted[0, 1:-1] = lower
    top_y = setup.mesh.ylim[1] + 0.5 * setup.mesh.dy
    ghosted[-1, 1:-1] = _exact_shock_row(x, top_y, time, setup)
    ghosted[0, 0] = post
    ghosted[-1, 0] = post
    ghosted[0, -1] = ghosted[0, -2]
    ghosted[-1, -1] = ghosted[-1, -2]
    return ghosted


def frozen_variants() -> tuple[tuple[str, float, float], ...]:
    """Return the only launchable causal configurations in A/B/D order."""

    return (("A_original", 13.2, 0.0), ("B_reduced_qaa", 3.96, 0.0), ("D_reduced_qaa_low_qat", 3.96, 0.396))


def validate_variant(q_aa: float, q_at: float) -> None:
    """Reject any tuning or scan point outside the frozen A/B/D set."""

    if (float(q_aa), float(q_at)) not in {(entry[1], entry[2]) for entry in frozen_variants()}:
        raise ValueError("DMR launch must use one of the frozen A/B/D variants")


def fixed_time_step(setup: DMRSetup) -> float:
    """Return the historical initial-CFL fixed step shared by all variants."""

    return stable_timestep(setup.state, setup.mesh, setup.gas, HISTORICAL_CFL)


def dmr_rhs(state: np.ndarray, setup: DMRSetup, *, time: float, q_aa: float, q_at: float) -> np.ndarray:
    """Apply the frozen first-order Cartesian FV operator with DMR ghost cells."""

    validate_variant(q_aa, q_at)
    ghosted = dmr_ghost_cells(state, setup, time=time)
    flux = lambda left, right, normal: proposed_cross_mode_flux(left, right, normal, setup.gas, q_aa=q_aa, q_at=q_at)
    x_flux = flux(ghosted[1:-1, :-1], ghosted[1:-1, 1:], np.array([1.0, 0.0]))
    y_flux = flux(ghosted[:-1, 1:-1], ghosted[1:, 1:-1], np.array([0.0, 1.0]))
    return -(x_flux[:, 1:] - x_flux[:, :-1]) / setup.mesh.dx - (y_flux[1:, :] - y_flux[:-1, :]) / setup.mesh.dy


def _advance_fixed_ssprk3(state: np.ndarray, setup: DMRSetup, *, time: float, dt: float, q_aa: float, q_at: float) -> np.ndarray:
    """Take one fixed SSP-RK3 step while evaluating moving boundary data by stage time."""

    assert_physical(state, setup.gas)
    stage_1 = state + dt * dmr_rhs(state, setup, time=time, q_aa=q_aa, q_at=q_at)
    assert_physical(stage_1, setup.gas)
    stage_2 = 0.75 * state + 0.25 * (stage_1 + dt * dmr_rhs(stage_1, setup, time=time + dt, q_aa=q_aa, q_at=q_at))
    assert_physical(stage_2, setup.gas)
    result = (state + 2.0 * (stage_2 + dt * dmr_rhs(stage_2, setup, time=time + 0.5 * dt, q_aa=q_aa, q_at=q_at))) / 3.0
    assert_physical(result, setup.gas)
    return result


def _checkpoint_steps(steps: int) -> tuple[int, ...]:
    return tuple(sorted({0, steps, *(int(round(fraction * steps / 4.0)) for fraction in (1, 2, 3))}))


def _snapshot(path: Path, state: np.ndarray, setup: DMRSetup, *, time: float) -> None:
    primitive = conservative_to_primitive(state, setup.gas)
    np.savez(path, state=state, density=primitive[..., 0], pressure=primitive[..., 3], velocity=primitive[..., 1:3], time=float(time))


def _variant_directory(output_directory: Path, name: str) -> Path:
    return Path(output_directory) / name


def initialize_variant(name: str, q_aa: float, q_at: float, output_directory: Path, *, nx: int = HISTORICAL_GRID[0], ny: int = HISTORICAL_GRID[1], final_time: float = FINAL_TIME) -> dict[str, object]:
    """Create a restartable fixed-dt DMR run without advancing it."""

    validate_variant(q_aa, q_at)
    if (name, float(q_aa), float(q_at)) not in frozen_variants():
        raise ValueError("variant name and coefficients must match the frozen launch list")
    setup = initial_setup(nx=nx, ny=ny)
    dt = fixed_time_step(setup)
    if final_time < dt:
        raise ValueError("requested final time is shorter than one historical fixed step")
    steps = int(round(float(final_time) / dt))
    if steps < 1:
        raise ValueError("requested final time must contain at least one historical fixed step")
    root = _variant_directory(output_directory, name)
    root.mkdir(parents=True, exist_ok=False)
    metadata = {"variant": name, "q_aa": float(q_aa), "q_at": float(q_at), "nx": nx, "ny": ny, "requested_final_time": float(final_time), "dt": dt, "initial_cfl_dt": dt, "steps": steps, "checkpoint_steps": list(_checkpoint_steps(steps)), "status": "RUNNING"}
    (root / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    _snapshot(root / "checkpoint_00000.npz", setup.state, setup, time=0.0)
    np.savez(root / "working_state.npz", state=setup.state, step=0)
    return metadata


def advance_variant_chunk(name: str, q_aa: float, q_at: float, output_directory: Path, *, max_steps: int) -> dict[str, object]:
    """Advance an initialized run by at most ``max_steps`` without changing dt."""

    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    validate_variant(q_aa, q_at)
    root = _variant_directory(output_directory, name)
    metadata = json.loads((root / "run_metadata.json").read_text(encoding="utf-8"))
    if (name, float(q_aa), float(q_at)) != (metadata["variant"], float(metadata["q_aa"]), float(metadata["q_at"])):
        raise ValueError("chunk launch does not match initialized frozen variant")
    with np.load(root / "working_state.npz") as working:
        state, step = np.asarray(working["state"]), int(working["step"])
    setup = initial_setup(nx=int(metadata["nx"]), ny=int(metadata["ny"]))
    dt, steps, checkpoints = float(metadata["dt"]), int(metadata["steps"]), set(metadata["checkpoint_steps"])
    status, failure = "RUNNING", None
    for _ in range(min(max_steps, steps - step)):
        try:
            state = _advance_fixed_ssprk3(state, setup, time=step * dt, dt=dt, q_aa=q_aa, q_at=q_at)
            step += 1
            if step in checkpoints:
                _snapshot(root / f"checkpoint_{step:05d}.npz", state, setup, time=step * dt)
        except (ValueError, FloatingPointError) as error:
            status, failure = "FAILED_NONPHYSICAL", str(error)
            _snapshot(root / "last_physical_state.npz", state, setup, time=step * dt)
            break
    if step == steps and status == "RUNNING":
        status = "COMPLETED"
    np.savez(root / "working_state.npz", state=state, step=step)
    primitive = conservative_to_primitive(state, setup.gas)
    row: dict[str, object] = {"variant": name, "q_aa": float(q_aa), "q_at": float(q_at), "status": status, "failure": failure, "dt": dt, "initial_cfl_dt": dt, "accepted_steps": step, "requested_final_time": metadata["requested_final_time"], "completed_time": step * dt, "checkpoint_steps": sorted(checkpoints), "checkpoint_times": [item * dt for item in sorted(checkpoints) if item <= step], "rho_min": float(np.min(primitive[..., 0])), "p_min": float(np.min(primitive[..., 3])), "case_directory": str(root)}
    (root / "case_row.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def run_variant(name: str, q_aa: float, q_at: float, output_directory: Path, *, nx: int = HISTORICAL_GRID[0], ny: int = HISTORICAL_GRID[1], final_time: float = FINAL_TIME) -> dict[str, object]:
    """Run one frozen DMR variant under the common historical fixed-dt protocol."""

    metadata = initialize_variant(name, q_aa, q_at, output_directory, nx=nx, ny=ny, final_time=final_time)
    return advance_variant_chunk(name, q_aa, q_at, output_directory, max_steps=int(metadata["steps"]))
