"""Historical Mach-1.1 Shock-Vortex protocol with documented completion.

The manuscript supplies the physical parameters but not executable boundaries,
the downstream primitive tuple, or a fixed-step count.  This module retains
the historical data verbatim and makes the minimum additional choices explicit
for the causal A/B/D experiment.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from solver.core.euler import IdealGas, assert_physical, conservative_to_primitive, primitive_to_conservative
from solver.core.implicit_integrator import ImplicitStepFailure, advance_backward_euler_jfnk
from solver.core.mesh import CartesianMesh
from solver.core.time_integrator import stable_timestep
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_flux


PROTOCOL_ID = "HISTORICAL_SHOCK_VORTEX_WITH_PROTOCOL_COMPLETION"
MACH = 1.1
DOMAIN = (0.0, 2.0, 0.0, 1.0)
HISTORICAL_GRID = (256, 128)
FINAL_TIME = 0.6
SHOCK_X0 = 1.25
GALILEAN_SPEED = 1.3015375523
VORTEX_CENTER = (1.0, 0.5)
EPSILON = 0.1
VORTEX_RADIUS = 0.05
ALPHA = 0.204
HISTORICAL_INITIAL_CFL = 1.0

HISTORICAL_EXPLICIT = "HISTORICAL_EXPLICIT"
HISTORICAL_RECOVERED = "HISTORICAL_RECOVERED"
PHYSICS_COMPLETION = "PHYSICS_COMPLETION"
NUMERICAL_COMPLETION = "NUMERICAL_COMPLETION"
NEW_DIAGNOSTIC = "NEW_DIAGNOSTIC"
ALLOWED_PROVENANCE = frozenset(
    {
        HISTORICAL_EXPLICIT,
        HISTORICAL_RECOVERED,
        PHYSICS_COMPLETION,
        NUMERICAL_COMPLETION,
        NEW_DIAGNOSTIC,
    }
)


@dataclass(frozen=True)
class ShockVortexSetup:
    """Immutable physical setup for one Cartesian Shock-Vortex grid."""

    mesh: CartesianMesh
    gas: IdealGas
    upstream: tuple[float, float, float, float]
    downstream: tuple[float, float, float, float]
    shock_speed: float
    state: np.ndarray
    matched_control_state: np.ndarray


def frozen_variants() -> tuple[tuple[str, float, float], ...]:
    """Return the only legal causal variants in their fixed A/B/D order."""

    return (
        ("A_original", 13.2, 0.0),
        ("B_reduced_qaa", 3.96, 0.0),
        ("D_reduced_qaa_low_qat", 3.96, 0.396),
    )


def validate_variant(q_aa: float, q_at: float) -> None:
    """Reject all parameter scans and any coefficient not in frozen A/B/D."""

    if (float(q_aa), float(q_at)) not in {
        (entry[1], entry[2]) for entry in frozen_variants()
    }:
        raise ValueError("Shock-Vortex launch must use one of the frozen A/B/D variants")


def shock_position(time: float) -> float:
    """Return the Galilean-frame normal-shock location at physical time."""

    return SHOCK_X0 - GALILEAN_SPEED * float(time)


def _shock_frame_upstream_speed(gas: IdealGas) -> float:
    return MACH * np.sqrt(gas.gamma)


def rankine_hugoniot_states(
    gas: IdealGas,
) -> tuple[tuple[float, float, float, float], tuple[float, float, float, float], float]:
    """Build the Mach-1.1 states and transform them into the manuscript frame."""

    gamma = gas.gamma
    upstream_frame_speed = _shock_frame_upstream_speed(gas)
    density_ratio = (gamma + 1.0) * MACH**2 / ((gamma - 1.0) * MACH**2 + 2.0)
    pressure_ratio = 1.0 + 2.0 * gamma * (MACH**2 - 1.0) / (gamma + 1.0)
    downstream_frame_speed = upstream_frame_speed / density_ratio
    if not np.isclose(upstream_frame_speed, GALILEAN_SPEED, rtol=0.0, atol=2.0e-10):
        raise ValueError("historical Galilean speed is inconsistent with Mach-1.1 upstream state")
    upstream = (1.0, 0.0, 0.0, 1.0)
    downstream = (
        density_ratio,
        downstream_frame_speed - GALILEAN_SPEED,
        0.0,
        pressure_ratio,
    )
    return upstream, downstream, -GALILEAN_SPEED


def normal_mass_flux(primitive: tuple[float, float, float, float], shock_speed: float) -> float:
    """Return x-normal mass flux in the moving-shock frame."""

    rho, u, _, _ = primitive
    return float(rho * (u - shock_speed))


def normal_momentum_flux(
    primitive: tuple[float, float, float, float], shock_speed: float, gas: IdealGas
) -> float:
    """Return moving-frame x-normal momentum flux."""

    rho, u, _, pressure = primitive
    return float(rho * (u - shock_speed) ** 2 + pressure)


def normal_energy_flux(
    primitive: tuple[float, float, float, float], shock_speed: float, gas: IdealGas
) -> float:
    """Return moving-frame total-energy flux for the RH audit."""

    rho, u, v, pressure = primitive
    relative_u = u - shock_speed
    internal = pressure / (gas.gamma - 1.0)
    total = internal + 0.5 * rho * (relative_u * relative_u + v * v)
    return float(relative_u * (total + pressure))


def entropy_indicator(primitive: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return the isentropic invariant p/rho**gamma used only for diagnostics."""

    values = np.asarray(primitive, dtype=float)
    return values[..., 3] / values[..., 0] ** gas.gamma


def vortex_primitive(x: np.ndarray, y: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return historical-vortex primitive perturbation on the normalized upstream state."""

    x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
    dx = x - VORTEX_CENTER[0]
    dy = y - VORTEX_CENTER[1]
    tau2 = (dx * dx + dy * dy) / VORTEX_RADIUS**2
    phi = np.exp(ALPHA * (1.0 - tau2))
    temperature = 1.0 - (gas.gamma - 1.0) * EPSILON**2 * np.exp(
        2.0 * ALPHA * (1.0 - tau2)
    ) / (4.0 * ALPHA * gas.gamma)
    if np.any(temperature <= 0.0):
        raise ValueError("historical vortex completion produced nonpositive temperature")
    rho = temperature ** (1.0 / (gas.gamma - 1.0))
    pressure = temperature ** (gas.gamma / (gas.gamma - 1.0))
    du = EPSILON * dy / VORTEX_RADIUS * phi
    dv = -EPSILON * dx / VORTEX_RADIUS * phi
    return np.stack((rho, du, dv, pressure), axis=-1)


def initial_setup(*, nx: int = HISTORICAL_GRID[0], ny: int = HISTORICAL_GRID[1]) -> ShockVortexSetup:
    """Construct the historical interaction field and a matched planar-shock control."""

    mesh = CartesianMesh(nx=nx, ny=ny, xlim=DOMAIN[:2], ylim=DOMAIN[2:])
    gas = IdealGas()
    upstream, downstream, shock_speed = rankine_hugoniot_states(gas)
    x = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    y = mesh.ylim[0] + (np.arange(mesh.ny) + 0.5) * mesh.dy
    control = np.broadcast_to(np.asarray(upstream), mesh.shape + (4,)).copy()
    downstream_mask = x[None, :] >= SHOCK_X0
    control[downstream_mask.repeat(mesh.ny, axis=0)] = downstream
    interaction = control.copy()
    upstream_mask = ~downstream_mask.repeat(mesh.ny, axis=0)
    vortex = vortex_primitive(x[None, :], y[:, None], gas)
    interaction[upstream_mask] = vortex[upstream_mask]
    return ShockVortexSetup(
        mesh=mesh,
        gas=gas,
        upstream=upstream,
        downstream=downstream,
        shock_speed=shock_speed,
        state=primitive_to_conservative(interaction, gas),
        matched_control_state=primitive_to_conservative(control, gas),
    )


def historical_protocol() -> dict[str, object]:
    """Return the per-component provenance record for result manifests."""

    return {
        "protocol_identity": PROTOCOL_ID,
        "exact_historical_reproduction": False,
        "protocol_components": [
            {"name": "domain", "value": [0.0, 2.0, 0.0, 1.0], "provenance": HISTORICAL_EXPLICIT},
            {"name": "grid", "value": [256, 128], "provenance": HISTORICAL_EXPLICIT},
            {"name": "shock", "value": {"mach": MACH, "x0": SHOCK_X0, "orientation": "x-normal"}, "provenance": HISTORICAL_EXPLICIT},
            {"name": "galilean_speed", "value": GALILEAN_SPEED, "provenance": HISTORICAL_EXPLICIT},
            {"name": "vortex", "value": {"centre": list(VORTEX_CENTER), "epsilon": EPSILON, "rc": VORTEX_RADIUS, "alpha": ALPHA}, "provenance": HISTORICAL_EXPLICIT},
            {"name": "downstream_state", "value": "Rankine-Hugoniot plus Galilean transform", "provenance": PHYSICS_COMPLETION},
            {"name": "vortex_thermodynamics", "value": "standard isentropic radial-balance temperature", "provenance": PHYSICS_COMPLETION},
            {"name": "boundaries", "value": "constant x far-fields with periodic y", "provenance": NUMERICAL_COMPLETION},
        ],
    }


def _centres(mesh: CartesianMesh) -> tuple[np.ndarray, np.ndarray]:
    x = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    y = mesh.ylim[0] + (np.arange(mesh.ny) + 0.5) * mesh.dy
    return x, y


def shock_vortex_ghost_cells(state: np.ndarray, setup: ShockVortexSetup) -> np.ndarray:
    """Apply the documented-completion x far fields and historical periodic y edges."""

    state = np.asarray(state, dtype=float)
    if state.shape != setup.mesh.shape + (4,):
        raise ValueError(f"state must have shape {setup.mesh.shape + (4,)}")
    ghosted = np.empty((setup.mesh.ny + 2, setup.mesh.nx + 2, 4), dtype=float)
    ghosted[1:-1, 1:-1] = state
    upstream = primitive_to_conservative(np.asarray(setup.upstream), setup.gas)
    downstream = primitive_to_conservative(np.asarray(setup.downstream), setup.gas)
    ghosted[1:-1, 0] = upstream
    ghosted[1:-1, -1] = downstream
    ghosted[0, 1:-1] = state[-1]
    ghosted[-1, 1:-1] = state[0]
    ghosted[0, 0] = upstream
    ghosted[-1, 0] = upstream
    ghosted[0, -1] = downstream
    ghosted[-1, -1] = downstream
    return ghosted


def shock_vortex_rhs(
    state: np.ndarray, setup: ShockVortexSetup, *, q_aa: float, q_at: float
) -> np.ndarray:
    """Return the frozen first-order Cartesian FV residual for a legal variant."""

    validate_variant(q_aa, q_at)
    ghosted = shock_vortex_ghost_cells(state, setup)
    flux = lambda left, right, normal: proposed_cross_mode_flux(
        left, right, normal, setup.gas, q_aa=q_aa, q_at=q_at
    )
    x_flux = flux(ghosted[1:-1, :-1], ghosted[1:-1, 1:], np.array([1.0, 0.0]))
    y_flux = flux(ghosted[:-1, 1:-1], ghosted[1:, 1:-1], np.array([0.0, 1.0]))
    return -(
        (x_flux[:, 1:] - x_flux[:, :-1]) / setup.mesh.dx
        + (y_flux[1:, :] - y_flux[:-1, :]) / setup.mesh.dy
    )


def fixed_time_step(setup: ShockVortexSetup, final_time: float) -> tuple[float, int, float]:
    """Derive the one common fixed time step from the historical initial CFL rule."""

    if final_time <= 0.0:
        raise ValueError("final_time must be positive")
    initial_cfl_dt = stable_timestep(
        setup.state, setup.mesh, setup.gas, HISTORICAL_INITIAL_CFL
    )
    steps = max(1, int(np.ceil(float(final_time) / initial_cfl_dt)))
    return float(final_time) / steps, steps, initial_cfl_dt


def checkpoint_steps(steps: int, final_time: float) -> tuple[int, ...]:
    """Return shared nearest fixed-step checkpoints for the declared physical times."""

    requested = (0.0, 0.10, 0.20, 0.30, 0.40, float(final_time))
    return tuple(
        sorted(
            {
                max(0, min(steps, int(round(time / final_time * steps))))
                for time in requested
            }
        )
    )


def _snapshot(path: Path, state: np.ndarray, setup: ShockVortexSetup, *, time: float) -> None:
    primitive = conservative_to_primitive(state, setup.gas)
    np.savez(
        path,
        state=state,
        density=primitive[..., 0],
        pressure=primitive[..., 3],
        velocity=primitive[..., 1:3],
        time=float(time),
    )


def _state_path(root: Path, field: str) -> Path:
    return root / field / "working_state.npz"


def initialize_variant(
    name: str,
    q_aa: float,
    q_at: float,
    output_directory: Path,
    *,
    nx: int = HISTORICAL_GRID[0],
    ny: int = HISTORICAL_GRID[1],
    final_time: float = FINAL_TIME,
) -> dict[str, object]:
    """Create a restartable paired interaction/control run without advancing it."""

    validate_variant(q_aa, q_at)
    if (name, float(q_aa), float(q_at)) not in frozen_variants():
        raise ValueError("variant name and coefficients must match the frozen A/B/D variants")
    setup = initial_setup(nx=nx, ny=ny)
    dt, steps, initial_cfl_dt = fixed_time_step(setup, final_time)
    root = Path(output_directory) / name
    root.mkdir(parents=True, exist_ok=False)
    checkpoints = checkpoint_steps(steps, final_time)
    for field, state in (("interaction", setup.state), ("matched_control", setup.matched_control_state)):
        directory = root / field
        directory.mkdir()
        _snapshot(directory / "checkpoint_00000.npz", state, setup, time=0.0)
        np.savez(directory / "working_state.npz", state=state, step=0)
    metadata: dict[str, object] = {
        "variant": name,
        "q_aa": float(q_aa),
        "q_at": float(q_at),
        "nx": int(nx),
        "ny": int(ny),
        "requested_final_time": float(final_time),
        "dt": dt,
        "initial_cfl_dt": initial_cfl_dt,
        "steps": steps,
        "checkpoint_steps": list(checkpoints),
        "status": "RUNNING",
    }
    (root / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def _advance_one(
    state: np.ndarray, setup: ShockVortexSetup, *, dt: float, q_aa: float, q_at: float
) -> tuple[np.ndarray, object]:
    assert_physical(state, setup.gas)
    return advance_backward_euler_jfnk(
        state,
        dt,
        1,
        lambda current: shock_vortex_rhs(current, setup, q_aa=q_aa, q_at=q_at),
        setup.gas,
    )


def advance_variant_chunk(
    name: str, q_aa: float, q_at: float, output_directory: Path, *, max_steps: int
) -> dict[str, object]:
    """Advance both fields by no more than ``max_steps`` using their shared fixed clock."""

    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    validate_variant(q_aa, q_at)
    root = Path(output_directory) / name
    metadata = json.loads((root / "run_metadata.json").read_text(encoding="utf-8"))
    if (name, float(q_aa), float(q_at)) != (
        metadata["variant"], float(metadata["q_aa"]), float(metadata["q_at"])
    ):
        raise ValueError("chunk launch does not match initialized frozen variant")
    setup = initial_setup(nx=int(metadata["nx"]), ny=int(metadata["ny"]))
    dt, steps = float(metadata["dt"]), int(metadata["steps"])
    checkpoints = set(int(value) for value in metadata["checkpoint_steps"])
    states: dict[str, np.ndarray] = {}
    current_steps: set[int] = set()
    for field in ("interaction", "matched_control"):
        with np.load(_state_path(root, field)) as source:
            states[field] = np.asarray(source["state"])
            current_steps.add(int(source["step"]))
    if len(current_steps) != 1:
        raise ValueError("interaction and matched-control restart steps differ")
    step = current_steps.pop()
    status, failure = "RUNNING", None
    for _ in range(min(max_steps, steps - step)):
        try:
            states["interaction"], _ = _advance_one(states["interaction"], setup, dt=dt, q_aa=q_aa, q_at=q_at)
            states["matched_control"], _ = _advance_one(states["matched_control"], setup, dt=dt, q_aa=q_aa, q_at=q_at)
            step += 1
            if step in checkpoints:
                for field in states:
                    _snapshot(root / field / f"checkpoint_{step:05d}.npz", states[field], setup, time=step * dt)
        except (ValueError, FloatingPointError, ImplicitStepFailure) as error:
            status, failure = "FAILED_PROTOCOL", f"{type(error).__name__}: {error}"
            for field in states:
                _snapshot(root / field / "last_physical_state.npz", states[field], setup, time=step * dt)
            break
    if status == "RUNNING" and step == steps:
        status = "COMPLETED"
    for field, state in states.items():
        np.savez(_state_path(root, field), state=state, step=step)
    interaction = conservative_to_primitive(states["interaction"], setup.gas)
    row: dict[str, object] = {
        "variant": name,
        "q_aa": float(q_aa),
        "q_at": float(q_at),
        "status": status,
        "failure": failure,
        "interaction_dt": dt,
        "control_dt": dt,
        "initial_cfl_dt": float(metadata["initial_cfl_dt"]),
        "accepted_steps": step,
        "requested_final_time": float(metadata["requested_final_time"]),
        "completed_time": step * dt,
        "checkpoint_times": [item * dt for item in sorted(checkpoints) if item <= step],
        "control_checkpoint_times": [item * dt for item in sorted(checkpoints) if item <= step],
        "rho_min": float(np.min(interaction[..., 0])),
        "p_min": float(np.min(interaction[..., 3])),
        "case_directory": str(root),
    }
    (root / "case_row.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def run_variant(
    name: str,
    q_aa: float,
    q_at: float,
    output_directory: Path,
    *,
    nx: int = HISTORICAL_GRID[0],
    ny: int = HISTORICAL_GRID[1],
    final_time: float = FINAL_TIME,
) -> dict[str, object]:
    """Run one complete frozen paired Shock-Vortex variant."""

    metadata = initialize_variant(name, q_aa, q_at, output_directory, nx=nx, ny=ny, final_time=final_time)
    return advance_variant_chunk(name, q_aa, q_at, output_directory, max_steps=int(metadata["steps"]))
