"""Experiment 2: MUSCL transfer of the frozen unified cross-mode flux.

Only reconstructed interface states differ from the first-order protocol.
The J2 channel observer is imported, not reimplemented.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from functools import partial
from pathlib import Path

import numpy as np

from solver.cases import isentropic_vortex as vortex_case
from solver.cases import flagship_cross_modal_case8 as case8_case
from solver.core.boundary import BoundarySet, with_ghost_cells
from solver.core.euler import IdealGas, assert_physical, conservative_to_primitive, primitive_to_conservative
from solver.diagnostics.flagship_cross_modal_case8 import local_front_widths, spectral_content
from solver.fluxes.cross_mode_ec_unified_v1 import cross_mode_ec_unified_flux

ROOT = Path(__file__).resolve().parents[2]
J2 = ROOT / "jcp_extension_v1" / "J2_entropy_diagnostics"
sys.path.insert(0, str(J2))
from diagnostics.channel_entropy_diagnostics import compute_channel_entropy_diagnostics  # noqa: E402
from diagnostics.aggregation import stage_weighted_increment  # noqa: E402

WEIGHTS = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)
PROTECTED = (
    "solver/fluxes/cross_mode_ec_unified_v1.py",
    "solver/fluxes/unbounded_cross_mode.py",
    "solver/core/entropy.py",
    "solver/experiments/baseline_case7_production.py",
    "solver/experiments/baseline_case8_production.py",
    "solver/diagnostics/isentropic_vortex.py",
    "solver/diagnostics/flagship_cross_modal_case8.py",
    "jcp_extension_v1/J2_entropy_diagnostics/diagnostics/channel_entropy_diagnostics.py",
    "jcp_extension_v1/J2_entropy_diagnostics/diagnostics/aggregation.py",
)


def hashes() -> dict[str, str]:
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in PROTECTED}


def mc_slope(backward: np.ndarray, forward: np.ndarray) -> np.ndarray:
    """Componentwise monotonized central slope in primitive variables."""
    centered = 0.5 * (backward + forward)
    same_sign = (backward * forward) > 0.0
    return np.where(same_sign, np.sign(centered) * np.minimum(np.abs(centered), np.minimum(2 * np.abs(backward), 2 * np.abs(forward))), 0.0)


def interfaces(state: np.ndarray, mesh: object, boundaries: BoundarySet, gas: IdealGas) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    padded = with_ghost_cells(state, boundaries, gas)
    # The shared one-layer boundary helper leaves unused corners undefined.
    padded[0, 0] = padded[0, 1]
    padded[0, -1] = padded[0, -2]
    padded[-1, 0] = padded[-1, 1]
    padded[-1, -1] = padded[-1, -2]
    ghost = conservative_to_primitive(padded, gas)
    sx = np.zeros_like(ghost)
    sy = np.zeros_like(ghost)
    sx[:, 1:-1] = mc_slope(ghost[:, 1:-1] - ghost[:, :-2], ghost[:, 2:] - ghost[:, 1:-1])
    sy[1:-1, :] = mc_slope(ghost[1:-1, :] - ghost[:-2, :], ghost[2:, :] - ghost[1:-1, :])
    if boundaries.x_lower.kind == "periodic":
        sx[:, 0] = sx[:, -2]
        sx[:, -1] = sx[:, 1]
    if boundaries.y_lower.kind == "periodic":
        sy[0, :] = sy[-2, :]
        sy[-1, :] = sy[1, :]
    x_l = ghost[1:-1, :-1] + 0.5 * sx[1:-1, :-1]
    x_r = ghost[1:-1, 1:] - 0.5 * sx[1:-1, 1:]
    y_l = ghost[:-1, 1:-1] + 0.5 * sy[:-1, 1:-1]
    y_r = ghost[1:, 1:-1] - 0.5 * sy[1:, 1:-1]
    for values in (x_l, x_r, y_l, y_r):
        if not np.all(np.isfinite(values)) or np.any(values[..., 0] <= 0) or np.any(values[..., 3] <= 0):
            raise ValueError("MUSCL reconstructed nonphysical face state")
    return tuple(primitive_to_conservative(values, gas) for values in (x_l, x_r, y_l, y_r))


def rhs_and_rates(state: np.ndarray, mesh: object, boundaries: BoundarySet, gas: IdealGas, q_at: float, *, case8: bool) -> tuple[np.ndarray, dict[str, float], float, float, float]:
    xl, xr, yl, yr = interfaces(state, mesh, boundaries, gas)
    flux = partial(cross_mode_ec_unified_flux, q_aa=3.96, q_at=q_at)
    fx = flux(xl, xr, np.array([1.0, 0.0]), gas)
    fy = flux(yl, yr, np.array([0.0, 1.0]), gas)
    residual = -(fx[:, 1:] - fx[:, :-1]) / mesh.dx - (fy[1:] - fy[:-1]) / mesh.dy
    # One x-face per interface; periodic y seam counted once.
    x_count = slice(None) if case8 else slice(0, -1)
    samples = (
        compute_channel_entropy_diagnostics(xl[:, x_count], xr[:, x_count], np.array([1.0, 0.0]), gas, q_aa=3.96, q_at=q_at, lightweight=True),
        compute_channel_entropy_diagnostics(yl[:-1], yr[:-1], np.array([0.0, 1.0]), gas, q_aa=3.96, q_at=q_at, lightweight=True),
    )
    rates = {f"dotE_{name}": float(mesh.dy * np.sum(samples[0][f"pi_{name}"]) + mesh.dx * np.sum(samples[1][f"pi_{name}"])) for name in ("bg", "aa", "at")}
    rates["dotE_total"] = sum(rates.values())
    max_pi = max(float(np.max(sample["pi_at"])) for sample in samples)
    if case8:
        xface = mesh.xlim[0] + np.arange(mesh.nx + 1) * mesh.dx
        yface = mesh.ylim[0] + np.arange(mesh.ny) * mesh.dy
        front_x = 0.5 + case8_case.CORRUGATION_AMPLITUDE * np.sin(2 * np.pi * case8_case.MODE * (yface - mesh.ylim[0]) / (mesh.ylim[1] - mesh.ylim[0]))
        xmask = np.abs(xface[None, :] - front_x[:, None]) <= 0.08
        xfront = float(mesh.dy * np.sum(np.asarray(samples[0]["pi_at"])[xmask]))
        # y faces lie between the periodic row centers, including the seam.
        yy = mesh.ylim[0] + np.arange(mesh.ny) * mesh.dy
        xcenter = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
        yfront = 0.5 + case8_case.CORRUGATION_AMPLITUDE * np.sin(2 * np.pi * case8_case.MODE * yy / (mesh.ylim[1] - mesh.ylim[0]))
        ymask = np.abs(xcenter[None, :] - yfront[:, None]) <= 0.08
        yfront_rate = float(mesh.dx * np.sum(np.asarray(samples[1]["pi_at"])[ymask]))
        front_rate = xfront + yfront_rate
    else:
        front_rate = 0.0
    return residual, rates, max_pi, front_rate, float(np.min(state[..., 0]))


def run(kind: str, n: int, q_at: float, output: Path, *, max_steps: int | None = None, resume: bool = False) -> dict[str, object]:
    gas = IdealGas(gamma=1.4)
    if kind == "vortex":
        mesh, initial = vortex_case.initial_state(n=n, gas=gas)
        protocol = vortex_case.locked_protocol(n=n, gas=gas)
        boundaries = BoundarySet.periodic()
    else:
        setup = case8_case.initial_setup(gas=gas)
        mesh, initial, boundaries = setup.mesh, setup.state, setup.boundaries
        protocol = case8_case.locked_protocol(gas=gas)
        if n != mesh.nx:
            raise ValueError("Case 8 uses frozen 128 x 32 mesh")
    count = int(protocol["steps"] if max_steps is None else max_steps)
    dt = float(protocol["dt"])
    output.mkdir(parents=True, exist_ok=True)
    stem = f"{kind}_{n}_{'B_u' if q_at == 0 else 'D_u'}"
    log = output / f"{stem}.log"
    checkpoint = output / f"{stem}.checkpoint.npz"
    state = initial.copy()
    totals = {name: 0.0 for name in ("bg", "aa", "at", "total", "front_at")}
    maximum = 0.0
    start_step = 0
    elapsed_before = 0.0
    if resume and checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as saved:
            if int(saved["n"]) != n or float(saved["q_at"]) != q_at or float(saved["dt"]) != dt or int(saved["count"]) != count:
                raise RuntimeError("checkpoint protocol mismatch")
            state = np.asarray(saved["state"]).copy()
            start_step = int(saved["step"])
            maximum = float(saved["maximum"])
            elapsed_before = float(saved["elapsed_s"])
            totals = {name: float(saved[name]) for name in totals}
        assert_physical(state, gas)
        if not 0 <= start_step <= count:
            raise RuntimeError("checkpoint step outside active run")
    started = time.perf_counter()
    with log.open("a" if resume else "w", encoding="utf-8", buffering=1) as stream:
        def emit(message: str) -> None:
            line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {message}"
            print(line, file=stream, flush=True)
            print(line, flush=True)
        emit(f"{'RESUME' if resume else 'START'} kind={kind} mesh={mesh.nx}x{mesh.ny} q_aa=3.96 q_at={q_at} dt={dt:.17g} from_step={start_step} steps={count} target_time={protocol['final_time'] if kind == 'case8' else vortex_case.FINAL_TIME} method=cross_mode_ec_unified_v1 MUSCL=MC")
        try:
            for step in range(start_step, count):
                k0, r0, m0, f0, _ = rhs_and_rates(state, mesh, boundaries, gas, q_at, case8=kind == "case8")
                s1 = state + dt * k0
                assert_physical(s1, gas)
                k1, r1, m1, f1, _ = rhs_and_rates(s1, mesh, boundaries, gas, q_at, case8=kind == "case8")
                s2 = 0.75 * state + 0.25 * (s1 + dt * k1)
                assert_physical(s2, gas)
                k2, r2, m2, f2, _ = rhs_and_rates(s2, mesh, boundaries, gas, q_at, case8=kind == "case8")
                state = state / 3 + 2 * (s2 + dt * k2) / 3
                assert_physical(state, gas)
                increments = stage_weighted_increment((r0, r1, r2), dt)
                for name in ("bg", "aa", "at", "total"):
                    totals[name] += increments[f"dotE_{name}"]
                totals["front_at"] += dt * sum(w * rate for w, rate in zip(WEIGHTS, (f0, f1, f2)))
                maximum = max(maximum, m0, m1, m2)
                if (step + 1) % 100 == 0 or step + 1 == count:
                    elapsed = elapsed_before + time.perf_counter() - started
                    temporary = output / f"{stem}.checkpoint.tmp.npz"
                    np.savez_compressed(temporary, state=state, step=step + 1, n=n, q_at=q_at, dt=dt, count=count, maximum=maximum, elapsed_s=elapsed, **totals)
                    os.replace(temporary, checkpoint)
                    emit(f"step={step+1}/{count} t={(step+1)*dt:.9g} E_at={totals['at']:.9g} max_Piat={maximum:.9g} elapsed_s={elapsed:.1f}")
        except Exception as exc:
            emit(f"FAILED step={step+1}/{count} {type(exc).__name__}: {exc}")
            (output / f"{stem}.failure.txt").write_text(f"step={step+1}/{count}\n{type(exc).__name__}: {exc}\n", encoding="utf-8")
            raise
        if abs(totals["total"] - sum(totals[name] for name in ("bg", "aa", "at"))) > 1e-9 * max(1.0, totals["total"]):
            raise RuntimeError("entropy channel additivity failure")
        primitive = conservative_to_primitive(state, gas)
        result: dict[str, object] = {"method": "B_u" if q_at == 0 else "D_u", "mesh": f"{mesh.nx}x{mesh.ny}", "q_aa": 3.96, "q_at": q_at, "E_at": totals["at"], "E_aa": totals["aa"], "E_bg": totals["bg"], "E_total": totals["total"], "max_Piat": maximum, "accepted_steps": count, "final_time": count * dt, "elapsed_s": elapsed_before + time.perf_counter() - started, "rho_min": float(np.min(primitive[..., 0])), "p_min": float(np.min(primitive[..., 3]))}
        if kind == "vortex":
            exact = vortex_case.exact_fields(mesh, count * dt, gas)["primitive"]
            result["L1_density"] = float(np.mean(np.abs(primitive[..., 0] - exact[..., 0])))
            result["L2_velocity"] = float(np.sqrt(np.mean(np.sum((primitive[..., 1:3] - exact[..., 1:3]) ** 2, axis=-1))))
        else:
            fronts = local_front_widths(primitive[..., 3], setup)
            spectrum = spectral_content(fronts["front_displacement"], setup.y, mode=case8_case.MODE)
            result.update({"shock_width": float(np.nanmean(fronts["width"])), "front_RMS": float(np.sqrt(np.nanmean(fronts["front_displacement"] ** 2))), "high_k_energy": spectrum["high_k_energy"], "front_window_fraction": totals["front_at"] / totals["at"] if totals["at"] > 0 else 0.0, "front_valid_rows": int(np.count_nonzero(np.isfinite(fronts["front"])))})
        np.save(output / f"{kind}_{n}_{result['method']}_density.npy", primitive[..., 0])
        (output / f"{kind}_{n}_{result['method']}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        emit(f"COMPLETE {json.dumps(result, allow_nan=False)}")
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("vortex", "case8"))
    parser.add_argument("--mesh", type=int, default=128)
    parser.add_argument("--q-at", type=float, choices=(0.0, 0.396), required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "high_order_transfer")
    parser.add_argument("--max-steps", type=int, default=None, help="Smoke run only; not scientific output")
    parser.add_argument("--resume", action="store_true", help="Resume an exact-protocol checkpoint, or append a fresh restart attempt")
    args = parser.parse_args()
    run(args.kind, args.mesh, args.q_at, args.output / args.kind, max_steps=args.max_steps, resume=args.resume)


if __name__ == "__main__":
    main()
