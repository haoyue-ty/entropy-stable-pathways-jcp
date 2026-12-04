"""Optional PETSc-backed fixed-step backward-Euler integrator.

This module intentionally imports :mod:`petsc4py` only when the solver is
called.  The normal Windows/SciPy workflow therefore remains usable without a
PETSc installation, while WSL/Linux runs can use PETSc's global sparse linear
algebra for the paper-scale Gresho case.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from solver.core.euler import IdealGas, assert_physical
from solver.core.implicit_integrator import ImplicitHistory, Rhs, _residual, assemble_colored_sparse_jacobian


def advance_backward_euler_petsc(
    initial_state: np.ndarray,
    final_time: float,
    steps: int,
    rhs: Rhs,
    gas: IdealGas,
    *,
    newton_rtol: float = 1.0e-9,
    newton_maxiter: int = 16,
    ksp_rtol: float = 1.0e-2,
    ksp_maxiter: int = 1600,
    pc_type: str = "gamg",
    on_accepted_step: Callable[[np.ndarray, ImplicitHistory], None] | None = None,
) -> tuple[np.ndarray, ImplicitHistory]:
    """Advance a fixed-step physical Euler state with PETSc SNES/KSP.

    Each backward-Euler step uses a globally assembled colored finite-
    difference Jacobian and PETSc's Newton line-search solver.  The matrix is
    refreshed at each Newton iterate; this is deliberately more expensive to
    assemble than the SciPy frozen-ILU path, but avoids relying on a local
    preconditioner for the paper's 128-by-128 low-Mach vortex.
    """

    try:
        from petsc4py import PETSc
    except ImportError as error:  # pragma: no cover - exercised only without optional dependency.
        raise RuntimeError(
            "PETSc backend requires petsc4py. Use the WSL cfd-petsc environment or install petsc4py."
        ) from error

    if final_time < 0.0:
        raise ValueError("final_time must be non-negative")
    if not isinstance(steps, int) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if not 0.0 < newton_rtol < 1.0 or not 0.0 < ksp_rtol < 1.0:
        raise ValueError("solver relative tolerances must lie in (0, 1)")
    if newton_maxiter < 1 or ksp_maxiter < 1:
        raise ValueError("iteration limits must be positive")

    state = np.asarray(initial_state, dtype=float).copy()
    assert_physical(state, gas)
    dt = final_time / steps
    history = ImplicitHistory(times=[0.0])

    for step in range(steps):
        old_state = state.copy()
        component_scale = np.maximum(np.abs(old_state), 1.0)
        size = state.size

        def scaled_residual(candidate: np.ndarray) -> np.ndarray:
            return _residual(candidate, old_state, dt, rhs) / component_scale

        # PETSc owns its matrix copy; the SciPy temporary can be released as
        # soon as PETSc has received the CSR arrays.
        initial_jacobian = assemble_colored_sparse_jacobian(scaled_residual, old_state, component_scale)
        jacobian = PETSc.Mat().createAIJ(
            (size, size), csr=(initial_jacobian.indptr, initial_jacobian.indices, initial_jacobian.data), comm=PETSc.COMM_SELF
        )
        jacobian.assemble()
        # The colored Jacobian differentiates with respect to U/scale, as
        # does the existing matrix-free JFNK operator.  Keep PETSc's unknown
        # in that dimensionless coordinate so its Newton correction has the
        # same meaning as the SciPy correction.
        solution = PETSc.Vec().createWithArray((old_state / component_scale).ravel().copy(), comm=PETSc.COMM_SELF)
        residual_vector = PETSc.Vec().createSeq(size, comm=PETSc.COMM_SELF)
        snes = PETSc.SNES().create(comm=PETSc.COMM_SELF)

        def form_function(_snes, vector, function):
            candidate = component_scale * vector.getArray(readonly=True).reshape(state.shape)
            try:
                assert_physical(candidate, gas)
                residual = scaled_residual(candidate)
                if not np.all(np.isfinite(residual)):
                    raise ValueError("non-finite residual")
                function.getArray()[:] = residual.ravel()
            except ValueError:
                # A finite, very large residual lets SNES's line search reject
                # an unphysical trial state without mutating or repairing it.
                function.getArray()[:] = 1.0e20

        def form_jacobian(_snes, vector, matrix, preconditioner):
            candidate = component_scale * vector.getArray(readonly=True).reshape(state.shape)
            approximation = assemble_colored_sparse_jacobian(scaled_residual, candidate, component_scale)
            matrix.zeroEntries()
            matrix.setValuesCSR(approximation.indptr, approximation.indices, approximation.data)
            matrix.assemble()
            if preconditioner.handle != matrix.handle:
                preconditioner.zeroEntries()
                preconditioner.setValuesCSR(approximation.indptr, approximation.indices, approximation.data)
                preconditioner.assemble()

        snes.setFunction(form_function, residual_vector)
        snes.setJacobian(form_jacobian, jacobian, jacobian)
        snes.setType(PETSc.SNES.Type.NEWTONLS)
        # PETSc measures an L2 norm whereas this solver's acceptance criterion
        # is RMS.  The matching absolute tolerance also handles an exactly
        # zero initial residual without entering a needless line search.
        snes.setTolerances(rtol=newton_rtol, atol=newton_rtol * np.sqrt(size), stol=0.0, max_it=newton_maxiter)
        ksp = snes.getKSP()
        ksp.setType(PETSc.KSP.Type.PREONLY if pc_type == "lu" else PETSc.KSP.Type.GMRES)
        ksp.setTolerances(rtol=ksp_rtol, atol=0.0, max_it=ksp_maxiter)
        ksp.getPC().setType(pc_type)
        snes.setFromOptions()
        snes.solve(None, solution)

        reason = snes.getConvergedReason()
        newton_iterations = snes.getIterationNumber()
        linear_iterations = snes.getLinearSolveIterations()
        candidate = (component_scale * solution.getArray(readonly=True).reshape(state.shape)).copy()
        try:
            assert_physical(candidate, gas)
            residual_norm = float(np.linalg.norm(scaled_residual(candidate).ravel()) / np.sqrt(size))
        finally:
            snes.destroy()
            residual_vector.destroy()
            solution.destroy()
            jacobian.destroy()
        if reason <= 0 or residual_norm > newton_rtol:
            raise ValueError(
                f"PETSc Newton failed at time step {(step + 1) * dt:.16g}: reason={reason}, residual={residual_norm:.3e}"
            )

        state = candidate
        history.newton_iterations.append(newton_iterations)
        history.gmres_iterations.append(linear_iterations)
        history.residual_norms.append(residual_norm)
        history.times.append((step + 1) * dt)
        if on_accepted_step is not None:
            on_accepted_step(state.copy(), history)

    return state, history
