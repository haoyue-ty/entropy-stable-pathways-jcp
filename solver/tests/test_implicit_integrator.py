import numpy as np
import pytest

import solver.core.implicit_integrator as implicit_integrator
from solver.core.euler import IdealGas, primitive_to_conservative
from solver.core.implicit_integrator import (
    advance_backward_euler_jfnk,
    assemble_colored_sparse_jacobian,
    build_checkerboard_block_jacobi,
)


def test_backward_euler_jfnk_keeps_physical_constant_state_for_zero_rhs():
    gas = IdealGas()
    initial = primitive_to_conservative(np.array([[[1.0, 0.2, 0.0, 1.0]]]), gas)

    state, history = advance_backward_euler_jfnk(
        initial, final_time=0.2, steps=2, rhs=lambda u: np.zeros_like(u), gas=gas
    )

    np.testing.assert_allclose(state, initial)
    assert history.times == [0.0, 0.1, 0.2]
    assert history.newton_iterations == [0, 0]


def test_backward_euler_jfnk_solves_linear_decay_without_changing_step_size():
    gas = IdealGas()
    initial = primitive_to_conservative(np.array([[[1.0, 0.0, 0.0, 1.0]]]), gas)

    state, history = advance_backward_euler_jfnk(
        initial, final_time=0.1, steps=1, rhs=lambda u: -u, gas=gas
    )

    np.testing.assert_allclose(state, initial / 1.1, rtol=1e-8, atol=1e-10)
    assert history.times[-1] == pytest.approx(0.1)


def test_backward_euler_preferred_newton_tolerance_is_absolute_scaled_rms():
    gas = IdealGas()
    initial = primitive_to_conservative(np.array([[[1.0, 0.0, 0.0, 1.0]]]), gas)

    state, history = advance_backward_euler_jfnk(
        initial,
        final_time=0.1,
        steps=1,
        rhs=lambda u: -u,
        gas=gas,
        newton_tolerance=0.5,
    )

    np.testing.assert_array_equal(state, initial)
    assert history.newton_iterations == [0]


def test_backward_euler_legacy_newton_rtol_alias_remains_compatible():
    gas = IdealGas()
    initial = primitive_to_conservative(np.array([[[1.0, 0.0, 0.0, 1.0]]]), gas)

    preferred, _ = advance_backward_euler_jfnk(
        initial,
        final_time=0.1,
        steps=1,
        rhs=lambda u: -u,
        gas=gas,
        newton_tolerance=0.5,
    )
    legacy, _ = advance_backward_euler_jfnk(
        initial,
        final_time=0.1,
        steps=1,
        rhs=lambda u: -u,
        gas=gas,
        newton_rtol=0.5,
    )

    np.testing.assert_array_equal(legacy, preferred)
    assert (
        implicit_integrator.DEFAULT_NEWTON_RTOL
        == implicit_integrator.DEFAULT_NEWTON_TOLERANCE
    )


def test_backward_euler_rejects_conflicting_newton_tolerance_aliases():
    gas = IdealGas()
    initial = primitive_to_conservative(np.array([[[1.0, 0.0, 0.0, 1.0]]]), gas)

    with pytest.raises(ValueError, match="newton_tolerance and newton_rtol conflict"):
        advance_backward_euler_jfnk(
            initial,
            final_time=0.1,
            steps=1,
            rhs=lambda u: -u,
            gas=gas,
            newton_tolerance=0.2,
            newton_rtol=0.3,
        )


def test_backward_euler_jfnk_calls_the_accepted_step_callback_with_a_state_copy():
    gas = IdealGas()
    initial = primitive_to_conservative(np.array([[[1.0, 0.2, 0.0, 1.0]]]), gas)
    snapshots = []

    state, _ = advance_backward_euler_jfnk(
        initial,
        final_time=0.2,
        steps=2,
        rhs=lambda u: np.zeros_like(u),
        gas=gas,
        on_accepted_step=lambda u, history: snapshots.append((u, history.times[-1])),
    )

    assert [time for _, time in snapshots] == [0.1, 0.2]
    np.testing.assert_allclose(snapshots[-1][0], state)
    assert not np.shares_memory(snapshots[-1][0], state)


def test_backward_euler_failure_on_first_step_preserves_structured_context():
    gas = IdealGas()
    initial = primitive_to_conservative(np.array([[[1.0, 0.0, 0.0, 1.0]]]), gas)

    def failing_rhs(state):
        raise RuntimeError("deterministic first-step RHS failure")

    with pytest.raises(implicit_integrator.ImplicitStepFailure) as caught:
        advance_backward_euler_jfnk(
            initial,
            final_time=0.1,
            steps=1,
            rhs=failing_rhs,
            gas=gas,
        )

    failure = caught.value
    assert failure.history.times == [0.0]
    assert failure.failed_step == 1
    assert failure.newton_iteration == 0
    assert failure.gmres_inner_iterations_current == 0
    assert failure.gmres_inner_iterations_total == 0
    assert np.isnan(failure.scaled_residual_rms)
    assert failure.failure_phase == "initial_residual"
    assert not failure.step_accepted
    assert isinstance(failure.original_reason, RuntimeError)
    assert str(failure.original_reason) == "deterministic first-step RHS failure"


def test_backward_euler_failure_after_one_step_preserves_accepted_history():
    gas = IdealGas()
    initial = primitive_to_conservative(np.array([[[1.0, 0.0, 0.0, 1.0]]]), gas)

    def threshold_rhs(state):
        if np.max(state[..., 0]) >= 1.021:
            raise ValueError("deterministic second-step RHS threshold")
        value = np.zeros_like(state)
        value[..., 0] = 0.2
        return value

    with pytest.raises(implicit_integrator.ImplicitStepFailure) as caught:
        advance_backward_euler_jfnk(
            initial,
            final_time=0.2,
            steps=2,
            rhs=threshold_rhs,
            gas=gas,
        )

    failure = caught.value
    assert failure.history.times == [0.0, 0.1]
    assert failure.history.newton_iterations == [1]
    assert failure.failed_step == 2
    assert failure.newton_iteration == 0
    assert failure.gmres_inner_iterations_current >= 1
    assert failure.gmres_inner_iterations_total >= failure.gmres_inner_iterations_current
    assert np.isfinite(failure.scaled_residual_rms)
    assert failure.failure_phase == "line_search"
    assert not failure.step_accepted
    assert isinstance(failure.original_reason, ValueError)
    assert str(failure.original_reason) == "deterministic second-step RHS threshold"


def test_backward_euler_callback_failure_marks_the_step_as_accepted():
    gas = IdealGas()
    initial = primitive_to_conservative(np.array([[[1.0, 0.0, 0.0, 1.0]]]), gas)

    def failing_callback(state, history):
        raise RuntimeError("deterministic accepted-step callback failure")

    with pytest.raises(implicit_integrator.ImplicitStepFailure) as caught:
        advance_backward_euler_jfnk(
            initial,
            final_time=0.1,
            steps=1,
            rhs=lambda state: np.zeros_like(state),
            gas=gas,
            on_accepted_step=failing_callback,
        )

    failure = caught.value
    assert failure.history.times == [0.0, 0.1]
    assert failure.history.newton_iterations == [0]
    assert failure.failed_step == 1
    assert failure.newton_iteration == 0
    assert failure.failure_phase == "accepted_step_callback"
    assert failure.step_accepted
    assert isinstance(failure.original_reason, RuntimeError)
    assert str(failure.original_reason) == "deterministic accepted-step callback failure"


def test_checkerboard_block_jacobi_inverts_a_cell_local_scaled_operator():
    state = np.ones((4, 4, 4))
    factors = np.array([2.0, 3.0, 5.0, 7.0])

    preconditioner = build_checkerboard_block_jacobi(lambda u: u * factors, state, np.ones_like(state))
    vector = np.arange(state.size, dtype=float) + 1.0

    np.testing.assert_allclose(preconditioner @ vector, vector / np.broadcast_to(factors, state.shape).ravel())


def test_colored_sparse_jacobian_recovers_a_periodic_nearest_neighbor_operator():
    state = np.ones((4, 4, 4))

    def residual(u):
        return 2.0 * u + np.roll(u, 1, axis=0) - 0.5 * np.roll(u, -1, axis=1)

    matrix = assemble_colored_sparse_jacobian(residual, state, np.ones_like(state))
    vector = np.arange(state.size, dtype=float).reshape(state.shape)

    np.testing.assert_allclose(matrix @ vector.ravel(), residual(vector).ravel(), rtol=1e-8, atol=1e-8)


def test_central_colored_sparse_jacobian_recovers_a_periodic_nearest_neighbor_operator():
    state = np.ones((4, 4, 4))

    def residual(u):
        return 2.0 * u + np.roll(u, 1, axis=0) - 0.5 * np.roll(u, -1, axis=1)

    matrix = assemble_colored_sparse_jacobian(residual, state, np.ones_like(state), central=True)
    vector = np.arange(state.size, dtype=float).reshape(state.shape)

    np.testing.assert_allclose(matrix @ vector.ravel(), residual(vector).ravel(), rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize(("ny", "nx"), ((1, 4), (4, 1)))
def test_colored_sparse_jacobian_recovers_one_dimensional_periodic_action(ny, nx):
    axis = 1 if nx > 1 else 0
    state = np.ones((ny, nx, 4))

    def residual(u):
        return 2.0 * u + np.roll(u, 1, axis=axis) - 0.5 * np.roll(u, -1, axis=axis)

    matrix = assemble_colored_sparse_jacobian(residual, state, np.ones_like(state))
    vector = np.arange(state.size, dtype=float).reshape(state.shape)

    np.testing.assert_allclose(
        matrix @ vector.ravel(),
        residual(vector).ravel(),
        rtol=1.0e-8,
        atol=1.0e-8,
    )


@pytest.mark.parametrize(("ny", "nx"), ((1, 2), (2, 1)))
def test_colored_sparse_jacobian_does_not_duplicate_size_two_periodic_neighbor(ny, nx):
    axis = 1 if nx > 1 else 0
    state = np.ones((ny, nx, 4))

    def residual(u):
        return 2.0 * u + np.roll(u, 1, axis=axis) - 0.5 * np.roll(u, -1, axis=axis)

    matrix = assemble_colored_sparse_jacobian(residual, state, np.ones_like(state))
    vector = np.arange(state.size, dtype=float).reshape(state.shape)

    np.testing.assert_allclose(
        matrix @ vector.ravel(),
        residual(vector).ravel(),
        rtol=1.0e-8,
        atol=1.0e-8,
    )
