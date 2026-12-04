"""Exact Euler entropy Hessian H(U) = d^2 eta / dU^2 = dw / dU (additive module).

Kept strictly separate from frozen ``solver/core/entropy.py``.
Uses the exact Barth/Chandrashekar entropy scaling factor C(U) satisfying
``C(U) C(U)^T = dU / dw = H(U)^{-1}`` for the mathematical entropy
``eta(U) = -rho * (ln(p) - gamma * ln(rho)) / (gamma - 1)``.
"""
from __future__ import annotations

import numpy as np

from solver.core.euler import IdealGas, conservative_to_primitive


def entropy_scaling_factor(state: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return C(U) of shape ``(..., 4, 4)`` satisfying ``C(U) C(U)^T = dU / dw``."""
    prim = conservative_to_primitive(state, gas)
    rho, u, v, p = np.moveaxis(prim, -1, 0)
    a = np.sqrt(gas.gamma * p / rho)
    k = 0.5 * (u * u + v * v)
    g = np.sqrt(gas.gamma - 1.0)
    c = np.zeros(np.shape(rho) + (4, 4), dtype=float)
    c[..., 0, 0] = 1.0
    c[..., 0, 3] = -g
    c[..., 1, 0] = u
    c[..., 1, 1] = a
    c[..., 1, 3] = -g * u
    c[..., 2, 0] = v
    c[..., 2, 2] = a
    c[..., 2, 3] = -g * v
    c[..., 3, 0] = k + a * a / (gas.gamma - 1.0)
    c[..., 3, 1] = a * u
    c[..., 3, 2] = a * v
    c[..., 3, 3] = -g * k
    return c * np.sqrt(rho[..., None, None] / gas.gamma)


def entropy_hessian_inverse(state: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return symmetric positive-definite ``H(U)^{-1} = dU / dw = C(U) C(U)^T``."""
    c = entropy_scaling_factor(state, gas)
    h_inv = c @ np.swapaxes(c, -1, -2)
    return 0.5 * (h_inv + np.swapaxes(h_inv, -1, -2))


def entropy_hessian(state: np.ndarray, gas: IdealGas) -> np.ndarray:
    """Return symmetric positive-definite ``H(U) = dw / dU = d^2 eta / dU^2``."""
    c = entropy_scaling_factor(state, gas)
    c_inv = np.linalg.inv(c)
    h = np.swapaxes(c_inv, -1, -2) @ c_inv
    return 0.5 * (h + np.swapaxes(h, -1, -2))


def entropy_hessian_sqrt_factors(state: np.ndarray, gas: IdealGas) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(H^{1/2}, H^{-1/2})`` per cell using symmetric eigendecomposition."""
    h = entropy_hessian(state, gas)
    eigvals, eigvecs = np.linalg.eigh(h)
    if np.any(eigvals <= 0.0):
        raise ValueError("Entropy Hessian lost positive definiteness")
    s_pos = np.sqrt(eigvals)
    s_neg = 1.0 / s_pos
    h_half = np.einsum("...ij,...j,...kj->...ik", eigvecs, s_pos, eigvecs)
    h_inv_half = np.einsum("...ij,...j,...kj->...ik", eigvecs, s_neg, eigvecs)
    return 0.5 * (h_half + np.swapaxes(h_half, -1, -2)), 0.5 * (h_inv_half + np.swapaxes(h_inv_half, -1, -2))


def block_diagonal_entropy_hessian(base_1d: np.ndarray, gas: IdealGas) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble global ``(4*nx, 4*nx)`` block-diagonal ``(H, H^{1/2}, H^{-1/2})`` on a 1-D base."""
    base_1d = np.asarray(base_1d, dtype=float)
    if base_1d.ndim != 2 or base_1d.shape[-1] != 4:
        raise ValueError("base_1d must have shape (nx, 4)")
    nx = base_1d.shape[0]
    h_cells = entropy_hessian(base_1d, gas)
    h_half_cells, h_inv_half_cells = entropy_hessian_sqrt_factors(base_1d, gas)
    n = 4 * nx
    h_mat = np.zeros((n, n), dtype=float)
    h_half = np.zeros((n, n), dtype=float)
    h_inv_half = np.zeros((n, n), dtype=float)
    for i in range(nx):
        sl = slice(4 * i, 4 * (i + 1))
        h_mat[sl, sl] = h_cells[i]
        h_half[sl, sl] = h_half_cells[i]
        h_inv_half[sl, sl] = h_inv_half_cells[i]
    return h_mat, h_half, h_inv_half
