"""Pure diagnostics tests for the historical Shock-Vortex benchmark."""

from __future__ import annotations

import numpy as np
import pytest

from solver.core.mesh import CartesianMesh
from solver.diagnostics import shock_vortex as diagnostics


def test_local_crossing_rejects_vortex_secondary_extrema_and_keeps_anchored_main_shock():
    result = diagnostics.select_local_crossings(
        np.arange(11.0),
        np.array([0.0, 0.1, 0.5, 0.9, 1.0, 0.7, 0.3, 0.6, 0.9, 1.0, 1.0]),
        anchor_x=2.5,
        increasing=True,
    )

    assert result["selected_p10"] < result["selected_p50"] < result["selected_p90"]
    assert result["rejected_candidates"]


def test_matched_control_subtraction_preserves_known_vortex_centroid_and_circulation():
    mesh = CartesianMesh(nx=80, ny=40, xlim=(0.0, 2.0), ylim=(0.0, 1.0))
    x = mesh.xlim[0] + (np.arange(mesh.nx) + 0.5) * mesh.dx
    y = mesh.ylim[0] + (np.arange(mesh.ny) + 0.5) * mesh.dy
    xx, yy = np.meshgrid(x, y)
    radius2 = (xx - 1.0) ** 2 + (yy - 0.5) ** 2
    stream = np.exp(-radius2 / 0.02)
    interaction = np.zeros(mesh.shape + (4,))
    control = np.zeros_like(interaction)
    interaction[..., 0] = control[..., 0] = 1.0
    interaction[..., 3] = control[..., 3] = 1.0
    interaction[..., 1] = np.gradient(stream, mesh.dy, axis=0)
    interaction[..., 2] = -np.gradient(stream, mesh.dx, axis=1)

    metrics = diagnostics.tracked_vortex_metrics(interaction, control, mesh)

    assert metrics["centroid"] == pytest.approx((1.0, 0.5), abs=0.04)
    assert metrics["signed_circulation"] > 0.0
    assert metrics["enstrophy"] > 0.0
    assert metrics["core_radius"] > 0.0


def test_front_low_mode_and_high_frequency_content_are_reported_separately():
    coordinate = np.linspace(0.0, 1.0, 32)
    front = 0.7 + 0.1 * np.sin(2.0 * np.pi * coordinate) + 0.002 * (-1.0) ** np.arange(32)

    result = diagnostics.front_metrics(coordinate, front, cell_size=0.01)

    assert result["physical_low_mode_amplitude"] > 0.0
    assert result["hf_rms"] > 0.0
    assert result["high_mode_fraction"] > 0.0
