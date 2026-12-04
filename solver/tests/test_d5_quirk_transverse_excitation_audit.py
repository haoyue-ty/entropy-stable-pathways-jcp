"""Tests for the read-only D5 Quirk transverse-excitation audit."""

from __future__ import annotations

import numpy as np

from solver.experiments import d5_quirk_transverse_excitation_audit as d5


def test_threshold_crossings_reports_all_linear_sign_changes_and_selected_first_pair():
    x = np.arange(5, dtype=float)
    normalized = np.array([1.0, 0.8, 0.2, 0.85, 0.0])

    crossings = d5.threshold_crossings(x, normalized, 0.5)

    assert len(crossings) == 3
    assert crossings[0] == 1.5
    assert d5.select_first_crossing_pair(
        d5.threshold_crossings(x, normalized, 0.9), crossings
    ) == (0.5, 1.5)


def test_excitation_classification_distinguishes_geometry_state_only_and_no_mode():
    assert d5.classify_excitation(
        geometric_change=True, state_change=True, max_y_momentum_rhs=0.0
    ) == "GEOMETRIC_QUIRK_ACTIVE"
    assert d5.classify_excitation(
        geometric_change=False, state_change=True, max_y_momentum_rhs=1.0e-12
    ) == "CARTESIAN_STATE_PERTURBATION_ONLY"
    assert d5.classify_excitation(
        geometric_change=False, state_change=True, max_y_momentum_rhs=0.0
    ) == "TRANSVERSE_MODE_NOT_EXCITED"


def test_density_crossing_audit_marks_a_unique_first_pair_as_non_artifactual():
    x = np.arange(4, dtype=float) + 0.5
    density = np.array([[6.0, 6.0, 3.5, 1.0]] * 2)

    audit = d5.audit_density_crossings(density, x, rho_pre=1.0, rho_post=6.0)

    assert audit["row_count"] == 2
    assert all(row["crossing_count_10"] == 1 for row in audit["rows"])
    assert all(row["crossing_count_90"] == 1 for row in audit["rows"])
    assert audit["crossing_selection_artifact"] is False
