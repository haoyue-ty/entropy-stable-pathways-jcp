"""Configuration-backed ablation variants for the cross-mode flux."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from solver.core.euler import IdealGas
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_flux


@dataclass(frozen=True)
class CrossModeVariant:
    """One reproducible point in the ``q_aa``--``q_at`` ablation grid."""

    name: str
    q_aa: float
    q_at: float


def _nonnegative_parameter(value: object, field: str, path: Path) -> float:
    try:
        parameter = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{path}: {field} must be a finite non-negative number") from error
    if not np.isfinite(parameter) or parameter < 0.0:
        raise ValueError(f"{path}: {field} must be a finite non-negative number")
    return parameter


def load_cross_mode_variant(path: str | Path) -> CrossModeVariant:
    """Load one named two-parameter cross-mode ablation from a YAML file."""

    path = Path(path)
    with path.open(encoding="utf-8") as stream:
        document = yaml.safe_load(stream)
    if not isinstance(document, dict):
        raise ValueError(f"{path}: YAML document must be a mapping")
    required = {"name", "q_aa", "q_at"}
    missing = required - document.keys()
    if missing:
        raise ValueError(f"{path}: missing required field(s): {', '.join(sorted(missing))}")
    name = document["name"]
    if not isinstance(name, str) or not name:
        raise ValueError(f"{path}: name must be a non-empty string")
    if name != path.stem:
        raise ValueError(f"{path}: name must match the configuration filename")
    return CrossModeVariant(
        name=name,
        q_aa=_nonnegative_parameter(document["q_aa"], "q_aa", path),
        q_at=_nonnegative_parameter(document["q_at"], "q_at", path),
    )


def make_cross_mode_flux(variant: CrossModeVariant) -> Callable[[np.ndarray, np.ndarray, np.ndarray, IdealGas], np.ndarray]:
    """Bind a variant to the single production cross-mode flux implementation."""

    return partial(proposed_cross_mode_flux, q_aa=variant.q_aa, q_at=variant.q_at)
