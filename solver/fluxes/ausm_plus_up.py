"""Liou (2006) AUSM+-up flux with an explicit case-level reference Mach.

``AUSMPlusUpConfig`` deliberately carries the reference Mach number instead of
silently baking an arbitrary value into a process-global numerical flux.  The
factory returns the standard four-argument ``NumericalFlux`` callable used by
the first-order Cartesian and curvilinear finite-volume operators.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Literal, TypeAlias

import numpy as np

from solver.core.euler import IdealGas
from solver.core.finite_volume import NumericalFlux
from solver.fluxes.common import from_local_flux, local_primitives, to_local_state


AUSMPlusUpMode: TypeAlias = Literal["all_speed_reference_mach", "shock_tube_basic"]
AUSM_PLUS_UP_KP = 0.25
AUSM_PLUS_UP_KU = 0.75
AUSM_PLUS_UP_SIGMA = 1.0
AUSM_PLUS_UP_BETA = 0.125


@dataclass(frozen=True, slots=True)
class AUSMPlusUpConfig:
    """Frozen case-level settings for one AUSM+-up baseline invocation.

    ``reference_mach`` is the physical freestream/reference Mach fixed in a
    comparison case.  ``shock_tube_basic`` is the separately frozen static
    shock-tube classification, for which Liou's all-speed factor is set to one.
    """

    reference_mach: float
    mode: AUSMPlusUpMode = "all_speed_reference_mach"

    def __post_init__(self) -> None:
        if not np.isfinite(self.reference_mach) or self.reference_mach <= 0.0:
            raise ValueError("reference_mach must be finite and positive")
        if self.mode not in ("all_speed_reference_mach", "shock_tube_basic"):
            raise ValueError("mode must be 'all_speed_reference_mach' or 'shock_tube_basic'")


def ausm_plus_up_mach_split(mach: np.ndarray, fa: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Return Liou (2006) Eq. 20--22 fourth-order Mach-number splits."""

    mach = np.asarray(mach, dtype=float)
    fa = np.asarray(fa, dtype=float)
    mach_one_plus = 0.5 * (mach + np.abs(mach))
    mach_one_minus = 0.5 * (mach - np.abs(mach))
    mach_two_plus = 0.25 * (mach + 1.0) ** 2
    mach_two_minus = -0.25 * (mach - 1.0) ** 2
    beta = AUSM_PLUS_UP_BETA
    fourth_plus_subsonic = mach_two_plus * (1.0 - 16.0 * beta * mach_two_minus)
    fourth_minus_subsonic = mach_two_minus * (1.0 + 16.0 * beta * mach_two_plus)
    supersonic = np.abs(mach) >= 1.0
    return (
        np.where(supersonic, mach_one_plus, fourth_plus_subsonic),
        np.where(supersonic, mach_one_minus, fourth_minus_subsonic),
    )


def ausm_plus_up_pressure_split(mach: np.ndarray, fa: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Return Liou (2006) Eq. 23--26 fifth-order pressure splits."""

    mach = np.asarray(mach, dtype=float)
    fa = np.asarray(fa, dtype=float)
    mach_one_plus = 0.5 * (mach + np.abs(mach))
    mach_one_minus = 0.5 * (mach - np.abs(mach))
    mach_two_plus = 0.25 * (mach + 1.0) ** 2
    mach_two_minus = -0.25 * (mach - 1.0) ** 2
    alpha = 3.0 / 16.0 * (-4.0 + 5.0 * fa * fa)
    fifth_plus_subsonic = mach_two_plus * ((2.0 - mach) - 16.0 * alpha * mach * mach_two_minus)
    fifth_minus_subsonic = mach_two_minus * ((-2.0 - mach) + 16.0 * alpha * mach * mach_two_plus)
    supersonic = np.abs(mach) >= 1.0
    # In the supersonic branch M_1^+/M and M_1^-/M reduce exactly to selectors.
    plus_supersonic = np.where(mach > 0.0, 1.0, 0.0)
    minus_supersonic = np.where(mach < 0.0, 1.0, 0.0)
    return (
        np.where(supersonic, plus_supersonic, fifth_plus_subsonic),
        np.where(supersonic, minus_supersonic, fifth_minus_subsonic),
    )


def ausm_plus_up_face_data(
    left_state: np.ndarray,
    right_state: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    config: AUSMPlusUpConfig,
) -> dict[str, np.ndarray]:
    """Expose source-locked local face quantities for focused audit tests.

    This diagnostic helper introduces no numerical regularisation; it merely
    evaluates the same Eq. 18--30 quantities used by the flux.
    """

    left = to_local_state(left_state, normal)
    right = to_local_state(right_state, normal)
    rho_left, un_left, ut_left, pressure_left, _, enthalpy_left = local_primitives(left, gas)
    rho_right, un_right, ut_right, pressure_right, _, enthalpy_right = local_primitives(right, gas)
    star_factor = 2.0 * (gas.gamma - 1.0) / (gas.gamma + 1.0)
    a_star_left = np.sqrt(star_factor * enthalpy_left)
    a_star_right = np.sqrt(star_factor * enthalpy_right)
    # Liou (2006) Eq. 30, intentionally one-sided rather than abs(u_n).
    ahat_left = a_star_left * a_star_left / np.maximum(a_star_left, un_left)
    ahat_right = a_star_right * a_star_right / np.maximum(a_star_right, -un_right)
    a12 = np.minimum(ahat_left, ahat_right)
    mach_left = un_left / a12
    mach_right = un_right / a12
    mach_bar_squared = (un_left * un_left + un_right * un_right) / (2.0 * a12 * a12)
    if config.mode == "all_speed_reference_mach":
        mach_zero_squared = np.minimum(1.0, np.maximum(mach_bar_squared, config.reference_mach**2))
        mach_zero = np.sqrt(mach_zero_squared)
        fa = mach_zero * (2.0 - mach_zero)
    else:
        mach_zero_squared = np.ones_like(mach_bar_squared)
        fa = np.ones_like(mach_bar_squared)
    return {
        "rho_left": rho_left,
        "rho_right": rho_right,
        "normal_velocity_left": un_left,
        "normal_velocity_right": un_right,
        "tangential_velocity_left": ut_left,
        "tangential_velocity_right": ut_right,
        "pressure_left": pressure_left,
        "pressure_right": pressure_right,
        "enthalpy_left": enthalpy_left,
        "enthalpy_right": enthalpy_right,
        "ahat_left": ahat_left,
        "ahat_right": ahat_right,
        "a12": a12,
        "mach_left": mach_left,
        "mach_right": mach_right,
        "mach_bar_squared": mach_bar_squared,
        "mach_zero_squared": mach_zero_squared,
        "fa": fa,
    }


def ausm_plus_up_flux(
    left_state: np.ndarray,
    right_state: np.ndarray,
    normal: np.ndarray,
    gas: IdealGas,
    *,
    config: AUSMPlusUpConfig,
) -> np.ndarray:
    """Return the Liou (2006) AUSM+-up flux for a frozen case configuration."""

    left = to_local_state(left_state, normal)
    right = to_local_state(right_state, normal)
    data = ausm_plus_up_face_data(left_state, right_state, normal, gas, config)
    rho_left = data["rho_left"]
    rho_right = data["rho_right"]
    un_left = data["normal_velocity_left"]
    un_right = data["normal_velocity_right"]
    pressure_left = data["pressure_left"]
    pressure_right = data["pressure_right"]
    a12 = data["a12"]
    mach_bar_squared = data["mach_bar_squared"]
    fa = data["fa"]
    mach_left = data["mach_left"]
    mach_right = data["mach_right"]
    mach_left_plus, _ = ausm_plus_up_mach_split(mach_left, fa)
    _, mach_right_minus = ausm_plus_up_mach_split(mach_right, fa)
    pressure_left_plus, _ = ausm_plus_up_pressure_split(mach_left, fa)
    _, pressure_right_minus = ausm_plus_up_pressure_split(mach_right, fa)

    rho12 = 0.5 * (rho_left + rho_right)
    mach12 = (
        mach_left_plus
        + mach_right_minus
        - AUSM_PLUS_UP_KP
        / fa
        * np.maximum(1.0 - AUSM_PLUS_UP_SIGMA * mach_bar_squared, 0.0)
        * (pressure_right - pressure_left)
        / (rho12 * a12 * a12)
    )
    mass_flux = a12 * mach12 * np.where(mach12 > 0.0, rho_left, rho_right)
    pressure12 = (
        pressure_left_plus * pressure_left
        + pressure_right_minus * pressure_right
        - AUSM_PLUS_UP_KU
        * pressure_left_plus
        * pressure_right_minus
        * (rho_left + rho_right)
        * (fa * a12)
        * (un_right - un_left)
    )
    upwind = np.where((mach12 > 0.0)[..., None], left, right)
    _, upwind_un, upwind_ut, _, _, upwind_enthalpy = local_primitives(upwind, gas)
    zeros = np.zeros_like(mass_flux)
    local_flux = mass_flux[..., None] * np.stack(
        (np.ones_like(mass_flux), upwind_un, upwind_ut, upwind_enthalpy), axis=-1
    ) + np.stack((zeros, pressure12, zeros, zeros), axis=-1)
    return from_local_flux(local_flux, normal)


def make_ausm_plus_up_flux(config: AUSMPlusUpConfig) -> NumericalFlux:
    """Bind a case-level configuration and return the common four-argument flux."""

    if not isinstance(config, AUSMPlusUpConfig):
        raise TypeError("config must be an AUSMPlusUpConfig")
    return partial(ausm_plus_up_flux, config=config)
