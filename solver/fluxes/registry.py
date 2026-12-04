"""Frozen registry for the external numerical fluxes already in the solver.

The registry intentionally exposes canonical method identifiers only.  It does
not normalize or alias identifiers, because comparative manifests must retain
the exact selected method name.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

from solver.core.finite_volume import NumericalFlux
from solver.fluxes.ausm_plus_up import AUSMPlusUpConfig, make_ausm_plus_up_flux
from solver.fluxes.chandrashekar_es import chandrashekar_ec_ev_llf_flux
from solver.fluxes.hllc import hllc_flux
from solver.fluxes.hlle import hlle_flux
from solver.fluxes.hllemcc import hllemcc_flux
from solver.fluxes.roe import roe_flux
from solver.fluxes.rusanov import rusanov_flux


MethodId = Literal[
    "roe_hh",
    "hlle",
    "hllc",
    "hllemcc",
    "ausm_plus_up",
    "chandrashekar_ec_ev_llf",
    "rusanov",
]


@dataclass(frozen=True, slots=True)
class FluxMetadata:
    """Immutable, manifest-ready description of one registered flux."""

    method_id: MethodId
    display_name: str
    family: str
    canonical_reference: str
    standard_settings: Mapping[str, str]
    entropy_property: str
    shock_sensor: str
    multidimensional_control: str
    positivity_strategy: str
    implementation_source: str
    canonical_source_name: str | None = None
    dissipation_family: str | None = None
    conservative_variable_rusanov: bool | None = None
    manuscript_labels: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Return JSON-serializable metadata without exposing mutable settings."""

        return {
            "method_id": self.method_id,
            "display_name": self.display_name,
            "family": self.family,
            "canonical_reference": self.canonical_reference,
            "standard_settings": dict(self.standard_settings),
            "entropy_property": self.entropy_property,
            "shock_sensor": self.shock_sensor,
            "multidimensional_control": self.multidimensional_control,
            "positivity_strategy": self.positivity_strategy,
            "implementation_source": self.implementation_source,
            "canonical_source_name": self.canonical_source_name,
            "dissipation_family": self.dissipation_family,
            "conservative_variable_rusanov": self.conservative_variable_rusanov,
            "manuscript_labels": list(self.manuscript_labels),
        }


@dataclass(frozen=True, slots=True)
class RegisteredFlux:
    """One callable numerical flux and its immutable baseline metadata."""

    metadata: FluxMetadata
    flux: NumericalFlux | None = None
    configured_factory: Callable[[AUSMPlusUpConfig], NumericalFlux] | None = None


def _settings(**values: str) -> Mapping[str, str]:
    return MappingProxyType(values)


_REGISTRY: Final[Mapping[MethodId, RegisteredFlux]] = MappingProxyType(
    {
        "roe_hh": RegisteredFlux(
            metadata=FluxMetadata(
                method_id="roe_hh",
                display_name="Roe-HH",
                family="Characteristic Roe",
                canonical_reference="Roe (1981), with the existing Harten-Hyman entropy correction",
                standard_settings=_settings(
                    entropy_fix="Harten-Hyman acoustic fan-crossing quadratic correction",
                    characteristic_decomposition="Roe-averaged Euler eigensystem",
                ),
                entropy_property="No formal entropy-stability claim",
                shock_sensor="None",
                multidimensional_control="Face-normal rotation to local normal/tangential coordinates",
                positivity_strategy="No flux fallback or clipping",
                implementation_source="solver/fluxes/roe.py",
            ),
            flux=roe_flux,
        ),
        "hlle": RegisteredFlux(
            metadata=FluxMetadata(
                method_id="hlle",
                display_name="HLLE",
                family="Robust HLL",
                canonical_reference="Einfeldt (1988), using the existing Davis left/right acoustic signal-speed bounds",
                standard_settings=_settings(
                    wave_speeds="Davis left/right acoustic signal-speed bounds",
                    intermediate_state="HLLE two-wave state",
                ),
                entropy_property="No formal entropy-stability claim",
                shock_sensor="None",
                multidimensional_control="Face-normal rotation to local normal/tangential coordinates",
                positivity_strategy="No flux fallback or clipping",
                implementation_source="solver/fluxes/hlle.py",
            ),
            flux=hlle_flux,
        ),
        "hllc": RegisteredFlux(
            metadata=FluxMetadata(
                method_id="hllc",
                display_name="HLLC",
                family="Contact-resolving HLL",
                canonical_reference="Toro, Spruce, and Speares (1994), using the existing HLLC contact state",
                standard_settings=_settings(
                    wave_speeds="Davis left/right acoustic signal-speed bounds",
                    contact_wave="Standard HLLC pressure/contact-star-state restoration",
                ),
                entropy_property="No formal entropy-stability claim",
                shock_sensor="None",
                multidimensional_control="Face-normal rotation to local normal/tangential coordinates",
                positivity_strategy="No flux fallback or clipping",
                implementation_source="solver/fluxes/hllc.py",
            ),
            flux=hllc_flux,
        ),
        "hllemcc": RegisteredFlux(
            metadata=FluxMetadata(
                method_id="hllemcc",
                display_name="HLLEMCC",
                family="Carbuncle-cured HLL",
                canonical_reference="Kemm (2018), Applied Mathematics and Computation 320, Eq. 14--22",
                standard_settings=_settings(
                    wave_speeds="Einfeldt Roe-plus-endpoint acoustic bounds including zero",
                    hllem_correction="Kemm (2018) Eq. 15 original Einfeldt S_L/S_R coefficient",
                    anti_diffusion="K=diag(0,(1-phi)*delta,(1-phi)*delta,0)",
                    delta="2*(1-abs(Roe normal velocity)/(Roe sound speed+abs(Roe normal velocity)))",
                    alpha="0.33",
                    beta="0.33",
                    epsilon="0.01",
                    directional_mach="project protocol: abs(Roe-averaged normal velocity) / Roe-averaged sound speed",
                    directional_mach_provenance="protocol-completion convention; not uniquely specified by Kemm",
                ),
                entropy_property="No formal entropy-stability claim",
                shock_sensor="Kemm Rankine-Hugoniot residual sensor suppressing contact/entropy and shear anti-diffusion",
                multidimensional_control="Face-normal Roe residual with local normal/tangential rotation",
                positivity_strategy="No flux fallback or clipping",
                implementation_source="solver/fluxes/hllemcc.py",
            ),
            flux=hllemcc_flux,
        ),
        "ausm_plus_up": RegisteredFlux(
            metadata=FluxMetadata(
                method_id="ausm_plus_up",
                display_name="AUSM+-up",
                family="All-speed AUSM pressure--velocity splitting",
                canonical_reference="Liou (2006), Journal of Computational Physics 214, Eq. 18--30",
                standard_settings=_settings(
                    configuration="explicit AUSMPlusUpConfig(reference_mach, mode); no registry default",
                    modes="all_speed_reference_mach or shock_tube_basic",
                    critical_speed="Liou (2006) Eq. 30 one-sided max(a*_L,u_L), max(a*_R,-u_R)",
                    constants="Kp=0.25, Ku=0.75, sigma=1, beta=1/8; alpha=3/16*(-4+5*f_a^2)",
                    all_speed_factor="f_a=M_o*(2-M_o), M_o^2=min(1,max(Mbar^2,M_inf^2))",
                ),
                entropy_property="No formal entropy-stability claim",
                shock_sensor="AUSM+-up pressure-diffusion and velocity-diffusion terms; no separate shock sensor",
                multidimensional_control="Face-normal/tangential local rotation",
                positivity_strategy="No flux fallback or clipping",
                implementation_source="solver/fluxes/ausm_plus_up.py",
            ),
            configured_factory=make_ausm_plus_up_flux,
        ),
        "chandrashekar_ec_ev_llf": RegisteredFlux(
            metadata=FluxMetadata(
                method_id="chandrashekar_ec_ev_llf",
                display_name="Chandrashekar EC+EV-LLF",
                family="Entropy-conservative flux with entropy-variable dissipation",
                canonical_reference="Chandrashekar (2013), KEP-ES(Rus)",
                standard_settings=_settings(
                    ec_flux="source-exact logarithmic-mean KEP flux; kinetic term uses arithmetic mean of velocity squared",
                    entropy_variables="Euler entropy variables in face-local normal/tangent coordinates",
                    dissipation="Q=R*(lambda I)*S*R^T; lambda=abs(averaged normal velocity)+averaged sound speed",
                    rusanov_speed="source averaged state only; no endpoint maximum",
                ),
                entropy_property="Discrete entropy stable: [v]^T f_ES - [psi_n] = -0.5*[v]^T Q [v] <= 0",
                shock_sensor="None; matrix Rusanov entropy-variable dissipation",
                multidimensional_control="Face-normal/tangential local rotation",
                positivity_strategy="No flux fallback or clipping",
                implementation_source="solver/fluxes/chandrashekar_es.py",
                canonical_source_name="KEP-ES(Rus)",
                dissipation_family="entropy-variable matrix Rusanov",
                conservative_variable_rusanov=False,
                manuscript_labels=("Chandrashekar KEP-ES(Rus)", "EC+EV-Rusanov"),
            ),
            flux=chandrashekar_ec_ev_llf_flux,
        ),
        "rusanov": RegisteredFlux(
            metadata=FluxMetadata(
                method_id="rusanov",
                display_name="Rusanov/LLF",
                family="Scalar diffusion",
                canonical_reference="Local Lax-Friedrichs (Rusanov) flux as implemented natively",
                standard_settings=_settings(
                    dissipation_speed="local maximum acoustic speed",
                    state_space="conservative-variable local Lax-Friedrichs dissipation",
                ),
                entropy_property="Not registered as an entropy-stable baseline",
                shock_sensor="None",
                multidimensional_control="Physical supplied face normal",
                positivity_strategy="No flux fallback or clipping",
                implementation_source="solver/fluxes/rusanov.py",
            ),
            flux=rusanov_flux,
        ),
    }
)


def available_method_ids() -> tuple[MethodId, ...]:
    """Return the canonical, deliberately alias-free method identifiers."""

    return tuple(_REGISTRY)


def get_flux(method_id: MethodId, *, config: AUSMPlusUpConfig | None = None) -> NumericalFlux:
    """Return a common numerical-flux callable for a canonical baseline.

    AUSM+-up requires its frozen case-level reference Mach number; the registry
    rejects an omitted configuration rather than inventing a global default.
    """

    try:
        registered = _REGISTRY[method_id]
    except KeyError as error:
        raise KeyError(f"unknown flux method {method_id!r}; use one of {available_method_ids()}") from error
    if registered.flux is not None:
        if config is not None:
            raise ValueError(f"{method_id!r} does not accept an AUSMPlusUpConfig")
        return registered.flux
    if registered.configured_factory is None:  # pragma: no cover - registry construction invariant
        raise RuntimeError(f"registered flux {method_id!r} has no callable implementation")
    if config is None:
        raise ValueError("ausm_plus_up requires an explicit AUSMPlusUpConfig; the registry has no global reference Mach")
    return registered.configured_factory(config)


def get_metadata(method_id: MethodId) -> FluxMetadata:
    """Return immutable, JSON-ready metadata for ``method_id``."""

    try:
        return _REGISTRY[method_id].metadata
    except KeyError as error:
        raise KeyError(f"unknown flux method {method_id!r}; use one of {available_method_ids()}") from error
