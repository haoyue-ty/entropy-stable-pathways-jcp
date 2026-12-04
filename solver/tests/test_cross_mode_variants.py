from pathlib import Path

import numpy as np

from solver.core.euler import IdealGas, primitive_to_conservative
from solver.experiments.cross_mode_variants import load_cross_mode_variant, make_cross_mode_flux
from solver.fluxes.proposed_cross_mode import proposed_cross_mode_flux
from solver.fluxes.sos_v4 import Q_S


CONFIG_DIRECTORY = Path(__file__).parents[1] / "experiments" / "configs"


def test_four_cross_mode_ablation_configs_select_the_expected_dissipation_channels():
    variants = {
        name: load_cross_mode_variant(CONFIG_DIRECTORY / f"{name}.yaml")
        for name in ("original", "reduced_qaa", "at_only", "proposed")
    }

    assert variants["original"].q_aa == Q_S
    assert variants["original"].q_at == 0.0
    assert variants["reduced_qaa"].q_aa < variants["original"].q_aa
    assert variants["reduced_qaa"].q_at == 0.0
    assert variants["at_only"].q_aa == Q_S
    assert variants["at_only"].q_at > 0.0
    assert variants["proposed"].q_aa == variants["reduced_qaa"].q_aa
    assert variants["proposed"].q_at == variants["at_only"].q_at

    gas = IdealGas()
    left = primitive_to_conservative(np.array([1.0, 0.2, 0.0, 1.0]), gas)
    right = primitive_to_conservative(np.array([0.8, -0.1, 0.3, 0.7]), gas)
    normal = np.array([1.0, 0.0])
    configured_flux = make_cross_mode_flux(variants["proposed"])

    np.testing.assert_allclose(
        configured_flux(left, right, normal, gas),
        proposed_cross_mode_flux(left, right, normal, gas, q_aa=variants["proposed"].q_aa, q_at=variants["proposed"].q_at),
    )
