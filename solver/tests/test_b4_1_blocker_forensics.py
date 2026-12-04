from pathlib import Path


def test_forensics_distinguishes_known_good_ec_core_from_production_core():
    from solver.experiments.b4_1_blocker_forensics import central_ec_forensics

    result = central_ec_forensics(Path("."))

    assert result["reference_core"]["status"] == "PASS"
    assert result["production_core"]["status"] == "FAIL"
    assert result["conclusion"] == "B2-B: PRODUCTION_CORE_NOT_EC_FULL_ES_NOT_CERTIFIED"


def test_forensics_classifies_cross_mode_implementations_as_non_equivalent():
    from solver.experiments.b4_1_blocker_forensics import implementation_forensics

    result = implementation_forensics(Path("."))

    assert result["conclusion"] == "B1-D: IMPLEMENTATIONS_GENUINELY_NON_EQUIVALENT"
    assert result["comparison_summary"]["outside_tolerance"] > 0
