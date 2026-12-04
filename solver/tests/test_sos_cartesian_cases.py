from solver.cases.sos_gresho import run_gresho
from solver.cases.sos_mach3_shock import run_mach3_shock


def test_mach3_shock_completes_with_positive_domain_compliant_state():
    metrics = run_mach3_shock(nx=80, final_time=0.01)
    assert metrics["rho_min"] > 0.0
    assert metrics["p_min"] > 0.0
    assert metrics["m_max"] <= 5.0


def test_gresho_short_run_completes_with_positive_domain_compliant_state():
    metrics = run_gresho(n=16, final_time=1.0e-4, mach=1.0e-3)
    assert metrics["rho_min"] > 0.0
    assert metrics["p_min"] > 0.0
    assert metrics["m_max"] <= 5.0
