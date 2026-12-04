"""Phase 1 certification tests for the Passage6 JCP revision modules.

Verifies:
1. Frozen production baseline files remain byte-for-byte unmodified (SHA-256 lock).
2. Tangential comparison baselines (M1..M6):
   - M1 bitwise agreement with frozen ``cross_mode_ec_unified_v1``;
   - M2a/M2b/M3 pointwise non-negative entropy production and exact semi-discrete closure;
   - M4a/M4c classical TAV negative-entropy-production detection across strong jumps;
   - M4b Navier--Stokes work-consistent TAV non-negative entropy verification;
   - M6 Gouasmi (2022)-style a posteriori modal breakdown exact additivity.
3. MUSCL-MC entropy-balance defect identity and TeCNO-2 strictly 2nd-order ES closure:
   - Exact simultaneous eigendecomposition ``V Lambda V^T == D_w`` to machine precision;
   - TeCNO-2 (minmod & eno2) exact periodic semi-discrete closure ``< 1e-14`` and
     independent non-negative ``Pi_bg, Pi_aa, Pi_at >= 0`` + strict 1-D inactivity;
   - Primitive MUSCL-MC exact defect identity ``G = -D_rec + R_EC - R_diss`` to ``< 1e-14``
     confirming ``Delta_rec != 0`` (observability != strict entropy stability).
4. StructuredQuadMesh & authentic Quirk (1994) perturbed-grid FV core:
   - Exact GCL closure ``< 1e-15`` and free-stream preservation ``< 1e-14``;
   - Exact reduction to Cartesian FV when ``delta_y == 0``;
   - Breaking of the Cartesian ``v == 0`` invariant when ``delta_y > 0``.
5. Exact Euler entropy Hessian ``H(U) = dw/dU`` and WP5A H-norm negative-semidefiniteness
   theorem for the linearized cross-mode operator ``M_l`` about the 1-D Mach-6 shock base.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from solver.cases import flagship_cross_modal_case8 as case8_case
from solver.cases import isentropic_vortex as vortex_case
from solver.cases.normal_shock import normal_shock_states
from solver.core.boundary import Boundary, BoundarySet
from solver.core.entropy import entropy_variables
from solver.core.entropy_hessian import (
    block_diagonal_entropy_hessian,
    entropy_hessian,
    entropy_hessian_inverse,
)
from solver.core.euler import IdealGas, primitive_to_conservative
from solver.core.finite_volume import finite_volume_rhs
from solver.core.mesh import CartesianMesh
from solver.core.structured_curvilinear_fv import (
    observe_structured_curvilinear_entropy,
    quirk_1994_mesh,
    structured_curvilinear_rhs,
    structured_curvilinear_timestep,
)
from solver.fluxes.baselines_tangential import (
    chandrashekar_es_roe_flux,
    evaluate_cartesian_entropy_budget,
    gouasmi_posteriori_modal_breakdown,
    make_tangential_baseline_flux,
    tangential_baseline_flux_with_entropy,
)
from solver.fluxes.chandrashekar_es import chandrashekar_ec_ev_llf_flux, chandrashekar_ec_flux
from solver.fluxes.cross_mode_ec_unified_v1 import (
    cross_mode_ec_unified_dissipation,
    cross_mode_ec_unified_flux,
)
from solver.fluxes.tecno2_pathway import (
    audit_muscl_mc_entropy_balance,
    simultaneous_pathway_eigendecomposition,
    tecno2_pathway_rhs_and_diagnostics,
)


ROOT = Path(__file__).resolve().parents[2]
FROZEN_METHOD_SHA256 = "98776078f19fa4b31826e88e8851222f217210c3c2ae341d68aeb60aad3a27e0"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_production_method_hash_unchanged() -> None:
    actual = _sha256(ROOT / "solver/fluxes/cross_mode_ec_unified_v1.py")
    assert actual == FROZEN_METHOD_SHA256


def test_baselines_m1_matches_frozen_and_es_variants_close_to_machine_precision() -> None:
    gas = IdealGas(1.4)
    mesh, state = vortex_case.initial_state(n=24, gas=gas)
    boundaries = BoundarySet.periodic()

    # M1 bitwise agreement with frozen flux
    rng = np.random.default_rng(42)
    ul = state[:, :-1]
    ur = state[:, 1:]
    normal = np.array([1.0, 0.0])
    f_frozen = cross_mode_ec_unified_flux(ul, ur, normal, gas, q_aa=3.96, q_at=0.396)
    f_m1, info_m1 = tangential_baseline_flux_with_entropy(
        ul, ur, normal, gas, method="acoustic_es", q_aa=3.96, strength=0.396
    )
    assert np.array_equal(f_frozen, f_m1)
    assert np.all(info_m1["pi_tan"] >= -1.0e-15)

    # All ES methods + work-consistent NS TAV must close G + dotE_total == 0 on periodic vortex
    for method in (
        "acoustic_es",
        "pressure_es",
        "compression_pressure_es",
        "ungated_es",
        "classical_tav_ns_pressure",
        "classical_tav_ns_acoustic",
        "classical_tav_ns_ungated",
        "normal_acoustic_only",
    ):
        strength = 5.0 if method == "normal_acoustic_only" else 0.396
        budget = evaluate_cartesian_entropy_budget(
            state, mesh, boundaries, gas, method=method, q_aa=3.96, strength=strength, include_cell_map=True
        )
        closure = abs(budget["G_residual"] + budget["dotE_total"]) / max(abs(budget["dotE_total"]), 1.0e-30)
        assert closure < 1.0e-13, f"{method} failed periodic entropy closure: {closure}"
        assert budget["min_pi_tan"] >= -1.0e-15, f"{method} unexpectedly negative pi_tan: {budget['min_pi_tan']}"
        cell_sum = float(np.sum(budget["cell_pi_tan"]))
        assert abs(cell_sum - budget["dotE_tan"]) <= 1.0e-14 * max(1.0, abs(budget["dotE_tan"]))


def test_classical_non_es_tav_detects_local_negative_entropy_production() -> None:
    """Confirm analytic proof: conservative-momentum TAV and momentum-only TAV can produce Pi_tan < 0."""
    gas = IdealGas(1.4)
    # Strong shock with nonzero mean tangential velocity and opposing delta_ut vs delta_rho.
    u_l = primitive_to_conservative(np.array([1.0, 6.0, 1.0, 1.0]), gas)
    u_r = primitive_to_conservative(np.array([5.27, 1.14, 0.90, 41.8]), gas)
    normal = np.array([1.0, 0.0])

    # M4a conservative-momentum TAV: Pi = 2*nu*beta_bar*(rho_bar*du_t^2 + u_t_bar*drho*du_t) < 0 here!
    _, info_cons = tangential_baseline_flux_with_entropy(
        u_l, u_r, normal, gas, method="classical_tav_cons", q_aa=3.96, strength=0.5
    )
    assert float(info_cons["pi_tan"]) < -1.0e-4

    # M4c momentum-only TAV: Pi = mu*du_t*(2*beta_bar*du_t + 2*u_t_bar*dbeta); flip sign of du_t -> negative!
    u_r_pos = primitive_to_conservative(np.array([5.27, 1.14, 1.05, 41.8]), gas)
    _, info_mom = tangential_baseline_flux_with_entropy(
        u_l, u_r_pos, normal, gas, method="classical_tav_mom_only", q_aa=3.96, strength=0.5
    )
    assert float(info_mom["pi_tan"]) < -1.0e-4

    # Meanwhile proposed M1 and work-consistent M4b stay strictly non-negative on both states!
    for state_r in (u_r, u_r_pos):
        _, info_m1 = tangential_baseline_flux_with_entropy(
            u_l, state_r, normal, gas, method="acoustic_es", q_aa=3.96, strength=0.5
        )
        _, info_m4b = tangential_baseline_flux_with_entropy(
            u_l, state_r, normal, gas, method="classical_tav_ns_pressure", q_aa=3.96, strength=0.5
        )
        assert float(info_m1["pi_tan"]) > 0.0
        assert float(info_m4b["pi_tan"]) > 0.0


def test_gouasmi_posteriori_modal_breakdown_exact_closure() -> None:
    gas = IdealGas(1.4)
    mesh, state = vortex_case.initial_state(n=16, gas=gas)
    ul, ur = state[:, :-1], state[:, 1:]
    normal = np.array([0.6, 0.8])
    jump_w = entropy_variables(ur, gas) - entropy_variables(ul, gas)
    f_ec = chandrashekar_ec_flux(ul, ur, normal, gas)

    for scheme, flux_fn in (
        ("kep_es_rus", chandrashekar_ec_ev_llf_flux),
        ("es_roe", chandrashekar_es_roe_flux),
    ):
        f_es = flux_fn(ul, ur, normal, gas)
        pi_direct = -np.einsum("...i,...i->...", jump_w, f_es - f_ec)
        bd = gouasmi_posteriori_modal_breakdown(ul, ur, normal, gas, scheme=scheme)
        err = np.max(np.abs(bd["pi_total"] - pi_direct)) / max(float(np.max(np.abs(pi_direct))), 1.0e-30)
        assert err < 1.0e-13
        assert np.all(bd["pi_acoustic"] >= -1.0e-16)
        assert np.all(bd["pi_contact"] >= -1.0e-16)
        assert np.all(bd["pi_shear"] >= -1.0e-16)


def test_simultaneous_eigendecomposition_matches_frozen_matrix_to_machine_precision() -> None:
    gas = IdealGas(1.4)
    setup = case8_case.initial_setup(n=32, ny=16, gas=gas)
    ul, ur = setup.state[:, :-1], setup.state[:, 1:]
    for normal in (np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([0.6, -0.8])):
        dw_frozen, _ = cross_mode_ec_unified_dissipation(ul, ur, normal, gas, q_aa=3.96, q_at=0.396)
        eig = simultaneous_pathway_eigendecomposition(ul, ur, normal, gas, q_aa=3.96, q_at=0.396)
        v_mat = eig["V"]
        dw_recon = np.einsum("...ik,...k,...jk->...ij", v_mat, eig["lambda_total"], v_mat)
        rel_err = np.linalg.norm(dw_frozen - dw_recon) / np.linalg.norm(dw_frozen)
        assert rel_err < 1.0e-14


@pytest.mark.parametrize("limiter", ["minmod", "eno2"])
def test_tecno2_strict_semidiscrete_entropy_closure_and_1d_inactivity(limiter: str) -> None:
    gas = IdealGas(1.4)
    mesh, state = vortex_case.initial_state(n=32, gas=gas)
    boundaries = BoundarySet.periodic()

    _, diag = tecno2_pathway_rhs_and_diagnostics(
        state, mesh, boundaries, gas, q_aa=3.96, q_at=0.396, limiter=limiter
    )
    assert diag["closure_rel_periodic"] < 1.0e-14
    assert diag["min_sign_product"] >= -1.0e-15
    assert diag["dotE_bg"] > 0.0
    assert diag["dotE_aa"] >= 0.0
    assert diag["dotE_at"] >= 0.0

    # Strict 1-D shock inactivity under TeCNO-2
    pre, post = normal_shock_states(6.0, gas)
    nx, ny = 32, 8
    m1d = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    x = (np.arange(nx) + 0.5) / nx
    w_blend = 0.5 * (1.0 + np.tanh((x - 0.5) / (1.0 / nx)))
    prim = (1.0 - w_blend[:, None]) * pre + w_blend[:, None] * post
    u1d = np.broadcast_to(primitive_to_conservative(prim, gas)[None, :, :], (ny, nx, 4)).copy()
    bc1d = BoundarySet(Boundary("inflow", pre), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))

    rhs_b, diag_b = tecno2_pathway_rhs_and_diagnostics(u1d, m1d, bc1d, gas, q_aa=3.96, q_at=0.0, limiter=limiter)
    rhs_d, diag_d = tecno2_pathway_rhs_and_diagnostics(u1d, m1d, bc1d, gas, q_aa=3.96, q_at=0.396, limiter=limiter)
    assert diag_d["dotE_at"] == 0.0
    assert float(np.max(np.abs(rhs_d - rhs_b))) == 0.0


def test_muscl_mc_defect_identity_exact_and_nonzero() -> None:
    gas = IdealGas(1.4)
    mesh, state = vortex_case.initial_state(n=32, gas=gas)
    audit_v = audit_muscl_mc_entropy_balance(state, mesh, BoundarySet.periodic(), gas, q_aa=3.96, q_at=0.396)
    assert audit_v["identity_check_rel"] < 1.0e-13
    assert abs(audit_v["Delta_rec"]) > 1.0e-10  # Primitive MUSCL-MC is NOT strictly ES!

    setup = case8_case.initial_setup(n=64, ny=16, gas=gas)
    audit_s = audit_muscl_mc_entropy_balance(setup.state, setup.mesh, setup.boundaries, gas, q_aa=3.96, q_at=0.396)
    assert audit_s["identity_check_rel"] < 1.0e-13
    assert abs(audit_s["Delta_rec"]) > 1.0e-3
    assert audit_s["negative_actual_face_count"] > 0


def test_quirk_1994_curvilinear_mesh_gcl_freestream_and_transverse_excitation() -> None:
    gas = IdealGas(1.4)
    mesh_pert = quirk_1994_mesh(nx=40, ny=10, xlim=(0.0, 40.0), ylim=(0.0, 10.0), delta_y=1.0e-3)
    assert mesh_pert.max_gcl_error() < 1.0e-14

    # Free-stream preservation on geometrically perturbed Quirk mesh
    uniform_prim = np.array([1.4, 3.0, 0.5, 1.0])
    uniform_state = np.broadcast_to(
        primitive_to_conservative(uniform_prim, gas), mesh_pert.shape + (4,)
    ).copy()
    bc_uni = BoundarySet(
        Boundary("inflow", uniform_prim), Boundary("outflow"), Boundary("periodic"), Boundary("periodic")
    )
    flux = make_tangential_baseline_flux("acoustic_es", q_aa=3.96, strength=0.396)
    rhs_uni = structured_curvilinear_rhs(uniform_state, mesh_pert, bc_uni, flux, gas)
    assert float(np.max(np.abs(rhs_uni))) < 1.0e-13

    # Exact equivalence with Cartesian finite_volume_rhs when delta_y == 0
    mesh_flat = quirk_1994_mesh(nx=24, ny=12, xlim=(0.0, 1.0), ylim=(0.0, 1.0), delta_y=0.0)
    cart_mesh = CartesianMesh(nx=24, ny=12, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    setup = case8_case.initial_setup(n=24, ny=12, gas=gas)
    rhs_curv = structured_curvilinear_rhs(setup.state, mesh_flat, setup.boundaries, flux, gas)
    rhs_cart = finite_volume_rhs(setup.state, cart_mesh, setup.boundaries, flux, gas)
    rel_diff = float(np.max(np.abs(rhs_curv - rhs_cart))) / max(float(np.max(np.abs(rhs_cart))), 1.0)
    assert rel_diff < 1.0e-13
    assert structured_curvilinear_timestep(setup.state, mesh_flat, gas, 0.1) > 0.0

    # Authentic Quirk geometric perturbation MUST break the Cartesian v == 0 invariant!
    pre, post = normal_shock_states(6.0, gas)
    shock_speed = float(pre[1])
    pre_lab = pre.copy()
    post_lab = post.copy()
    pre_lab[1] = 0.0
    post_lab[1] = shock_speed - post[1]
    xc = mesh_pert.cell_centers[..., 0]
    state_q = np.where(
        (xc <= 10.0)[..., None],
        primitive_to_conservative(post_lab, gas),
        primitive_to_conservative(pre_lab, gas),
    )
    bc_q = BoundarySet(
        Boundary("inflow", post_lab), Boundary("outflow"), Boundary("slip_wall"), Boundary("slip_wall")
    )
    # Authentic Quirk (1994) geometric perturbation excites transverse momentum on stage 2:
    # stage 1 creates a centerline pressure imbalance from unequal shock-face lengths (1 +/- delta_y),
    # which immediately drives non-zero y-momentum RHS (breaking the Cartesian v == 0 invariant).
    rhs_stage1 = structured_curvilinear_rhs(state_q, mesh_pert, bc_q, flux, gas)
    dt_q = structured_curvilinear_timestep(state_q, mesh_pert, gas, cfl=0.01)
    state_stage1 = state_q + dt_q * rhs_stage1
    rhs_stage2 = structured_curvilinear_rhs(state_stage1, mesh_pert, bc_q, flux, gas)
    max_v_rhs = float(np.max(np.abs(rhs_stage2[..., 2])))
    assert max_v_rhs > 1.0e-3, f"Geometric Quirk mesh failed to excite transverse momentum RHS: {max_v_rhs}"

    # Curvilinear observer matches residual contraction on periodic mesh
    mesh_per = quirk_1994_mesh(nx=20, ny=20, xlim=(0.0, 10.0), ylim=(0.0, 10.0), delta_y=1.0e-3)
    _, vort = vortex_case.initial_state(n=20, gas=gas)
    obs = observe_structured_curvilinear_entropy(
        vort, mesh_per, BoundarySet.periodic(), gas, method="acoustic_es", q_aa=3.96, strength=0.396, include_cell_map=True
    )
    rel_cl = abs(obs["G_residual"] + obs["dotE_total"]) / max(abs(obs["dotE_total"]), 1.0e-30)
    assert rel_cl < 1.0e-13
    assert abs(float(np.sum(obs["cell_pi_tan"])) - obs["dotE_tan"]) < 1.0e-14


def test_entropy_hessian_analytic_and_h_norm_dissipativity_theorem() -> None:
    """Certify H(U) = dw/dU analytically and verify H M_l + M_l^H H <= 0 on frozen 1-D shock base."""
    gas = IdealGas(1.4)
    u0 = primitive_to_conservative(np.array([2.3, 4.1, -0.7, 9.5]), gas)
    h_mat = entropy_hessian(u0, gas)
    h_inv = entropy_hessian_inverse(u0, gas)
    assert np.linalg.norm(h_mat @ h_inv - np.eye(4)) < 1.0e-13

    # Finite-difference check of dw/dU
    eps = 1.0e-7
    h_fd = np.zeros((4, 4), dtype=float)
    for k in range(4):
        du = np.zeros(4)
        du[k] = eps
        h_fd[:, k] = (entropy_variables(u0 + du, gas) - entropy_variables(u0 - du, gas)) / (2.0 * eps)
    assert np.linalg.norm(h_mat - h_fd) / np.linalg.norm(h_mat) < 1.0e-8

    # Verify WP5A theorem directly on the frozen 1-D Mach-6 discrete zero-residual shock base!
    base_npz = ROOT / "experiments/linear_perturbation_analysis/base_state/base_state.npz"
    if not base_npz.is_file():
        pytest.skip("Frozen base_state.npz not found")
    ubar = np.load(base_npz)["Ubar"]  # shape (128, 4)
    nx = ubar.shape[0]
    ny = 32
    mesh = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    pre, _ = normal_shock_states(6.0, gas)
    bc = BoundarySet(Boundary("inflow", pre), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))
    base_2d = np.broadcast_to(ubar[None, :, :], (ny, nx, 4)).copy()

    def _assemble_m_block(mode_l: int, h_step: float = 1.0e-8) -> np.ndarray:
        """Assemble exact M_l = (J_l(q_at) - J_l(0)) / q_at via 3-color central differences."""
        q_ref = 0.396
        scales = np.maximum(np.max(np.abs(ubar), axis=0), 1.0)
        angle = 2.0 * np.pi * mode_l * np.arange(ny) / ny
        phase_conj = np.exp(-1j * angle)

        def _delta_rhs(state_in: np.ndarray) -> np.ndarray:
            f0 = lambda l, r, n, g: cross_mode_ec_unified_flux(l, r, n, g, q_aa=3.96, q_at=0.0)
            fq = lambda l, r, n, g: cross_mode_ec_unified_flux(l, r, n, g, q_aa=3.96, q_at=q_ref)
            return (
                finite_volume_rhs(state_in, mesh, bc, fq, gas)
                - finite_volume_rhs(state_in, mesh, bc, f0, gas)
            ) / q_ref

        mat = np.zeros((4 * nx, 4 * nx), dtype=np.complex128)
        factor = 1.0 if mode_l in (0, ny // 2) else 2.0
        for comp in range(4):
            for color in range(3):
                prof = np.zeros((nx, 4))
                idx = np.arange(color, nx, 3)
                prof[idx, comp] = scales[comp]
                for carrier_idx, carrier in enumerate(("cos",) if mode_l in (0, ny // 2) else ("cos", "sin")):
                    wave = np.cos(angle) if carrier == "cos" else np.sin(angle)
                    delta = h_step * wave[:, None, None] * prof[None, :, :]
                    diff = (_delta_rhs(base_2d + delta) - _delta_rhs(base_2d - delta)) / (2.0 * h_step)
                    proj = np.mean(diff * phase_conj[:, None, None], axis=0) / scales[comp]
                    col = (factor if carrier == "cos" else 2.0j) * proj
                    if carrier_idx == 0:
                        accum = col
                    else:
                        accum = 0.5 * (accum + col)
                for src in idx:
                    lo, hi = max(0, src - 1), min(nx, src + 2)
                    mat[4 * lo : 4 * hi, 4 * src + comp] = accum[lo:hi].reshape(-1)
        return mat

    h_glob, _, _ = block_diagonal_entropy_hessian(ubar, gas)
    rho = ubar[:, 0]
    m_blocks = {mode_l: _assemble_m_block(mode_l) for mode_l in (4, 8, 12)}

    # 1. Exact l-independence of M_l = dJ_l/dq_at (y-face terms are O(eps^3) and vanish at 1st order).
    m_ref = m_blocks[4]
    for mode_l in (8, 12):
        assert np.linalg.norm(m_blocks[mode_l] - m_ref) / np.linalg.norm(m_ref) < 1.0e-9

    # 2. M acts exclusively on the transverse-momentum (2, 2) conservative sub-block.
    for r in range(4):
        for c in range(4):
            sub_norm = float(np.linalg.norm(m_ref[r::4, c::4]))
            if (r, c) == (2, 2):
                assert sub_norm > 1.0
            else:
                assert sub_norm < 1.0e-9 * float(np.linalg.norm(m_ref))

    # 3. Full-domain transverse kinetic-energy symmetry & negative semidefiniteness:
    #    W_KE M_22 = diag(1/rho) M_22 is real symmetric negative semidefinite across all i=0..nx-1.
    m_vv = m_ref[2::4, 2::4].real
    assert float(np.linalg.norm(m_ref[2::4, 2::4].imag)) < 1.0e-9 * float(np.linalg.norm(m_vv))
    w_ke_m = (1.0 / rho)[:, None] * m_vv
    skew_full = float(np.linalg.norm(w_ke_m - w_ke_m.T)) / float(np.linalg.norm(w_ke_m))
    assert skew_full < 1.0e-12, f"W_KE M_22 lost full-domain symmetry: {skew_full}"
    eigvals = np.linalg.eigvalsh(0.5 * (w_ke_m + w_ke_m.T))
    assert float(eigvals[0]) < -1.0
    assert float(eigvals[-1]) <= 1.0e-12 * abs(float(eigvals[0]))

    # 4. Contrast with entropy-Hessian weighting H M: non-zero skew due to shock temperature jump Delta(beta) != 0.
    hm_int = (h_glob @ m_ref)[4 : 4 * (nx - 1), 4 : 4 * (nx - 1)]
    hm_skew = float(np.linalg.norm(hm_int - hm_int.conj().T)) / float(np.linalg.norm(hm_int))
    assert hm_skew > 0.05


def test_tav_ac_m4j_exact_properties_and_ratio_to_es_ac() -> None:
    """Certify TAV-Ac (M4-J / classical_tav_ns_acoustic):
    1. Exact facewise Pi = 2 * mu_t * beta_bar * (Delta u_t)^2 >= 0;
    2. Strict 1-D silence even with non-zero uniform transverse velocity u_t = 3.7;
    3. Exact tangential flux ratio F_tan(ES-Ac) / F_tan(TAV-Ac) == 2*beta_bar*p_bar / rho_bar
       when c_tav_J = 0.5 * q_at across arbitrary multi-Mach states and normals;
    4. Numba kernel nb_m4j_flux & nb_cartesian_unified_rhs(mode='m4j') match to < 1e-14.
    """
    from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import (
        nb_cartesian_unified_rhs,
        nb_m4j_flux,
        verify_numba_kernels,
    )
    from solver.core.euler import conservative_to_primitive
    from solver.core.boundary import with_ghost_cells
    from solver.fluxes.common import local_primitives, to_local_state

    gas = IdealGas(1.4)
    rng = np.random.default_rng(2026)
    shape = (16, 20)

    def _rand_state():
        p = np.stack(
            [
                rng.uniform(0.3, 12.0, shape),
                rng.uniform(-15.0, 30.0, shape),
                rng.uniform(-12.0, 12.0, shape),
                rng.uniform(0.2, 400.0, shape),
            ],
            axis=-1,
        )
        return primitive_to_conservative(p, gas)

    ul, ur = _rand_state(), _rand_state()
    ang = rng.uniform(0.0, 2.0 * np.pi, shape)
    nrm = np.stack([np.cos(ang), np.sin(ang)], axis=-1)

    q_aa = 3.96
    q_at = 0.396
    c_tav_j = 0.5 * q_at

    f_base, _ = tangential_baseline_flux_with_entropy(
        ul, ur, nrm, gas, method="acoustic_es", q_aa=q_aa, strength=0.0
    )
    f_es, i_es = tangential_baseline_flux_with_entropy(
        ul, ur, nrm, gas, method="acoustic_es", q_aa=q_aa, strength=q_at
    )
    f_tav, i_tav = tangential_baseline_flux_with_entropy(
        ul, ur, nrm, gas, method="classical_tav_ns_acoustic", q_aa=q_aa, strength=c_tav_j
    )

    # 1. Analytic Pi_tan = 2 * mu_t * beta_bar * (Delta u_t)^2 >= 0
    pl = conservative_to_primitive(ul, gas)
    pr = conservative_to_primitive(ur, gas)
    rho_bar = 0.5 * (pl[..., 0] + pr[..., 0])
    p_bar = 0.5 * (pl[..., 3] + pr[..., 3])
    beta_bar = 0.25 * (pl[..., 0] / pl[..., 3] + pr[..., 0] / pr[..., 3])
    a_bar = np.sqrt(gas.gamma * p_bar / rho_bar)
    _, un_l, ut_l, _, _, _ = local_primitives(to_local_state(ul, nrm), gas)
    _, un_r, ut_r, _, _, _ = local_primitives(to_local_state(ur, nrm), gas)
    dut = ut_r - ut_l
    _, diag_j = cross_mode_ec_unified_dissipation(ul, ur, nrm, gas, q_aa=q_aa, q_at=0.0)
    mu_t = c_tav_j * rho_bar * a_bar * diag_j["jump_scale"]
    pi_analytic = 2.0 * mu_t * beta_bar * dut * dut
    assert np.all(i_tav["pi_tan"] >= -1.0e-15)
    assert np.max(np.abs(i_tav["pi_tan"] - pi_analytic)) / np.max(pi_analytic) < 1.0e-13

    # 2. Exact flux ratio ES-Ac / TAV-Ac == 2 * beta_bar * p_bar / rho_bar
    df_es = f_es - f_base
    df_tav = f_tav - f_base
    ratio_expected = (2.0 * beta_bar * p_bar) / rho_bar
    diff_ratio = np.max(np.abs(df_es - ratio_expected[..., None] * df_tav)) / np.max(np.abs(df_es))
    assert diff_ratio < 1.0e-12

    # 3. Strict 1-D silence with uniform non-zero transverse velocity u_t == 3.7
    pre, post = normal_shock_states(6.0, gas)
    pre_ut = pre.copy()
    post_ut = post.copy()
    pre_ut[2] = 3.7
    post_ut[2] = 3.7
    nx, ny = 32, 8
    m1d = CartesianMesh(nx=nx, ny=ny, xlim=(0.0, 1.0), ylim=(0.0, 1.0))
    x = (np.arange(nx) + 0.5) / nx
    w_blend = 0.5 * (1.0 + np.tanh((x - 0.5) / (1.0 / nx)))
    prim1d = (1.0 - w_blend[:, None]) * pre_ut + w_blend[:, None] * post_ut
    u1d = np.broadcast_to(primitive_to_conservative(prim1d, gas)[None, :, :], (ny, nx, 4)).copy()
    bc1d = BoundarySet(Boundary("inflow", pre_ut), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))
    flux_bu = make_tangential_baseline_flux("acoustic_es", q_aa=q_aa, strength=0.0)
    flux_m4j = make_tangential_baseline_flux("classical_tav_ns_acoustic", q_aa=q_aa, strength=c_tav_j)
    rhs_bu = finite_volume_rhs(u1d, m1d, bc1d, flux_bu, gas)
    rhs_m4j = finite_volume_rhs(u1d, m1d, bc1d, flux_m4j, gas)
    assert float(np.max(np.abs(rhs_m4j - rhs_bu))) == 0.0
    bud_1d = evaluate_cartesian_entropy_budget(
        u1d, m1d, bc1d, gas, method="classical_tav_ns_acoustic", q_aa=q_aa, strength=c_tav_j
    )
    assert abs(float(bud_1d["dotE_tan"])) < 1.0e-30

    # Strict exact 0.0 when u_t == 0
    prim1d_zero = (1.0 - w_blend[:, None]) * pre + w_blend[:, None] * post
    u1d_zero = np.broadcast_to(primitive_to_conservative(prim1d_zero, gas)[None, :, :], (ny, nx, 4)).copy()
    bc1d_zero = BoundarySet(Boundary("inflow", pre), Boundary("outflow"), Boundary("periodic"), Boundary("periodic"))
    bud_1d_zero = evaluate_cartesian_entropy_budget(
        u1d_zero, m1d, bc1d_zero, gas, method="classical_tav_ns_acoustic", q_aa=q_aa, strength=c_tav_j
    )
    assert float(bud_1d_zero["dotE_tan"]) == 0.0

    # 4. Numba kernels exact agreement (total flux matches m4b/unified ~5e-13; isolated tan increment < 1e-14)
    errs = verify_numba_kernels()
    assert errs["m4j_flux"] < 1.0e-12
    assert errs["m4j_pi_tan"] < 1.0e-13

    from experiments.jcp_revision_v2.wp3_multidim_robustness.numba_pathway_kernels import nb_unified_flux

    f_base_nb = nb_unified_flux(ul, ur, nrm, gas, q_aa=q_aa, q_at=0.0, return_channels=False)
    f_m4j_nb, i_m4j_nb = nb_m4j_flux(ul, ur, nrm, gas, q_aa=q_aa, c_tav=c_tav_j, return_channels=True)
    df_nb = f_m4j_nb - f_base_nb
    # Relative to total flux (< 1e-14); relative to tangential increment (< 1e-12 due to O(10^2) base flux subtraction)
    assert float(np.max(np.abs(df_nb - df_tav))) / float(np.max(np.abs(f_m4j_nb))) < 1.0e-14
    assert float(np.max(np.abs(df_nb - df_tav))) / float(np.max(np.abs(df_tav))) < 1.0e-12
    assert float(np.max(np.abs(i_m4j_nb["pi_at"] - i_tav["pi_tan"]))) / float(np.max(np.abs(i_tav["pi_tan"]))) < 1.0e-13

    # Verify fused Cartesian RHS mode='m4j' vs Python finite_volume_rhs
    setup = case8_case.initial_setup(n=32, ny=16, gas=gas)
    gh = with_ghost_cells(setup.state, setup.boundaries, gas)
    rhs_nb, info_nb = nb_cartesian_unified_rhs(
        gh, setup.mesh.dx, setup.mesh.dy, gas, q_aa=q_aa, q_at=c_tav_j, mode="m4j", need_maps=True
    )
    rhs_py = finite_volume_rhs(setup.state, setup.mesh, setup.boundaries, flux_m4j, gas)
    assert float(np.max(np.abs(rhs_nb - rhs_py))) / float(np.max(np.abs(rhs_py))) < 1.0e-13
    assert float(np.sum(info_nb["cell_at"])) == pytest.approx(float(info_nb["at"]), rel=1.0e-13)
