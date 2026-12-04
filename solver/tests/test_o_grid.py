import numpy as np
import pytest

from solver.core.curvilinear_boundary import reflect_slip_state
from solver.core.curvilinear_mesh import OGridMesh
from solver.core.euler import IdealGas, conservative_to_primitive, primitive_to_conservative


def test_o_grid_has_positive_areas_and_opposite_shared_radial_faces():
    mesh = OGridMesh(nr=4, ntheta=8)

    assert np.all(mesh.areas > 0.0)
    assert mesh.radial_face_vectors_for_left.shape == (5, 8, 2)
    np.testing.assert_allclose(
        mesh.radial_face_vectors_for_left[1, 3],
        -mesh.radial_face_vectors_for_right[1, 3],
    )


def test_slip_reflection_removes_normal_velocity_and_preserves_thermodynamics():
    gas = IdealGas()
    state = primitive_to_conservative(np.array([1.0, 2.0, 3.0, 1.0]), gas)

    ghost = reflect_slip_state(state, np.array([1.0, 0.0]), gas)
    primitive = conservative_to_primitive(ghost, gas)

    assert primitive[1] == pytest.approx(-2.0)
    assert primitive[0] == pytest.approx(1.0)
    assert primitive[3] == pytest.approx(1.0)


def test_slip_reflection_accepts_one_normal_per_boundary_state():
    gas = IdealGas()
    state = primitive_to_conservative(np.array([[1.0, 2.0, 0.0, 1.0], [1.0, 0.0, 3.0, 1.0]]), gas)

    ghost = reflect_slip_state(state, np.array([[1.0, 0.0], [0.0, 1.0]]), gas)
    primitive = conservative_to_primitive(ghost, gas)

    np.testing.assert_allclose(primitive[:, 1:3], np.array([[-2.0, 0.0], [0.0, -3.0]]))
