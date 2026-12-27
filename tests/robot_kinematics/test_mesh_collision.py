"""通过公开网格接口验证几何见证、刚体变换和批查询。"""

import numpy as np
import pytest

from robot_kinematics.mesh_collision import MeshBVH, mesh_collision, mesh_collisions
from se3_math import delta_se3_from_axis_angle, make_se3


I = np.eye(4)
FLAT = np.array([[[0, 0, 0], [2, 0, 0], [0, 2, 0]]], dtype=float)
BLADE = np.array([[[0.5, 0, -1], [0.5, 0, 1], [0.5, 1, 0]]], dtype=float)


def shift(x, y=0, z=0):
    return make_se3(I[:3, :3], [x, y, z])


def test_crossing_preserves_original_face_indices_and_world_coordinates():
    faces = np.concatenate([FLAT + [9, 0, 0], FLAT])
    a, b = MeshBVH(faces), MeshBVH(BLADE)
    faces[:] = 0
    assert a.triangle_count == 2 and not a.is_closed
    np.testing.assert_array_equal(a.bounds_m, [[0, 0, 0], [11, 2, 0]])
    T = delta_se3_from_axis_angle([0, 0, 1], 90, [3, 4, 5])
    hit = mesh_collision(a, T, b, T)
    assert hit.kind == "crossing" and hit.penetrating
    assert (hit.triangle_a, hit.triangle_b) == (1, 0)
    x, y, z = hit.point_world_m
    assert 2 < x < 3
    np.testing.assert_allclose([y, z], [4.5, 5])
    assert mesh_collision(a, T, b, T @ shift(1.25, 0.5)) is None


def cube(side=1.0):
    points = np.array([
        [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
        [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
    ]) * side
    return points[[
        [0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6],
        [0, 5, 1], [0, 4, 5], [1, 6, 2], [1, 5, 6],
        [2, 7, 3], [2, 6, 7], [3, 4, 0], [3, 7, 4],
    ]]


def test_containment_checks_all_components_in_both_orders_and_beats_contact():
    shell = MeshBVH(cube())
    parts = MeshBVH(np.concatenate([cube(0.2)+[1, 0, 0], cube(0.2)+0.3]))
    assert shell.is_closed and parts.is_closed
    for a, b in ((parts, shell), (shell, parts)):
        hit = mesh_collision(a, I, b, I)
        assert hit.kind == "containment" and hit.penetrating
        inner, outer = (hit.triangle_a, hit.triangle_b) if a is parts else (hit.triangle_b, hit.triangle_a)
        assert 12 <= inner < 24 and outer is None
        assert all(0.3 <= c <= 0.5 for c in hit.point_world_m)


def test_open_shell_does_not_invent_an_enclosed_volume():
    open_shell = MeshBVH(cube()[1:])
    assert not open_shell.is_closed
    assert mesh_collision(open_shell, I, MeshBVH(cube(0.2)), shift(0.3, 0.3, 0.3)) is None


def test_closed_nonconvex_mesh_does_not_fill_empty_space_or_nested_void():
    hollow = MeshBVH(np.concatenate([cube(3), cube()+1]))
    small = MeshBVH(cube(0.5))
    assert hollow.is_closed
    assert mesh_collision(hollow, I, small, shift(1.25, 1.25, 1.25)) is None
    assert mesh_collision(hollow, I, small, shift(0.25, 0.25, 0.25)).kind == "containment"


def test_batch_distinguishes_separation_touch_and_aligned_volume_overlap():
    mesh = MeshBVH(cube())
    poses = np.stack([shift(2), shift(1), shift(1, 1), shift(1, 1, 1), shift(0.8), shift(0.8, 0.2, 0.1)])
    hits = mesh_collisions(mesh, I, mesh, poses)
    assert hits[0] is None
    for hit in hits[1:4]:
        assert hit.kind == "touching" and not hit.penetrating
    assert hits[4].penetrating
    assert hits[5].kind == "crossing"
    assert mesh_collisions(mesh, poses[::-1], mesh, I) == [
        mesh_collision(mesh, pose, mesh, I) for pose in poses[::-1]
    ]


def test_coincident_closed_solids_share_volume_even_with_opposite_winding():
    a = MeshBVH(cube())
    b = MeshBVH(cube()[:, ::-1])
    assert mesh_collision(a, I, b, I).penetrating


def test_coplanar_contacts_and_vertex_only_contact_are_not_crossings():
    a = MeshBVH(FLAT)
    b = MeshBVH(FLAT * 0.1)
    for x, y in ((0.5, 0.5), (0, 0), (1, 1)):
        for first, tf, other, to in ((a, I, b, shift(x, y)), (b, shift(x, y), a, I)):
            hit = mesh_collision(first, tf, other, to)
            assert hit.kind == "touching" and not hit.penetrating
            assert (hit.triangle_a, hit.triangle_b) == (0, 0)
    assert mesh_collision(a, I, b, shift(1.2, 1.2)) is None
    assert mesh_collision(a, I, b, shift(0.3, 0.3, 2e-9)) is None
    assert mesh_collision(a, I, b, shift(0.3, 0.3, 2e-9), tolerance_m=3e-9).kind == "touching"
    assert mesh_collision(a, I, MeshBVH(BLADE), shift(1.5)).kind == "touching"


def test_crossing_beats_touch_even_with_a_thin_open_surface():
    mesh = MeshBVH(np.concatenate([FLAT, FLAT + [0, 0, 1e-6]]))
    probe = MeshBVH(np.concatenate([FLAT, BLADE * [1, 1, 5e-7]]))
    hit = mesh_collision(mesh, I, probe, I)
    assert hit.kind == "crossing" and hit.triangle_b == 1
    assert mesh_collision(mesh, I, probe, shift(0, 0, 2e-6)) is None


def test_closed_shape_with_disconnected_parts_preserves_a_gap_in_its_convex_hull():
    parts = MeshBVH(np.concatenate([cube(), cube()+[2, 0, 0]]))
    probe = MeshBVH(cube(0.2))
    assert mesh_collision(parts, I, probe, shift(1.5, 0.4, 0.4)) is None
    assert mesh_collision(parts, I, probe, shift(2.5, 0.4, 0.4)).kind == "containment"


@pytest.mark.parametrize("invalid", [
    FLAT[0], np.empty((0, 3, 3)), np.empty((1, 3, 2)), np.zeros_like(FLAT),
    FLAT.astype(bool), FLAT.astype(str), FLAT.astype(complex), FLAT + np.nan,
    np.ma.array(FLAT),
])
def test_mesh_rejects_invalid_geometry(invalid):
    with pytest.raises(ValueError):
        MeshBVH(invalid)


def test_invalid_poses_and_tolerances_never_reach_the_narrow_phase():
    a = MeshBVH(FLAT)
    for tolerance in (True, -1, np.nan, np.inf):
        with pytest.raises(ValueError):
            mesh_collision(a, I, a, I, tolerance_m=tolerance)
    for bad in (np.diag([-1, 1, 1, 1]), np.diag([1, 2, 1, 1]), np.zeros((4, 4)), I+np.nan):
        with pytest.raises(ValueError):
            mesh_collisions(a, I, a, np.stack([shift(3), bad, shift(4)]))
    with pytest.raises(ValueError):
        mesh_collisions(a, np.stack([I, I]), a, np.stack([I, I, I]))
    with pytest.raises(ValueError):
        mesh_collision(a, I[None], a, I)
    with pytest.raises(ValueError):
        mesh_collisions(a, I, a, np.eye(3)[None])
    with pytest.raises(TypeError):
        mesh_collision(a, I, FLAT, I)
    assert mesh_collisions(a, I, a, np.empty((0, 4, 4))) == []


def test_tolerance_does_not_extend_an_acute_tip_along_its_supporting_lines():
    needle = MeshBVH([[[0, 0, 0], [2, 0, 0], [2, 0.0001, 0]]])
    away = MeshBVH([[[-1, 0, 0], [-1, -1, 0], [1, -1, 0]]])
    assert mesh_collision(needle, I, away, I, tolerance_m=1e-4) is None


def test_world_bounds_return_conservative_min_max_for_single_or_batched_poses():
    mesh = MeshBVH(FLAT)
    poses = np.stack([shift(3, 4, 5), delta_se3_from_axis_angle([0, 0, 1], 90, [3, 4, 5])])
    expected = np.array([[[3, 4, 5], [5, 6, 5]], [[1, 4, 5], [3, 6, 5]]])
    np.testing.assert_allclose(mesh.world_bounds(poses), expected)
    np.testing.assert_allclose(mesh.world_bounds(poses[1]), expected[1])
    assert mesh.world_bounds(poses[:0]).shape == (0, 2, 3)
    with pytest.raises(ValueError):
        mesh.world_bounds(np.zeros((3, 4, 4)))
    tilted = delta_se3_from_axis_angle([3, 4, 5], 73, [-1.5, 2.12, -0.2])
    vertices = FLAT[0] @ tilted[:3, :3].T + tilted[:3, 3]
    lower, upper = mesh.world_bounds(tilted)
    assert np.all(vertices >= lower) and np.all(vertices <= upper)
