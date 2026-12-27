"""网格回放的批量连杆位姿必须与逐帧 URDF FK 一致。"""

import numpy as np
import pytest

from embodiment_specs import AUTOLIFE_ARM_JOINT_NAMES, DEFAULT_BASE_LINK
from robot_kinematics import load_urdf_kinematics
from verification.e2e_sim.urdf_sim_backend import make_autolife_gripper_spec
from verification.paths import URDF_PATH


def test_mesh_trajectory_matches_scalar_fk_including_mimic():
    kin = load_urdf_kinematics(URDF_PATH)
    wrist, master, left, right = make_autolife_gripper_spec().link_names("left")
    poses = {AUTOLIFE_ARM_JOINT_NAMES["left"][0]: [0, 21, -12], master: [-2, 0, 18]}
    transforms = kin.fk_trajectory([wrist, left, right], poses, base_link=DEFAULT_BASE_LINK)
    for name in (wrist, left, right):
        for i in range(3):
            q = {joint: values[i] for joint, values in poses.items()}
            expected = kin.fk(name, q, base_link=DEFAULT_BASE_LINK)
            np.testing.assert_allclose(transforms[name][i], expected, atol=1e-12)
    with pytest.raises(ValueError):
        kin.fk_trajectory([left], {**poses, master: [0]}, base_link=wrist)
    with pytest.raises(ValueError):
        kin.fk_trajectory([left], {master: [np.nan]}, base_link=wrist)


def test_collision_mesh_uses_its_own_origin_and_rejects_unsupported_shapes(tmp_path):
    from robot_kinematics.urdf_loader import load_collision_meshes

    path = tmp_path / "test.urdf"
    xml = """<robot><link name="a">
    <visual><geometry><mesh filename="display.stl"/></geometry></visual>
    <collision><origin xyz="0.01 0 -0.2" rpy="1 2 3"/>
    <geometry><mesh filename="shape.stl"/></geometry></collision>
    </link></robot>"""
    path.write_text(xml)
    spec, = load_collision_meshes(path)["a"]
    assert spec.mesh_path == tmp_path / "shape.stl"
    np.testing.assert_array_equal(spec.origin_xyz, [.01, 0, -.2])
    np.testing.assert_array_equal(spec.origin_rpy, [1, 2, 3])
    for unsupported in ('<mesh filename="shape.stl" scale="1 1 2"/>', '<sphere radius="1"/>'):
        path.write_text(xml.replace('<mesh filename="shape.stl"/>', unsupported))
        with pytest.raises(ValueError):
            load_collision_meshes(path)


def test_box_has_six_full_faces_and_correct_thickness():
    from robot_kinematics.stl_mesh import box_triangles

    mesh = box_triangles([2, 3, .04])
    assert mesh.shape == (12, 3, 3)
    np.testing.assert_allclose(mesh.min(axis=(0, 1)), [-1, -1.5, -.02])
    np.testing.assert_allclose(mesh.max(axis=(0, 1)), [1, 1.5, .02])
    normals = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0])
    assert np.all((mesh[:, 0] * normals).sum(axis=1) > 0)
    assert np.linalg.norm(normals, axis=1).sum() / 2 == pytest.approx(12.4)
    with pytest.raises(ValueError):
        box_triangles([1, 1, 0])
