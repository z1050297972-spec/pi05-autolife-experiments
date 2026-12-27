"""``robot_kinematics`` L0 离线运动学包全量单元测试与零硬件污染 AST 门禁。"""

from __future__ import annotations

import ast
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import re
import struct
import subprocess
import sys

import numpy as np
import pytest

import robot_kinematics as rk
from robot_kinematics.four_bar_contact import (
    ParallelFourBarGripperKinematics,
    ParallelGripperSpec,
    extract_parallel_gripper_translation_offsets,
)
from robot_kinematics.serial_arm_ik import Bimanual7DofArmIK, Bimanual7DofArmSpec
from robot_kinematics.stl_mesh import (
    build_urdf_links_mesh,
    merge_transformed_stl_meshes,
    merge_triangle_meshes,
    read_binary_stl_triangles,
    read_binary_stl_vertices,
    transform_stl_triangles,
)
from robot_kinematics.urdf_loader import (
    JointSpec,
    UrdfKinematics,
    VisualMeshSpec,
    compute_urdf_camera_optical_pose,
    compute_urdf_fk,
    load_urdf_kinematics,
)
import se3_math as sm
from se3_math.piecewise_linear import MonotonicPiecewiseLinear1D

REPO_ROOT = Path(__file__).resolve().parents[3]
PKG_DIR = REPO_ROOT / "core" / "robot_kinematics"
URDF_PATH = REPO_ROOT / "assets" / "autolife_s2_urdf" / "descriptions" / "urdfs" / "robot_v2_2.urdf"
MESH_DIR = REPO_ROOT / "assets" / "autolife_s2_urdf" / "descriptions" / "meshes" / "robot_v2_2"
INIT_POSE_JSON = REPO_ROOT / "assets" / "autolife_310" / "rollout_init_pose.json"

ARM_SUFFIXES = (
    "Shoulder_Inner",
    "Shoulder_Outer",
    "UpperArm",
    "Elbow",
    "Forearm",
    "Wrist_Upper",
    "Wrist_Lower",
)
TEST_ARM_JOINTS = {
    "left": tuple(f"Joint_Left_{s}" for s in ARM_SUFFIXES),
    "right": tuple(f"Joint_Right_{s}" for s in ARM_SUFFIXES),
}
TEST_NECK_JOINTS = ("Joint_Neck_Roll", "Joint_Neck_Pitch", "Joint_Neck_Yaw")
TEST_LEG_WAIST_JOINTS = ("Joint_Ankle", "Joint_Knee", "Joint_Waist_Pitch", "Joint_Waist_Yaw")
TEST_R_CAMERA_LINK_FROM_OPTICAL = np.array(
    [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
TEST_R_WRIST_FROM_TOOL = np.array(
    [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]],
    dtype=np.float64,
)
TEST_GRIPPER_MIMICS = (
    ("", 1.0),
    ("_Left_Inner_Knuckle", 1.0),
    ("_Left_Finger", -1.0),
    ("_Right_Outer_Knuckle", -1.0),
    ("_Right_Inner_Knuckle", -1.0),
    ("_Right_Finger", 1.0),
)
EXPECTED_ASSET_SHA256 = {
    "urdfs/robot_v2_2.urdf": "0a2c883e19aa1af25c04fa91b6f669a46640f181ceba631fa1b78d2fa138cae0",
    "meshes/robot_v2_2/Link_Left_Gripper_Left_Finger.STL": (
        "aa7acd7ba602993674bbbcd3699dc3e9e291363cf6f7b9ac7690d592e3e8c644"
    ),
    "meshes/robot_v2_2/Link_Left_Gripper_Right_Finger.STL": (
        "13e28d9bb3a25e5d1d53d201df588c2c8419c07e6b74ea841fa828c5a1b95029"
    ),
    "meshes/robot_v2_2/Link_Right_Gripper_Left_Finger.STL": (
        "27ccc64cde0c23a249a7c6d053b8bab50ff9f3871d863713edc5226de8059bea"
    ),
    "meshes/robot_v2_2/Link_Right_Gripper_Right_Finger.STL": (
        "f28cb7d6f18a14c69a2968111ce325e08734d6effd3ccebb378a0306647881a3"
    ),
}
EXPECTED_WRIST_FROM_TOOL_M = {
    "left": {
        "pad_bbox_center": (0.22907424175898206, -0.00015571863955842532, -0.030346590809375563),
        "pad_area_centroid": (0.2269606598535814, -0.00016311606529709286, -0.030346619606097233),
        "distal_tip": (0.24157912753873617, -0.00015571863955842532, -0.0303464163866801),
    },
    "right": {
        "pad_bbox_center": (0.22907953667163328, 3.4392409222535475e-07, -0.030349602039538143),
        "pad_area_centroid": (0.2269621659939862, 3.8777724394155214e-07, -0.03034960949103057),
        "distal_tip": (0.2415795779260545, 3.4392409222535475e-07, -0.030349556124463405),
    },
}


def _make_bimanual_arm_spec() -> Bimanual7DofArmSpec:
    return Bimanual7DofArmSpec(
        urdf_path=URDF_PATH,
        base_link="Link_Zero_Point",
        wrist_links={
            "left": "Link_Left_Wrist_Lower_to_Gripper",
            "right": "Link_Right_Wrist_Lower_to_Gripper",
        },
        arm_joint_names=TEST_ARM_JOINTS,
        neck_joint_names=TEST_NECK_JOINTS,
        default_neck_deg=(0.0, -25.0, 0.0),
        camera_link="Link_Camera_Head_Forehead",
        R_camera_link_from_optical=TEST_R_CAMERA_LINK_FROM_OPTICAL,
        default_rest_deg={
            "left": (-25.0, -15.0, 15.0, 90.0, 0.0, 0.0, 0.0),
            "right": (25.0, 15.0, -15.0, -90.0, 0.0, 0.0, 0.0),
        },
    )


def _make_gripper_spec(*, with_hashes: bool = True) -> ParallelGripperSpec:
    return ParallelGripperSpec(
        urdf_path=URDF_PATH,
        wrist_link_template="Link_{Side}_Wrist_Lower_to_Gripper",
        master_joint_template="Joint_{Side}_Gripper",
        left_finger_link_template="Link_{Side}_Gripper_Left_Finger",
        right_finger_link_template="Link_{Side}_Gripper_Right_Finger",
        mimic_multipliers=TEST_GRIPPER_MIMICS,
        R_wrist_from_tool=TEST_R_WRIST_FROM_TOOL,
        expected_sha256=EXPECTED_ASSET_SHA256 if with_hashes else None,
    )


def _make_motor_to_gap_curve() -> MonotonicPiecewiseLinear1D:
    return MonotonicPiecewiseLinear1D.from_knots(
        ((0.0, 0.0900), (150.0, 0.0525), (250.0, 0.0225), (360.0, 0.0000)),
        name="test_motor_to_gap_m",
    )


# ---------------------------------------------------------------------------
# 1. AST & Dependency Decoupling Gate (L0 Zero Hardware Identity & Zero Reinvention)
# ---------------------------------------------------------------------------


def test_l0_zero_hardware_identity_and_dependency_gate() -> None:
    expected_exports = {
        "Bimanual7DofArmIK",
        "Bimanual7DofArmSpec",
        "JointSpec",
        "ParallelFourBarGripperKinematics",
        "ParallelGripperSpec",
        "UrdfKinematics",
        "VisualMeshSpec",
        "build_urdf_links_mesh",
        "compute_urdf_camera_optical_pose",
        "compute_urdf_fk",
        "extract_parallel_gripper_translation_offsets",
        "load_urdf_kinematics",
        "merge_transformed_stl_meshes",
        "merge_triangle_meshes",
        "read_binary_stl_triangles",
        "read_binary_stl_vertices",
        "transform_stl_triangles",
    }
    assert set(rk.__all__) == expected_exports
    for sym in expected_exports:
        assert hasattr(rk, sym)

    py_files = sorted(PKG_DIR.glob("*.py"))
    assert {p.name for p in py_files} == {
        "__init__.py",
        "four_bar_contact.py",
        "serial_arm_ik.py",
        "stl_mesh.py",
        "urdf_loader.py",
    }

    banned_ci_regex = re.compile(
        r"(pika|autolife|\bc1\b|stage|lerobot|assets/|150\.0|5\.25|0\.0525|0\.0967)",
        flags=re.IGNORECASE,
    )
    banned_cs_regex = re.compile(r"\b(Link_|Joint_)")
    banned_helper_names = {
        "_req_finite_float",
        "_req_strict_int",
        "_parse_finite_vec",
        "_strict_bool",
        "_frozen_vec",
        "_bound",
        "_bound_scalar",
    }
    allowed_import_roots = (
        set(sys.stdlib_module_names)
        | {"__future__", "numpy", "se3_math", "rigid_body", "robot_kinematics"}
    )

    for py_path in py_files:
        src = py_path.read_text(encoding="utf-8")
        hit_ci = banned_ci_regex.search(src)
        assert hit_ci is None, (
            f"Forbidden hardware/calibration token {hit_ci.group(0)!r} found in {py_path}"
        )
        hit_cs = banned_cs_regex.search(src)
        assert hit_cs is None, f"Forbidden hardcoded URDF prefix {hit_cs.group(0)!r} found in {py_path}"

        tree = ast.parse(src, filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                assert node.name not in banned_helper_names, (
                    f"Reinvented validation helper {node.name!r} found in {py_path}"
                )
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root in allowed_import_roots, f"Disallowed import {alias.name!r} in {py_path}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root in allowed_import_roots, f"Disallowed import from {node.module!r} in {py_path}"

    probe_code = (
        "import json, sys, robot_kinematics\n"
        "forbidden = ('torch', 'lerobot', 'scipy', 'cv2', 'rerun', 'yaml', 'rclpy', "
        "'embodiment_specs', 'gripper_mapping', 'device_connect', 'policy_contract', "
        "'robot_safety', 'robot_posture', 'verification')\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "print(json.dumps(loaded))\n"
    )
    sub_env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            str(REPO_ROOT / s) if s else str(REPO_ROOT)
            for s in ("", "core", "embodiment", "policy", "robot_ops")
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(REPO_ROOT),
        env=sub_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout) == []


# ---------------------------------------------------------------------------
# 2. STL Binary Mesh IO, Rigid Transform & Merging
# ---------------------------------------------------------------------------


def test_stl_mesh_io_transform_merge_and_rejections(tmp_path: Path) -> None:
    lf_stl = MESH_DIR / "Link_Left_Gripper_Left_Finger.STL"
    tris = read_binary_stl_triangles(lf_stl)
    verts = read_binary_stl_vertices(lf_stl)
    assert tris.ndim == 3 and tris.shape[1:] == (3, 3) and tris.shape[0] > 50
    assert verts.shape == (tris.shape[0] * 3, 3)
    np.testing.assert_array_equal(verts, np.vstack([tris[:, i] for i in range(3)]))

    T = sm.make_validated_se3(sm.rpy_to_rotmat(0.4, -0.7, 1.2), [0.3, -0.2, 0.5])
    tris_tf = transform_stl_triangles(tris, T)
    a0 = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    a1 = 0.5 * np.linalg.norm(
        np.cross(tris_tf[:, 1] - tris_tf[:, 0], tris_tf[:, 2] - tris_tf[:, 0]),
        axis=1,
    )
    assert np.allclose(a0, a1, atol=1e-12)

    m_verts, m_faces = merge_transformed_stl_meshes(
        [(lf_stl, np.eye(4)), (tmp_path / "missing.stl", np.eye(4)), (lf_stl, T)],
        skip_missing=True,
    )
    assert m_verts.shape == (tris.shape[0] * 6, 3)
    assert m_faces.shape == (tris.shape[0] * 2, 3) and m_faces.dtype == np.uint32

    with pytest.raises(FileNotFoundError):
        merge_transformed_stl_meshes([(tmp_path / "missing.stl", np.eye(4))], skip_missing=False)
    with pytest.raises(ValueError):
        merge_transformed_stl_meshes([(lf_stl, np.eye(4))], skip_missing=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        merge_triangle_meshes([])
    with pytest.raises(ValueError):
        transform_stl_triangles(np.zeros((0, 3, 3)), np.eye(4))
    with pytest.raises(ValueError):
        build_urdf_links_mesh(None, MESH_DIR, "not_a_sequence_of_links")

    short_stl = tmp_path / "short.stl"
    short_stl.write_bytes(b"short")
    with pytest.raises(ValueError):
        read_binary_stl_triangles(short_stl)
    with pytest.raises(ValueError):
        read_binary_stl_vertices(short_stl)

    zero_stl = tmp_path / "zero.stl"
    zero_stl.write_bytes(b"\x00" * 80 + struct.pack("<I", 0))
    with pytest.raises(ValueError):
        read_binary_stl_triangles(zero_stl)

    nan_rec = struct.pack("<12fH", 0.0, 0.0, 1.0, float("nan"), 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0)
    nan_stl = tmp_path / "nan.stl"
    nan_stl.write_bytes(b"\x00" * 80 + struct.pack("<I", 1) + nan_rec)
    with pytest.raises(ValueError, match="Non-finite"):
        read_binary_stl_triangles(nan_stl)


# ---------------------------------------------------------------------------
# 3. URDF Tree, <mimic> Propagation & Generalized Camera Optical Pose
# ---------------------------------------------------------------------------


def test_urdf_loader_tree_mimic_and_camera_optical_pose(tmp_path: Path) -> None:
    kin = load_urdf_kinematics(URDF_PATH)
    assert isinstance(kin, UrdfKinematics)
    assert kin.root_link == "Link_Ground_Vehicle_X"
    assert "Link_Camera_Head_Forehead" in kin.all_links
    assert isinstance(kin.joints_by_name["Joint_Left_Gripper_Left_Finger"], JointSpec)
    assert kin.joints_by_name["Joint_Left_Gripper_Left_Finger"].mimic_multiplier == -1.0
    vis0 = kin.visual_meshes["Link_Ground_Vehicle"][0]
    assert isinstance(vis0, VisualMeshSpec) and vis0.mesh_path.is_file()

    chain_sub = kin.chain_between(
        "Link_Camera_Head_Forehead",
        base_link="Link_Zero_Point",
    )
    assert len(chain_sub) == 9
    with pytest.raises(ValueError, match="does not descend"):
        kin.chain_between("Link_Zero_Point", base_link="Link_Camera_Head_Forehead")

    # Parallel four-bar <mimic> propagation keeps finger orientation strictly invariant
    T0 = kin.fk(
        "Link_Left_Gripper_Left_Finger",
        {"Joint_Left_Gripper": 0.0},
        base_link="Link_Left_Wrist_Lower_to_Gripper",
    )
    T15 = kin.fk(
        "Link_Left_Gripper_Left_Finger",
        {"Joint_Left_Gripper": 15.0},
        base_link="Link_Left_Wrist_Lower_to_Gripper",
    )
    assert abs(float(np.linalg.norm(T15[:3, 3] - T0[:3, 3]) * 1000.0) - 14.92) < 0.2
    assert sm.geodesic_angle_deg(T0[:3, :3], T15[:3, :3]) < 1e-10

    assert np.allclose(
        compute_urdf_fk(URDF_PATH, "Link_Left_Wrist_Lower_to_Gripper", base_link="Link_Zero_Point"),
        kin.fk("Link_Left_Wrist_Lower_to_Gripper", base_link="Link_Zero_Point"),
        atol=1e-15,
    )

    # Generalized camera optical pose (both UrdfKinematics & Path inputs, unclamped joint angles)
    T_m45 = compute_urdf_camera_optical_pose(
        kin,
        {"Joint_Neck_Pitch": -45.0},
        camera_link="Link_Camera_Head_Forehead",
        base_link="Link_Zero_Point",
        R_link_from_optical=TEST_R_CAMERA_LINK_FROM_OPTICAL,
    )
    T_m46 = compute_urdf_camera_optical_pose(
        URDF_PATH,
        {"Joint_Neck_Pitch": -46.763},
        camera_link="Link_Camera_Head_Forehead",
        base_link="Link_Zero_Point",
        R_link_from_optical=TEST_R_CAMERA_LINK_FROM_OPTICAL,
    )
    assert sm.geodesic_angle_deg(T_m45[:3, :3], T_m46[:3, :3]) == pytest.approx(1.763, abs=1e-3)

    with pytest.raises(ValueError):
        compute_urdf_camera_optical_pose(
            kin,
            {},
            camera_link="Link_Camera_Head_Forehead",
            base_link="Link_Zero_Point",
            R_link_from_optical=np.diag([1.0, 1.0, -1.0]),  # det = -1 reflection rejected
        )
    with pytest.raises(ValueError):
        kin.fk("Link_Left_Wrist_Lower_to_Gripper", {"Joint_Left_Elbow": True})  # type: ignore[dict-item]
    with pytest.raises(KeyError):
        kin.fk("Link_Does_Not_Exist")
    with pytest.raises(KeyError):
        kin.fk("Link_Left_Wrist_Lower_to_Gripper", {"Joint_Unknown": 1.0})

    # Cyclic <mimic> chain detection on synthetic URDF
    cyclic_urdf = tmp_path / "cyclic.urdf"
    cyclic_urdf.write_text(
        '<robot name="cyc">'
        '<link name="base"/><link name="l1"/><link name="l2"/>'
        '<joint name="j1" type="revolute"><parent link="base"/><child link="l1"/>'
        '<axis xyz="0 0 1"/><mimic joint="j2" multiplier="1"/></joint>'
        '<joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/>'
        '<axis xyz="0 0 1"/><mimic joint="j1" multiplier="1"/></joint>'
        "</robot>",
        encoding="utf-8",
    )
    cyc_kin = load_urdf_kinematics(cyclic_urdf)
    with pytest.raises(ValueError, match="Cyclic <mimic>"):
        cyc_kin.fk("l2")

    # Prismatic + default <axis> + cross-branch sibling FK check on synthetic URDF
    prism_urdf = tmp_path / "prism.urdf"
    prism_urdf.write_text(
        '<robot name="prism">'
        '<link name="root"/><link name="branch_a"/><link name="branch_b"/>'
        '<joint name="j_rot_default_axis" type="revolute">'
        '<parent link="root"/><child link="branch_a"/></joint>'
        '<joint name="j_prism" type="prismatic">'
        '<parent link="root"/><child link="branch_b"/><axis xyz="0 0 2"/></joint>'
        "</robot>",
        encoding="utf-8",
    )
    p_kin = load_urdf_kinematics(prism_urdf)
    T_rb = p_kin.fk("branch_b", {"j_prism": 0.25})
    assert np.allclose(T_rb[:3, 3], [0.0, 0.0, 0.25], atol=1e-15)
    T_ab = p_kin.fk("branch_b", {"j_rot_default_axis": 90.0, "j_prism": 0.5}, base_link="branch_a")
    assert np.allclose(
        T_ab,
        np.linalg.inv(p_kin.fk("branch_a", {"j_rot_default_axis": 90.0})) @ p_kin.fk("branch_b", {"j_prism": 0.5}),
        atol=1e-14,
    )


# ---------------------------------------------------------------------------
# 4. 7-DOF Serial Arm FK, Analytic Jacobian vs Finite Difference & DLS IK
# ---------------------------------------------------------------------------


def test_joint_constraints_only_tighten_planning_and_leave_fk_unchanged() -> None:
    spec = _make_bimanual_arm_spec()
    joint = spec.arm_joint_names["left"][0]
    nominal = Bimanual7DofArmIK(spec)
    limited = Bimanual7DofArmIK(replace(
        spec, joint_margins_deg={joint: (2.0, 3.0)}, joint_velocity_limits_deg_s={joint: 1e4},
    ))
    lo, hi = nominal.joint_limits_rad("left")
    low, high = limited.joint_limits_rad("left")
    assert low[0] - lo[0] == pytest.approx(math.radians(2))
    assert hi[0] - high[0] == pytest.approx(math.radians(3))
    np.testing.assert_array_equal(limited.arm_velocity_limits_rad_s("left"), nominal.arm_velocity_limits_rad_s("left"))
    np.testing.assert_array_equal(limited.fk("left", lo), nominal.fk("left", lo))
    for pair in ((-1, 0), (0, False), (0, math.inf), (360, 360)):
        with pytest.raises(ValueError):
            Bimanual7DofArmIK(replace(spec, joint_margins_deg={joint: pair}))
    for speed in (0, -1, True, math.nan):
        with pytest.raises(ValueError):
            Bimanual7DofArmIK(replace(spec, joint_velocity_limits_deg_s={joint: speed}))
    with pytest.raises(ValueError, match="Unknown joints"):
        Bimanual7DofArmIK(replace(spec, joint_velocity_limits_deg_s={"missing": 25}))


def test_serial_arm_ik_jacobian_dls_and_multi_seed_initial() -> None:
    spec = _make_bimanual_arm_spec()
    kin = load_urdf_kinematics(URDF_PATH)

    # Cross-check against real telemetry snapshot (torso + neck + wrists)
    raw_snap = json.loads(INIT_POSE_JSON.read_text(encoding="utf-8"))
    obs_snap = raw_snap["stage5_observation"]
    lw_pos_deg = {
        jn: float(ang)
        for jn, ang in zip(TEST_LEG_WAIST_JOINTS, obs_snap["leg_waist_deg"])
    }
    neck_snap_deg = tuple(float(v) for v in obs_snap["neck_deg"])
    arm_snap_deg = {
        "left": tuple(float(v) for v in obs_snap["left_arm_deg"]),
        "right": tuple(float(v) for v in obs_snap["right_arm_deg"]),
    }

    ik_snap = Bimanual7DofArmIK(
        spec,
        neck_deg=neck_snap_deg,
        base_body_joints_deg=lw_pos_deg,
        arm_rest_deg=arm_snap_deg,
    )
    for side, pos_key, quat_key in (
        ("left", "left_pos", "left_quat_xyzw"),
        ("right", "right_pos", "right_quat_xyzw"),
    ):
        T_meas = sm.pose_to_se3(obs_snap[pos_key], obs_snap[quat_key])
        T_fk = ik_snap.fk_arm_wrist(side, np.radians(arm_snap_deg[side]))
        err_w = sm.se3_error(T_meas, T_fk)
        assert err_w["pos_err_mm"] < 0.01 and err_w["rot_err_deg"] < 0.01

    T_head_meas = sm.pose_to_se3(obs_snap["head_pos"], obs_snap["head_quat_xyzw"])
    err_head = sm.se3_error(T_head_meas, ik_snap.head_link_pose())
    assert err_head["pos_err_mm"] < 0.05 and err_head["rot_err_deg"] < 0.05
    full_head_q = dict(lw_pos_deg)
    for jn, ang in zip(TEST_NECK_JOINTS, neck_snap_deg):
        full_head_q[jn] = ang

    T_cam_ik = ik_snap.head_camera_pose()
    T_cam_urdf = compute_urdf_camera_optical_pose(
        kin,
        full_head_q,
        camera_link=spec.camera_link,
        base_link=spec.base_link,
        R_link_from_optical=spec.R_camera_link_from_optical,
    )
    assert float(np.max(np.abs(T_cam_ik - T_cam_urdf))) < 1e-12
    assert float(
        np.max(np.abs(ik_snap.head_link_pose() - kin.fk("Link_Neck_Yaw_to_Head", full_head_q, base_link=spec.base_link)))
    ) < 1e-12

    # Nominal + torso-bent Jacobian vs central finite-difference & DLS IK convergence
    ik_nom = Bimanual7DofArmIK(spec)
    for solver, base_q_deg in ((ik_nom, {"Joint_Neck_Pitch": -25.0}), (ik_snap, full_head_q)):
        for side in ("left", "right"):
            lo, hi = solver.joint_limits_rad(side)
            assert solver.arm_velocity_limits_rad_s(side).shape == (7,)
            assert solver.gripper_velocity_limit_rad_s(side) > 0.0

            q_test = np.radians(
                np.array([-22.0, -18.0, 14.0, 82.0, -12.0, 8.0, 18.0])
                if side == "left"
                else np.array([18.0, 14.0, -16.0, -88.0, 15.0, -9.0, 22.0])
            )
            T_ours, J_ana = solver.fk_and_jacobian(side, q_test)
            assert np.allclose(solver.fk(side, q_test), T_ours, atol=1e-15)
            assert np.allclose(solver.fk_arm_wrist(side, q_test), T_ours, atol=1e-15)

            jmap = dict(base_q_deg)
            for jn, qv in zip(solver.arm_joint_names(side), q_test):
                jmap[jn] = math.degrees(float(qv))
            T_urdf = kin.fk(spec.wrist_links[side], jmap, base_link=spec.base_link)
            assert float(np.max(np.abs(T_ours - T_urdf))) < 1e-12

            eps = 1e-6
            J_fd = np.zeros((6, 7), dtype=np.float64)
            for k in range(7):
                qp, qm = q_test.copy(), q_test.copy()
                qp[k] += eps
                qm[k] -= eps
                Tp, Tm = solver.fk(side, qp), solver.fk(side, qm)
                J_fd[:3, k] = (Tp[:3, 3] - Tm[:3, 3]) / (2.0 * eps)
                J_fd[3:, k] = sm.rotmat_to_rotvec(Tp[:3, :3] @ Tm[:3, :3].T) / (2.0 * eps)
            assert float(np.max(np.abs(J_ana - J_fd))) < 1e-5

            q_sol, T_ach, pe_mm, re_deg = solver.solve_initial(side, T_ours)
            assert pe_mm < 0.05 and re_deg < 0.01
            assert np.all(q_sol >= lo) and np.all(q_sol <= hi)
            assert float(np.linalg.norm(T_ach[:3, 3] - T_ours[:3, 3])) * 1000.0 < 0.05

            q_ref, _, pe2_mm, re2_deg = solver.solve_arm_ik(side, T_ours, q_sol + 0.03)
            assert pe2_mm < 0.05 and re2_deg < 0.01
            assert np.all(q_ref >= lo) and np.all(q_ref <= hi)

    # Fail-closed rejections via se3_math.validators & URDF topology guards
    with pytest.raises(ValueError):
        ik_nom.fk("left", np.array([True, False, False, False, False, False, False]))
    with pytest.raises(ValueError):
        ik_nom.fk("middle", np.zeros(7))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ik_nom.solve_ik("left", np.eye(4), np.zeros(7), tol_pos_m=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        ik_nom.solve_ik("left", np.eye(4), np.zeros(7), max_iter=0)
    with pytest.raises(ValueError):
        Bimanual7DofArmIK(spec, neck_deg=(0.0, -90.0, 0.0))
    for bad_body in (
        {"Joint_Ground_Vehicle_X": 1.0},  # above base_link
        {"Joint_Neck_Pitch": -10.0},  # overrides neck
        {"Joint_Left_Elbow": 30.0},  # overrides arm
        {"Joint_Left_Gripper": 10.0},  # distal gripper joint below wrist
        {"Joint_Ankle": 120.0},  # exceeds URDF limit
    ):
        with pytest.raises(ValueError):
            Bimanual7DofArmIK(spec, base_body_joints_deg=bad_body)


# ---------------------------------------------------------------------------
# 5. Parallel Four-Bar Contact Pad Geometry & 361-Point Monotonic Kinematics
# ---------------------------------------------------------------------------


def test_four_bar_contact_extraction_and_361pt_kinematics() -> None:
    gspec = _make_gripper_spec(with_hashes=True)
    offsets = extract_parallel_gripper_translation_offsets(gspec)
    assert offsets["sha256_all_matched"] is True
    assert offsets["left_right_symmetric_within_0_5mm"] is True
    assert offsets["left_right_diff_mm"] < 0.25

    for side in ("left", "right"):
        arm = offsets["arms"][side]
        assert abs(arm["closed_state"]["residual_gap_mm"]) < 1e-3
        assert abs(arm["contact_pad_geometry"]["length_x_mm"] - 25.0) < 0.05
        assert abs(arm["contact_pad_geometry"]["area_per_finger_mm2"] - 463.29) < 0.5
        assert abs(arm["references"]["pad_bbox_center"]["setback_from_distal_tip_mm"] - 12.5) < 0.02
        assert abs(arm["open_max_state"]["x_retraction_vs_closed_mm"] - (-18.089)) < 0.05
        for ref, exp_vec in EXPECTED_WRIST_FROM_TOOL_M[side].items():
            t_live = np.asarray(arm["references"][ref]["t_wrist_from_tool_m"], dtype=np.float64)
            assert float(np.linalg.norm(t_live - np.asarray(exp_vec, dtype=np.float64))) < 1e-9

    # Tampered SHA-256 must fail closed when verify_sha256=True and report mismatch when False
    tampered_spec = ParallelGripperSpec(
        urdf_path=URDF_PATH,
        wrist_link_template=gspec.wrist_link_template,
        master_joint_template=gspec.master_joint_template,
        left_finger_link_template=gspec.left_finger_link_template,
        right_finger_link_template=gspec.right_finger_link_template,
        mimic_multipliers=gspec.mimic_multipliers,
        R_wrist_from_tool=gspec.R_wrist_from_tool,
        expected_sha256={"urdfs/robot_v2_2.urdf": "0" * 64},
    )
    with pytest.raises(ValueError, match="SHA-256 verification failed"):
        extract_parallel_gripper_translation_offsets(tampered_spec, verify_sha256=True)
    rep_no_verify = extract_parallel_gripper_translation_offsets(tampered_spec, verify_sha256=False)
    assert rep_no_verify["sha256_all_matched"] is False

    # Multi-link URDF STL assembly at solved closed master angle
    kin = load_urdf_kinematics(URDF_PATH)
    q_closed_deg = float(offsets["arms"]["left"]["closed_state"]["q_deg"])
    verts, faces = build_urdf_links_mesh(
        kin,
        MESH_DIR,
        [
            "Link_Left_Wrist_Lower_to_Gripper",
            "Link_Left_Gripper",
            "Link_Left_Gripper_Left_Finger",
            "Link_Left_Gripper_Right_Finger",
        ],
        joint_values_deg={"Joint_Left_Gripper": q_closed_deg},
        base_link="Link_Left_Wrist_Lower_to_Gripper",
    )
    assert verts.shape[0] > 100 and faces.shape[0] > 100

    # ParallelFourBarGripperKinematics with injected MonotonicPiecewiseLinear1D (deg -> m)
    curve = _make_motor_to_gap_curve()
    gkin = ParallelFourBarGripperKinematics(gspec, motor_to_gap_curve=curve)

    for deg, gap_m in curve.knots:
        assert gkin.motor_deg_to_gap_m(deg) == pytest.approx(gap_m, abs=1e-12)
        assert gkin.gap_m_to_motor_deg(gap_m) == pytest.approx(deg, abs=1e-12)
        g01 = gkin.motor_deg_to_gripper_01(deg)
        assert gkin.gripper_01_to_motor_deg(g01) == pytest.approx(deg, abs=1e-12)

    assert gkin.motor_deg_to_gap_m(-10.0, clip=True) == pytest.approx(0.0900, abs=1e-12)
    assert gkin.motor_deg_to_gripper_01(-1.5, tol_deg=2.0) == pytest.approx(1.0, abs=1e-12)
    with pytest.raises(ValueError):
        gkin.motor_deg_to_gap_m(-0.1, clip=False)
    with pytest.raises(ValueError):
        gkin.motor_deg_to_gripper_01(-2.5, tol_deg=2.0)

    # Full 361-point monotonicity & 3D physical gap roundtrip check
    lf_tris = read_binary_stl_triangles(MESH_DIR / "Link_Left_Gripper_Left_Finger.STL")
    rf_tris = read_binary_stl_triangles(MESH_DIR / "Link_Left_Gripper_Right_Finger.STL")

    for side in ("left", "right"):
        master_jname = f"Joint_{side.capitalize()}_Gripper"
        gaps_361: list[float] = []
        master_rads_361: list[float] = []
        for m_deg in range(361):
            g_m = gkin.motor_deg_to_gap_m(float(m_deg))
            j_rad_map = gkin.joint_angles_rad_for_motor_deg(side, float(m_deg))
            assert len(j_rad_map) == len(TEST_GRIPPER_MIMICS)
            m_rad = j_rad_map[master_jname]
            for sfx, mult in TEST_GRIPPER_MIMICS:
                assert j_rad_map[f"{master_jname}{sfx}"] == pytest.approx(m_rad * mult, abs=1e-15)
            gaps_361.append(g_m)
            master_rads_361.append(m_rad)

        assert gaps_361[0] == pytest.approx(0.0900, abs=1e-12)
        assert gaps_361[-1] == pytest.approx(0.0000, abs=1e-12)
        assert bool(np.all(np.diff(np.asarray(gaps_361)) < 0.0))
        assert bool(np.all(np.diff(np.asarray(master_rads_361)) < 0.0))

        # Verify joint_angles_rad_for_gripper_01 == joint_angles_rad_for_gap_m at g_01 = 0.5 (0.045 m)
        j_from_01 = gkin.joint_angles_rad_for_gripper_01(side, 0.5)
        j_from_gap = gkin.joint_angles_rad_for_gap_m(side, 0.045)
        for k in j_from_01:
            assert j_from_01[k] == pytest.approx(j_from_gap[k], abs=1e-12)

    # Verify 3D STL physical contact gap from joint_angles_rad_for_gap_m matches requested gap_m
    for target_gap_m in (0.0, 0.0173, 0.045, 0.0718, 0.090):
        j_rad = gkin.joint_angles_rad_for_gap_m("left", target_gap_m)
        q_deg_map = {jn: math.degrees(val) for jn, val in j_rad.items()}
        T_wl = kin.fk("Link_Left_Gripper_Left_Finger", q_deg_map, base_link="Link_Left_Wrist_Lower_to_Gripper")
        T_wr = kin.fk("Link_Left_Gripper_Right_Finger", q_deg_map, base_link="Link_Left_Wrist_Lower_to_Gripper")
        pts_l = (TEST_R_WRIST_FROM_TOOL.T @ ((T_wl[:3, :3] @ lf_tris.reshape(-1, 3).T) + T_wl[:3, 3:4])).T
        pts_r = (TEST_R_WRIST_FROM_TOOL.T @ ((T_wr[:3, :3] @ rf_tris.reshape(-1, 3).T) + T_wr[:3, 3:4])).T
        y_l = float(pts_l[pts_l[:, 0] >= pts_l[:, 0].max() - 0.027][:, 1].min())
        y_r = float(pts_r[pts_r[:, 0] >= pts_r[:, 0].max() - 0.027][:, 1].max())
        assert (y_l - y_r) == pytest.approx(target_gap_m, abs=2e-5)

    with pytest.raises(ValueError):
        gkin.joint_angles_rad_for_gap_m("left", float("nan"))
    with pytest.raises(ValueError):
        gkin.joint_angles_rad_for_gripper_01("left", np.array(True))  # type: ignore[arg-type]
