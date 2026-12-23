"""Comprehensive unit tests for all Wave 2-A ``rigid_body`` workstation submodules."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import struct
import subprocess
import sys
import types
from typing import Any

import numpy as np
import pytest

import rigid_body as rb
import se3_math as sm
from rigid_body.arm_ik_7dof import Autolife7DofArmIK, DEFAULT_NECK_DEG
from rigid_body.gripper_four_bar import (
    AUTOLIFE_GRIPPER_MIMICS,
    AutolifeGripperKinematics,
    DEFAULT_GRIPPER_CALIBRATION_KNOTS,
    compute_autolife_translation_offsets,
    default_gripper_01_to_motor_deg,
    default_motor_deg_to_gap_cm,
    default_motor_deg_to_gripper_01,
)
from rigid_body.handeye_axxb import (
    R_CANONICAL_FROM_WRIST_OPTICAL,
    evaluate_axxb_residuals,
    select_axxb_rotation_pairs,
    slerp_rotmat,
    solve_axxb_rotation_pairs,
    solve_park_martin_rotation,
)
from rigid_body.pika_extrinsics import (
    REFERENCE_SETBACK_M,
    get_pika_canonical_transform,
    load_camera_intrinsics,
    load_ego_extrinsics_se3,
    load_pika_pivot_translation,
)
from rigid_body.pivot_io import (
    load_pika_pose_dir,
    load_pivot_capture_json,
    load_pivot_capture_with_metadata,
    run_synthetic_pivot_benchmark,
)
from rigid_body.pivot_solver import solve_pivot_calibration
from rigid_body.rollout_init_pose import (
    AUTOLIFE_ARM_JOINT_NAMES,
    DEFAULT_INIT_POSE_JSON,
    load_rollout_init_pose_json,
)
from rigid_body.stl_mesh import (
    build_urdf_links_mesh,
    load_binary_stl_vertices,
    load_stl_triangles,
    merge_transformed_stl_meshes,
    read_binary_stl_triangles,
    read_binary_stl_vertices,
    transform_stl_triangles,
)
from rigid_body.urdf_loader import (
    JointSpec,
    UrdfKinematics,
    VisualMeshSpec,
    compute_urdf_fk,
    compute_urdf_head_camera_pose,
    load_urdf_kinematics,
)

EXP_ROOT = Path(__file__).resolve().parents[2]
URDF_PATH = EXP_ROOT / "assets" / "autolife_s2_urdf" / "descriptions" / "urdfs" / "robot_v2_2.urdf"
MESH_DIR = EXP_ROOT / "assets" / "autolife_s2_urdf" / "descriptions" / "meshes" / "robot_v2_2"
PIVOT_CLI = EXP_ROOT / "rigid_body" / "pivot_cli.py"

WORKSTATION_MODULES = (
    "pika_extrinsics",
    "stl_mesh",
    "urdf_loader",
    "gripper_four_bar",
    "rollout_init_pose",
    "arm_ik_7dof",
    "pivot_solver",
    "pivot_io",
    "pivot_cli",
    "handeye_axxb",
)


# ---------------------------------------------------------------------------
# 1. Onboard freeze & dependency hygiene
# ---------------------------------------------------------------------------


def test_onboard_init_untouched_and_workstation_import_hygiene() -> None:
    init_path = EXP_ROOT / "rigid_body" / "__init__.py"
    init_tree = ast.parse(init_path.read_text(encoding="utf-8"), filename=str(init_path))
    imported_in_init: set[str] = set()
    for node in ast.walk(init_tree):
        if isinstance(node, ast.Import):
            imported_in_init.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_in_init.add(node.module)
    for mod in WORKSTATION_MODULES:
        assert f"rigid_body.{mod}" not in imported_in_init
        assert mod not in imported_in_init

    # Fresh interpreter check: importing `rigid_body` must NOT load any offline submodule or yaml/rclpy
    code = (
        "import json, sys, rigid_body\n"
        f"mods = {list(WORKSTATION_MODULES)!r}\n"
        "loaded = [m for m in mods if f'rigid_body.{m}' in sys.modules]\n"
        "extra = [m for m in ('yaml', 'rclpy', 'cv2', 'scipy', 'torch') if m in sys.modules]\n"
        "print(json.dumps({'loaded': loaded, 'extra': extra}))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(EXP_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout)
    assert info["loaded"] == []
    assert info["extra"] == []

    # Dependency hygiene across all 10 new workstation modules
    banned_anywhere = {
        "common",
        "stage_1",
        "stage_2",
        "stage_3",
        "stage_4",
        "stage_5",
        "e2e",
        "relative_pose",
        "verification",
        "robot_safety",
        "torch",
        "lerobot",
        "scipy",
        "cv2",
        "rerun",
    }
    for mod in WORKSTATION_MODULES:
        py_path = EXP_ROOT / "rigid_body" / f"{mod}.py"
        src = py_path.read_text(encoding="utf-8")
        if mod != "pivot_cli":
            assert "sys.path" not in src, f"Unexpected sys.path in {py_path}"
        tree = ast.parse(src, filename=str(py_path))
        # Top-level imports must never include yaml or rclpy
        for top_node in tree.body:
            if isinstance(top_node, ast.Import):
                for alias in top_node.names:
                    assert alias.name.split(".")[0] not in (banned_anywhere | {"yaml", "rclpy", "geometry_msgs"})
            elif isinstance(top_node, ast.ImportFrom) and top_node.module:
                assert top_node.module.split(".")[0] not in (banned_anywhere | {"yaml", "rclpy", "geometry_msgs"})
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root not in banned_anywhere, f"Banned import {alias.name} in {py_path}"
                    if root == "yaml":
                        assert mod == "pika_extrinsics"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root not in banned_anywhere, f"Banned import {node.module} in {py_path}"
                if root == "yaml":
                    assert mod == "pika_extrinsics"


# ---------------------------------------------------------------------------
# 2. pika_extrinsics.py
# ---------------------------------------------------------------------------


def test_pika_extrinsics_yaml_intrinsics_and_pivot_reference_guard(tmp_path: Path) -> None:
    assert REFERENCE_SETBACK_M == {
        "distal_tip": 0.0,
        "pad_bbox_center": 0.0125,
        "pad_area_centroid": 0.014617,
    }

    # Valid ego extrinsics YAML with matching translation & quaternion
    R_ext = sm.rpy_to_rotmat(0.12, -0.35, 1.05)
    t_ext = np.array([0.045, -0.012, 0.088], dtype=np.float64)
    T_ext = sm.make_validated_se3(R_ext, t_ext)
    q_ext = sm.strict_rotmat_to_quat_xyzw(R_ext)
    good_yaml = tmp_path / "ego_extrinsics.yaml"
    good_yaml.write_text(
        "T_tracker_to_camera_h_color_optical:\n"
        f"  translation_xyz_m: {t_ext.tolist()}\n"
        f"  quaternion_xyzw: {q_ext.tolist()}\n"
        "  matrix_4x4:\n"
        + "".join(f"    - {row.tolist()}\n" for row in T_ext),
        encoding="utf-8",
    )
    T_loaded = load_ego_extrinsics_se3(good_yaml)
    assert sm.se3_error(T_loaded, T_ext)["pos_err_m"] < 1e-14
    assert sm.se3_error(T_loaded, T_ext)["rot_err_deg"] < 1e-12

    # Disagreement in translation or quaternion must be rejected
    bad_t_yaml = tmp_path / "bad_t.yaml"
    bad_t_yaml.write_text(
        "T_tracker_to_camera_h_color_optical:\n"
        "  translation_xyz_m: [0.5, 0.0, 0.0]\n"
        "  matrix_4x4:\n"
        + "".join(f"    - {row.tolist()}\n" for row in np.eye(4)),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disagrees"):
        load_ego_extrinsics_se3(bad_t_yaml)

    bad_q_yaml = tmp_path / "bad_q.yaml"
    bad_q_yaml.write_text(
        "T_tracker_to_camera_h_color_optical:\n"
        "  quaternion_xyzw: [0.0, 0.0, 0.70710678, 0.70710678]\n"
        "  matrix_4x4:\n"
        + "".join(f"    - {row.tolist()}\n" for row in np.eye(4)),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="disagrees"):
        load_ego_extrinsics_se3(bad_q_yaml)

    with pytest.raises(FileNotFoundError):
        load_ego_extrinsics_se3(tmp_path / "missing.yaml")

    # Camera intrinsics JSON (flat 9-elem K + strict rejections)
    cam_json = tmp_path / "cam.json"
    cam_json.write_text(
        json.dumps({"K": [610.0, 0.0, 320.0, 0.0, 612.0, 240.0, 0.0, 0.0, 1.0], "D": [0, 0, 0, 0, 0], "width": 640, "height": 480}),
        encoding="utf-8",
    )
    intr = load_camera_intrinsics(cam_json)
    assert intr["K"].shape == (3, 3) and intr["width"] == 640 and intr["height"] == 480

    bad_cam = tmp_path / "bad_cam.json"
    bad_cam.write_text(
        json.dumps({"K": [0, 0, 320, 0, 612, 240, 0, 0, 1], "D": [0, 0, 0, 0, 0], "width": True, "height": 480}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_camera_intrinsics(bad_cam)

    # Pivot calibration JSON reference mismatch & combined report checks
    good_left = tmp_path / "pivot_left.json"
    good_left.write_text(
        json.dumps(
            {
                "side": "left",
                "status": "PASS",
                "pivot_point_name": "distal_tip",
                "tip_to_canonical_setback_m": 0.0125,
                "t_pika_from_canonical_m": [0.015, -0.004, 0.002],
                "residuals_mm": {"rms": 0.42},
            }
        ),
        encoding="utf-8",
    )
    t_vec, meta = load_pika_pivot_translation(good_left, "left", reference="pad_bbox_center")
    assert np.allclose(t_vec, [0.015, -0.004, 0.002])
    assert meta["rms_mm"] == 0.42 and meta["reference"] == "pad_bbox_center"

    T_pe = get_pika_canonical_transform("left", reference="pad_bbox_center", pivot_calibration_json=good_left)
    assert np.allclose(T_pe[:3, 3], [0.015, -0.004, 0.002])
    assert np.allclose(T_pe[:3, :3], np.eye(3))
    assert np.allclose(get_pika_canonical_transform("left"), np.eye(4))

    # Reference mismatch must fail closed
    with pytest.raises(ValueError, match="reference mismatch"):
        load_pika_pivot_translation(good_left, "left", reference="distal_tip")
    with pytest.raises(ValueError, match="reference mismatch"):
        load_pika_pivot_translation(good_left, "left", reference="pad_area_centroid")
    # Side mismatch & mutually exclusive args
    with pytest.raises(ValueError, match="side="):
        load_pika_pivot_translation(good_left, "right", reference="pad_bbox_center")
    with pytest.raises(ValueError):
        get_pika_canonical_transform("left", pivot_calibration_json=good_left, t_override_m=[0.0, 0.0, 0.0])

    # Combined report with PENDING left and WARN right
    combined = tmp_path / "combined.json"
    combined.write_text(
        json.dumps(
            {
                "pika_pivot_calibration": {
                    "left": {"status": "PENDING_PIVOT_CAPTURE"},
                    "right": {
                        "status": "WARN",
                        "pivot_point_name": "pad_bbox_center",
                        "tip_to_canonical_setback_m": 0.0,
                        "t_pika_from_canonical_m": [-0.01, 0.003, 0.004],
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="PENDING_PIVOT_CAPTURE"):
        load_pika_pivot_translation(combined, "left")
    with pytest.raises(ValueError, match="status='WARN'"):
        load_pika_pivot_translation(combined, "right")
    t_warn, _ = load_pika_pivot_translation(combined, "right", allow_warn=True)
    assert np.allclose(t_warn, [-0.01, 0.003, 0.004])


# ---------------------------------------------------------------------------
# 3. stl_mesh.py & urdf_loader.py
# ---------------------------------------------------------------------------


def test_stl_mesh_io_transform_and_merge(tmp_path: Path) -> None:
    lf_stl = MESH_DIR / "Link_Left_Gripper_Left_Finger.STL"
    tris = read_binary_stl_triangles(lf_stl)
    verts = read_binary_stl_vertices(lf_stl)
    assert load_stl_triangles is read_binary_stl_triangles
    assert load_binary_stl_vertices is read_binary_stl_vertices
    assert tris.ndim == 3 and tris.shape[1:] == (3, 3) and tris.shape[0] > 50
    assert verts.shape == (tris.shape[0] * 3, 3)

    T = sm.make_validated_se3(sm.rpy_to_rotmat(0.4, -0.7, 1.2), [0.3, -0.2, 0.5])
    tris_tf = transform_stl_triangles(tris, T)
    # Rigid transform preserves triangle areas
    a0 = 0.5 * np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
    a1 = 0.5 * np.linalg.norm(np.cross(tris_tf[:, 1] - tris_tf[:, 0], tris_tf[:, 2] - tris_tf[:, 0]), axis=1)
    assert np.allclose(a0, a1, atol=1e-12)

    m_verts, m_faces = merge_transformed_stl_meshes([(lf_stl, np.eye(4)), (lf_stl, T)])
    assert m_verts.shape == (tris.shape[0] * 6, 3)
    assert m_faces.shape == (tris.shape[0] * 2, 3) and m_faces.dtype == np.uint32

    # Corrupted / empty binary STLs rejected
    short_stl = tmp_path / "short.stl"
    short_stl.write_bytes(b"short")
    with pytest.raises(ValueError):
        read_binary_stl_triangles(short_stl)

    zero_stl = tmp_path / "zero.stl"
    zero_stl.write_bytes(b"\x00" * 80 + struct.pack("<I", 0))
    with pytest.raises(ValueError):
        read_binary_stl_triangles(zero_stl)


def test_urdf_loader_mimic_visuals_and_head_camera_matches_analytic() -> None:
    kin = load_urdf_kinematics(URDF_PATH)
    assert isinstance(kin, UrdfKinematics)
    assert kin.root_link == "Link_Ground_Vehicle_X"
    assert "Link_Camera_Head_Forehead" in kin.all_links
    assert isinstance(kin.joints_by_name["Joint_Left_Gripper_Left_Finger"], JointSpec)
    assert kin.joints_by_name["Joint_Left_Gripper_Left_Finger"].mimic_multiplier == -1.0
    assert "Link_Ground_Vehicle" in kin.visual_meshes
    vis0 = kin.visual_meshes["Link_Ground_Vehicle"][0]
    assert isinstance(vis0, VisualMeshSpec) and vis0.mesh_path.is_file()

    # Mimic parallel four-bar propagation: +15 deg master keeps finger orientation parallel & shifts ~14.92 mm
    T0 = kin.fk("Link_Left_Gripper_Left_Finger", {"Joint_Left_Gripper": 0.0}, base_link="Link_Left_Wrist_Lower_to_Gripper")
    T15 = kin.fk("Link_Left_Gripper_Left_Finger", {"Joint_Left_Gripper": 15.0}, base_link="Link_Left_Wrist_Lower_to_Gripper")
    assert abs(float(np.linalg.norm(T15[:3, 3] - T0[:3, 3]) * 1000.0) - 14.92) < 0.2
    assert sm.geodesic_angle_deg(T0[:3, :3], T15[:3, :3]) < 1e-10
    assert np.allclose(compute_urdf_fk(URDF_PATH, "Link_Left_Wrist_Lower_to_Gripper", base_link="Link_Zero_Point"), kin.fk("Link_Left_Wrist_Lower_to_Gripper", base_link="Link_Zero_Point"), atol=1e-15)

    # URDF head camera FK vs onboard analytic FK < 1e-12 (including unclamped -46.763 deg & rollout_init_pose leg/waist)
    init_data = load_rollout_init_pose_json(DEFAULT_INIT_POSE_JSON)
    cases = [
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 0.0)),
        ((0.0, -25.0, 0.0), (0.0, 0.0, 0.0, 0.0)),
        ((-0.010928, -46.762921, -4.994311), (0.0, 0.0, 0.0, 0.0)),
        (
            tuple(float(v) for v in init_data["neck_deg"]),
            tuple(float(init_data["leg_waist_deg"][j]) for j in rb.AUTOLIFE_LEG_WAIST_JOINTS),
        ),
    ]
    for nk, lw in cases:
        extra = dict(zip(rb.AUTOLIFE_LEG_WAIST_JOINTS, lw))
        T_urdf = compute_urdf_head_camera_pose(URDF_PATH, nk, extra_joints_deg=extra, kin=kin)
        T_ana = rb.compute_autolife_head_camera_pose(nk, leg_waist_deg=lw)
        assert float(np.max(np.abs(T_urdf - T_ana))) < 1e-12

    # Unclamped neck pitch check: -46.763 deg differs from -45 deg by 1.763 deg
    T_m45 = compute_urdf_head_camera_pose(URDF_PATH, (0.0, -45.0, 0.0), kin=kin)
    T_m46 = compute_urdf_head_camera_pose(URDF_PATH, (0.0, -46.763, 0.0), kin=kin)
    assert sm.geodesic_angle_deg(T_m45[:3, :3], T_m46[:3, :3]) == pytest.approx(1.763, abs=1e-3)

    with pytest.raises(ValueError):
        kin.fk("Link_Left_Wrist_Lower_to_Gripper", {"Joint_Left_Elbow": True})  # type: ignore[dict-item]
    with pytest.raises(KeyError):
        kin.fk("Link_Does_Not_Exist")


# ---------------------------------------------------------------------------
# 4. gripper_four_bar.py
# ---------------------------------------------------------------------------


def test_gripper_four_bar_offsets_match_constants_and_361pt_monotonic() -> None:
    offsets = compute_autolife_translation_offsets(URDF_PATH)
    assert offsets["onboard_sha256_all_matched"] is True
    assert offsets["left_right_symmetric_within_0_5mm"] is True
    assert offsets["left_right_diff_mm"] < 0.25

    for side in ("left", "right"):
        arm = offsets["arms"][side]
        assert abs(arm["closed_state"]["residual_gap_mm"]) < 1e-3
        assert abs(arm["contact_pad_geometry"]["length_x_mm"] - 25.0) < 0.05
        assert abs(arm["contact_pad_geometry"]["area_per_finger_mm2"] - 463.29) < 0.5
        assert abs(arm["references"]["pad_bbox_center"]["setback_from_distal_tip_mm"] - 12.5) < 0.02
        assert abs(arm["open_90mm_state"]["x_retraction_vs_closed_mm"] - (-18.089)) < 0.05
        # Every reference must match frozen onboard AUTOLIFE_CANONICAL_TRANSLATION_M within < 1e-9 m
        for ref in rb.VALID_GRIPPER_REFS:
            t_live = np.asarray(arm["references"][ref]["t_robot_from_canonical_m"], dtype=np.float64)
            t_const = np.asarray(rb.AUTOLIFE_CANONICAL_TRANSLATION_M[side][ref], dtype=np.float64)
            assert float(np.linalg.norm(t_live - t_const)) < 1e-9

    # Closed gripper multi-STL merge via build_urdf_links_mesh
    kin = load_urdf_kinematics(URDF_PATH)
    q_closed = float(offsets["arms"]["left"]["closed_state"]["q_deg"])
    verts, faces = build_urdf_links_mesh(
        kin,
        MESH_DIR,
        [
            "Link_Left_Wrist_Lower_to_Gripper",
            "Link_Left_Gripper",
            "Link_Left_Gripper_Left_Finger",
            "Link_Left_Gripper_Right_Finger",
        ],
        joint_values_deg={"Joint_Left_Gripper": q_closed},
        base_link="Link_Left_Wrist_Lower_to_Gripper",
    )
    assert verts.shape[0] > 100 and faces.shape[0] > 100

    # 4-knot default piecewise linear mapping exact roundtrip
    for deg, gap_cm in DEFAULT_GRIPPER_CALIBRATION_KNOTS:
        assert default_motor_deg_to_gap_cm(deg) == pytest.approx(gap_cm, abs=1e-12)
        g01 = default_motor_deg_to_gripper_01(deg)
        assert default_gripper_01_to_motor_deg(g01) == pytest.approx(deg, abs=1e-12)

    # AutolifeGripperKinematics 361-point monotonicity (default built-in mapper & custom injected mapper)
    gkin = AutolifeGripperKinematics(offsets)
    for side in ("left", "right"):
        mono = gkin.verify_full_361_monotonicity(side)
        assert mono["status"] == "PASS" and mono["points_checked"] == 361
        u_q, m_deg, gap_cm = gkin.gripper_01_to_urdf_master_deg(side, 0.5)
        assert 0.0 < m_deg < 360.0 and abs(gap_cm - 4.5) < 1e-9
        mimics = AutolifeGripperKinematics.expand_mimic_joints_rad(side, u_q)
        assert len(mimics) == len(AUTOLIFE_GRIPPER_MIMICS)

    with pytest.raises(ValueError):
        AutolifeGripperKinematics.expand_mimic_joints_rad("left", float("nan"))
    with pytest.raises(ValueError):
        AutolifeGripperKinematics.expand_mimic_joints_rad("left", np.array(True))  # type: ignore[arg-type]

    # Non-monotonic curve rejected
    bad_off = json.loads(json.dumps(offsets))
    bad_off["arms"]["left"]["opening_curve"][4]["q_deg"] = bad_off["arms"]["left"]["opening_curve"][2]["q_deg"] - 2.0
    with pytest.raises(ValueError, match="strictly increasing"):
        AutolifeGripperKinematics(bad_off)


# ---------------------------------------------------------------------------
# 5. rollout_init_pose.py & arm_ik_7dof.py
# ---------------------------------------------------------------------------


def test_rollout_init_pose_and_7dof_arm_ik_roundtrip(tmp_path: Path) -> None:
    assert len(AUTOLIFE_ARM_JOINT_NAMES["left"]) == 7
    assert len(AUTOLIFE_ARM_JOINT_NAMES["right"]) == 7

    init_data = load_rollout_init_pose_json(DEFAULT_INIT_POSE_JSON)
    ik = Autolife7DofArmIK(
        URDF_PATH,
        neck_deg=init_data["neck_deg"],
        extra_joints_deg=init_data["leg_waist_deg"],
        arm_rest_deg=init_data["arm_rest_deg"],
    )
    kin = load_urdf_kinematics(URDF_PATH)

    # Real hardware snapshot FK verification (wrists + head link + head camera optical)
    for side in ("left", "right"):
        T_fk = ik.fk_arm_wrist(side, np.radians(init_data["arm_rest_deg"][side]))
        err_m = sm.se3_error(init_data["measured_T_wrist"][side], T_fk)
        err_r = sm.se3_error(init_data["raw_T_wrist"][side], T_fk)
        assert err_m["pos_err_mm"] < 0.01 and err_m["rot_err_deg"] < 0.01
        assert err_r["pos_err_mm"] < 0.01 and err_r["rot_err_deg"] < 0.01

    err_head = sm.se3_error(init_data["measured_T_head"], ik.compute_independent_head_link_pose())
    assert err_head["pos_err_mm"] < 0.05 and err_head["rot_err_deg"] < 0.05

    T_cam_ik = ik.compute_independent_head_camera_optical_pose()
    T_cam_urdf = compute_urdf_head_camera_pose(
        URDF_PATH,
        init_data["neck_deg"],
        extra_joints_deg=init_data["leg_waist_deg"],
        kin=kin,
    )
    assert float(np.max(np.abs(T_cam_ik - T_cam_urdf))) < 1e-12

    # Analytic Jacobian vs central finite difference + 7-DOF IK roundtrip
    ik_nom = Autolife7DofArmIK(URDF_PATH, neck_deg=DEFAULT_NECK_DEG)
    for side in ("left", "right"):
        cap = side.capitalize()
        lo, hi = ik_nom.joint_limits_rad(side)
        assert ik_nom.arm_velocity_limits_rad_s(side).shape == (7,)
        assert ik_nom.gripper_velocity_limit_rad_s(side) > 0.0
        q_test = np.radians(
            np.array([-22.0, -18.0, 14.0, 82.0, -12.0, 8.0, 18.0])
            if side == "left"
            else np.array([18.0, 14.0, -16.0, -88.0, 15.0, -9.0, 22.0])
        )
        T_ours, J_ana = ik_nom.fk_and_jacobian(side, q_test)
        jmap = {"Joint_Neck_Roll": 0.0, "Joint_Neck_Pitch": -25.0, "Joint_Neck_Yaw": 0.0}
        for jn, qv in zip(ik_nom.arm_joint_names(side), q_test):
            jmap[jn] = math.degrees(float(qv))
        T_urdf = kin.fk(f"Link_{cap}_Wrist_Lower_to_Gripper", jmap, base_link="Link_Zero_Point")
        assert float(np.max(np.abs(T_ours - T_urdf))) < 1e-12

        eps = 1e-6
        J_fd = np.zeros((6, 7), dtype=np.float64)
        for k in range(7):
            qp, qm = q_test.copy(), q_test.copy()
            qp[k] += eps
            qm[k] -= eps
            Tp, Tm = ik_nom.fk(side, qp), ik_nom.fk(side, qm)
            J_fd[:3, k] = (Tp[:3, 3] - Tm[:3, 3]) / (2.0 * eps)
            J_fd[3:, k] = sm.rotmat_to_rotvec(Tp[:3, :3] @ Tm[:3, :3].T) / (2.0 * eps)
        assert float(np.max(np.abs(J_ana - J_fd))) < 1e-5

        q_sol, T_ach, pe_mm, re_deg = ik_nom.solve_initial(side, T_ours)
        assert pe_mm < 0.05 and re_deg < 0.01
        assert np.all(q_sol >= lo) and np.all(q_sol <= hi)
        q_ref, _, pe2_mm, re2_deg = ik_nom.solve_arm_ik(side, T_ours, q_sol + 0.03)
        assert pe2_mm < 0.05 and re2_deg < 0.01 and np.all(q_ref >= lo) and np.all(q_ref <= hi)
        assert float(np.linalg.norm(T_ach[:3, 3] - T_ours[:3, 3])) * 1000.0 < 0.05

    # Strict rejections on IK and rollout_init_pose.json
    with pytest.raises(ValueError):
        ik_nom.fk("left", np.array([True, False, False, False, False, False, False]))
    with pytest.raises(ValueError):
        ik_nom.solve_ik("left", np.eye(4), np.zeros(7), tol_pos_m=True)  # type: ignore[arg-type]
    for bad_extra in (
        {"Joint_Ground_Vehicle_X": 1.0},
        {"Joint_Neck_Pitch": -10.0},
        {"Joint_Left_Elbow": 30.0},
        {"Joint_Ankle": 120.0},
    ):
        with pytest.raises(ValueError):
            Autolife7DofArmIK(URDF_PATH, extra_joints_deg=bad_extra)
    with pytest.raises(ValueError):
        Autolife7DofArmIK(URDF_PATH, neck_deg=(0.0, -90.0, 0.0))

    base_raw = json.loads(DEFAULT_INIT_POSE_JSON.read_text(encoding="utf-8"))
    for label, mutate in (
        ("comm_lost", lambda d: d["raw_joints_msg"]["leg_waist_joint_state"]["communication_lost"].__setitem__(0, True)),
        ("non_unit_q", lambda d: d["stage5_observation"].__setitem__("left_quat_xyzw", [0.0, 0.0, 0.0, 1.009])),
        ("neck_mismatch", lambda d: d["stage5_observation"]["neck_deg"].__setitem__(1, -5.0)),
        ("grip_mismatch", lambda d: d["stage5_observation"].__setitem__("left_gripper_01", 0.9)),
    ):
        mut = json.loads(json.dumps(base_raw))
        mutate(mut)
        mp = tmp_path / f"{label}.json"
        mp.write_text(json.dumps(mut), encoding="utf-8")
        with pytest.raises(ValueError):
            load_rollout_init_pose_json(mp)


# ---------------------------------------------------------------------------
# 6. pivot_solver.py, pivot_io.py, and pivot_cli.py
# ---------------------------------------------------------------------------


def test_pivot_solver_io_and_cli_from_tmp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Noiseless exact recovery + setback
    t_true = np.array([0.0213, -0.0047, 0.0089], dtype=np.float64)
    p_pivot = np.array([-0.32, 0.61, 1.12], dtype=np.float64)
    ts = np.linspace(0.0, 6.0, 120)
    rots = np.array(
        [
            sm.rpy_to_rotmat(
                math.radians(30.0 * math.sin(1.1 * t)),
                math.radians(25.0 * math.cos(0.8 * t)),
                math.radians(35.0 * math.sin(0.6 * t + 0.5)),
            )
            for t in ts
        ]
    )
    pos = np.array([p_pivot - R @ t_true for R in rots])
    res_exact = solve_pivot_calibration(
        pos, rots, timestamps=ts, pivot_point_name="distal_tip", tip_to_canonical_setback_m=0.0125
    )
    assert res_exact["status"] == "PASS" and res_exact["observable_3axis"] is True
    assert np.allclose(res_exact["t_pika_from_pivot_point_m"], t_true, atol=1e-12)
    assert np.allclose(res_exact["t_pika_from_canonical_m"], t_true - np.array([0.0125, 0.0, 0.0]), atol=1e-12)

    # Synthetic benchmark with noise + 25% gross jumps recovers < 1 mm (typically < 0.5 mm)
    res_25, _, _ = run_synthetic_pivot_benchmark(outlier_fraction=0.25, seed=7)
    assert res_25["estimation_error_mm"] < 0.5
    assert res_25["residuals_mm"]["rms"] < 1.5
    assert res_25["raw_driver_origin_scatter_mm"]["reduction_factor"] > 5.0

    # 1-axis degeneracy & hand slip rejected as FAIL
    rots_1d = np.array([sm.rpy_to_rotmat(0.0, 0.0, math.radians(40.0 * math.sin(t))) for t in ts])
    pos_1d = np.array([p_pivot - R @ t_true for R in rots_1d])
    res_1d = solve_pivot_calibration(pos_1d, rots_1d, timestamps=ts)
    assert res_1d["observable_3axis"] is False and res_1d["status"] == "FAIL"

    pos_slip = np.array([(p_pivot if i < 60 else p_pivot + np.array([0.008, 0.0, 0.0])) - R @ t_true for i, R in enumerate(rots)])
    res_slip = solve_pivot_calibration(pos_slip, rots, timestamps=ts)
    assert res_slip["status"] == "FAIL" and res_slip["stability_mm"]["chronological_pivot_slip"] > 4.0

    # IO roundtrip (pose_dir + capture JSON)
    pose_dir = tmp_path / "pika_l"
    pose_dir.mkdir()
    json_records = []
    for i in range(60):
        tau = i * 0.05
        r, p_ang, y = 0.5 * math.sin(1.2 * tau), 0.45 * math.cos(0.9 * tau), 0.6 * math.sin(0.7 * tau + 0.4)
        R = sm.rpy_to_rotmat(r, p_ang, y)
        p_i = p_pivot - R @ t_true
        t_stamp = 1797600000.0 + tau
        (pose_dir / f"{t_stamp:.6f}.json").write_text(
            json.dumps({"x": p_i[0], "y": p_i[1], "z": p_i[2], "roll": r, "pitch": p_ang, "yaw": y}),
            encoding="utf-8",
        )
        json_records.append({"t": t_stamp, "position": p_i.tolist(), "quat_xyzw": sm.strict_rotmat_to_quat_xyzw(R).tolist()})

    ts_d, pos_d, rot_d = load_pika_pose_dir(pose_dir)
    assert len(ts_d) == 60 and pos_d.shape == (60, 3) and rot_d.shape == (60, 3, 3)

    cap_json = tmp_path / "cap_right.json"
    cap_json.write_text(
        json.dumps({"side": "right", "pivot_point": "pad_bbox_center", "poses": json_records}),
        encoding="utf-8",
    )
    ts_c, pos_c, rot_c, meta_c = load_pivot_capture_with_metadata(cap_json, expected_side="right")
    assert meta_c["side"] == "right" and meta_c["pivot_point"] == "pad_bbox_center"
    assert np.allclose(load_pivot_capture_json(cap_json)[1], pos_c)
    with pytest.raises(ValueError):
        load_pivot_capture_with_metadata(cap_json, expected_side="left")

    # CLI run from /tmp: --help, --self-test, --pose-dir, --pose-json, and conflicting side
    r_help = subprocess.run([sys.executable, str(PIVOT_CLI), "--help"], cwd="/tmp", capture_output=True, text=True)
    assert r_help.returncode == 0 and "--self-test" in r_help.stdout

    st_json = tmp_path / "self_test.json"
    r_st = subprocess.run(
        [sys.executable, str(PIVOT_CLI), "--self-test", "--out-json", str(st_json)],
        cwd="/tmp",
        capture_output=True,
        text=True,
    )
    assert r_st.returncode == 0, r_st.stderr + r_st.stdout
    st_res = json.loads(st_json.read_text(encoding="utf-8"))
    assert st_res["status"] == "PASS" and st_res["estimation_error_mm"] < 1.0

    out_cap = tmp_path / "out_cap.json"
    r_cap = subprocess.run(
        [sys.executable, str(PIVOT_CLI), "--side", "right", "--pose-json", str(cap_json), "--out-json", str(out_cap)],
        cwd="/tmp",
        capture_output=True,
        text=True,
    )
    assert r_cap.returncode == 0, r_cap.stderr + r_cap.stdout
    d_cap = json.loads(out_cap.read_text(encoding="utf-8"))
    assert d_cap["pivot_point_name"] == "pad_bbox_center" and d_cap["tip_to_canonical_setback_m"] == 0.0
    assert np.allclose(d_cap["t_pika_from_canonical_m"], t_true, atol=1e-9)

    r_bad_side = subprocess.run(
        [sys.executable, str(PIVOT_CLI), "--side", "left", "--pose-json", str(cap_json)],
        cwd="/tmp",
        capture_output=True,
        text=True,
    )
    assert r_bad_side.returncode != 0

    # Mocked ROS 2 live capture ensures countdown runs before subscription
    from rigid_body import pivot_cli as cli_mod

    events: list[str] = []
    cb_holder: dict[str, Any] = {}
    msg = types.SimpleNamespace(
        header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=0, nanosec=0)),
        pose=types.SimpleNamespace(
            position=types.SimpleNamespace(x=0.1, y=0.2, z=0.3),
            orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
        ),
    )

    class _MockNode:
        def __init__(self, *_a: Any, **_k: Any) -> None:
            events.append("node")

        def create_subscription(self, _t: Any, _topic: str, cb: Any, _qos: Any) -> None:
            events.append("subscribe")
            cb_holder["cb"] = cb

        def destroy_node(self) -> None:
            events.append("destroy")

    fake_rclpy = types.ModuleType("rclpy")
    fake_rclpy.init = lambda **_k: events.append("init")
    fake_rclpy.shutdown = lambda: events.append("shutdown")
    fake_rclpy.spin_once = lambda _n, timeout_sec=0.02: cb_holder["cb"](msg)
    fake_node = types.ModuleType("rclpy.node")
    fake_node.Node = _MockNode
    fake_qos = types.ModuleType("rclpy.qos")
    fake_qos.qos_profile_sensor_data = 10
    fake_geom = types.ModuleType("geometry_msgs")
    fake_geom_msg = types.ModuleType("geometry_msgs.msg")
    fake_geom_msg.PoseStamped = object

    monkeypatch.setitem(sys.modules, "rclpy", fake_rclpy)
    monkeypatch.setitem(sys.modules, "rclpy.node", fake_node)
    monkeypatch.setitem(sys.modules, "rclpy.qos", fake_qos)
    monkeypatch.setitem(sys.modules, "geometry_msgs", fake_geom)
    monkeypatch.setitem(sys.modules, "geometry_msgs.msg", fake_geom_msg)
    monkeypatch.setattr(cli_mod.time, "sleep", lambda _s: events.append("sleep"))
    t_seq = iter([100.0, 100.01, 100.02, 100.5])
    monkeypatch.setattr(cli_mod.time, "monotonic", lambda: next(t_seq, 101.0))
    ts_m, _, _, recs_m = cli_mod._capture_live_pika_poses("/pika_pose_l", 0.2, countdown_sec=1)
    assert events.index("sleep") < events.index("subscribe") and len(recs_m) >= 1 and len(ts_m) == len(recs_m)


# ---------------------------------------------------------------------------
# 7. handeye_axxb.py
# ---------------------------------------------------------------------------


def test_handeye_axxb_pair_selection_recovery_and_quality_gates() -> None:
    X_true = R_CANONICAL_FROM_WRIST_OPTICAL

    # 1) End-to-end synthetic absolute trajectories -> select_axxb_rotation_pairs -> solve_axxb_rotation_pairs
    rng = np.random.default_rng(2026)
    n_seq = 25
    R_b_seq = [np.eye(3, dtype=np.float64)]
    for _ in range(n_seq - 1):
        axis = rng.normal(size=3)
        ang = math.radians(float(rng.uniform(12.0, 28.0)))
        R_b_seq.append(R_b_seq[-1] @ sm.axis_angle_to_rotmat(axis, ang))
    R_a_seq = [X_true @ Rb @ X_true.T for Rb in R_b_seq]

    pairs = select_axxb_rotation_pairs(rot_a=R_a_seq, rot_b=R_b_seq, max_pair_gap=4, min_rot_deg=8.0, max_rot_deg=50.0)
    assert len(pairs) >= 12
    res_pairs = solve_axxb_rotation_pairs(pairs)
    assert res_pairs["status"] == "PASS" and res_pairs["observable_2axis"] is True
    assert res_pairs["candidate_error_deg"] < 1e-9
    assert res_pairs["best_signed_axis_perm"] == "+X,+Y,+Z"
    assert res_pairs["margin_to_second_perm_deg"] > 80.0

    # Keyword rot_a / rot_b API equivalence & residual evaluation
    rot_a_rel = [ra for ra, _ in pairs]
    rot_b_rel = [rb_m for _, rb_m in pairs]
    res_kw = solve_axxb_rotation_pairs(rot_a=rot_a_rel, rot_b=rot_b_rel)
    assert res_kw["status"] == "PASS" and res_kw["candidate_error_deg"] < 1e-9
    resids = evaluate_axxb_residuals(pairs, np.asarray(res_kw["measured_R_pika_from_wrist_optical"]))
    assert float(np.max(resids)) < 1e-10

    # Direct Park-Martin linear/SVD solver check
    WA = np.array([sm.rotmat_to_rotvec(ra, canonicalize_pi_axis=False) for ra, _ in pairs])
    WB = np.array([sm.rotmat_to_rotvec(rb_m, canonicalize_pi_axis=False) for _, rb_m in pairs])
    X_hat = solve_park_martin_rotation(WA, WB)
    assert sm.geodesic_angle_deg(X_hat, X_true) < 1e-12

    # 2) 180-deg mixed-sign slerp_rotmat consistency
    R_pi_mixed = np.array([[-0.6, -0.8, 0.0], [-0.8, 0.6, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
    expected_axis = np.array([-1.0, 2.0, 0.0], dtype=np.float64) / math.sqrt(5.0)
    R_half = slerp_rotmat(np.eye(3), R_pi_mixed, 0.5)
    assert np.allclose(R_half, sm.axis_angle_to_rotmat(expected_axis, math.pi / 2.0), atol=1e-12)
    assert np.allclose(R_half @ R_half, R_pi_mixed, atol=1e-12)

    # 3) Noisy inconsistent pairs, 1-axis degeneracy, and chronological drift gates
    noisy_pairs = []
    for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        for deg in (20.0, 35.0):
            RB = sm.axis_angle_to_rotmat(axis, math.radians(deg))
            noise = sm.axis_angle_to_rotmat(rng.normal(size=3), math.radians(13.0))
            noisy_pairs.append((noise @ (X_true @ RB @ X_true.T), RB))
    res_noisy = solve_axxb_rotation_pairs(noisy_pairs)
    assert not res_noisy["fit_quality_ok"] and res_noisy["status"] == "FAIL"

    one_axis = []
    for deg in np.linspace(15.0, 40.0, 80):
        RA = sm.axis_angle_to_rotmat((0.0, 1.0, 1.0), math.radians(float(deg)))
        RB_exact = X_true.T @ RA @ X_true
        jitter = sm.axis_angle_to_rotmat(rng.normal(size=3), math.radians(2.0))
        one_axis.append((RA, jitter @ RB_exact))
    res_1d = solve_axxb_rotation_pairs(one_axis)
    assert not res_1d["observable_2axis"] and res_1d["status"] == "FAIL"

    X_shifted = sm.axis_angle_to_rotmat((0.0, 0.0, 1.0), math.radians(10.0)) @ X_true
    drift_pairs = []
    for X_cur in (X_true, X_shifted):
        for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)):
            for deg in (20.0, 25.0):
                RB = sm.axis_angle_to_rotmat(axis, math.radians(deg))
                drift_pairs.append((X_cur @ RB @ X_cur.T, RB))
    res_drift = solve_axxb_rotation_pairs(drift_pairs)
    assert not res_drift["stability_ok"] and res_drift["status"] != "PASS"


# ---------------------------------------------------------------------------
# 8. P2-6 & P2-8 regressions: URDF FK bit-exactness & Euclidean quat boundary
# ---------------------------------------------------------------------------


def test_p2_6_urdf_fk_base_inv_bit_exact_and_p2_8_euclidean_quat_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # P2-6: bit-exact parity between URDF computation and stored Stage 2.3 constants
    s22_offsets = compute_autolife_translation_offsets(URDF_PATH, default_reference="pad_bbox_center")
    for side in ("left", "right"):
        T_s23 = rb.get_autolife_T_robot_from_e_star(side, reference="pad_bbox_center")
        t_s22 = np.asarray(
            s22_offsets["arms"][side]["references"]["pad_bbox_center"]["t_robot_from_canonical_m"],
            dtype=np.float64,
        )
        assert float(np.linalg.norm(T_s23[:3, 3] - t_s22)) == 0.0

    # P2-8: offline calibration loaders use Euclidean ||q||_2 > 1e-12 boundary
    q_accept = [6e-13, 6e-13, 6e-13, 6e-13]  # ||q||_2 = 1.2e-12 > 1e-12 -> accepted
    q_reject = [1e-12, 0.0, 0.0, 0.0]  # ||q||_2 = 1e-12 <= 1e-12 -> rejected

    # 1) load_ego_extrinsics_se3 (use decimal-point scientific notation so YAML 1.1 parses as float)
    R_acc = sm.quat_xyzw_to_rotmat_euclidean(q_accept)
    T_acc = sm.make_validated_se3(R_acc, [0.01, -0.02, 0.03])
    q_accept_yaml = "[" + ", ".join(f"{v:.16e}" for v in q_accept) + "]"
    yaml_acc = tmp_path / "ego_accept.yaml"
    yaml_acc.write_text(
        "T_tracker_to_camera_h_color_optical:\n"
        f"  quaternion_xyzw: {q_accept_yaml}\n"
        "  matrix_4x4:\n"
        + "".join(f"    - {row.tolist()}\n" for row in T_acc),
        encoding="utf-8",
    )
    T_loaded = load_ego_extrinsics_se3(yaml_acc)
    assert np.allclose(T_loaded, T_acc, atol=1e-15)

    R_rej = sm.quat_xyzw_to_rotmat(q_reject)
    T_rej = sm.make_validated_se3(R_rej, [0.01, -0.02, 0.03])
    q_reject_yaml = "[" + ", ".join(f"{v:.16e}" for v in q_reject) + "]"
    yaml_rej = tmp_path / "ego_reject.yaml"
    yaml_rej.write_text(
        "T_tracker_to_camera_h_color_optical:\n"
        f"  quaternion_xyzw: {q_reject_yaml}\n"
        "  matrix_4x4:\n"
        + "".join(f"    - {row.tolist()}\n" for row in T_rej),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_ego_extrinsics_se3(yaml_rej)

    # 2) load_pivot_capture_json
    cap_acc = tmp_path / "pivot_accept.json"
    cap_acc.write_text(
        json.dumps({"poses": [{"t": 0.0, "position": [0.1, 0.2, 0.3], "quat_xyzw": q_accept}]}),
        encoding="utf-8",
    )
    _, _, rots_acc = load_pivot_capture_json(cap_acc)
    assert np.allclose(rots_acc[0], R_acc, atol=1e-15)

    cap_rej = tmp_path / "pivot_reject.json"
    cap_rej.write_text(
        json.dumps({"poses": [{"t": 0.0, "position": [0.1, 0.2, 0.3], "quat_xyzw": q_reject}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_pivot_capture_json(cap_rej)

    # 3) pivot_cli._capture_live_pika_poses
    from rigid_body import pivot_cli as cli_mod

    for q_val, expect_ok in ((q_accept, True), (q_reject, False)):
        cb_holder: dict[str, Any] = {}
        msg = types.SimpleNamespace(
            header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=0, nanosec=0)),
            pose=types.SimpleNamespace(
                position=types.SimpleNamespace(x=0.1, y=0.2, z=0.3),
                orientation=types.SimpleNamespace(x=q_val[0], y=q_val[1], z=q_val[2], w=q_val[3]),
            ),
        )

        class _MockNode:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                pass

            def create_subscription(self, _t: Any, _topic: str, cb: Any, _qos: Any) -> None:
                cb_holder["cb"] = cb

            def destroy_node(self) -> None:
                pass

        fake_rclpy = types.ModuleType("rclpy")
        fake_rclpy.init = lambda **_k: None
        fake_rclpy.shutdown = lambda: None
        fake_rclpy.spin_once = lambda _n, timeout_sec=0.02: cb_holder["cb"](msg)
        fake_node = types.ModuleType("rclpy.node")
        fake_node.Node = _MockNode
        fake_qos = types.ModuleType("rclpy.qos")
        fake_qos.qos_profile_sensor_data = 10
        fake_geom = types.ModuleType("geometry_msgs")
        fake_geom_msg = types.ModuleType("geometry_msgs.msg")
        fake_geom_msg.PoseStamped = object

        monkeypatch.setitem(sys.modules, "rclpy", fake_rclpy)
        monkeypatch.setitem(sys.modules, "rclpy.node", fake_node)
        monkeypatch.setitem(sys.modules, "rclpy.qos", fake_qos)
        monkeypatch.setitem(sys.modules, "geometry_msgs", fake_geom)
        monkeypatch.setitem(sys.modules, "geometry_msgs.msg", fake_geom_msg)
        monkeypatch.setattr(cli_mod.time, "sleep", lambda _s: None)
        t_seq = iter([200.0, 200.01, 200.5])
        monkeypatch.setattr(cli_mod.time, "monotonic", lambda: next(t_seq, 201.0))

        if expect_ok:
            _, _, rots_live, _ = cli_mod._capture_live_pika_poses("/pika_pose_l", 0.1, countdown_sec=0)
            assert np.allclose(rots_live[0], R_acc, atol=1e-15)
        else:
            with pytest.raises(ValueError):
                cli_mod._capture_live_pika_poses("/pika_pose_l", 0.1, countdown_sec=0)
