"""Stage 4 Gate 2：AutoLife 310 前额相机光学系 ``R_z(+90 deg)``、真机快照零截断 FK 与 ``robot_safety`` 桥接核验。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from relative_pose import (
    DEFAULT_BASE_LINK,
    DEFAULT_CAMERA_LINK,
    DEFAULT_ERGONOMIC_NECK_DEG,
    encode_autolife_state_20d,
    encode_robot_observation_state_20d,
    unpack_state_20d,
    validate_gripper_ref,
)
from rigid_body.autolife_extrinsics import (
    AUTOLIFE_NECK_JOINTS,
    AUTOLIFE_R_LINK_FROM_OPTICAL,
)
from rigid_body.urdf_loader import (
    UrdfKinematics,
    compute_urdf_head_camera_pose as _compute_urdf_head_camera_pose,
    load_urdf_kinematics,
)
from se3_math import (
    geodesic_angle_deg,
    make_validated_se3 as make_se3,
    quat_xyzw_to_rotmat,
    rpy_to_rotmat,
    se3_error,
    so3_orthogonality_metrics,
    validate_se3,
)
from verification.external_isolation import (
    DEFAULT_ROBOT_SAFETY_PATH,
    load_safety_submodule,
    validate_safety_package_path,
)
from verification.paths import LIVE_SNAPSHOT_EEF_JSON, LIVE_SNAPSHOT_JOINTS_JSON, URDF_PATH
from verification.stage_audits.orientation_audit import parse_autolife_joints_status

# 保留模块级绑定，支持对 R_LINK_FROM_OPTICAL 与 compute_urdf_head_camera_pose 的负向变异测试注入
R_LINK_FROM_OPTICAL: np.ndarray = AUTOLIFE_R_LINK_FROM_OPTICAL
compute_urdf_head_camera_pose = _compute_urdf_head_camera_pose


def _describe_cam_pose(T_BC: np.ndarray, T_Blink: np.ndarray) -> dict[str, Any]:
    x_c = T_BC[:3, 0]
    y_c = T_BC[:3, 1]
    z_c = T_BC[:3, 2]
    pitch_down_deg = math.degrees(math.atan2(float(z_c[2]), math.hypot(float(z_c[0]), float(z_c[1]))))
    return {
        "origin_in_base_m": [round(float(v), 6) for v in T_BC[:3, 3]],
        "optical_x_right_in_base": [round(float(v), 6) for v in x_c],
        "optical_y_down_in_base": [round(float(v), 6) for v in y_c],
        "optical_z_forward_in_base": [round(float(v), 6) for v in z_c],
        "optical_axis_pitch_deg": round(pitch_down_deg, 3),
        "dot_x_c_with_base_right": round(float(np.dot(x_c, np.array([0.0, -1.0, 0.0]))), 6),
        "dot_y_c_with_base_down": round(float(np.dot(y_c, np.array([0.0, 0.0, -1.0]))), 6),
        "dot_z_c_with_base_forward": round(float(np.dot(z_c, np.array([1.0, 0.0, 0.0]))), 6),
        "dot_y_c_with_link_neg_x": round(float(np.dot(y_c, -T_Blink[:3, 0])), 6),
        "dot_x_c_with_link_pos_y": round(float(np.dot(x_c, T_Blink[:3, 1])), 6),
        "dot_z_c_with_link_pos_z": round(float(np.dot(z_c, T_Blink[:3, 2])), 6),
    }


def _check_robot_safety_observation_bridge(
    *,
    eef_payload: dict[str, Any],
    joints_payload: dict[str, Any],
    T_B_wl: np.ndarray,
    T_B_wr: np.ndarray,
    T_BC_neck_only_ref: np.ndarray,
    neck_live_deg: tuple[float, ...],
    valid_ref: str,
    kin: UrdfKinematics,
    robot_safety_path: Path,
) -> tuple[bool, dict[str, Any]]:
    """逐字段核对 ``robot_safety.ros2_bridge.combine_feedback_to_observation`` 与原始真机 JSON。"""
    s_path = Path(robot_safety_path).resolve()
    with load_safety_submodule(s_path, "ros2_bridge") as (bridge_mod, resolved_mod_file):
        obs = bridge_mod.combine_feedback_to_observation(eef_payload, joints_payload)
        s_obs_ego = encode_robot_observation_state_20d(obs, mode="umi_ego", reference=valid_ref, kin=kin)
        s_obs_umi = encode_robot_observation_state_20d(obs, mode="umi", reference=valid_ref, kin=kin)

    knot_deg = np.array([0.0, 150.0, 250.0, 360.0], dtype=np.float64)
    knot_gap = np.array([9.00, 5.25, 2.25, 0.00], dtype=np.float64)
    raw_gl_deg = float(joints_payload["left_gripper_state"]["position"][0])
    raw_gr_deg = float(joints_payload["right_gripper_state"]["position"][0])
    exp_gl_01 = float(np.interp(max(0.0, min(360.0, raw_gl_deg)), knot_deg, knot_gap) / 9.0)
    exp_gr_01 = float(np.interp(max(0.0, min(360.0, raw_gr_deg)), knot_deg, knot_gap) / 9.0)

    s_raw_ref_ego = encode_autolife_state_20d(
        T_B_wl, exp_gl_01, T_B_wr, exp_gr_01,
        mode="umi_ego", T_B_C_robot=T_BC_neck_only_ref, reference=valid_ref,
    )
    s_raw_ref_umi = encode_autolife_state_20d(
        T_B_wl, exp_gl_01, T_B_wr, exp_gr_01, mode="umi", reference=valid_ref,
    )

    bridge_mismatches: list[str] = []
    obs_l_pos_err = float(np.linalg.norm(np.asarray(obs.left_pos, dtype=np.float64) - T_B_wl[:3, 3]))
    obs_r_pos_err = float(np.linalg.norm(np.asarray(obs.right_pos, dtype=np.float64) - T_B_wr[:3, 3]))
    obs_l_rot_err = float(geodesic_angle_deg(quat_xyzw_to_rotmat(obs.left_quat_xyzw), T_B_wl[:3, :3]))
    obs_r_rot_err = float(geodesic_angle_deg(quat_xyzw_to_rotmat(obs.right_quat_xyzw), T_B_wr[:3, :3]))
    obs_gl_err = abs(float(obs.left_gripper_01) - exp_gl_01)
    obs_gr_err = abs(float(obs.right_gripper_01) - exp_gr_01)
    if obs.neck_deg is None:
        obs_neck_err = float("inf")
        bridge_mismatches.append("obs.neck_deg is None")
    else:
        obs_neck_err = float(np.max(np.abs(np.asarray(obs.neck_deg, dtype=np.float64) - np.asarray(neck_live_deg))))
        if obs_neck_err >= 1e-6:
            bridge_mismatches.append(f"obs.neck_deg max diff {obs_neck_err:.3e} deg >= 1e-6")
    if max(obs_l_pos_err, obs_r_pos_err) >= 1e-9:
        bridge_mismatches.append(f"obs wrist pos diff {max(obs_l_pos_err, obs_r_pos_err):.3e} m >= 1e-9")
    if max(obs_l_rot_err, obs_r_rot_err) >= 1e-7:
        bridge_mismatches.append(f"obs wrist rot diff {max(obs_l_rot_err, obs_r_rot_err):.3e} deg >= 1e-7")
    if max(obs_gl_err, obs_gr_err) >= 1e-6:
        bridge_mismatches.append(f"obs gripper diff {max(obs_gl_err, obs_gr_err):.3e} >= 1e-6")

    diff_ego = float(np.max(np.abs(s_obs_ego - s_raw_ref_ego)))
    diff_umi = float(np.max(np.abs(s_obs_umi - s_raw_ref_umi)))
    if diff_ego >= 1e-6:
        bridge_mismatches.append(f"umi_ego state vs raw JSON ref diff {diff_ego:.3e} >= 1e-6")
    if diff_umi >= 1e-6:
        bridge_mismatches.append(f"umi state vs raw JSON ref diff {diff_umi:.3e} >= 1e-6")

    s5_ok = (
        bool(np.all(np.isfinite(s_obs_ego)) and np.all(np.isfinite(s_obs_umi)))
        and s_obs_ego.shape == (20,)
        and s_obs_umi.shape == (20,)
        and len(bridge_mismatches) == 0
        and float(s_obs_ego[2]) > 0.3
        and float(s_obs_ego[12]) > 0.3
    )
    return s5_ok, {
        "status": "PASS" if s5_ok else "FAIL",
        "safety_interface_path": str(s_path),
        "resolved_module_file": str(resolved_mod_file),
        "obs_neck_deg": [round(float(v), 6) for v in obs.neck_deg] if obs.neck_deg is not None else None,
        "obs_left_gripper_01": round(float(obs.left_gripper_01), 6),
        "obs_right_gripper_01": round(float(obs.right_gripper_01), 6),
        "expected_left_gripper_01": round(exp_gl_01, 6),
        "expected_right_gripper_01": round(exp_gr_01, 6),
        "obs_neck_max_err_deg": None if not math.isfinite(obs_neck_err) else obs_neck_err,
        "obs_gripper_max_err": max(obs_gl_err, obs_gr_err),
        "umi_ego_max_abs_diff_vs_raw_ref": diff_ego,
        "umi_max_abs_diff_vs_raw_ref": diff_umi,
        "mismatches": bridge_mismatches,
    }


def verify_autolife_head_camera_and_live_snapshot(
    *,
    urdf_path: Path = URDF_PATH,
    reference: str = "pad_bbox_center",
    live_joints_json: Path | None = LIVE_SNAPSHOT_JOINTS_JSON,
    live_eef_json: Path | None = LIVE_SNAPSHOT_EEF_JSON,
    robot_safety_path: Path | None = DEFAULT_ROBOT_SAFETY_PATH,
) -> dict[str, Any]:
    """门禁 2：验证 AutoLife 310 前额相机光学系 ``R_LINK_FROM_OPTICAL=R_z(+90 deg)``、零截断 FK 与真机快照。"""
    up = Path(urdf_path).resolve()
    if not up.is_file():
        raise FileNotFoundError(f"AutoLife URDF not found: {up}")
    if robot_safety_path is not None:
        validate_safety_package_path(robot_safety_path, "ros2_bridge")
    valid_ref = validate_gripper_ref(reference)
    kin = load_urdf_kinematics(up)

    R_opt = R_LINK_FROM_OPTICAL
    orth = so3_orthogonality_metrics(R_opt)
    R_z90_ref = rpy_to_rotmat(0.0, 0.0, math.radians(90.0))
    r_z90_diff = float(geodesic_angle_deg(R_opt, R_z90_ref))

    T_link_opt_ref = make_se3(R_z90_ref, (0.0, 0.0, 0.0))
    T_Blink_0 = kin.fk(DEFAULT_CAMERA_LINK, {}, base_link=DEFAULT_BASE_LINK)
    T_BC_0_ref = validate_se3(T_Blink_0 @ T_link_opt_ref)
    T_BC_0 = compute_urdf_head_camera_pose(up, (0.0, 0.0, 0.0), kin=kin)
    q0_fk_err = se3_error(T_BC_0, T_BC_0_ref)
    q0_info = _describe_cam_pose(T_BC_0, T_Blink_0)
    q0_ok = (
        orth["orthogonality_fro_err"] < 1e-14
        and orth["det_err"] < 1e-14
        and r_z90_diff < 1e-12
        and q0_fk_err["pos_err_m"] < 1e-14
        and q0_fk_err["rot_err_deg"] < 1e-12
        and q0_info["dot_x_c_with_base_right"] > 0.9999
        and q0_info["dot_y_c_with_base_down"] > 0.92
        and q0_info["dot_z_c_with_base_forward"] > 0.92
        and q0_info["dot_y_c_with_link_neg_x"] > 0.999999
        and q0_info["dot_x_c_with_link_pos_y"] > 0.999999
        and q0_info["dot_z_c_with_link_pos_z"] > 0.999999
        and abs(q0_info["optical_axis_pitch_deg"] - (-22.0)) < 0.2
    )

    q_ergo_map = {j: v for j, v in zip(AUTOLIFE_NECK_JOINTS, DEFAULT_ERGONOMIC_NECK_DEG)}
    T_Blink_ergo = kin.fk(DEFAULT_CAMERA_LINK, q_ergo_map, base_link=DEFAULT_BASE_LINK)
    T_BC_ergo_ref = validate_se3(T_Blink_ergo @ T_link_opt_ref)
    T_BC_ergo = compute_urdf_head_camera_pose(up, DEFAULT_ERGONOMIC_NECK_DEG, kin=kin)
    ergo_fk_err = se3_error(T_BC_ergo, T_BC_ergo_ref)
    ergo_info = _describe_cam_pose(T_BC_ergo, T_Blink_ergo)
    ergo_ok = (
        ergo_fk_err["pos_err_m"] < 1e-14
        and ergo_fk_err["rot_err_deg"] < 1e-12
        and ergo_info["dot_x_c_with_base_right"] > 0.9999
        and abs(ergo_info["optical_axis_pitch_deg"] - (-47.0)) < 0.2
    )

    live_info: dict[str, Any] = {"status": "SKIPPED"}
    live_ok = True
    if live_joints_json is not None or live_eef_json is not None:
        if live_joints_json is None or live_eef_json is None:
            raise ValueError("Both live_joints_json and live_eef_json must be provided together.")
        jp = Path(live_joints_json).resolve()
        ep = Path(live_eef_json).resolve()
        if not jp.is_file():
            raise FileNotFoundError(f"Live AutoLife joints snapshot not found: {jp}")
        if not ep.is_file():
            raise FileNotFoundError(f"Live AutoLife EEF snapshot not found: {ep}")

        joints_payload = json.loads(jp.read_text(encoding="utf-8"))
        eef_payload = json.loads(ep.read_text(encoding="utf-8"))
        q_live = parse_autolife_joints_status(joints_payload)
        neck_live_deg = tuple(float(v) for v in joints_payload["neck_joint_state"]["position"])
        if len(neck_live_deg) != 3:
            raise ValueError(f"Expected 3 neck joints in {jp}, got {len(neck_live_deg)}.")
        neck_pitch_exceeds_urdf_limit = bool(neck_live_deg[1] < -45.0)

        T_B_head_fk = kin.fk("Link_Neck_Yaw_to_Head", q_live, base_link=DEFAULT_BASE_LINK)
        head_pose = eef_payload["head_pose"]
        T_B_head_live = make_se3(quat_xyzw_to_rotmat(head_pose["rotation"]), head_pose["position"])
        head_fk_err = se3_error(T_B_head_fk, T_B_head_live)

        T_head_to_cam_fixed = kin.fk(DEFAULT_CAMERA_LINK, {}, base_link="Link_Neck_Yaw_to_Head")
        T_BC_from_live_head = validate_se3(T_B_head_live @ T_head_to_cam_fixed @ T_link_opt_ref)
        q_neck_live_map = {j: v for j, v in zip(AUTOLIFE_NECK_JOINTS, neck_live_deg)}
        T_BC_neck_only_ref = validate_se3(
            kin.fk(DEFAULT_CAMERA_LINK, q_neck_live_map, base_link=DEFAULT_BASE_LINK) @ T_link_opt_ref
        )

        T_Blink_live = kin.fk(DEFAULT_CAMERA_LINK, q_live, base_link=DEFAULT_BASE_LINK)
        T_BC_live_full = compute_urdf_head_camera_pose(up, neck_live_deg, extra_joints_deg=q_live, kin=kin)
        T_BC_live_neck_only = compute_urdf_head_camera_pose(up, neck_live_deg, kin=kin)
        live_cam_vs_head_pose_err = se3_error(T_BC_live_full, T_BC_from_live_head)
        live_cam_neck_only_vs_fk_err = se3_error(T_BC_live_neck_only, T_BC_neck_only_ref)
        neck_only_vs_full_err = se3_error(T_BC_live_neck_only, T_BC_live_full)
        T_BC_clamped_45 = compute_urdf_head_camera_pose(up, (neck_live_deg[0], -45.0, neck_live_deg[2]), kin=kin)
        clamp_diff_deg = float(geodesic_angle_deg(T_BC_live_neck_only[:3, :3], T_BC_clamped_45[:3, :3]))

        T_B_wl = make_se3(
            quat_xyzw_to_rotmat(eef_payload["left_eef_pose"]["rotation"]),
            eef_payload["left_eef_pose"]["position"],
        )
        T_B_wr = make_se3(
            quat_xyzw_to_rotmat(eef_payload["right_eef_pose"]["rotation"]),
            eef_payload["right_eef_pose"]["position"],
        )
        state_live_ego = encode_autolife_state_20d(
            T_B_wl, 0.5, T_B_wr, 0.5, mode="umi_ego", T_B_C_robot=T_BC_live_full, reference=valid_ref,
        )
        un_live = unpack_state_20d(state_live_ego)
        p_c_l = un_live["left"][0][:3, 3]
        p_c_r = un_live["right"][0][:3, 3]

        s5_obs_check: dict[str, Any] = {"status": "SKIPPED"}
        s5_ok = True
        if robot_safety_path is not None:
            s5_ok, s5_obs_check = _check_robot_safety_observation_bridge(
                eef_payload=eef_payload,
                joints_payload=joints_payload,
                T_B_wl=T_B_wl,
                T_B_wr=T_B_wr,
                T_BC_neck_only_ref=T_BC_neck_only_ref,
                neck_live_deg=neck_live_deg,
                valid_ref=valid_ref,
                kin=kin,
                robot_safety_path=robot_safety_path,
            )

        live_ok = (
            head_fk_err["pos_err_m"] < 1e-12
            and head_fk_err["rot_err_deg"] < 1e-10
            and live_cam_vs_head_pose_err["pos_err_m"] < 1e-12
            and live_cam_vs_head_pose_err["rot_err_deg"] < 1e-10
            and live_cam_neck_only_vs_fk_err["pos_err_m"] < 1e-14
            and live_cam_neck_only_vs_fk_err["rot_err_deg"] < 1e-12
            and float(p_c_l[2]) > 0.3
            and float(p_c_r[2]) > 0.3
            and float(p_c_l[0]) < 0.0
            and float(p_c_r[0]) > 0.0
            and s5_ok
        )
        live_info = {
            "status": "PASS" if live_ok else "FAIL",
            "live_joints_json": str(jp),
            "live_eef_json": str(ep),
            "neck_deg": [round(v, 6) for v in neck_live_deg],
            "neck_pitch_exceeds_urdf_minus45_limit": neck_pitch_exceeds_urdf_limit,
            "unclamped_vs_minus45_clamped_rot_diff_deg": round(clamp_diff_deg, 6),
            "head_link_fk_vs_live_eef_pos_err_m": head_fk_err["pos_err_m"],
            "head_link_fk_vs_live_eef_rot_err_deg": head_fk_err["rot_err_deg"],
            "live_cam_vs_head_pose_pos_err_m": live_cam_vs_head_pose_err["pos_err_m"],
            "live_cam_vs_head_pose_rot_err_deg": live_cam_vs_head_pose_err["rot_err_deg"],
            "live_cam_neck_only_vs_fk_pos_err_m": live_cam_neck_only_vs_fk_err["pos_err_m"],
            "live_cam_neck_only_vs_fk_rot_err_deg": live_cam_neck_only_vs_fk_err["rot_err_deg"],
            "neck_only_vs_full_leg_waist_pos_diff_mm": round(neck_only_vs_full_err["pos_err_mm"], 6),
            "neck_only_vs_full_leg_waist_rot_diff_deg": round(neck_only_vs_full_err["rot_err_deg"], 6),
            "camera_pose_in_base": _describe_cam_pose(T_BC_live_full, T_Blink_live),
            "live_left_E_star_in_C_robot_m": [round(float(v), 6) for v in p_c_l],
            "live_right_E_star_in_C_robot_m": [round(float(v), 6) for v in p_c_r],
            "both_hands_positive_z_c": bool(p_c_l[2] > 0.0 and p_c_r[2] > 0.0),
            "left_hand_left_of_optical_axis": bool(p_c_l[0] < 0.0),
            "right_hand_right_of_optical_axis": bool(p_c_r[0] > 0.0),
            "stage5_robot_observation_compat": s5_obs_check,
        }

    gate_ok = q0_ok and ergo_ok and live_ok
    return {
        "status": "PASS" if gate_ok else "FAIL",
        "urdf_path": str(up),
        "camera_link": DEFAULT_CAMERA_LINK,
        "R_link_from_optical_matrix": R_opt.tolist(),
        "R_link_from_optical_orth_err": orth["orthogonality_fro_err"],
        "R_link_from_optical_det_err": orth["det_err"],
        "R_link_from_optical_vs_Rz_plus90_deg": r_z90_diff,
        "q_zero": {"status": "PASS" if q0_ok else "FAIL", **q0_info},
        "ergonomic_tabletop_neck_minus25deg": {
            "status": "PASS" if ergo_ok else "FAIL",
            "neck_deg": list(DEFAULT_ERGONOMIC_NECK_DEG),
            **ergo_info,
        },
        "live_snapshot": live_info,
    }


__all__ = [
    "R_LINK_FROM_OPTICAL",
    "compute_urdf_head_camera_pose",
    "verify_autolife_head_camera_and_live_snapshot",
]
