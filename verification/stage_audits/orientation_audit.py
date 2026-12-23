"""Stage 2.1 AutoLife URDF 与真机 EEF 末端朝向统一核心门禁。

底层旋转原语与规范朝向系完全复用 ``se3_math``、``relative_pose.canonical_frame``、
``rigid_body.urdf_loader`` 与 ``rigid_body.stl_mesh``，精确保留 Stage 2.1 数值契约：
- ``quat_xyzw_to_rotmat`` 采用欧氏范数严格下限（``se3_math.quat_xyzw_to_rotmat_euclidean``）；
- ``rotmat_to_quat_xyzw(R)`` 先严格校验 SO(3) 再转换（``se3_math.strict_rotmat_to_quat_xyzw``）；
- ``_rotmat_to_rotvec(R)`` 保留 180° 分支非规范化列选轴约定（``canonicalize_pi_axis=False``）。
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from relative_pose.canonical_frame import (
    R_AUTOLIFE_FROM_CANONICAL,
    R_PIKA_FROM_CANONICAL,
    THREE_LOCATOR_BAKED_RPY_DEG,
    THREE_LOCATOR_BAKED_TRANS_M,
    apply_canonical_delta_rotation,
    autolife_rot_to_canonical,
    canonical_rot_to_autolife,
    canonical_rot_to_pika,
    get_autolife_canonical_rotation,
    get_pika_canonical_rotation,
    pika_rot_to_canonical,
)
from relative_pose.contract_20d import ArmSide, validate_side
from rigid_body.stl_mesh import read_binary_stl_vertices
from rigid_body.urdf_loader import (
    UrdfJointSpec,
    UrdfKinematics,
    compute_urdf_fk,
    load_urdf_kinematics,
)
from se3_math import (
    axis_angle_to_rotmat,
    geodesic_angle_deg,
    geodesic_angle_deg_unchecked,
    quat_xyzw_to_rotmat_euclidean as quat_xyzw_to_rotmat,
    rotmat_to_rotvec,
    rotmat_to_rpy_deg,
    rpy_to_rotmat,
    strict_rotmat_to_quat_xyzw,
    validate_rotation_matrix,
)

# AutoLife S2 ROS 2 关节反馈字段到 URDF 关节名的精确映射
AUTOLIFE_JOINT_GROUPS: dict[str, tuple[str, ...]] = {
    "leg_waist_joint_state": (
        "Joint_Ankle",
        "Joint_Knee",
        "Joint_Waist_Pitch",
        "Joint_Waist_Yaw",
    ),
    "left_arm_joint_state": (
        "Joint_Left_Shoulder_Inner",
        "Joint_Left_Shoulder_Outer",
        "Joint_Left_UpperArm",
        "Joint_Left_Elbow",
        "Joint_Left_Forearm",
        "Joint_Left_Wrist_Upper",
        "Joint_Left_Wrist_Lower",
    ),
    "right_arm_joint_state": (
        "Joint_Right_Shoulder_Inner",
        "Joint_Right_Shoulder_Outer",
        "Joint_Right_UpperArm",
        "Joint_Right_Elbow",
        "Joint_Right_Forearm",
        "Joint_Right_Wrist_Upper",
        "Joint_Right_Wrist_Lower",
    ),
    "neck_joint_state": (
        "Joint_Neck_Roll",
        "Joint_Neck_Pitch",
        "Joint_Neck_Yaw",
    ),
}


def rotmat_to_quat_xyzw(R: np.ndarray) -> np.ndarray:
    """Stage 2 严格版：保留参数名 ``R``，先校验 SO(3) 再转换为单位四元数 ``[qx, qy, qz, qw]``。"""
    return strict_rotmat_to_quat_xyzw(R)


def _rotmat_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Stage 2 版 SO(3) 对数映射（180° 分支保持非规范化列选轴约定）。"""
    return rotmat_to_rotvec(R, canonicalize_pi_axis=False)


def verify_autolife_urdf_orientation(urdf_path: Path) -> dict[str, Any]:
    """基于 AutoLife S2 URDF 与双指/腕相机 STL 网格，全面验证 ``R_{robot <- E*} = Rx(+90°)``。"""
    urdf_path = Path(urdf_path).resolve()
    kin = load_urdf_kinematics(urdf_path)
    mesh_dir = (urdf_path.parent / "../meshes/robot_v2_2").resolve()
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}

    results: dict[str, Any] = {
        "urdf_path": str(urdf_path),
        "R_robot_from_canonical": R_AUTOLIFE_FROM_CANONICAL.tolist(),
        "hardware_live_verification_status": "MODEL_ONLY",
        "arms": {},
    }

    for side in ("left", "right"):
        Side = side.capitalize()
        wrist_link = f"Link_{Side}_Wrist_Lower_to_Gripper"
        lf_link = f"Link_{Side}_Gripper_Left_Finger"
        rf_link = f"Link_{Side}_Gripper_Right_Finger"
        cam_link = f"Link_Camera_Gripper_{Side}"

        T_B_w_zero = kin.fk(wrist_link, base_link="Link_Zero_Point")
        T_B_w_reach = kin.fk(wrist_link, q_reach, base_link="Link_Zero_Point")
        R_B_E_zero = autolife_rot_to_canonical(T_B_w_zero[:3, :3], side=side)
        R_B_E_reach = autolife_rot_to_canonical(T_B_w_reach[:3, :3], side=side)

        def _mesh_center_in_wrist(link_name: str) -> np.ndarray:
            T_rel = kin.fk(link_name, base_link=wrist_link)
            pts = read_binary_stl_vertices(mesh_dir / f"{link_name}.STL")
            pts_w = (T_rel[:3, :3] @ pts.T).T + T_rel[:3, 3]
            return 0.5 * (pts_w.min(axis=0) + pts_w.max(axis=0))

        c_left = _mesh_center_in_wrist(lf_link)
        c_right = _mesh_center_in_wrist(rf_link)
        c_cam = _mesh_center_in_wrist(cam_link)
        c_mid = 0.5 * (c_left + c_right)

        p_out_mid = 0.5 * (
            kin.fk(f"Link_{Side}_Gripper", base_link=wrist_link)[:3, 3]
            + kin.fk(f"Link_{Side}_Gripper_Right_Outer_Knuckle", base_link=wrist_link)[:3, 3]
        )
        p_in_mid = 0.5 * (
            kin.fk(f"Link_{Side}_Gripper_Left_Inner_Knuckle", base_link=wrist_link)[:3, 3]
            + kin.fk(f"Link_{Side}_Gripper_Right_Inner_Knuckle", base_link=wrist_link)[:3, 3]
        )
        y_geom = c_left - c_right
        y_geom /= np.linalg.norm(y_geom)
        x_raw = p_in_mid - p_out_mid
        if float(np.dot(x_raw, c_mid - p_out_mid)) < 0.0:
            x_raw = -x_raw
        x_geom = x_raw - np.dot(x_raw, y_geom) * y_geom
        x_geom /= np.linalg.norm(x_geom)
        z_geom = np.cross(x_geom, y_geom)
        z_geom /= np.linalg.norm(z_geom)
        R_geom = np.column_stack([x_geom, y_geom, z_geom])

        cam_rel_E = R_AUTOLIFE_FROM_CANONICAL.T @ (c_cam - c_mid)

        results["arms"][side] = {
            "wrist_link": wrist_link,
            "q_zero_wrist_axes_in_base": T_B_w_zero[:3, :3].tolist(),
            "q_zero_canonical_axes_in_base": R_B_E_zero.tolist(),
            "q_reach_wrist_axes_in_base": T_B_w_reach[:3, :3].tolist(),
            "q_reach_canonical_axes_in_base": R_B_E_reach.tolist(),
            "q_reach_canonical_vs_base_I_deg": geodesic_angle_deg(R_B_E_reach, np.eye(3)),
            "finger_left_minus_right_in_wrist_m": (c_left - c_right).tolist(),
            "finger_left_minus_right_in_canonical_m": (R_AUTOLIFE_FROM_CANONICAL.T @ (c_left - c_right)).tolist(),
            "R_wrist_from_finger_geometry": R_geom.tolist(),
            "geom_derived_vs_Rx90_deg": geodesic_angle_deg(R_geom, R_AUTOLIFE_FROM_CANONICAL),
            "wrist_camera_offset_from_finger_mid_in_canonical_m": cam_rel_E.tolist(),
        }

    return results


def parse_autolife_joints_status(
    joints_payload: dict[str, Any],
    *,
    required_groups: tuple[str, ...] = (
        "leg_waist_joint_state",
        "left_arm_joint_state",
        "right_arm_joint_state",
    ),
) -> dict[str, float]:
    """将 ``/topic_arm_whole_body_and_gripper_current_joints_status_0_310`` JSON 转为 URDF 关节角字典（度）。"""
    if not isinstance(joints_payload, dict):
        raise ValueError(f"Expected JSON object for joints status payload, got {type(joints_payload).__name__}.")
    q_deg: dict[str, float] = {}
    for field, names in AUTOLIFE_JOINT_GROUPS.items():
        grp = joints_payload.get(field)
        if grp is None:
            if field in required_groups:
                raise ValueError(f"Missing required joint group {field!r} in joints status payload.")
            continue
        if not isinstance(grp, dict) or "position" not in grp:
            raise ValueError(f"Malformed joint group {field!r}: expected dict with 'position'.")
        vals = grp["position"]
        if not isinstance(vals, (list, tuple)):
            raise ValueError(f"Field {field!r}.position must be a numeric array, got {type(vals).__name__}.")
        if len(vals) != len(names):
            raise ValueError(f"Field {field!r} expected {len(names)} joint values, got {len(vals)}.")
        for nm, v in zip(names, vals):
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise ValueError(f"Non-numeric joint value for {nm!r}: {v!r}.")
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Non-finite joint value for {nm!r}: {v}.")
            q_deg[nm] = fv
    return q_deg


def autolife_sync_skew_sec(eef: dict[str, Any], joints: dict[str, Any]) -> float | None:
    """310 在两条消息中写入同一时基的秒数；无采样时间时不得用接收时刻替代。"""
    a, b = eef.get("timestamp"), joints.get("timestamp")
    if a is None or b is None:
        return None
    for t in (a, b):
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or t <= 0:
            raise ValueError("Invalid AutoLife source timestamp (seconds).")
    return abs(a - b)


def verify_autolife_eef_feedback(
    eef_payload: dict[str, Any],
    *,
    urdf_path: Path | None = None,
    joints_payload: dict[str, Any] | None = None,
    fk_rot_tol_deg: float = 2.0,
    fk_pos_tol_mm: float = 1.0,
    flat_reach_tol_deg: float = 10.0,
    max_sync_skew_sec: float = 0.005,
) -> dict[str, Any]:
    """检查手腕 FK、模型夹爪轴与平伸条件（``PASS`` 仅表示数值条件满足，实物轴向须独立核验）。"""
    if not isinstance(eef_payload, dict):
        raise ValueError(f"Expected JSON object for EEF payload, got {type(eef_payload).__name__}.")
    if (joints_payload is not None) and (urdf_path is None):
        raise ValueError("urdf_path must be provided when joints_payload is supplied for FK verification.")
    for tol in (fk_rot_tol_deg, fk_pos_tol_mm, flat_reach_tol_deg, max_sync_skew_sec):
        if not math.isfinite(tol) or tol < 0:
            raise ValueError("Tolerances must be finite and non-negative.")
    kin = load_urdf_kinematics(urdf_path) if (urdf_path is not None and joints_payload is not None) else None
    q_deg = parse_autolife_joints_status(joints_payload) if (kin is not None and joints_payload is not None) else None
    geom = verify_autolife_urdf_orientation(urdf_path)["arms"] if kin is not None else {}
    skew = autolife_sync_skew_sec(eef_payload, joints_payload) if joints_payload is not None else None
    sync_status = "UNVERIFIED" if skew is None else ("PASS" if skew <= max_sync_skew_sec else "FAIL")

    arms_out: dict[str, Any] = {}
    for side in ("left", "right"):
        key = f"{side}_eef_pose"
        side_data = eef_payload.get(key)
        if not isinstance(side_data, dict):
            raise ValueError(f"Missing or malformed {key!r} in EEF payload.")
        raw_pos = side_data.get("position")
        raw_rot = side_data.get("rotation")
        if not isinstance(raw_pos, (list, tuple)) or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_pos
        ):
            raise ValueError(f"Invalid position array in {key!r}: {raw_pos!r}.")
        if not isinstance(raw_rot, (list, tuple)) or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) for v in raw_rot
        ):
            raise ValueError(f"Invalid rotation array in {key!r}: {raw_rot!r}.")
        pos = np.asarray(raw_pos, dtype=np.float64)
        if pos.shape != (3,) or not np.all(np.isfinite(pos)):
            raise ValueError(f"Invalid position in {key!r}: {raw_pos!r}.")
        R_br = quat_xyzw_to_rotmat(raw_rot)
        R_be = R_br @ validate_rotation_matrix(R_AUTOLIFE_FROM_CANONICAL)
        flat_err_deg = geodesic_angle_deg_unchecked(R_be, np.eye(3))
        flat_ok = flat_err_deg <= flat_reach_tol_deg
        entry: dict[str, Any] = {
            "position_m": pos.tolist(),
            "quat_xyzw": [float(v) for v in raw_rot],
            "R_base_robot": R_br.tolist(),
            "R_base_canonical": R_be.tolist(),
            "canonical_rpy_deg": [round(v, 3) for v in rotmat_to_rpy_deg(R_be)],
            "flat_reach_vs_I_deg": round(flat_err_deg, 4),
            "flat_reach_ok": flat_ok,
            "flat_reach_status": "FLAT_POSE" if flat_ok else "NON_FLAT_POSE",
            "fk_status": "UNVERIFIED",
            "geometry_status": "UNVERIFIED",
        }
        if kin is not None and q_deg is not None:
            wrist_link = f"Link_{side.capitalize()}_Wrist_Lower_to_Gripper"
            T_fk = kin.fk(wrist_link, q_deg, base_link="Link_Zero_Point")
            fk_rot_err = geodesic_angle_deg_unchecked(R_br, T_fk[:3, :3])
            fk_pos_err_mm = float(np.linalg.norm(pos - T_fk[:3, 3]) * 1000.0)
            entry["urdf_fk_rot_err_deg"] = fk_rot_err
            entry["urdf_fk_pos_err_mm"] = fk_pos_err_mm
            entry["urdf_fk_rot_ok"] = fk_rot_err <= fk_rot_tol_deg
            entry["urdf_fk_pos_ok"] = fk_pos_err_mm <= fk_pos_tol_mm
            entry["fk_status"] = "PASS" if entry["urdf_fk_rot_ok"] and entry["urdf_fk_pos_ok"] else "FAIL"
            R_geom = np.asarray(geom[side]["R_wrist_from_finger_geometry"])
            geom_err = geodesic_angle_deg(R_be, R_br @ R_geom)
            entry["geometry_err_deg"] = geom_err
            entry["geometry_status"] = "PASS" if geom_err <= fk_rot_tol_deg else "FAIL"
        arms_out[side] = entry

    if kin is None:
        overall_status = "ORIENTATION_ONLY_UNVERIFIED_VS_FK"
    elif sync_status == "FAIL" or any(
        a["fk_status"] == "FAIL" or a["geometry_status"] == "FAIL" for a in arms_out.values()
    ):
        overall_status = "FAIL"
    elif sync_status != "PASS":
        overall_status = "PENDING_TIMESTAMPS"
    elif not all(a["flat_reach_ok"] for a in arms_out.values()):
        overall_status = "PENDING_FLAT_POSE"
    else:
        overall_status = "PASS"

    return {
        "overall_status": overall_status,
        "status_scope": "NUMERICAL_FLAT_POSE_CHECK",
        "physical_axes_status": "UNVERIFIED",
        "sync_status": sync_status,
        "source_skew_ms": None if skew is None else skew * 1000,
        "max_sync_skew_ms": max_sync_skew_sec * 1000,
        "fk_rot_tol_deg": fk_rot_tol_deg,
        "fk_pos_tol_mm": fk_pos_tol_mm,
        "flat_reach_tol_deg": flat_reach_tol_deg,
        "arms": arms_out,
    }


__all__ = [
    "AUTOLIFE_JOINT_GROUPS",
    "ArmSide",
    "R_AUTOLIFE_FROM_CANONICAL",
    "R_PIKA_FROM_CANONICAL",
    "THREE_LOCATOR_BAKED_RPY_DEG",
    "THREE_LOCATOR_BAKED_TRANS_M",
    "UrdfJointSpec",
    "UrdfKinematics",
    "_rotmat_to_rotvec",
    "apply_canonical_delta_rotation",
    "autolife_rot_to_canonical",
    "autolife_sync_skew_sec",
    "axis_angle_to_rotmat",
    "canonical_rot_to_autolife",
    "canonical_rot_to_pika",
    "compute_urdf_fk",
    "geodesic_angle_deg",
    "get_autolife_canonical_rotation",
    "get_pika_canonical_rotation",
    "load_urdf_kinematics",
    "parse_autolife_joints_status",
    "pika_rot_to_canonical",
    "quat_xyzw_to_rotmat",
    "read_binary_stl_vertices",
    "rotmat_to_quat_xyzw",
    "rotmat_to_rotvec",
    "rotmat_to_rpy_deg",
    "rpy_to_rotmat",
    "validate_rotation_matrix",
    "validate_side",
    "verify_autolife_eef_feedback",
    "verify_autolife_urdf_orientation",
]
