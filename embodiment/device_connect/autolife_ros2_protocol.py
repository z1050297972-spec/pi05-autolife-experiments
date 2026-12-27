"""AutoLife 310 原厂 ROS 2 话题命名、双格式 EEF/关节反馈解析与下发指令协议校验（纯 NumPy，零业务耦合）。"""

from __future__ import annotations

import os
import re
from typing import Any, Mapping

import numpy as np

from embodiment_specs import AUTOLIFE_GRIPPER_COMMAND_DEG, DEFAULT_NODE_ID, VALID_ARM_SIDES, autolife_gripper_command_window
from se3_math import as_finite_float, as_finite_vec, bound_scalar, normalize_quat_xyzw

REQUIRED_EEF_COMMAND_KEYS: tuple[str, ...] = (
    "pos_left_in_robot",
    "quat_left_in_robot",
    "pos_right_in_robot",
    "quat_right_in_robot",
)
ALLOWED_GRIPPER_COMMAND_KEYS: tuple[str, ...] = (
    "left_gripper_target_joints_position",
    "right_gripper_target_joints_position",
)
FACTORY_GRIPPER_MIN_MOTOR_DEG: float = 0.0
FACTORY_GRIPPER_MAX_MOTOR_DEG: float = AUTOLIFE_GRIPPER_COMMAND_DEG[1]

_NODE_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")


def resolve_node_id(node_id: str | None = None, *, env: Mapping[str, str] | None = None) -> str:
    """按显式参数 > ``AUTOLIFE_NODE_ID`` > ``ROS_DOMAIN_ID_ROBOT_ID`` > ``DEFAULT_NODE_ID`` 解析合法节点后缀。"""
    if node_id is not None:
        if not isinstance(node_id, str) or not _NODE_ID_RE.match(node_id.strip()):
            raise ValueError(f"Invalid node_id {node_id!r}: must match ^[A-Za-z0-9_]+$.")
        return node_id.strip()
    environ = os.environ if env is None else env
    if explicit := environ.get("AUTOLIFE_NODE_ID", "").strip():
        if not _NODE_ID_RE.match(explicit):
            raise ValueError(f"Invalid AUTOLIFE_NODE_ID {explicit!r}.")
        return explicit
    if robot_id := environ.get("ROBOT_ID", "").strip():
        cand = f"{environ.get('ROS_DOMAIN_ID', '0').strip() or '0'}_{robot_id}"
        if not _NODE_ID_RE.match(cand):
            raise ValueError(f"Invalid ROS_DOMAIN_ID/ROBOT_ID: {cand!r}.")
        return cand
    return DEFAULT_NODE_ID


def build_topic_names(node_id: str = DEFAULT_NODE_ID) -> dict[str, str]:
    """根据节点后缀构造 AutoLife 310 原厂 4 个 ROS 2 核心话题名。"""
    nid = resolve_node_id(node_id)
    return {
        "eef_current": f"/topic_arm_current_robot_eef_pose_{nid}",
        "joints_status": f"/topic_arm_whole_body_and_gripper_current_joints_status_{nid}",
        "eef_move": f"/topic_arm_move_eef_pose_in_robot_frame_{nid}",
        "gripper_target": f"/topic_arm_gripper_target_joints_position_{nid}",
    }


def teleop_monitor_topics(node_id: str) -> tuple[str, tuple[str, ...]]:
    nid = resolve_node_id(node_id)
    topics = build_topic_names(nid)
    return f"/robot_state_topic_{nid}", (
        topics["eef_move"], topics["gripper_target"], f"/control_topic_{nid}",
        f"/topic_arm_move_eef_pose_in_vr_frame_{nid}", f"/topic_arm_move_up_down_z_{nid}",
        f"/topic_arm_move_joints_trajectory_{nid}", f"/topic_arm_move_whole_body_joints_by_planning_{nid}",
        f"/topic_arm_whole_body_target_joints_position_{nid}", f"/topic_arm_whole_body_target_joints_velocity_{nid}",
        f"/topic_arm_gripper_target_joints_torque_{nid}", f"/control_reset_{nid}",
    )


def _parse_optional_positive_ts(payload: Mapping[str, Any], name: str) -> float | None:
    raw = payload.get("timestamp")
    if raw is None:
        return None
    ts = as_finite_float(raw, name)
    if ts <= 0.0:
        raise ValueError(f"{name} must be > 0, got {ts}.")
    return ts


def parse_eef_pose_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """解析嵌套 ``<side>_eef_pose`` 或扁平 ``pos_<side>_in_robot``/``quat_<side>_in_robot`` 末端位姿反馈。"""
    if not isinstance(payload, Mapping):
        raise ValueError(f"EEF payload must be JSON object, got {type(payload).__name__}.")
    out: dict[str, Any] = {}
    for side in VALID_ARM_SIDES:
        nested = payload.get(f"{side}_eef_pose")
        if nested is not None:
            if not isinstance(nested, Mapping) or "position" not in nested or "rotation" not in nested:
                raise ValueError(f"{side}_eef_pose missing 'position' or 'rotation'.")
            p = as_finite_vec(nested["position"], 3, f"{side}.pos")
            q = normalize_quat_xyzw(nested["rotation"], name=f"{side}.rot")
        elif f"pos_{side}_in_robot" in payload and f"quat_{side}_in_robot" in payload:
            p = as_finite_vec(payload[f"pos_{side}_in_robot"], 3, f"pos_{side}")
            q = normalize_quat_xyzw(payload[f"quat_{side}_in_robot"], name=f"quat_{side}")
        else:
            raise ValueError(f"EEF payload missing {side!r} arm pose.")
        out[f"{side}_pos"], out[f"{side}_quat_xyzw"] = p, q

    head_nested = payload.get("head_pose")
    if isinstance(head_nested, Mapping) and "position" in head_nested and "rotation" in head_nested:
        out["head_pos"] = as_finite_vec(head_nested["position"], 3, "head.pos")
        out["head_quat_xyzw"] = normalize_quat_xyzw(head_nested["rotation"], name="head.rot")
    else:
        out["head_pos"], out["head_quat_xyzw"] = None, None
    out["source_eef_ts_s"] = _parse_optional_positive_ts(payload, "eef.timestamp")
    return out


def _validate_motor_deg_bounds(min_motor_deg: float, max_motor_deg: float) -> tuple[float, float]:
    lo = as_finite_float(min_motor_deg, "min_motor_deg")
    hi = as_finite_float(max_motor_deg, "max_motor_deg")
    if lo > hi:
        raise ValueError(f"Invalid motor_deg bounds: min_motor_deg ({lo}) > max_motor_deg ({hi}).")
    return lo, hi


def validate_motor_window(
    min_motor_deg: float, max_motor_deg: float, overshoot_tol_deg: float
) -> tuple[float, float, float]:
    lo, hi = _validate_motor_deg_bounds(min_motor_deg, max_motor_deg)
    tol = bound_scalar(overshoot_tol_deg, 0.0, 30.0, name="encoder_overshoot_tol_deg")
    return lo, hi, tol


def parse_joints_status_raw_payload(
    payload: Mapping[str, Any],
    *,
    min_motor_deg: float = FACTORY_GRIPPER_MIN_MOTOR_DEG,
    max_motor_deg: float = FACTORY_GRIPPER_MAX_MOTOR_DEG,
    encoder_overshoot_tol_deg: float = 5.0,
) -> dict[str, Any]:
    """解析 ``joints_status`` 原始关节度数载荷，严格拦截 ``communication_lost`` 与编码器越界。"""
    if not isinstance(payload, Mapping):
        raise ValueError(f"Joints payload must be JSON object, got {type(payload).__name__}.")
    lo, hi, tol = validate_motor_window(min_motor_deg, max_motor_deg, encoder_overshoot_tol_deg)

    def _grp(name: str, dof: int, required: bool) -> np.ndarray | None:
        g = payload.get(name)
        if g is None:
            if required:
                raise ValueError(f"Missing required group {name!r}.")
            return None
        if not isinstance(g, Mapping) or "position" not in g:
            raise ValueError(f"Malformed group {name!r}.")
        comm_lost = g.get("communication_lost")
        if comm_lost is not None:
            if isinstance(comm_lost, (bool, np.bool_)):
                if bool(comm_lost):
                    raise ValueError(f"Robot joint group {name!r} reports communication_lost=True.")
            elif isinstance(comm_lost, (list, tuple)):
                if not comm_lost or any(not isinstance(flag, (bool, np.bool_)) for flag in comm_lost):
                    raise ValueError(f"Malformed {name}.communication_lost elements: expected booleans.")
                if any(bool(flag) for flag in comm_lost):
                    raise ValueError(f"Robot joint group {name!r} reports communication_lost=True.")
            else:
                raise ValueError(f"Malformed {name}.communication_lost type: {type(comm_lost).__name__}")
        return as_finite_vec(g["position"], dof, f"{name}.position")

    lg_vec = _grp("left_gripper_state", 1, True)
    rg_vec = _grp("right_gripper_state", 1, True)
    assert lg_vec is not None and rg_vec is not None
    lg_d, rg_d = float(lg_vec[0]), float(rg_vec[0])
    for label, deg in (("left_gripper_deg", lg_d), ("right_gripper_deg", rg_d)):
        if deg < lo - tol or deg > hi + tol:
            raise ValueError(
                f"{label} motor_deg={deg} outside allowed encoder range [{lo - tol}, {hi + tol}]."
            )

    neck_deg = _grp("neck_joint_state", 3, False)
    left_arm_deg = _grp("left_arm_joint_state", 7, False)
    right_arm_deg = _grp("right_arm_joint_state", 7, False)
    leg_waist_deg = _grp("leg_waist_joint_state", 4, False)
    ts_s = _parse_optional_positive_ts(payload, "joints.timestamp")

    return {
        "left_gripper_deg": lg_d,
        "right_gripper_deg": rg_d,
        "neck_deg": neck_deg,
        "left_arm_deg": left_arm_deg,
        "right_arm_deg": right_arm_deg,
        "leg_waist_deg": leg_waist_deg,
        "joint_units": "deg",
        "source_joints_ts_s": ts_s,
    }


def validate_eef_command_payload(payload: Mapping[str, Any]) -> dict[str, list[float]]:
    """校验 AutoLife 310 必填 4 字段双臂末端位姿下发指令（拒绝缺省/未知字段与零范数四元数）。"""
    if not isinstance(payload, Mapping) or set(payload.keys()) != set(REQUIRED_EEF_COMMAND_KEYS):
        raise ValueError(f"EEF payload keys must equal {REQUIRED_EEF_COMMAND_KEYS}.")
    return {
        "pos_left_in_robot": as_finite_vec(payload["pos_left_in_robot"], 3, "pos_left_in_robot").tolist(),
        "quat_left_in_robot": normalize_quat_xyzw(payload["quat_left_in_robot"], name="quat_left_in_robot").tolist(),
        "pos_right_in_robot": as_finite_vec(payload["pos_right_in_robot"], 3, "pos_right_in_robot").tolist(),
        "quat_right_in_robot": normalize_quat_xyzw(payload["quat_right_in_robot"], name="quat_right_in_robot").tolist(),
    }


def validate_gripper_command_payload(
    payload: Mapping[str, Any],
    *,
    min_motor_deg: float = FACTORY_GRIPPER_MIN_MOTOR_DEG,
    max_motor_deg: float = FACTORY_GRIPPER_MAX_MOTOR_DEG,
) -> dict[str, list[float]]:
    """校验 AutoLife 310 夹爪电机目标角度下发指令（单位：度，容许 ``1e-6`` 浮点尾差后精确钳位）。"""
    lo, hi = autolife_gripper_command_window(min_motor_deg, max_motor_deg)
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError("Gripper command payload must be a non-empty mapping.")
    out: dict[str, list[float]] = {}
    for key, raw in payload.items():
        if not isinstance(key, str) or key not in ALLOWED_GRIPPER_COMMAND_KEYS:
            raise ValueError(f"Invalid gripper key {key!r}; expected subset of {ALLOWED_GRIPPER_COMMAND_KEYS}")
        deg = float(as_finite_vec(raw, 1, key)[0])
        if deg < lo - 1e-6 or deg > hi + 1e-6:
            raise ValueError(f"Gripper {key}={deg} outside [{lo}, {hi}].")
        out[key] = [max(lo, min(hi, deg))]
    return out


__all__ = [
    "ALLOWED_GRIPPER_COMMAND_KEYS",
    "FACTORY_GRIPPER_MAX_MOTOR_DEG",
    "FACTORY_GRIPPER_MIN_MOTOR_DEG",
    "REQUIRED_EEF_COMMAND_KEYS",
    "build_topic_names",
    "parse_eef_pose_payload",
    "parse_joints_status_raw_payload",
    "resolve_node_id",
    "validate_eef_command_payload",
    "validate_gripper_command_payload",
    "validate_motor_window",
]
