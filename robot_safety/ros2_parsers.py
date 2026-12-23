"""AutoLife 310 ROS 2 节点 ID、话题模板与双格式 EEF/关节反馈 JSON 解析器（纯 NumPy）。"""

from __future__ import annotations

import os
import re
import time
from typing import Any, Mapping

import numpy as np

from se3_math.quaternion import normalize_quat_xyzw
from se3_math.validators import as_finite_float, as_finite_vec

from robot_safety.gripper_mapper import DEFAULT_GRIPPER_MAPPER, GripperMapper
from robot_safety.safety_types import DEFAULT_NODE_ID, RobotObservation, VALID_ARM_SIDES

_NODE_ID_RE = re.compile(r"^[A-Za-z0-9_]+$")


def resolve_node_id(node_id: str | None = None, *, env: Mapping[str, str] | None = None) -> str:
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
    nid = resolve_node_id(node_id)
    return {
        "eef_current": f"/topic_arm_current_robot_eef_pose_{nid}",
        "joints_status": f"/topic_arm_whole_body_and_gripper_current_joints_status_{nid}",
        "eef_move": f"/topic_arm_move_eef_pose_in_robot_frame_{nid}",
        "gripper_target": f"/topic_arm_gripper_target_joints_position_{nid}",
    }


def _parse_ts(payload: Mapping[str, Any], name: str) -> float | None:
    raw = payload.get("timestamp")
    if raw is None:
        return None
    ts = as_finite_float(raw, name)
    if ts <= 0.0:
        raise ValueError(f"{name} must be > 0, got {ts}")
    return ts


def parse_eef_pose_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"EEF payload must be JSON object, got {type(payload).__name__}.")
    out: dict[str, Any] = {}
    for side in VALID_ARM_SIDES:
        nested = payload.get(f"{side}_eef_pose")
        if nested is not None:
            if not isinstance(nested, Mapping) or "position" not in nested or "rotation" not in nested:
                raise ValueError(f"{side}_eef_pose missing 'position' or 'rotation'.")
            p, q = as_finite_vec(nested["position"], 3, f"{side}.pos"), normalize_quat_xyzw(nested["rotation"], name=f"{side}.rot")
        elif f"pos_{side}_in_robot" in payload and f"quat_{side}_in_robot" in payload:
            p, q = as_finite_vec(payload[f"pos_{side}_in_robot"], 3, f"pos_{side}"), normalize_quat_xyzw(payload[f"quat_{side}_in_robot"], name=f"quat_{side}")
        else:
            raise ValueError(f"EEF payload missing {side!r} arm pose.")
        out[f"{side}_pos"], out[f"{side}_quat_xyzw"] = p, q
    head_nested = payload.get("head_pose")
    if isinstance(head_nested, Mapping) and "position" in head_nested and "rotation" in head_nested:
        out["head_pos"] = as_finite_vec(head_nested["position"], 3, "head.pos")
        out["head_quat_xyzw"] = normalize_quat_xyzw(head_nested["rotation"], name="head.rot")
    else:
        out["head_pos"], out["head_quat_xyzw"] = None, None
    out["source_eef_ts_s"] = _parse_ts(payload, "eef.timestamp")
    return out


def parse_joints_status_payload(
    payload: Mapping[str, Any], *, gripper_mapper: GripperMapper = DEFAULT_GRIPPER_MAPPER, encoder_overshoot_tol_deg: float = 5.0
) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise ValueError(f"Joints payload must be JSON object, got {type(payload).__name__}.")
    def _grp(name: str, n: int, req: bool) -> np.ndarray | None:
        g = payload.get(name)
        if g is None:
            if req:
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
                if any(bool(flag) for flag in comm_lost):
                    raise ValueError(f"Robot joint group {name!r} reports communication_lost=True.")
            else:
                raise ValueError(f"Malformed {name}.communication_lost type: {type(comm_lost).__name__}")
        return as_finite_vec(g["position"], n, f"{name}.position")
    lg_d, rg_d = float(_grp("left_gripper_state", 1, True)[0]), float(_grp("right_gripper_state", 1, True)[0])  # type: ignore[index]
    return {
        "left_gripper_deg": lg_d, "right_gripper_deg": rg_d,
        "left_gripper_01": gripper_mapper.motor_deg_to_gripper_01(lg_d, encoder_overshoot_tol_deg=encoder_overshoot_tol_deg),
        "right_gripper_01": gripper_mapper.motor_deg_to_gripper_01(rg_d, encoder_overshoot_tol_deg=encoder_overshoot_tol_deg),
        "neck_deg": _grp("neck_joint_state", 3, False), "left_arm_deg": _grp("left_arm_joint_state", 7, False),
        "right_arm_deg": _grp("right_arm_joint_state", 7, False), "leg_waist_deg": _grp("leg_waist_joint_state", 4, False),
        "joint_units": "deg", "source_joints_ts_s": _parse_ts(payload, "joints.timestamp"),
    }


def combine_feedback_to_observation(
    eef_payload: Mapping[str, Any], joints_payload: Mapping[str, Any], *, gripper_mapper: GripperMapper = DEFAULT_GRIPPER_MAPPER,
    recv_monotonic_ns: int | None = None, wall_ns: int | None = None, encoder_overshoot_tol_deg: float = 5.0,
) -> RobotObservation:
    eef = parse_eef_pose_payload(eef_payload)
    jnt = parse_joints_status_payload(joints_payload, gripper_mapper=gripper_mapper, encoder_overshoot_tol_deg=encoder_overshoot_tol_deg)
    se, sj = eef["source_eef_ts_s"], jnt["source_joints_ts_s"]
    ts_ns = int(wall_ns) if wall_ns is not None else (int(round(min(se, sj) * 1e9)) if (se is not None and sj is not None) else (int(round((se or sj) * 1e9)) if (se or sj) is not None else time.time_ns()))
    return RobotObservation(
        ts_ns, eef["left_pos"], eef["left_quat_xyzw"], eef["right_pos"], eef["right_quat_xyzw"],
        jnt["left_gripper_01"], jnt["right_gripper_01"], jnt["neck_deg"], jnt["left_arm_deg"], jnt["right_arm_deg"],
        recv_monotonic_ns, se, sj, jnt["leg_waist_deg"], eef["head_pos"], eef["head_quat_xyzw"],
    )


def make_default_safe_observation(*, ts_ns: int | None = None, recv_monotonic_ns: int | None = None) -> RobotObservation:
    q = np.array([-0.70710678, 0.0, 0.0, 0.70710678], dtype=np.float64)
    return RobotObservation(
        time.time_ns() if ts_ns is None else int(ts_ns),
        np.array([0.32, 0.25, 0.85]), q.copy(), np.array([0.32, -0.25, 0.85]), q.copy(),
        0.80, 0.80, np.array([0.0, -35.0, 0.0]), np.zeros(7), np.zeros(7),
        time.monotonic_ns() if recv_monotonic_ns is None else int(recv_monotonic_ns),
    )


__all__ = [
    "build_topic_names", "combine_feedback_to_observation", "make_default_safe_observation",
    "parse_eef_pose_payload", "parse_joints_status_payload", "resolve_node_id",
]
