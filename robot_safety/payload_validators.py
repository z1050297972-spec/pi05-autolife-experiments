"""AutoLife 310 下发负载与观测 Fail-Closed 校验器（契约 C1）。"""

from __future__ import annotations

from typing import Any, Mapping

from se3_math.quaternion import normalize_quat_xyzw
from se3_math.validators import as_finite_float, as_finite_vec

from robot_safety.gripper_mapper import DEFAULT_GRIPPER_MAPPER, GripperMapper
from robot_safety.safety_types import (
    REQUIRED_EEF_COMMAND_KEYS,
    RobotObservation,
    _ALLOWED_GRIPPER_KEYS,
    _as_strict_int,
)


def validate_eef_command_payload(payload: Mapping[str, Any]) -> dict[str, list[float]]:
    """校验 AutoLife 310 必填 4 字段 EEF 下发负载（含 P0-02 四元数零范数拒收）。"""
    if not isinstance(payload, Mapping) or set(payload.keys()) != set(REQUIRED_EEF_COMMAND_KEYS):
        raise ValueError(f"EEF payload keys must equal {REQUIRED_EEF_COMMAND_KEYS}.")
    return {
        "pos_left_in_robot": as_finite_vec(payload["pos_left_in_robot"], 3, "pos_left_in_robot").tolist(),
        "quat_left_in_robot": normalize_quat_xyzw(payload["quat_left_in_robot"], name="quat_left_in_robot").tolist(),
        "pos_right_in_robot": as_finite_vec(payload["pos_right_in_robot"], 3, "pos_right_in_robot").tolist(),
        "quat_right_in_robot": normalize_quat_xyzw(payload["quat_right_in_robot"], name="quat_right_in_robot").tolist(),
    }


def validate_gripper_command_payload(
    payload: Mapping[str, Any], *, gripper_mapper: GripperMapper = DEFAULT_GRIPPER_MAPPER
) -> dict[str, list[float]]:
    """校验 AutoLife 310 夹爪电机目标角度负载（单位：度）。"""
    if not isinstance(payload, Mapping) or not payload:
        raise ValueError("Gripper command payload must be a non-empty mapping.")
    out: dict[str, list[float]] = {}
    for key, raw in payload.items():
        if key not in _ALLOWED_GRIPPER_KEYS:
            raise ValueError(f"Invalid gripper key {key!r}; expected subset of {_ALLOWED_GRIPPER_KEYS}")
        deg = float(as_finite_vec(raw, 1, key)[0])
        if deg < gripper_mapper.min_motor_deg - 1e-6 or deg > gripper_mapper.max_motor_deg + 1e-6:
            raise ValueError(
                f"Gripper {key}={deg} outside [{gripper_mapper.min_motor_deg}, {gripper_mapper.max_motor_deg}]."
            )
        out[key] = [max(gripper_mapper.min_motor_deg, min(gripper_mapper.max_motor_deg, deg))]
    return out


def validate_observation_numerics(obs: RobotObservation) -> RobotObservation:
    """对 ``RobotObservation`` 所有位姿、四元数、夹爪与关节数组执行 Fail-Closed 数值校验。"""
    if not isinstance(obs, RobotObservation):
        raise ValueError(f"obs must be RobotObservation, got {type(obs).__name__}")
    ts_ns = _as_strict_int(obs.ts_ns, "obs.ts_ns")
    lp, lq = as_finite_vec(obs.left_pos, 3, "obs.left_pos"), normalize_quat_xyzw(obs.left_quat_xyzw, name="obs.left_quat_xyzw")
    rp, rq = as_finite_vec(obs.right_pos, 3, "obs.right_pos"), normalize_quat_xyzw(obs.right_quat_xyzw, name="obs.right_quat_xyzw")
    lg, rg = as_finite_float(obs.left_gripper_01, "obs.left_gripper_01"), as_finite_float(obs.right_gripper_01, "obs.right_gripper_01")
    if not (0.0 <= lg <= 1.0 and 0.0 <= rg <= 1.0):
        raise ValueError(f"Gripper obs out of [0, 1]: left={lg}, right={rg}")
    nk = None if obs.neck_deg is None else as_finite_vec(obs.neck_deg, 3, "obs.neck_deg")
    la = None if obs.left_arm_deg is None else as_finite_vec(obs.left_arm_deg, 7, "obs.left_arm_deg")
    ra = None if obs.right_arm_deg is None else as_finite_vec(obs.right_arm_deg, 7, "obs.right_arm_deg")
    lw = None if obs.leg_waist_deg is None else as_finite_vec(obs.leg_waist_deg, 4, "obs.leg_waist_deg")
    hp = None if obs.head_pos is None else as_finite_vec(obs.head_pos, 3, "obs.head_pos")
    hq = None if obs.head_quat_xyzw is None else normalize_quat_xyzw(obs.head_quat_xyzw, name="obs.head_quat_xyzw")
    return RobotObservation(
        ts_ns, lp, lq, rp, rq, lg, rg, nk, la, ra,
        obs.recv_monotonic_ns, obs.source_eef_ts_s, obs.source_joints_ts_s, lw, hp, hq,
    )


__all__ = [
    "validate_eef_command_payload",
    "validate_gripper_command_payload",
    "validate_observation_numerics",
]
