"""AutoLife 310 下发负载协议委托与观测数值 Fail-Closed 校验器。"""

from __future__ import annotations

from typing import Any, Mapping

from device_connect.autolife_ros2_protocol import (
    validate_eef_command_payload,
    validate_gripper_command_payload as _validate_raw_gripper_command_payload,
)
from gripper_mapping import (
    AutolifeGripperRangeMapper,
    DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
    UnifiedGripperMapper,
)
from se3_math.quaternion import normalize_quat_xyzw
from se3_math.validators import as_finite_int, as_finite_vec, bound_scalar

from robot_safety.safety_types import RobotObservation


def resolve_autolife_gripper_mapper(
    gripper_mapper: AutolifeGripperRangeMapper | UnifiedGripperMapper | None = None,
) -> AutolifeGripperRangeMapper:
    """解析或解包 AutoLife 夹爪量程映射器（兼容直接传入 ``UnifiedGripperMapper``）。"""
    if gripper_mapper is None:
        return DEFAULT_AUTOLIFE_GRIPPER_MAPPER
    if isinstance(gripper_mapper, UnifiedGripperMapper):
        return gripper_mapper.autolife
    if isinstance(gripper_mapper, AutolifeGripperRangeMapper):
        return gripper_mapper
    raise ValueError(
        f"Expected AutolifeGripperRangeMapper, got {type(gripper_mapper).__name__}."
    )


def validate_gripper_command_payload(
    payload: Mapping[str, Any],
    *,
    gripper_mapper: AutolifeGripperRangeMapper = DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
) -> dict[str, list[float]]:
    """委托 ``device_connect`` 协议层校验夹爪电机角度下发载荷（单位：度）。"""
    gm = resolve_autolife_gripper_mapper(gripper_mapper)
    return _validate_raw_gripper_command_payload(
        payload,
        min_motor_deg=gm.min_motor_deg,
        max_motor_deg=gm.max_motor_deg,
    )


def validate_observation_numerics(obs: RobotObservation) -> RobotObservation:
    """对 ``RobotObservation`` 全部位姿、四元数、夹爪行程比与关节数组执行 Fail-Closed 数值校验。"""
    if not isinstance(obs, RobotObservation):
        raise ValueError(f"obs must be RobotObservation, got {type(obs).__name__}")
    ts_ns = as_finite_int(obs.ts_ns, "obs.ts_ns")
    lp = as_finite_vec(obs.left_pos, 3, "obs.left_pos")
    lq = normalize_quat_xyzw(obs.left_quat_xyzw, name="obs.left_quat_xyzw")
    rp = as_finite_vec(obs.right_pos, 3, "obs.right_pos")
    rq = normalize_quat_xyzw(obs.right_quat_xyzw, name="obs.right_quat_xyzw")
    lg = bound_scalar(obs.left_gripper_01, 0.0, 1.0, clip=False, name="obs.left_gripper_01")
    rg = bound_scalar(obs.right_gripper_01, 0.0, 1.0, clip=False, name="obs.right_gripper_01")
    nk = None if obs.neck_deg is None else as_finite_vec(obs.neck_deg, 3, "obs.neck_deg")
    la = None if obs.left_arm_deg is None else as_finite_vec(obs.left_arm_deg, 7, "obs.left_arm_deg")
    ra = None if obs.right_arm_deg is None else as_finite_vec(obs.right_arm_deg, 7, "obs.right_arm_deg")
    lw = None if obs.leg_waist_deg is None else as_finite_vec(obs.leg_waist_deg, 4, "obs.leg_waist_deg")
    hp = None if obs.head_pos is None else as_finite_vec(obs.head_pos, 3, "obs.head_pos")
    hq = (
        None
        if obs.head_quat_xyzw is None
        else normalize_quat_xyzw(obs.head_quat_xyzw, name="obs.head_quat_xyzw")
    )
    return RobotObservation(
        ts_ns,
        lp,
        lq,
        rp,
        rq,
        lg,
        rg,
        nk,
        la,
        ra,
        obs.recv_monotonic_ns,
        obs.source_eef_ts_s,
        obs.source_joints_ts_s,
        lw,
        hp,
        hq,
    )


__all__ = [
    "resolve_autolife_gripper_mapper",
    "validate_eef_command_payload",
    "validate_gripper_command_payload",
    "validate_observation_numerics",
]
