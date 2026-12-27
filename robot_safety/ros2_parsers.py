"""AutoLife 310 ROS 2 反馈解析与 ``RobotObservation`` 合成器（底层协议委托 ``device_connect``）。"""

from __future__ import annotations

import time
from typing import Any, Mapping

import numpy as np

from device_connect.autolife_ros2_protocol import (
    build_topic_names,
    parse_eef_pose_payload,
    parse_joints_status_raw_payload,
    resolve_node_id,
)
from gripper_mapping import AutolifeGripperRangeMapper, DEFAULT_AUTOLIFE_GRIPPER_MAPPER
from se3_math.validators import as_finite_int

from robot_safety.payload_validators import resolve_autolife_gripper_mapper
from robot_safety.safety_types import RobotObservation


def parse_joints_status_payload(
    payload: Mapping[str, Any],
    *,
    gripper_mapper: AutolifeGripperRangeMapper = DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
    encoder_overshoot_tol_deg: float | None = None,
) -> dict[str, Any]:
    """解析关节与夹爪状态反馈，并通过 ``AutolifeGripperRangeMapper`` 补齐 ``[0, 1]`` 夹爪行程比。"""
    gm = resolve_autolife_gripper_mapper(gripper_mapper)
    tol = (
        gm.encoder_overshoot_tol_deg
        if encoder_overshoot_tol_deg is None
        else encoder_overshoot_tol_deg
    )
    out = parse_joints_status_raw_payload(
        payload,
        min_motor_deg=gm.min_motor_deg,
        max_motor_deg=gm.max_motor_deg,
        encoder_overshoot_tol_deg=tol,
    )
    out["left_gripper_01"] = gm.motor_deg_to_01(out["left_gripper_deg"], encoder_overshoot_tol_deg=tol)
    out["right_gripper_01"] = gm.motor_deg_to_01(out["right_gripper_deg"], encoder_overshoot_tol_deg=tol)
    return out


def combine_feedback_to_observation(
    eef_payload: Mapping[str, Any],
    joints_payload: Mapping[str, Any],
    *,
    gripper_mapper: AutolifeGripperRangeMapper = DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
    recv_monotonic_ns: int | None = None,
    wall_ns: int | None = None,
    encoder_overshoot_tol_deg: float | None = None,
) -> RobotObservation:
    """将双路 EEF 位姿与关节反馈合成为 ``RobotObservation``（双源时间戳取较旧者保证保守新鲜度）。"""
    eef = parse_eef_pose_payload(eef_payload)
    jnt = parse_joints_status_payload(
        joints_payload,
        gripper_mapper=gripper_mapper,
        encoder_overshoot_tol_deg=encoder_overshoot_tol_deg,
    )
    return _observation_from_parsed(eef, jnt, recv_monotonic_ns=recv_monotonic_ns, wall_ns=wall_ns)


def _observation_from_parsed(
    eef: Mapping[str, Any],
    jnt: Mapping[str, Any],
    *,
    recv_monotonic_ns: int | None,
    wall_ns: int | None,
) -> RobotObservation:
    se, sj = eef["source_eef_ts_s"], jnt["source_joints_ts_s"]
    if wall_ns is not None:
        ts_ns = as_finite_int(wall_ns, "wall_ns")
    elif se is not None and sj is not None:
        ts_ns = int(round(min(se, sj) * 1e9))
    elif (se or sj) is not None:
        ts_ns = int(round((se or sj) * 1e9))
    else:
        ts_ns = time.time_ns()
    recv_mono = None if recv_monotonic_ns is None else as_finite_int(recv_monotonic_ns, "recv_monotonic_ns")
    return RobotObservation(
        ts_ns,
        eef["left_pos"],
        eef["left_quat_xyzw"],
        eef["right_pos"],
        eef["right_quat_xyzw"],
        jnt["left_gripper_01"],
        jnt["right_gripper_01"],
        jnt["neck_deg"],
        jnt["left_arm_deg"],
        jnt["right_arm_deg"],
        recv_mono,
        se,
        sj,
        jnt["leg_waist_deg"],
        eef["head_pos"],
        eef["head_quat_xyzw"],
    )


def make_default_safe_observation(
    *,
    ts_ns: int | None = None,
    recv_monotonic_ns: int | None = None,
) -> RobotObservation:
    """构造位于安全工作空间内的默认静止对称观测（供离线仿真与测试使用）。"""
    q = np.array([-0.70710678, 0.0, 0.0, 0.70710678], dtype=np.float64)
    return RobotObservation(
        time.time_ns() if ts_ns is None else as_finite_int(ts_ns, "ts_ns"),
        np.array([0.32, 0.25, 0.85]),
        q.copy(),
        np.array([0.32, -0.25, 0.85]),
        q.copy(),
        0.80,
        0.80,
        np.array([0.0, -35.0, 0.0]),
        np.zeros(7),
        np.zeros(7),
        time.monotonic_ns()
        if recv_monotonic_ns is None
        else as_finite_int(recv_monotonic_ns, "recv_monotonic_ns"),
    )


__all__ = [
    "build_topic_names",
    "combine_feedback_to_observation",
    "make_default_safe_observation",
    "parse_eef_pose_payload",
    "parse_joints_status_payload",
    "resolve_node_id",
]
