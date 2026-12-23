"""AutoLife 310 实机 ``rollout_init_pose.json`` 严格解析与关节名/通信健康/镜像一致性校验。

仅依赖标准库、``numpy``、``se3_math``、``relative_pose.contract_20d`` 与同包模块，
返回结构与 ``e2e/kinematics.py`` 中的 ``load_rollout_init_pose_json`` 100% 等价。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from relative_pose.contract_20d import ArmSide
from rigid_body.autolife_extrinsics import AUTOLIFE_LEG_WAIST_JOINTS, AUTOLIFE_NECK_JOINTS
from rigid_body.gripper_four_bar import default_motor_deg_to_gripper_01
from se3_math.quaternion import quat_xyzw_to_rotmat
from se3_math.se3_transform import make_se3
from se3_math.validators import as_finite_float, as_finite_vec, reject_booleans

DEFAULT_INIT_POSE_JSON: Path = (
    Path(__file__).resolve().parents[1] / "assets" / "autolife_310" / "rollout_init_pose.json"
)

AUTOLIFE_ARM_JOINT_SUFFIXES: tuple[str, ...] = (
    "Shoulder_Inner",
    "Shoulder_Outer",
    "UpperArm",
    "Elbow",
    "Forearm",
    "Wrist_Upper",
    "Wrist_Lower",
)

AUTOLIFE_ARM_JOINT_NAMES: dict[ArmSide, tuple[str, ...]] = {
    "left": tuple(f"Joint_Left_{sfx}" for sfx in AUTOLIFE_ARM_JOINT_SUFFIXES),
    "right": tuple(f"Joint_Right_{sfx}" for sfx in AUTOLIFE_ARM_JOINT_SUFFIXES),
}


def _req_finite_float(
    value: Any,
    name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    if isinstance(value, np.ndarray):
        raise ValueError(f"{name} must be finite real, got {type(value).__name__}: {value!r}")
    fv = as_finite_float(value, name)
    if min_val is not None and fv < min_val:
        raise ValueError(f"{name}={fv} must be >= {min_val}.")
    if max_val is not None and fv > max_val:
        raise ValueError(f"{name}={fv} must be <= {max_val}.")
    return fv


def _parse_finite_vec(value: Any, length: int, name: str) -> np.ndarray:
    if isinstance(value, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    reject_booleans(value, name)
    return as_finite_vec(value, length, name)


def _unit_pose_to_se3(pos: Any, quat_xyzw: Any) -> np.ndarray:
    """将位置与严格单位四元数 ``[qx, qy, qz, qw]``（``|norm - 1| <= 1e-4``）构造为 4x4 SE(3)。"""
    q = _parse_finite_vec(quat_xyzw, 4, "quat_xyzw")
    qn = float(np.linalg.norm(q))
    if not (abs(qn - 1.0) <= 1e-4):
        raise ValueError(f"quat_xyzw must be unit-length (|norm-1|<=1e-4), got norm={qn:.6g}")
    return make_se3(quat_xyzw_to_rotmat(q), _parse_finite_vec(pos, 3, "pos"))


def load_rollout_init_pose_json(
    pose_json_path: Path | str = DEFAULT_INIT_POSE_JSON,
    *,
    gripper_mapper: Any | None = None,
) -> dict[str, Any]:
    """严格解析实机 ``rollout_init_pose.json``（下肢/腰部 4 轴 + 颈部 3 轴 + 双臂 7 轴 + 通信健康 + 腕/头 EEF）。"""
    p = Path(pose_json_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"rollout_init_pose.json not found: {p}")
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in rollout_init_pose.json {p}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"rollout_init_pose.json must be a JSON object: {p}")

    jmsg = raw.get("raw_joints_msg")
    obs = raw.get("stage5_observation")
    eef = raw.get("raw_eef_msg")
    if not isinstance(jmsg, dict) or not isinstance(obs, dict) or not isinstance(eef, dict):
        raise ValueError("rollout_init_pose.json missing 'raw_joints_msg', 'stage5_observation', or 'raw_eef_msg'.")

    def _validate_comm_flags(sec: Mapping[str, Any], section_key: str, length: int) -> None:
        flags = sec.get("communication_lost")
        if not isinstance(flags, list) or len(flags) != length:
            raise ValueError(
                f"rollout_init_pose.json missing or invalid raw_joints_msg.{section_key}.communication_lost (expected len {length})."
            )
        for idx, flag in enumerate(flags):
            if not isinstance(flag, bool):
                raise ValueError(
                    f"rollout_init_pose.json raw_joints_msg.{section_key}.communication_lost[{idx}] must be bool, got {flag!r}."
                )
            if flag:
                raise ValueError(
                    f"rollout_init_pose.json reports communication_lost=True at raw_joints_msg.{section_key}[{idx}]."
                )

    def _extract_pos(section_key: str, length: int) -> np.ndarray:
        sec = jmsg.get(section_key)
        if not isinstance(sec, dict) or "position" not in sec:
            raise ValueError(f"rollout_init_pose.json missing raw_joints_msg.{section_key}.position")
        _validate_comm_flags(sec, section_key, length)
        return _parse_finite_vec(sec["position"], length, f"{section_key}.position")

    lw_pos = _extract_pos("leg_waist_joint_state", 4)
    nk_pos = _extract_pos("neck_joint_state", 3)
    la_pos = _extract_pos("left_arm_joint_state", 7)
    ra_pos = _extract_pos("right_arm_joint_state", 7)

    g_motor_deg: dict[ArmSide, float] = {}
    for g_side, g_key in (("left", "left_gripper_state"), ("right", "right_gripper_state")):
        g_sec = jmsg.get(g_key)
        if not isinstance(g_sec, dict) or "position" not in g_sec:
            raise ValueError(f"rollout_init_pose.json missing or invalid raw_joints_msg.{g_key}.position")
        _validate_comm_flags(g_sec, g_key, 1)
        g_motor_deg[g_side] = _req_finite_float(
            _parse_finite_vec(g_sec["position"], 1, f"{g_key}.position")[0],
            f"{g_key}.position[0]",
            min_val=0.0,
            max_val=360.0,
        )

    extra_joints_deg = {name: float(val) for name, val in zip(AUTOLIFE_LEG_WAIST_JOINTS, lw_pos)}

    # 若 stage5_observation 同时携带镜像关节角字段，强制校验二者一致，防止半编辑错配
    for obs_k, raw_v, n_len in (
        ("neck_deg", nk_pos, 3),
        ("left_arm_deg", la_pos, 7),
        ("right_arm_deg", ra_pos, 7),
    ):
        if obs_k in obs and obs[obs_k] is not None:
            obs_v = _parse_finite_vec(obs[obs_k], n_len, f"stage5_observation.{obs_k}")
            if float(np.max(np.abs(obs_v - raw_v))) > 1e-4:
                raise ValueError(
                    f"rollout_init_pose.json mismatch between stage5_observation.{obs_k} and raw_joints_msg."
                )

    for req_k in ("left_pos", "left_quat_xyzw", "right_pos", "right_quat_xyzw", "left_gripper_01", "right_gripper_01"):
        if req_k not in obs:
            raise ValueError(f"rollout_init_pose.json missing stage5_observation.{req_k}")

    init_grip_01: dict[ArmSide, float] = {}
    for side in ("left", "right"):
        g01 = _req_finite_float(
            obs[f"{side}_gripper_01"],
            f"stage5_observation.{side}_gripper_01",
            min_val=0.0,
            max_val=1.0,
        )
        g_from_m = (
            float(gripper_mapper.motor_deg_to_gripper_01(g_motor_deg[side]))
            if gripper_mapper is not None
            else default_motor_deg_to_gripper_01(g_motor_deg[side])
        )
        if abs(g01 - g_from_m) > 1e-4:
            raise ValueError(
                f"rollout_init_pose.json mismatch between stage5_observation.{side}_gripper_01={g01:.6f} "
                f"and raw_joints_msg.{side}_gripper_state={g_from_m:.6f}."
            )
        init_grip_01[side] = g01

    def _extract_raw_eef(pose_key: str) -> np.ndarray:
        sub = eef.get(pose_key)
        if not isinstance(sub, dict) or "position" not in sub or "rotation" not in sub:
            raise ValueError(f"rollout_init_pose.json missing raw_eef_msg.{pose_key}.position/rotation")
        return _unit_pose_to_se3(sub["position"], sub["rotation"])

    return {
        "path": str(p),
        "node_id": str(raw.get("node_id", "")),
        "leg_waist_deg": extra_joints_deg,
        "neck_deg": nk_pos,
        "arm_rest_deg": {"left": la_pos, "right": ra_pos},
        "initial_gripper_01": init_grip_01,
        "measured_T_wrist": {
            "left": _unit_pose_to_se3(obs["left_pos"], obs["left_quat_xyzw"]),
            "right": _unit_pose_to_se3(obs["right_pos"], obs["right_quat_xyzw"]),
        },
        "raw_T_wrist": {
            "left": _extract_raw_eef("left_eef_pose"),
            "right": _extract_raw_eef("right_eef_pose"),
        },
        "measured_T_head": _extract_raw_eef("head_pose"),
    }


__all__ = [
    "AUTOLIFE_ARM_JOINT_NAMES",
    "AUTOLIFE_ARM_JOINT_SUFFIXES",
    "AUTOLIFE_LEG_WAIST_JOINTS",
    "AUTOLIFE_NECK_JOINTS",
    "DEFAULT_INIT_POSE_JSON",
    "load_rollout_init_pose_json",
]
