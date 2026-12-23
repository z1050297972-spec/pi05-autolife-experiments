"""机载观测 → 策略 20D/16D/32D 状态编码与训练集分布（OOD）诊断（零 ML 依赖）。

统一复用 ``rigid_body.autolife_extrinsics``、``se3_math`` 与 ``relative_pose``。
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from relative_pose.camera_relative_state import encode_autolife_state_20d
from relative_pose.contract_20d import EXPECTED_STATE_FORMAT_BY_MODE
from rigid_body.autolife_extrinsics import (
    AUTOLIFE_T_HEAD_LINK_TO_OPTICAL,
    compute_autolife_head_camera_pose,
)
from se3_math.quaternion import quat_xyzw_to_rotmat
from se3_math.rot6d import rotmat_to_rot6d_col_major
from se3_math.se3_transform import make_se3

_LOGGER = logging.getLogger("inference.safety_adapter")

CANONICAL_STATE_FORMATS: tuple[str, ...] = (
    EXPECTED_STATE_FORMAT_BY_MODE["umi_ego"],
    EXPECTED_STATE_FORMAT_BY_MODE["umi"],
)
VALID_STATE_FORMATS: tuple[str, ...] = (
    "eef20d",
    "eef16d",
    "zeros32",
    *CANONICAL_STATE_FORMATS,
)

# OOD 日志用的 20D 维度短名（每臂：xyz + 列优先 rot6d + 夹爪）
STATE_20D_DIM_NAMES: tuple[str, ...] = (
    "Lx", "Ly", "Lz", "Lr0", "Lr1", "Lr2", "Lr3", "Lr4", "Lr5", "Lg",
    "Rx", "Ry", "Rz", "Rr0", "Rr1", "Rr2", "Rr3", "Rr4", "Rr5", "Rg",
)

_WARNED_MISSING_LEG_WAIST: bool = False


def resolve_head_camera_pose_from_obs(
    obs: Any,
    *,
    T_B_C_robot: Any | None = None,
    neck_deg_fallback: Any | None = None,
    leg_waist_deg_fallback: Any | None = None,
    require_full_head_pose: bool = False,
) -> np.ndarray:
    """按严格优先级从实时 ``RobotObservation`` 解析 ``T_{B <- C_robot}``。"""
    global _WARNED_MISSING_LEG_WAIST

    if T_B_C_robot is not None:
        arr = np.asarray(T_B_C_robot, dtype=np.float64).reshape(4, 4)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Explicit T_B_C_robot contains non-finite values.")
        return arr.copy()

    head_pos = getattr(obs, "head_pos", None)
    head_quat = getattr(obs, "head_quat_xyzw", None)
    if head_pos is not None and head_quat is not None:
        return make_se3(quat_xyzw_to_rotmat(head_quat), head_pos) @ AUTOLIFE_T_HEAD_LINK_TO_OPTICAL

    obs_neck = getattr(obs, "neck_deg", None)
    neck_use = obs_neck if obs_neck is not None else neck_deg_fallback
    if neck_use is None:
        raise ValueError(
            "canonical_c_e_star_20d requires live obs.head_pos/head_quat_xyzw, obs.neck_deg, "
            "explicit T_B_C_robot, or --neck-deg-fallback."
        )

    obs_lw = getattr(obs, "leg_waist_deg", None)
    lw_use = obs_lw if obs_lw is not None else leg_waist_deg_fallback
    if lw_use is None:
        if require_full_head_pose:
            raise ValueError(
                "Calibrated live canonical_c_e_star_20d requires live obs.head_pos/head_quat_xyzw "
                "or obs.leg_waist_deg (or --leg-waist-deg-fallback); refusing silent zero-waist crouch bias (~93 mm)."
            )
        if not _WARNED_MISSING_LEG_WAIST:
            _LOGGER.warning(
                "RobotObservation has neither live head_pose nor leg_waist_deg; "
                "falling back to leg_waist_deg=(0,0,0,0) for forehead camera FK. "
                "If the robot is crouching, sync robot_safety/ros2_parsers.py or pass --leg-waist-deg-fallback."
            )
            _WARNED_MISSING_LEG_WAIST = True
        lw_use = (0.0, 0.0, 0.0, 0.0)
    return compute_autolife_head_camera_pose(neck_use, leg_waist_deg=lw_use)


def observation_to_state_vector(
    obs: Any,
    state_format: str = "eef20d",
    *,
    reference: str = "pad_bbox_center",
    T_B_C_robot: Any | None = None,
    neck_deg_fallback: Any | None = None,
    leg_waist_deg_fallback: Any | None = None,
    require_full_head_pose: bool = False,
) -> np.ndarray:
    """把 C1 ``RobotObservation`` 编码为有限的一维 float32 策略状态向量。"""
    if state_format == "zeros32":
        return np.zeros((32,), dtype=np.float32)

    left_pos = np.asarray(obs.left_pos, dtype=np.float64).reshape(3)
    right_pos = np.asarray(obs.right_pos, dtype=np.float64).reshape(3)
    left_q = np.asarray(obs.left_quat_xyzw, dtype=np.float64).reshape(4)
    right_q = np.asarray(obs.right_quat_xyzw, dtype=np.float64).reshape(4)
    left_g = float(obs.left_gripper_01)
    right_g = float(obs.right_gripper_01)

    if state_format in CANONICAL_STATE_FORMATS:
        T_B_wl = make_se3(quat_xyzw_to_rotmat(left_q), left_pos)
        T_B_wr = make_se3(quat_xyzw_to_rotmat(right_q), right_pos)
        if state_format == EXPECTED_STATE_FORMAT_BY_MODE["umi_ego"]:
            T_BC = resolve_head_camera_pose_from_obs(
                obs,
                T_B_C_robot=T_B_C_robot,
                neck_deg_fallback=neck_deg_fallback,
                leg_waist_deg_fallback=leg_waist_deg_fallback,
                require_full_head_pose=require_full_head_pose,
            )
            vec64 = encode_autolife_state_20d(
                T_B_wl, left_g, T_B_wr, right_g, mode="umi_ego", T_B_C_robot=T_BC, reference=reference
            )
        else:
            vec64 = encode_autolife_state_20d(
                T_B_wl, left_g, T_B_wr, right_g, mode="umi", reference=reference
            )
        return np.ascontiguousarray(vec64, dtype=np.float32)

    lg_arr = np.array([left_g], dtype=np.float32)
    rg_arr = np.array([right_g], dtype=np.float32)
    if state_format == "eef20d":
        left_r6 = rotmat_to_rot6d_col_major(quat_xyzw_to_rotmat(left_q)).astype(np.float32)
        right_r6 = rotmat_to_rot6d_col_major(quat_xyzw_to_rotmat(right_q)).astype(np.float32)
        vec = np.concatenate([left_pos.astype(np.float32), left_r6, lg_arr, right_pos.astype(np.float32), right_r6, rg_arr])
        return np.ascontiguousarray(vec, dtype=np.float32)

    if state_format == "eef16d":
        vec = np.concatenate([left_pos.astype(np.float32), left_q.astype(np.float32), lg_arr, right_pos.astype(np.float32), right_q.astype(np.float32), rg_arr])
        return np.ascontiguousarray(vec, dtype=np.float32)

    raise ValueError(f"Unsupported state_format: {state_format!r}")


def evaluate_state_distribution(
    state: Any,
    state_q01: Any,
    state_q99: Any,
    *,
    ood_norm_limit: float = 1.15,
) -> dict[str, Any]:
    """对照训练集 ``[q01, q99]`` 分位数检查策略 ``observation.state`` 是否分布外（OOD）。"""
    s = np.asarray(state, dtype=np.float64).reshape(-1)
    q01 = np.asarray(state_q01, dtype=np.float64).reshape(-1)
    q99 = np.asarray(state_q99, dtype=np.float64).reshape(-1)
    if s.shape != q01.shape or s.shape != q99.shape:
        raise ValueError(f"State/quantile shape mismatch: state={s.shape}, q01={q01.shape}, q99={q99.shape}")
    limit = float(ood_norm_limit)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError(f"ood_norm_limit must be > 0, got {ood_norm_limit!r}")

    span = np.maximum(q99 - q01, 1e-6)
    norm = 2.0 * (s - q01) / span - 1.0
    names = STATE_20D_DIM_NAMES if s.shape[0] == 20 else tuple(f"d{i}" for i in range(s.shape[0]))
    ood_dims = [
        {
            "index": idx,
            "name": names[idx],
            "value": round(float(s[idx]), 4),
            "q01": round(float(q01[idx]), 4),
            "q99": round(float(q99[idx]), 4),
            "norm": round(float(norm[idx]), 3),
        }
        for idx in range(s.shape[0])
        if abs(float(norm[idx])) > limit
    ]
    return {
        "in_distribution": len(ood_dims) == 0,
        "ood_norm_limit": limit,
        "max_abs_norm": round(float(np.max(np.abs(norm))), 4) if norm.size > 0 else 0.0,
        "norm": [round(float(v), 4) for v in norm.tolist()],
        "ood_dims": ood_dims,
    }


__all__ = [
    "CANONICAL_STATE_FORMATS",
    "STATE_20D_DIM_NAMES",
    "VALID_STATE_FORMATS",
    "evaluate_state_distribution",
    "observation_to_state_vector",
    "resolve_head_camera_pose_from_obs",
]
