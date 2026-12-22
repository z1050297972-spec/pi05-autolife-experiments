"""观测 → 策略状态向量编码（纯 numpy，零 ML 依赖）。

职责：
- 由 C1 ``RobotObservation`` 解析额头相机光学系位姿 ``T_{B <- C_robot}``；
- 把观测编码为策略 ``observation.state``（canonical 20D / base 系 eef20d / eef16d / zeros32）；
- 对照训练集 ``[q01, q99]`` 分位数评估 t=0 状态是否分布外（OOD）。
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from common.autolife import (
    AUTOLIFE_T_HEAD_LINK_TO_OPTICAL,
    compute_autolife_head_camera_pose,
    get_autolife_T_robot_from_e_star,
)
from common.geometry import (
    invert_se3,
    make_se3,
    quat_xyzw_to_rotmat,
    rotmat_to_rot6d_col_major,
)

_LOGGER = logging.getLogger("inference.stage5_adapter")

VALID_STATE_FORMATS: tuple[str, ...] = (
    "eef20d",
    "eef16d",
    "zeros32",
    "canonical_c_e_star_20d",
    "canonical_inter_hand_e_star_20d",
)
CANONICAL_STATE_FORMATS: tuple[str, ...] = (
    "canonical_c_e_star_20d",
    "canonical_inter_hand_e_star_20d",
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
    """按严格优先级从实时 ``RobotObservation`` 解析 ``T_{B <- C_robot}``：

    1. 显式传入的 4x4 ``T_B_C_robot``；
    2. 实时 ``obs.head_pos`` + ``obs.head_quat_xyzw``（来自 ROS 2 ``/eef_pose`` 的 ``head_pose``），
       右乘常量 ``AUTOLIFE_T_HEAD_LINK_TO_OPTICAL``（精确到 0.069 mm，自动包含实时踝/膝/腰/颈）；
    3. 由 ``obs.neck_deg``（或 ``neck_deg_fallback``）+ ``obs.leg_waist_deg``（或
       ``leg_waist_deg_fallback``）做精确 URDF FK；腿腰角缺失时置零并告警一次——
       若 ``require_full_head_pose=True``（实机模式）则直接抛 ``ValueError``。
    """
    global _WARNED_MISSING_LEG_WAIST

    if T_B_C_robot is not None:
        arr = np.asarray(T_B_C_robot, dtype=np.float64).reshape(4, 4)
        if not np.all(np.isfinite(arr)):
            raise ValueError("Explicit T_B_C_robot contains non-finite values.")
        return arr.copy()

    head_pos = getattr(obs, "head_pos", None)
    head_quat = getattr(obs, "head_quat_xyzw", None)
    if head_pos is not None and head_quat is not None:
        T_B_head = make_se3(quat_xyzw_to_rotmat(head_quat), head_pos)
        return T_B_head @ AUTOLIFE_T_HEAD_LINK_TO_OPTICAL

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
                "If the robot is crouching, sync stage_5/ros2_bridge.py or pass --leg-waist-deg-fallback."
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
    """把 C1 ``RobotObservation`` 编码为有限的一维 float32 策略状态向量。

    支持的格式：
    - ``canonical_c_e_star_20d``（Stage 4 ``umi_ego`` 微调格式）：双臂 canonical 指尖位姿
      ``T_{C_robot <- E*}``（额头相机光学系）+ gripper_01，共 20D；
    - ``canonical_inter_hand_e_star_20d``（Stage 4 纯 ``umi`` 消融格式）：左臂 = ``I_4`` + ``g_L``，
      右臂 = ``inv(T_{B <- E*_L}) @ T_{B <- E*_R}`` + ``g_R``，共 20D；
    - ``eef20d``（默认，base 系 ``pi05_base`` 测试）：``[left_pos(3), left_rot6d_colmajor(6),
      left_gripper_01(1), right_pos(3), right_rot6d_colmajor(6), right_gripper_01(1)]``；
    - ``eef16d``：``[left_pos(3), left_quat_xyzw(4), left_gripper_01(1),
      right_pos(3), right_quat_xyzw(4), right_gripper_01(1)]``；
    - ``zeros32``：32D 全零（``pi05_base`` 纯视觉基线测试）。
    """
    if state_format == "zeros32":
        return np.zeros((32,), dtype=np.float32)

    left_pos = np.asarray(obs.left_pos, dtype=np.float64).reshape(3)
    right_pos = np.asarray(obs.right_pos, dtype=np.float64).reshape(3)
    left_q = np.asarray(obs.left_quat_xyzw, dtype=np.float64).reshape(4)
    right_q = np.asarray(obs.right_quat_xyzw, dtype=np.float64).reshape(4)
    left_g = np.array([float(obs.left_gripper_01)], dtype=np.float32)
    right_g = np.array([float(obs.right_gripper_01)], dtype=np.float32)

    if state_format in CANONICAL_STATE_FORMATS:
        T_B_wl = make_se3(quat_xyzw_to_rotmat(left_q), left_pos)
        T_B_wr = make_se3(quat_xyzw_to_rotmat(right_q), right_pos)
        T_B_El = T_B_wl @ get_autolife_T_robot_from_e_star("left", reference=reference)
        T_B_Er = T_B_wr @ get_autolife_T_robot_from_e_star("right", reference=reference)
        if state_format == "canonical_c_e_star_20d":
            T_BC = resolve_head_camera_pose_from_obs(
                obs,
                T_B_C_robot=T_B_C_robot,
                neck_deg_fallback=neck_deg_fallback,
                leg_waist_deg_fallback=leg_waist_deg_fallback,
                require_full_head_pose=require_full_head_pose,
            )
            inv_T_BC = invert_se3(T_BC)
            T_state_l = inv_T_BC @ T_B_El
            T_state_r = inv_T_BC @ T_B_Er
        else:
            T_state_l = np.eye(4, dtype=np.float64)
            T_state_r = invert_se3(T_B_El) @ T_B_Er

        vec = np.concatenate(
            [
                T_state_l[:3, 3].astype(np.float32),
                rotmat_to_rot6d_col_major(T_state_l[:3, :3]).astype(np.float32),
                left_g,
                T_state_r[:3, 3].astype(np.float32),
                rotmat_to_rot6d_col_major(T_state_r[:3, :3]).astype(np.float32),
                right_g,
            ]
        )
        return np.ascontiguousarray(vec, dtype=np.float32)

    if state_format == "eef20d":
        left_r6 = rotmat_to_rot6d_col_major(quat_xyzw_to_rotmat(left_q)).astype(np.float32)
        right_r6 = rotmat_to_rot6d_col_major(quat_xyzw_to_rotmat(right_q)).astype(np.float32)
        vec = np.concatenate(
            [
                left_pos.astype(np.float32),
                left_r6,
                left_g,
                right_pos.astype(np.float32),
                right_r6,
                right_g,
            ]
        )
        return np.ascontiguousarray(vec, dtype=np.float32)

    if state_format == "eef16d":
        vec = np.concatenate(
            [
                left_pos.astype(np.float32),
                left_q.astype(np.float32),
                left_g,
                right_pos.astype(np.float32),
                right_q.astype(np.float32),
                right_g,
            ]
        )
        return np.ascontiguousarray(vec, dtype=np.float32)

    raise ValueError(f"Unsupported state_format: {state_format!r}")


def evaluate_state_distribution(
    state: Any,
    state_q01: Any,
    state_q99: Any,
    *,
    ood_norm_limit: float = 1.15,
) -> dict[str, Any]:
    """对照训练集 ``[q01, q99]`` 分位数检查策略 ``observation.state``。

    LeRobot ``PI05Policy`` 的 QUANTILES 归一化把 ``[q01, q99]`` 线性映射到 ``[-1, +1]``，
    再裁剪到 ``[-1, +1]`` 并做 256 档离散化。任一维 ``|norm| > ood_norm_limit`` 都会饱和到
    边界档，说明起始姿态分布外（例如待机半闭夹爪 ``0.48`` -> ``norm = -1.92``）。
    """
    s = np.asarray(state, dtype=np.float64).reshape(-1)
    q01 = np.asarray(state_q01, dtype=np.float64).reshape(-1)
    q99 = np.asarray(state_q99, dtype=np.float64).reshape(-1)
    if s.shape != q01.shape or s.shape != q99.shape:
        raise ValueError(
            f"State/quantile shape mismatch: state={s.shape}, q01={q01.shape}, q99={q99.shape}"
        )
    limit = float(ood_norm_limit)
    if not math.isfinite(limit) or limit <= 0.0:
        raise ValueError(f"ood_norm_limit must be > 0, got {ood_norm_limit!r}")

    span = np.maximum(q99 - q01, 1e-6)
    norm = 2.0 * (s - q01) / span - 1.0
    names = STATE_20D_DIM_NAMES if s.shape[0] == 20 else tuple(f"d{i}" for i in range(s.shape[0]))
    ood_dims: list[dict[str, Any]] = []
    for idx in range(s.shape[0]):
        nv = float(norm[idx])
        if abs(nv) > limit:
            ood_dims.append(
                {
                    "index": idx,
                    "name": names[idx],
                    "value": round(float(s[idx]), 4),
                    "q01": round(float(q01[idx]), 4),
                    "q99": round(float(q99[idx]), 4),
                    "norm": round(nv, 3),
                }
            )
    return {
        "in_distribution": len(ood_dims) == 0,
        "ood_norm_limit": limit,
        "max_abs_norm": round(float(np.max(np.abs(norm))), 4) if norm.size > 0 else 0.0,
        "norm": [round(float(v), 4) for v in norm.tolist()],
        "ood_dims": ood_dims,
    }
