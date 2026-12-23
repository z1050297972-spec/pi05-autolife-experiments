"""方案 A 单步增量 ↔ 50 步块锚定增量（chunk-anchored）双向 ``SE(3)`` 组合与逆分解（纯 NumPy）。

- 硬盘 Parquet 存单步增量 ``Delta_T(t -> t+1)``；
- 训练读窗与真机执行统一使用块锚定增量 ``Delta_T(t0 -> t0+k+1)``，消除多步积分漂移；
- 夹爪通道 ``[9]`` / ``[19]`` 为绝对目标值，原样透传不叠加。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from relative_pose.gripper_norm import ARM_OFFSETS, parse_gripper_01
from relative_pose.local_action_delta import (
    compute_local_delta_se3,
    pack_bimanual_action_20d,
    unpack_bimanual_action_20d,
)
from se3_math.rot6d import rot6d_col_major_to_rotmat
from se3_math.validators import reject_booleans


def _parse_actions_array(actions: Any, name: str) -> np.ndarray:
    if isinstance(actions, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a MaskedArray.")
    reject_booleans(actions, name)
    raw = actions if isinstance(actions, np.ndarray) else np.asarray(actions)
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"{name} must have real numeric dtype, got {raw.dtype}.")
    arr = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr


def _compose_single_chunk(step_chunk: np.ndarray, *, clip_gripper: bool) -> np.ndarray:
    out = np.empty((step_chunk.shape[0], 20), dtype=np.float64)
    for offset, side in zip(ARM_OFFSETS, ("left", "right")):
        R = np.eye(3, dtype=np.float64)
        t = np.zeros(3, dtype=np.float64)
        for k, row in enumerate(step_chunk):
            t = t + R @ row[offset : offset + 3]
            R = R @ rot6d_col_major_to_rotmat(row[offset + 3 : offset + 9])
            out[k, offset : offset + 3] = t
            out[k, offset + 3 : offset + 6] = R[:, 0]
            out[k, offset + 6 : offset + 9] = R[:, 1]
            out[k, offset + 9], _ = parse_gripper_01(row[offset + 9], f"{side}_gripper", clip=clip_gripper)
    return out


def compose_step_deltas_to_chunk_anchored(step_actions: Any, *, clip_gripper: bool = False) -> np.ndarray:
    """单步增量 ``(K, 20)`` 或 ``(B, K, 20)`` → 块锚定增量（``SE(3)`` 连乘）。"""
    arr = _parse_actions_array(step_actions, "step_actions")
    if arr.ndim == 2:
        if arr.shape[0] < 1 or arr.shape[1] != 20:
            raise ValueError(f"Expected shape (K>=1, 20), got {arr.shape}.")
        return _compose_single_chunk(arr, clip_gripper=clip_gripper)
    if arr.ndim == 3:
        if arr.shape[0] < 1 or arr.shape[1] < 1 or arr.shape[2] != 20:
            raise ValueError(f"Expected shape (B>=1, K>=1, 20), got {arr.shape}.")
        return np.stack([_compose_single_chunk(chunk, clip_gripper=clip_gripper) for chunk in arr])
    raise ValueError(f"Expected 2D (K, 20) or 3D (B, K, 20) step_actions, got shape {arr.shape}.")


def decompose_chunk_anchored_to_step_deltas(
    chunk_actions: Any,
    *,
    clip_gripper: bool = False,
) -> np.ndarray:
    """块锚定增量 ``(K, 20)`` → 单步增量精确逆变换：``dT_step[k] = inv(T_cum[k-1]) @ T_cum[k]``。"""
    arr = _parse_actions_array(chunk_actions, "chunk_actions")
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != 20:
        raise ValueError(f"Expected shape (K>=1, 20), got {arr.shape}.")
    out = np.empty_like(arr, dtype=np.float64)
    prev_l = np.eye(4, dtype=np.float64)
    prev_r = np.eye(4, dtype=np.float64)
    for k in range(arr.shape[0]):
        unpacked = unpack_bimanual_action_20d(arr[k], clip_gripper=clip_gripper)
        cur_l, gl = unpacked["left"]
        cur_r, gr = unpacked["right"]
        dT_l = compute_local_delta_se3(prev_l, cur_l)
        dT_r = compute_local_delta_se3(prev_r, cur_r)
        out[k] = pack_bimanual_action_20d(dT_l, gl, dT_r, gr)
        prev_l = cur_l
        prev_r = cur_r
    return out


__all__ = [
    "compose_step_deltas_to_chunk_anchored",
    "decompose_chunk_anchored_to_step_deltas",
]
