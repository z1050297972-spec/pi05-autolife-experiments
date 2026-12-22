"""20D 双臂动作的 SE(3) 运算：单步增量 ↔ 块锚定增量（方案 A 核心，纯 numpy）。

- Parquet 存单步增量 ``ΔT(t → t+1)``（末帧补 ``I_4``，等价原地保持）；
- 训练读窗与真机执行统一使用块锚定增量 ``ΔT(t0 → t0+k+1)``，消除 50 步误差累积；
- 夹爪通道 ``[9]`` / ``[19]`` 为绝对目标值，原样透传不叠加。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from common.geometry import as_finite_float, reject_booleans, rot6d_col_major_to_rotmat

ARM_OFFSETS: tuple[int, int] = (0, 10)  # 左臂 [0:10]，右臂 [10:20]


def parse_gripper_01(value: Any, name: str, *, clip: bool = False) -> tuple[float, bool]:
    """校验绝对夹爪值 ∈ [0, 1]；``clip=True`` 时截断并返回 ``(值, 是否截断)``。"""
    reject_booleans(value, name)
    if not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number, got {type(value).__name__}.")
    fv = as_finite_float(value, name)
    if 0.0 <= fv <= 1.0:
        return fv, False
    if clip:
        return min(1.0, max(0.0, fv)), True
    raise ValueError(f"{name} must be in [0, 1], got {fv!r}.")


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
    """单步增量 ``(K, 20)`` 或 ``(B, K, 20)`` → 块锚定增量（SE(3) 连乘）。"""
    reject_booleans(step_actions, "step_actions")
    try:
        arr = np.asarray(step_actions, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"step_actions must be numeric: {exc}") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError("step_actions contains non-finite values.")
    if arr.ndim == 2:
        if arr.shape[0] < 1 or arr.shape[1] != 20:
            raise ValueError(f"Expected shape (K>=1, 20), got {arr.shape}.")
        return _compose_single_chunk(arr, clip_gripper=clip_gripper)
    if arr.ndim == 3:
        if arr.shape[0] < 1 or arr.shape[1] < 1 or arr.shape[2] != 20:
            raise ValueError(f"Expected shape (B>=1, K>=1, 20), got {arr.shape}.")
        return np.stack([_compose_single_chunk(chunk, clip_gripper=clip_gripper) for chunk in arr])
    raise ValueError(f"Expected 2D (K, 20) or 3D (B, K, 20) step_actions, got shape {arr.shape}.")
