"""双臂 20D 单步局部增量 ↔ 块锚定累计增量双向 SE(3) 连乘与逆差分（纯 NumPy）。"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np

from relative_pose.pose_delta import compute_local_delta_se3
from se3_math import (
    as_real_numeric_array,
    pose9d_col_major_to_se3,
    rot6d_col_major_to_rotmat,
    se3_to_pose9d_col_major,
)

_BIMANUAL_OFFSETS: tuple[int, int] = (0, 10)


def _compose_single_chunk(step_chunk: np.ndarray) -> np.ndarray:
    out = np.empty((step_chunk.shape[0], 20), dtype=np.float64)
    for offset in _BIMANUAL_OFFSETS:
        R = np.eye(3, dtype=np.float64)
        t = np.zeros(3, dtype=np.float64)
        for k, row in enumerate(step_chunk):
            t = t + R @ row[offset : offset + 3]
            R = R @ rot6d_col_major_to_rotmat(row[offset + 3 : offset + 9])
            out[k, offset : offset + 3] = t
            out[k, offset + 3 : offset + 6] = R[:, 0]
            out[k, offset + 6 : offset + 9] = R[:, 1]
            out[k, offset + 9] = row[offset + 9]
    return out


def _decompose_single_chunk(anchored_chunk: np.ndarray) -> np.ndarray:
    out = np.empty((anchored_chunk.shape[0], 20), dtype=np.float64)
    for offset in _BIMANUAL_OFFSETS:
        prev = np.eye(4, dtype=np.float64)
        for k, row in enumerate(anchored_chunk):
            cur = pose9d_col_major_to_se3(row[offset : offset + 9])
            dT = compute_local_delta_se3(prev, cur)
            out[k, offset : offset + 9] = se3_to_pose9d_col_major(dT)
            out[k, offset + 9] = row[offset + 9]
            prev = cur
    return out


def _map_chunks(values: Any, name: str, transform: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    arr = as_real_numeric_array(values, name, dtype=np.float64, copy=False)
    if arr.ndim == 2:
        if arr.shape[0] < 1 or arr.shape[1] != 20:
            raise ValueError(f"Expected shape (K>=1, 20), got {arr.shape}.")
        return transform(arr)
    if arr.ndim == 3:
        if min(arr.shape[:2]) < 1 or arr.shape[2] != 20:
            raise ValueError(f"Expected shape (B>=1, K>=1, 20), got {arr.shape}.")
        return np.stack([transform(chunk) for chunk in arr])
    raise ValueError(f"Expected 2D (K, 20) or 3D (B, K, 20) {name}, got shape {arr.shape}.")


def compose_bimanual_20d_step_to_chunk_anchored(step_actions_20d: Any) -> np.ndarray:
    """单步局部增量 ``(K, 20)`` 或 ``(B, K, 20)`` → 块锚定累计增量（索引 ``9`` 与 ``19`` 标量原样透传为 float64）。"""
    return _map_chunks(step_actions_20d, "step_actions_20d", _compose_single_chunk)


def decompose_bimanual_20d_chunk_to_step_deltas(chunk_actions_20d: Any) -> np.ndarray:
    """块锚定累计增量 ``(K, 20)`` 或 ``(B, K, 20)`` → 单步局部增量逆差分（索引 ``9`` 与 ``19`` 标量原样透传为 float64）。"""
    return _map_chunks(chunk_actions_20d, "chunk_actions_20d", _decompose_single_chunk)


__all__ = [
    "compose_bimanual_20d_step_to_chunk_anchored",
    "decompose_bimanual_20d_chunk_to_step_deltas",
]
