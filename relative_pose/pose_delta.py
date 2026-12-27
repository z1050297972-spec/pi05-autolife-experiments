"""局部相对 SE(3) 位姿增量计算与列优先 9D 增量序列编码（纯 NumPy）。"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from se3_math import (
    as_finite_int,
    as_positive_int,
    freeze_array,
    invert_se3,
    se3_to_pose9d_col_major,
    validate_se3,
)

IDENTITY_POSE9D_F32: np.ndarray = freeze_array(
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    dtype=np.float32,
)
IDENTITY_POSE9D_F64: np.ndarray = freeze_array(
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    dtype=np.float64,
)


def _validate_pose_seq_container(T_seq: Any, *, min_len: int, name: str = "T_seq") -> int:
    if isinstance(T_seq, (str, bytes, bytearray, Mapping, np.ma.MaskedArray)):
        raise ValueError(f"{name} must be a sequence of 4x4 SE(3) matrices, got {type(T_seq).__name__}.")
    if isinstance(T_seq, np.ndarray):
        if T_seq.ndim != 3 or T_seq.shape[1:] != (4, 4):
            raise ValueError(f"{name} ndarray must have shape (L, 4, 4), got {T_seq.shape}.")
    elif not (hasattr(T_seq, "__len__") and hasattr(T_seq, "__getitem__")):
        raise ValueError(f"{name} must be an indexable sequence of 4x4 SE(3) matrices.")
    n = len(T_seq)
    if n < min_len:
        raise ValueError(f"Expected {name} length >= {min_len}, got {n}.")
    return n


def compute_local_delta_se3(T_ref_from: Any, T_ref_to: Any) -> np.ndarray:
    """计算局部右乘相对变换 ``Delta_T = inv(T_ref_from) @ T_ref_to``。"""
    T0 = validate_se3(T_ref_from)
    T1 = validate_se3(T_ref_to)
    if np.array_equal(T0, T1):
        return np.eye(4, dtype=np.float64)
    return validate_se3(invert_se3(T0) @ T1)


def encode_step_deltas_pose9d(T_seq: Sequence[Any]) -> np.ndarray:
    """将长度 ``L >= 2`` 的 SE(3) 轨迹编码为 ``(L, 9)`` 单步局部增量，末帧置为 ``IDENTITY_POSE9D_F64``。"""
    L = _validate_pose_seq_container(T_seq, min_len=2, name="T_seq")
    poses = [validate_se3(T_seq[t]) for t in range(L)]
    out = np.empty((L, 9), dtype=np.float64)
    for t in range(L - 1):
        out[t] = se3_to_pose9d_col_major(compute_local_delta_se3(poses[t], poses[t + 1]))
    out[L - 1] = IDENTITY_POSE9D_F64
    return out


def encode_chunk_anchored_deltas_pose9d(
    T_seq: Sequence[Any],
    *,
    start_idx: int,
    chunk_size: int = 50,
) -> np.ndarray:
    """从锚点帧 ``start_idx`` 编码 ``chunk_size`` 步块锚定局部增量 ``Delta_T(t0 -> min(t0+k+1, L-1))``。"""
    L = _validate_pose_seq_container(T_seq, min_len=2, name="T_seq")
    t0 = as_finite_int(start_idx, "start_idx")
    if not (0 <= t0 < L):
        raise ValueError(f"Invalid start_idx={start_idx!r} for trajectory length L={L}.")
    K = as_positive_int(chunk_size, "chunk_size")

    T0 = validate_se3(T_seq[t0])
    max_tk = min(t0 + K, L - 1)
    cached_pose9d: dict[int, np.ndarray] = {}
    for tk in range(t0 + 1, max_tk + 1):
        dT = compute_local_delta_se3(T0, T_seq[tk])
        cached_pose9d[tk] = se3_to_pose9d_col_major(dT)
    if t0 == L - 1:
        cached_pose9d[t0] = np.array(IDENTITY_POSE9D_F64, dtype=np.float64, copy=True)

    out = np.empty((K, 9), dtype=np.float64)
    for k in range(K):
        tk = min(t0 + k + 1, L - 1)
        out[k] = cached_pose9d[tk]
    return out


__all__ = [
    "IDENTITY_POSE9D_F32",
    "IDENTITY_POSE9D_F64",
    "compute_local_delta_se3",
    "encode_chunk_anchored_deltas_pose9d",
    "encode_step_deltas_pose9d",
]
