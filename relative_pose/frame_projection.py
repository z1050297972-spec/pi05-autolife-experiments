"""参考系相对位姿投影、初态锚定轨迹投影与双臂相对代数消元（纯 NumPy）。"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from relative_pose.pose_delta import (
    IDENTITY_POSE9D_F32,
    IDENTITY_POSE9D_F64,
    _validate_pose_seq_container,
)
from se3_math import (
    as_real_numeric_array,
    invert_se3,
    rot6d_col_major_to_rotmat_batch,
    validate_se3,
)


def express_pose_in_reference(T_world_ref: Any, T_world_target: Any) -> np.ndarray:
    """将目标位姿投影至参考系：``T_{ref <- target} = inv(T_{world <- ref}) @ T_{world <- target}``。"""
    T_ref = validate_se3(T_world_ref)
    T_tgt = validate_se3(T_world_target)
    if np.array_equal(T_ref, T_tgt):
        return np.eye(4, dtype=np.float64)
    return validate_se3(invert_se3(T_ref) @ T_tgt)


def map_reference_pose_to_world(T_world_ref: Any, T_ref_target: Any) -> np.ndarray:
    """将参考系局部目标位姿映射回世界系：``T_{world <- target} = T_{world <- ref} @ T_{ref <- target}``。"""
    T_ref = validate_se3(T_world_ref)
    T_local = validate_se3(T_ref_target)
    return validate_se3(T_ref @ T_local)


def express_bimanual_in_inter_hand_frame(
    T_world_left: Any,
    T_world_right: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """以左臂坐标系为基准表达双臂位姿，返回 ``(I_4, inv(T_world_left) @ T_world_right)``。"""
    T_l = validate_se3(T_world_left)
    T_r = validate_se3(T_world_right)
    T_rel = np.eye(4, dtype=np.float64) if np.array_equal(T_l, T_r) else validate_se3(invert_se3(T_l) @ T_r)
    return np.eye(4, dtype=np.float64), T_rel


def express_trajectory_from_initial(T_seq: Sequence[Any]) -> list[np.ndarray]:
    """将非空位姿序列投影到首帧坐标系：``[inv(T_0) @ T_t for T_t in T_seq]``（首帧精确为 ``I_4``）。"""
    n = _validate_pose_seq_container(T_seq, min_len=1, name="T_seq")
    T0 = validate_se3(T_seq[0])
    inv_T0 = invert_se3(T0)
    out: list[np.ndarray] = [np.eye(4, dtype=np.float64)]
    for t in range(1, n):
        Tt = validate_se3(T_seq[t])
        out.append(np.eye(4, dtype=np.float64) if np.array_equal(Tt, T0) else validate_se3(inv_T0 @ Tt))
    return out


def transform_bimanual_20d_to_inter_hand(
    states_20d: Any,
    *,
    dtype: Any = np.float32,
) -> np.ndarray:
    """将 ``(N, 20)`` 双臂相对公共参考系的位姿向量代数消元为左臂基准相对表示，原样保留索引 ``9`` 与 ``19``。"""
    try:
        out_dtype = np.dtype(dtype)
    except TypeError as exc:
        raise ValueError(f"Invalid target dtype {dtype!r}.") from exc
    if out_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        raise ValueError(f"dtype must be float32 or float64, got {out_dtype}.")

    raw = as_real_numeric_array(states_20d, "states_20d", ndim=2, dtype=None, copy=False)
    if raw.shape[0] < 1 or raw.shape[1] != 20:
        raise ValueError(f"Expected non-empty (N, 20) states_20d, got shape={raw.shape}.")
    src_typed = raw.astype(out_dtype, copy=False)
    if not np.all(np.isfinite(src_typed)):
        raise ValueError("Non-finite values in states_20d.")

    arr64 = raw.astype(np.float64, copy=False)
    if not np.all(np.isfinite(arr64)):
        raise ValueError("Non-finite values in states_20d.")

    p_l = arr64[:, 0:3]
    R_l = rot6d_col_major_to_rotmat_batch(arr64[:, 3:9])
    p_r = arr64[:, 10:13]
    R_r = rot6d_col_major_to_rotmat_batch(arr64[:, 13:19])

    R_l_T = np.swapaxes(R_l, -1, -2)
    R_rel = np.matmul(R_l_T, R_r)
    p_rel = np.einsum("nij,nj->ni", R_l_T, p_r - p_l)

    eye3 = np.eye(3, dtype=np.float64)
    ortho_err = np.linalg.norm(np.matmul(np.swapaxes(R_rel, -1, -2), R_rel) - eye3, axis=(-2, -1))
    dets = np.linalg.det(R_rel)
    if np.any(ortho_err > 1e-10) or np.any(np.abs(dets - 1.0) > 1e-10):
        raise ValueError(
            f"Relative rotation failed SO(3) check: max_ortho_err={float(np.max(ortho_err)):.3e}"
        )

    identity_9d = IDENTITY_POSE9D_F32 if out_dtype == np.dtype(np.float32) else IDENTITY_POSE9D_F64
    out = np.empty((raw.shape[0], 20), dtype=out_dtype)
    out[:, 0:9] = identity_9d[None, :]
    out[:, 9] = src_typed[:, 9]
    out[:, 10:13] = p_rel.astype(out_dtype)
    out[:, 13:16] = R_rel[:, :, 0].astype(out_dtype)
    out[:, 16:19] = R_rel[:, :, 1].astype(out_dtype)
    out[:, 19] = src_typed[:, 19]
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite values generated in inter-hand 20D projection.")
    return out


__all__ = [
    "express_bimanual_in_inter_hand_frame",
    "express_pose_in_reference",
    "express_trajectory_from_initial",
    "map_reference_pose_to_world",
    "transform_bimanual_20d_to_inter_hand",
]
