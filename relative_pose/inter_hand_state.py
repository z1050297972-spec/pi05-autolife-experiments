"""双爪相对状态代数消元：``umi_ego`` 头摄相对 20D → ``umi`` 双爪相对 20D（纯 NumPy）。

数学恒等式：
``T_{E*_L <- E*_R} = inv(T_{C <- E*_L}) @ T_{C <- E*_R} = inv(T_{W <- E*_L}) @ T_{W <- E*_R}``，
头摄位姿 ``T_{W <- C}`` 与手眼外参 ``T_{head <- C}`` 在代数上严格抵消。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from se3_math.rot6d import rot6d_col_major_to_rotmat_batch
from se3_math.validators import reject_booleans

# 9D 位姿 [p(3), R 第 0 列(3), R 第 1 列(3)] 的单位元
IDENTITY_POSE9D_F32: np.ndarray = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
IDENTITY_POSE9D_F32.setflags(write=False)
IDENTITY_POSE9D_F64: np.ndarray = IDENTITY_POSE9D_F32.astype(np.float64)
IDENTITY_POSE9D_F64.setflags(write=False)


def transform_state_umi_ego_to_umi(states_ego: Any) -> np.ndarray:
    """将 ``(N, 20)`` 的 ``canonical_c_e_star_20d`` 状态转换为 ``canonical_inter_hand_e_star_20d``。

    左爪 ``[0:9]`` 置为精确 ``I_4``（保留 ``g_L``）；右爪 ``[10:19]`` 置为
    ``T_{E*_L <- E*_R} = inv(T_{C <- E*_L}) @ T_{C <- E*_R}``（保留 ``g_R``）。
    """
    if isinstance(states_ego, np.ma.MaskedArray):
        raise ValueError("states_ego must not be a MaskedArray.")
    reject_booleans(states_ego, "states_ego")
    raw = states_ego if isinstance(states_ego, np.ndarray) else np.asarray(states_ego)
    if raw.dtype == np.bool_ or raw.dtype.kind not in ("i", "u", "f"):
        raise ValueError(f"states_ego must have real numeric dtype, got {raw.dtype}.")
    s = raw.astype(np.float32, copy=False)
    if s.ndim != 2 or s.shape[1] != 20 or s.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N, 20) states, got shape={s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite values in source observation.state.")

    p_l = s[:, 0:3].astype(np.float64)
    R_l = rot6d_col_major_to_rotmat_batch(s[:, 3:9])
    p_r = s[:, 10:13].astype(np.float64)
    R_r = rot6d_col_major_to_rotmat_batch(s[:, 13:19])

    R_l_T = np.swapaxes(R_l, -1, -2)
    R_rel = np.matmul(R_l_T, R_r)
    p_rel = np.einsum("nij,nj->ni", R_l_T, p_r - p_l)

    eye3 = np.eye(3, dtype=np.float64)
    ortho_err = np.linalg.norm(np.matmul(np.swapaxes(R_rel, -1, -2), R_rel) - eye3, axis=(-2, -1))
    dets = np.linalg.det(R_rel)
    if np.any(ortho_err > 1e-10) or np.any(np.abs(dets - 1.0) > 1e-10):
        raise ValueError(
            f"Relative rotation T_{{E*_L<-E*_R}} failed SO(3) check: "
            f"max_ortho_err={float(np.max(ortho_err)):.3e}"
        )

    out = np.empty((s.shape[0], 20), dtype=np.float32)
    out[:, 0:9] = IDENTITY_POSE9D_F32[None, :]
    out[:, 9] = s[:, 9]
    out[:, 10:13] = p_rel.astype(np.float32)
    out[:, 13:16] = R_rel[:, :, 0].astype(np.float32)
    out[:, 16:19] = R_rel[:, :, 1].astype(np.float32)
    out[:, 19] = s[:, 19]
    if not np.all(np.isfinite(out)):
        raise ValueError("Non-finite values generated in pure UMI observation.state.")
    return out


__all__ = [
    "IDENTITY_POSE9D_F32",
    "IDENTITY_POSE9D_F64",
    "transform_state_umi_ego_to_umi",
]
