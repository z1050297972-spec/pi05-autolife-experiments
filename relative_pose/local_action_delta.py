"""世界系 ``E*`` 轨迹 → 局部相对 ``SE(3)`` 动作与 20D 双臂编解码（纯 NumPy）。

约定：
- 局部增量 ``Delta_T(t -> t+k) = inv(T_{ref <- E*}(t)) @ T_{ref <- E*}(t+k)``，对任意固定世界/底座
  刚体变换左乘严格不变；
- 20D 动作结构：``[左9D局部增量, 左绝对夹爪, 右9D局部增量, 右绝对夹爪]``，旋转采用列优先 rot6d。
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from relative_pose.contract_20d import ArmSide
from relative_pose.gripper_norm import parse_gripper_01
from se3_math.se3_transform import (
    invert_validated_se3,
    pose9d_col_major_to_se3,
    se3_to_pose9d_col_major,
    validate_se3,
)
from se3_math.validators import as_finite_int, as_float_array


def compute_local_delta_se3(T_ref_E_from: Any, T_ref_E_to: Any) -> np.ndarray:
    """计算 ``E*`` 局部相对 ``SE(3)`` 增量：``Delta_T = inv(T_{ref <- E*}(t)) @ T_{ref <- E*}(t+k)``。"""
    T0 = validate_se3(T_ref_E_from)
    T1 = validate_se3(T_ref_E_to)
    return validate_se3(invert_validated_se3(T0) @ T1)


def pack_bimanual_action_20d(
    dT_left: Any,
    g_left_01: float,
    dT_right: Any,
    g_right_01: float,
    *,
    clip_gripper: bool = False,
) -> np.ndarray:
    """打包 20 维双臂动作：``[左9D相对增量, 左绝对夹爪, 右9D相对增量, 右绝对夹爪]``。"""
    p_l = se3_to_pose9d_col_major(dT_left)
    p_r = se3_to_pose9d_col_major(dT_right)
    gl, _ = parse_gripper_01(g_left_01, "g_left_01", clip=clip_gripper)
    gr, _ = parse_gripper_01(g_right_01, "g_right_01", clip=clip_gripper)
    out = np.empty(20, dtype=np.float64)
    out[0:9] = p_l
    out[9] = gl
    out[10:19] = p_r
    out[19] = gr
    return out


def unpack_bimanual_action_20d(
    action_20d: Any,
    *,
    clip_gripper: bool = False,
    eps: float = 1e-8,
    norm_eps: float | None = None,
    collinear_eps: float | None = None,
) -> dict[ArmSide, tuple[np.ndarray, float]]:
    """拆包 20D 双臂动作并经双阈值 Gram-Schmidt 正交化，返回 ``{'left': (dT_l, g_l), 'right': (dT_r, g_r)}``。"""
    arr = as_float_array(action_20d, (20,), "action_20d")
    dT_l = pose9d_col_major_to_se3(arr[0:9], eps=eps, norm_eps=norm_eps, collinear_eps=collinear_eps)
    gl, _ = parse_gripper_01(arr[9], "left_gripper", clip=clip_gripper)
    dT_r = pose9d_col_major_to_se3(arr[10:19], eps=eps, norm_eps=norm_eps, collinear_eps=collinear_eps)
    gr, _ = parse_gripper_01(arr[19], "right_gripper", clip=clip_gripper)
    return {"left": (dT_l, gl), "right": (dT_r, gr)}


def encode_trajectory_step_actions_20d(
    T_W_El: Sequence[np.ndarray] | np.ndarray,
    g_l_01: Sequence[float] | np.ndarray,
    T_W_Er: Sequence[np.ndarray] | np.ndarray,
    g_r_01: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """将整条规范指尖轨迹编码为方案 A 硬盘单步增量 ``(L, 20)``：末帧补 ``I_4 + g_{L-1}``。"""
    L = len(T_W_El)
    if L < 2 or not (len(T_W_Er) == len(g_l_01) == len(g_r_01) == L):
        raise ValueError(f"Expected matching trajectory lengths >= 2, got L={L}.")
    Tl = [validate_se3(T) for T in T_W_El]
    Tr = [validate_se3(T) for T in T_W_Er]
    actions = np.empty((L, 20), dtype=np.float64)
    for t in range(L):
        tn = min(t + 1, L - 1)
        dT_l = compute_local_delta_se3(Tl[t], Tl[tn])
        dT_r = compute_local_delta_se3(Tr[t], Tr[tn])
        actions[t] = pack_bimanual_action_20d(dT_l, g_l_01[tn], dT_r, g_r_01[tn])
    return actions


def encode_chunk_anchored_actions_20d(
    T_W_El: Sequence[np.ndarray] | np.ndarray,
    g_l_01: Sequence[float] | np.ndarray,
    T_W_Er: Sequence[np.ndarray] | np.ndarray,
    g_r_01: Sequence[float] | np.ndarray,
    *,
    start_idx: int,
    chunk_size: int = 50,
) -> np.ndarray:
    """从轨迹起点 ``start_idx`` 直接编码 ``chunk_size`` 步块锚定累计增量 ``Delta_T(t0 -> min(t0+k+1, L-1))``。"""
    L = len(T_W_El)
    if L < 2 or not (len(T_W_Er) == len(g_l_01) == len(g_r_01) == L):
        raise ValueError(f"Expected matching trajectory lengths >= 2, got L={L}.")
    t0 = as_finite_int(start_idx, "start_idx")
    if not (0 <= t0 < L):
        raise ValueError(f"Invalid start_idx={start_idx!r} for L={L}.")
    K = as_finite_int(chunk_size, "chunk_size")
    if K < 1:
        raise ValueError(f"Invalid chunk_size={chunk_size!r}.")
    T0_l = validate_se3(T_W_El[t0])
    T0_r = validate_se3(T_W_Er[t0])
    out = np.empty((K, 20), dtype=np.float64)
    for k in range(K):
        tk = min(t0 + k + 1, L - 1)
        dT_l = compute_local_delta_se3(T0_l, T_W_El[tk])
        dT_r = compute_local_delta_se3(T0_r, T_W_Er[tk])
        out[k] = pack_bimanual_action_20d(dT_l, g_l_01[tk], dT_r, g_r_01[tk])
    return out


__all__ = [
    "compute_local_delta_se3",
    "encode_chunk_anchored_actions_20d",
    "encode_trajectory_step_actions_20d",
    "pack_bimanual_action_20d",
    "unpack_bimanual_action_20d",
]
