"""Stage 3 20D 双臂相对 SE(3) 动作编解码、方案 A 逆分解与 AutoLife 手腕推理还原。"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from common.action import parse_gripper_01
from common.geometry import (
    as_float_array,
    reject_booleans,
    rot6d_col_major_to_rotmat,
    rotmat_to_rot6d_col_major,
    so3_orthogonality_metrics,
)
from stage_2 import orientation as s21
from stage_2 import se3_alignment as s23

ArmSide = s21.ArmSide
ActionRepresentation = Literal["chunk_anchored", "step_delta"]

DEFAULT_PIKA_MAX_OPEN_M = 0.0967


# ---------------------------------------------------------------------------
# 夹爪归一化与列优先 9D 位姿 <-> SE(3)
# ---------------------------------------------------------------------------


def normalize_gripper_01(
    distance_m: float,
    *,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
    min_close_m: float = 0.0,
    clip: bool = True,
) -> float:
    """将物理夹爪开度（米）线性归一化到绝对开合度 g ∈ [0, 1]（0=全闭，1=全开）。"""
    d = s23._parse_finite_scalar(distance_m, "distance_m")
    hi = s23._parse_finite_scalar(max_open_m, "max_open_m")
    lo = s23._parse_finite_scalar(min_close_m, "min_close_m")
    if hi <= lo:
        raise ValueError(f"max_open_m ({hi}) must be strictly greater than min_close_m ({lo}).")
    g = (d - lo) / (hi - lo)
    if clip:
        return min(1.0, max(0.0, g))
    if not (0.0 <= g <= 1.0):
        raise ValueError(f"Normalized gripper {g} outside [0, 1] for distance_m={d}.")
    return g


def se3_to_pose9d_col_major(T: Any) -> np.ndarray:
    """将 4x4 SE(3) 打包为 9D [dx, dy, dz, r00, r10, r20, r01, r11, r21]。"""
    Tm = s23.validate_se3(T)
    return np.concatenate([Tm[:3, 3], rotmat_to_rot6d_col_major(Tm[:3, :3])]).astype(np.float64)


def pose9d_col_major_to_se3(pose9d: Any, *, eps: float = 1e-8) -> np.ndarray:
    """将 9D（可含预测噪声）经 Gram-Schmidt 还原为严格 4x4 SE(3)。"""
    v = as_float_array(pose9d, (9,), "pose9d")
    Rm = rot6d_col_major_to_rotmat(v[3:9], eps=eps)
    return s23.make_se3(Rm, v[0:3])


# ---------------------------------------------------------------------------
# E* 局部相对 SE(3) 增量编码、20D 打包/拆包、方案 A 逆分解与 AutoLife 推理还原
# ---------------------------------------------------------------------------


def compute_local_delta_se3(T_ref_E_from: Any, T_ref_E_to: Any) -> np.ndarray:
    """计算 E* 局部相对 SE(3) 增量：Delta_T = inv(T_{ref <- E*}(t)) @ T_{ref <- E*}(t+k)。"""
    T0 = s23.validate_se3(T_ref_E_from)
    T1 = s23.validate_se3(T_ref_E_to)
    return s23.validate_se3(s23.invert_se3(T0) @ T1)


def pack_bimanual_action_20d(
    dT_left: Any,
    g_left_01: float,
    dT_right: Any,
    g_right_01: float,
    *,
    clip_gripper: bool = False,
) -> np.ndarray:
    """打包 20 维双臂动作：[左9D相对增量, 左绝对夹爪, 右9D相对增量, 右绝对夹爪]。"""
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
) -> dict[ArmSide, tuple[np.ndarray, float]]:
    """拆包 20 维双臂动作并对两臂 6D 旋转做 Gram-Schmidt 正交化，返回 {'left': (dT_l, g_l), 'right': (dT_r, g_r)}。"""
    arr = as_float_array(action_20d, (20,), "action_20d")
    dT_l = pose9d_col_major_to_se3(arr[0:9], eps=eps)
    gl, _ = parse_gripper_01(arr[9], "left_gripper", clip=clip_gripper)
    dT_r = pose9d_col_major_to_se3(arr[10:19], eps=eps)
    gr, _ = parse_gripper_01(arr[19], "right_gripper", clip=clip_gripper)
    return {"left": (dT_l, gl), "right": (dT_r, gr)}


def encode_trajectory_step_actions_20d(
    T_W_El: list[np.ndarray] | np.ndarray,
    g_l_01: list[float] | np.ndarray,
    T_W_Er: list[np.ndarray] | np.ndarray,
    g_r_01: list[float] | np.ndarray,
) -> np.ndarray:
    """将整条规范指尖轨迹编码为方案 A 硬盘单步增量 (L, 20)：t 行为 Delta_T(t->t+1) + g_{t+1}，末帧为 I_4 + g_{L-1}。"""
    L = len(T_W_El)
    if L < 2 or not (len(T_W_Er) == len(g_l_01) == len(g_r_01) == L):
        raise ValueError(f"Expected matching trajectory lengths >= 2, got L={L}.")
    Tl = [s23.validate_se3(T) for T in T_W_El]
    Tr = [s23.validate_se3(T) for T in T_W_Er]
    actions = np.empty((L, 20), dtype=np.float64)
    for t in range(L):
        tn = min(t + 1, L - 1)
        dT_l = compute_local_delta_se3(Tl[t], Tl[tn])
        dT_r = compute_local_delta_se3(Tr[t], Tr[tn])
        actions[t] = pack_bimanual_action_20d(dT_l, g_l_01[tn], dT_r, g_r_01[tn])
    return actions


def encode_chunk_anchored_actions_20d(
    T_W_El: list[np.ndarray] | np.ndarray,
    g_l_01: list[float] | np.ndarray,
    T_W_Er: list[np.ndarray] | np.ndarray,
    g_r_01: list[float] | np.ndarray,
    *,
    start_idx: int,
    chunk_size: int = 50,
) -> np.ndarray:
    """从轨迹起点 t0 直接编码 K 步 chunk-anchored 累计增量 Delta_T(t0 -> min(t0+k+1, L-1)) + 绝对 g。"""
    L = len(T_W_El)
    if L < 2 or not (len(T_W_Er) == len(g_l_01) == len(g_r_01) == L):
        raise ValueError(f"Expected matching trajectory lengths >= 2, got L={L}.")
    if isinstance(start_idx, bool) or not isinstance(start_idx, int) or not (0 <= start_idx < L):
        raise ValueError(f"Invalid start_idx={start_idx!r} for L={L}.")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"Invalid chunk_size={chunk_size!r}.")
    T0_l = s23.validate_se3(T_W_El[start_idx])
    T0_r = s23.validate_se3(T_W_Er[start_idx])
    out = np.empty((chunk_size, 20), dtype=np.float64)
    for k in range(chunk_size):
        tk = min(start_idx + k + 1, L - 1)
        dT_l = compute_local_delta_se3(T0_l, T_W_El[tk])
        dT_r = compute_local_delta_se3(T0_r, T_W_Er[tk])
        out[k] = pack_bimanual_action_20d(dT_l, g_l_01[tk], dT_r, g_r_01[tk])
    return out


def decompose_chunk_anchored_to_step_deltas(
    chunk_actions: Any,
    *,
    clip_gripper: bool = False,
) -> np.ndarray:
    """chunk-anchored -> 单步增量精确逆变换：dT_step[k] = inv(T_cum[k-1]) @ T_cum[k]（支持 (K, 20)）。"""
    reject_booleans(chunk_actions, "chunk_actions")
    try:
        arr = np.asarray(chunk_actions, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"chunk_actions must be numeric: {exc}") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError("chunk_actions contains non-finite values.")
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


def apply_action_20d_to_autolife_wrists(
    T_B_robot_left_anchor: Any,
    T_B_robot_right_anchor: Any,
    action_20d: Any,
    *,
    reference: str = "pad_bbox_center",
    T_robot_E_left: Any | None = None,
    T_robot_E_right: Any | None = None,
    clip_gripper: bool = True,
) -> dict[ArmSide, dict[str, Any]]:
    """单步推理还原：20D 模型输出 -> Gram-Schmidt 正交化 -> Stage 2.3 SE(3) 相似变换 -> AutoLife 目标手腕与指尖位姿。"""
    unpacked = unpack_bimanual_action_20d(action_20d, clip_gripper=clip_gripper)
    anchors = {
        "left": s23.validate_se3(T_B_robot_left_anchor),
        "right": s23.validate_se3(T_B_robot_right_anchor),
    }
    T_res = {
        "left": (
            s23.get_autolife_canonical_transform("left", reference=reference)
            if T_robot_E_left is None
            else s23.validate_se3(T_robot_E_left)
        ),
        "right": (
            s23.get_autolife_canonical_transform("right", reference=reference)
            if T_robot_E_right is None
            else s23.validate_se3(T_robot_E_right)
        ),
    }
    result: dict[ArmSide, dict[str, Any]] = {}
    for side in ("left", "right"):
        dT, g_abs = unpacked[side]
        T_re = T_res[side]
        T_B_w_cmd = s23.apply_canonical_delta_to_autolife_wrist(
            anchors[side], dT, side, T_robot_E=T_re, reference=reference
        )
        T_B_E_cmd = s23.autolife_wrist_to_canonical(T_B_w_cmd, side, T_robot_E=T_re, reference=reference)
        result[side] = {
            "T_B_robot_cmd": T_B_w_cmd,
            "T_B_E_cmd": T_B_E_cmd,
            "delta_T_E": dT,
            "gripper_01": g_abs,
            "so3_metrics": so3_orthogonality_metrics(dT[:3, :3]),
        }
    return result


def rollout_action_chunk_on_autolife(
    T_B_robot_left_start: Any,
    T_B_robot_right_start: Any,
    actions_20d: Any,
    *,
    representation: ActionRepresentation = "chunk_anchored",
    reference: str = "pad_bbox_center",
    T_robot_E_left: Any | None = None,
    T_robot_E_right: Any | None = None,
    clip_gripper: bool = True,
) -> dict[ArmSide, dict[str, Any]]:
    """按 chunk_anchored 或 step_delta 语义在 AutoLife 310 手腕系上完整还原多步轨迹。

    返回的轨迹长度为 K+1（索引 0 为起点，索引 k+1 为执行第 k 步后的目标位姿）。
    """
    if representation not in ("chunk_anchored", "step_delta"):
        raise ValueError(f"Unsupported representation={representation!r}; expected 'chunk_anchored' or 'step_delta'.")
    reject_booleans(actions_20d, "actions_20d")
    arr = np.asarray(actions_20d, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] != 20:
        raise ValueError(f"Expected actions_20d shape (K>=1, 20), got {arr.shape}.")

    T_l0 = s23.validate_se3(T_B_robot_left_start)
    T_r0 = s23.validate_se3(T_B_robot_right_start)
    T_re_l = (
        s23.get_autolife_canonical_transform("left", reference=reference)
        if T_robot_E_left is None
        else s23.validate_se3(T_robot_E_left)
    )
    T_re_r = (
        s23.get_autolife_canonical_transform("right", reference=reference)
        if T_robot_E_right is None
        else s23.validate_se3(T_robot_E_right)
    )

    out: dict[ArmSide, dict[str, Any]] = {
        "left": {
            "T_B_robot": [T_l0],
            "T_B_E": [s23.autolife_wrist_to_canonical(T_l0, "left", T_robot_E=T_re_l)],
            "gripper_01": [],
            "max_orth_err": 0.0,
            "max_det_err": 0.0,
        },
        "right": {
            "T_B_robot": [T_r0],
            "T_B_E": [s23.autolife_wrist_to_canonical(T_r0, "right", T_robot_E=T_re_r)],
            "gripper_01": [],
            "max_orth_err": 0.0,
            "max_det_err": 0.0,
        },
    }

    cur_l, cur_r = T_l0, T_r0
    for k in range(arr.shape[0]):
        base_l = T_l0 if representation == "chunk_anchored" else cur_l
        base_r = T_r0 if representation == "chunk_anchored" else cur_r
        step = apply_action_20d_to_autolife_wrists(
            base_l,
            base_r,
            arr[k],
            reference=reference,
            T_robot_E_left=T_re_l,
            T_robot_E_right=T_re_r,
            clip_gripper=clip_gripper,
        )
        cur_l = step["left"]["T_B_robot_cmd"]
        cur_r = step["right"]["T_B_robot_cmd"]
        for side in ("left", "right"):
            out[side]["T_B_robot"].append(step[side]["T_B_robot_cmd"])
            out[side]["T_B_E"].append(step[side]["T_B_E_cmd"])
            out[side]["gripper_01"].append(step[side]["gripper_01"])
            out[side]["max_orth_err"] = max(out[side]["max_orth_err"], step[side]["so3_metrics"]["orthogonality_fro_err"])
            out[side]["max_det_err"] = max(out[side]["max_det_err"], step[side]["so3_metrics"]["det_err"])
    return out
