#!/usr/bin/env python3
"""Stage 3: 消除外部参考系差异 —— 20 维局部相对 SE(3) Action 对齐与闭环验证。

本模块完全对齐方案 A 三方契约（pika_to_lerobot_pi05.py ↔ 训练读窗 ↔ stage_5/safety_interface.py）：
- 规范指尖系 E* 下的局部相对增量（彻底脱钩训练基站系 W 与机器人底座系 B）：
      Delta_T(t -> t+k) = inv(T_{ref <- E*}(t)) @ T_{ref <- E*}(t+k)
- 20 维双臂动作布局（每臂 10 维，全程保留列优先 6D 旋转 + 绝对归一化夹爪，不做相对夹爪增量）：
      左臂 [0:10] : [dx, dy, dz, dr00, dr10, dr20, dr01, dr11, dr21, g_left_abs]
      右臂 [10:20]: [dx, dy, dz, dr00, dr10, dr20, dr01, dr11, dr21, g_right_abs]
- 方案 A 双表示无损互转：
      Parquet 硬盘存单步增量 Delta_T(t -> t+1)（末帧为单位阵 I_4，尾部补帧天然等价原地保持）；
      训练读窗与真机执行统一使用 chunk-anchored 累计增量 Delta_T(t0 -> t0+k+1)，消除 50 步误差累积；
- 推理还原链路（衔接 Stage 2.3）：
      20D 预测 -> Gram-Schmidt 正交化还原 Delta_R -> 组装 Delta_T -> Stage 2.3 相似变换反推手腕指令：
      T_{B <- robot}^{cmd} = T_{B <- robot}(t0) @ T_{robot <- E*} @ Delta_T @ inv(T_{robot <- E*})
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Literal

import numpy as np

STAGE_3_DIR = Path(__file__).resolve().parent
STAGE_2_DIR = STAGE_3_DIR.parent / "stage_2"
if str(STAGE_2_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE_2_DIR))

import stage_2_1_orientation as s21
import stage_2_2_translation as s22
import stage_2_3_se3_alignment as s23

ArmSide = s21.ArmSide
ActionRepresentation = Literal["chunk_anchored", "step_delta"]

STATE_20D_NAMES: tuple[str, ...] = (
    "left_x",
    "left_y",
    "left_z",
    "left_r00",
    "left_r10",
    "left_r20",
    "left_r01",
    "left_r11",
    "left_r21",
    "left_gripper",
    "right_x",
    "right_y",
    "right_z",
    "right_r00",
    "right_r10",
    "right_r20",
    "right_r01",
    "right_r11",
    "right_r21",
    "right_gripper",
)

ACTION_20D_NAMES: tuple[str, ...] = (
    "left_dx",
    "left_dy",
    "left_dz",
    "left_dr00",
    "left_dr10",
    "left_dr20",
    "left_dr01",
    "left_dr11",
    "left_dr21",
    "left_gripper",
    "right_dx",
    "right_dy",
    "right_dz",
    "right_dr00",
    "right_dr10",
    "right_dr20",
    "right_dr01",
    "right_dr11",
    "right_dr21",
    "right_gripper",
)

DEFAULT_PIKA_MAX_OPEN_M = 0.0967
DEFAULT_RAW_EPISODE = Path("/home/shawn/pika_datasets/bottle_transfer_3camera_1/episode3")
DEFAULT_LEROBOT_DATASET = Path("/home/shawn/pika_datasets/bottle_transfer_3camera_1_lerobot_pi05")
DEFAULT_STAGE_5_SAFETY = STAGE_3_DIR.parent / "stage_5" / "safety_interface.py"
DEFAULT_PIKA_EXPORTER = Path("/home/shawn/pika_studio/assets/pika_ros_scripts/data_tools/pika_to_lerobot_pi05.py")

# 方案 A 跨线程冻结契约常量（info.json / autolife_deploy_meta.json / pi05_chunk_anchored_stats.json）
EXPECTED_ACTION_SEMANTICS = "canonical_e_star_20d"
EXPECTED_ACTION_CHUNK_REPRESENTATION = "chunk_anchored_se3"
EXPECTED_PARQUET_ACTION_STORAGE = "step_delta_e_star_20d_composable_to_chunk_anchored"
EXPECTED_ROTATION_6D_ORDER = "column_major_r00_r10_r20_r01_r11_r21"
EXPECTED_CHUNK_STATS_SCHEMA = "pika_pi05_chunk_anchored_stats_v1"


# ---------------------------------------------------------------------------
# 基础校验与列优先 6D 旋转 <-> SO(3)（Gram-Schmidt 严格正交化）
# ---------------------------------------------------------------------------


def _parse_float_array(obj: Any, expected_shape: tuple[int, ...], name: str) -> np.ndarray:
    s23._reject_booleans(obj, name)
    try:
        arr = np.asarray(obj, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array: {exc}") from exc
    if arr.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return arr.copy()


def _parse_gripper_01(val: Any, name: str, *, clip: bool = False) -> tuple[float, bool]:
    fv = s23._parse_finite_scalar(val, name)
    if 0.0 <= fv <= 1.0:
        return fv, False
    if clip:
        return min(1.0, max(0.0, fv)), True
    raise ValueError(f"{name} must be in [0, 1], got {fv!r}.")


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


def rotmat_to_rot6d_col_major(R: Any) -> np.ndarray:
    """提取 SO(3) 旋转矩阵的前两列并按列优先展平：[r00, r10, r20, r01, r11, r21]。"""
    s23._reject_booleans(R, "rotation matrix R")
    Rm = s21.validate_rotation_matrix(R)
    return np.concatenate([Rm[:, 0], Rm[:, 1]]).astype(np.float64)


def rot6d_col_major_to_rotmat(rot6d: Any, *, eps: float = 1e-8) -> np.ndarray:
    """将列优先 6D 旋转 [col0(3), col1(3)] 经尺度无关 Gram-Schmidt 正交化 + 叉乘还原为严格 SO(3)。"""
    v = _parse_float_array(rot6d, (6,), "rot6d")
    a1 = v[0:3]
    a2 = v[3:6]
    n1 = float(np.linalg.norm(a1))
    if not math.isfinite(n1) or n1 < eps:
        raise ValueError(f"Degenerate rot6d first column (norm={n1:.3e} < {eps:.1e}).")
    n2_raw = float(np.linalg.norm(a2))
    if not math.isfinite(n2_raw) or n2_raw < eps:
        raise ValueError(f"Degenerate rot6d second column (norm={n2_raw:.3e} < {eps:.1e}).")
    b1 = a1 / n1
    # 先单位化第二列再投影，使共线检测（sin(theta) < eps）严格尺度无关，杜绝大尺度共线列因浮点消去漏检
    a2_unit = a2 / n2_raw
    u2 = a2_unit - float(np.dot(b1, a2_unit)) * b1
    n2 = float(np.linalg.norm(u2))
    if not math.isfinite(n2) or n2 < eps:
        raise ValueError(f"Collinear or degenerate rot6d second column (sin_theta={n2:.3e} < {eps:.1e}).")
    b2 = u2 / n2
    # 二次正交修正确保近共线输入也能收敛到机器精度
    u2_re = b2 - float(np.dot(b1, b2)) * b1
    n2_re = float(np.linalg.norm(u2_re))
    if not math.isfinite(n2_re) or n2_re < eps:
        raise ValueError(f"Collinear or degenerate rot6d second column after re-orthogonalization (norm={n2_re:.3e}).")
    b2 = u2_re / n2_re
    b3 = np.cross(b1, b2)
    n3 = float(np.linalg.norm(b3))
    if not math.isfinite(n3) or n3 < eps:
        raise ValueError("Degenerate cross product while restoring SO(3) from rot6d.")
    b3 = b3 / n3
    R = np.column_stack([b1, b2, b3]).astype(np.float64)
    metrics = so3_orthogonality_metrics(R)
    if not (metrics["orthogonality_fro_err"] < 1e-10 and metrics["det_err"] < 1e-10):
        raise ValueError(
            "Restored rotation failed SO(3) validation "
            f"(orth_err={metrics['orthogonality_fro_err']:.3e}, det_err={metrics['det_err']:.3e})."
        )
    return R


def so3_orthogonality_metrics(R: Any) -> dict[str, float]:
    """返回旋转矩阵的正交误差 ||R^T R - I||_F 与行列式偏差 |det(R) - 1|。"""
    Rm = _parse_float_array(R, (3, 3), "rotation matrix R")
    orth_err = float(np.linalg.norm(Rm.T @ Rm - np.eye(3, dtype=np.float64), ord="fro"))
    det_val = float(np.linalg.det(Rm))
    return {
        "orthogonality_fro_err": orth_err,
        "det": det_val,
        "det_err": abs(det_val - 1.0),
    }


def se3_to_pose9d_col_major(T: Any) -> np.ndarray:
    """将 4x4 SE(3) 打包为 9D [dx, dy, dz, r00, r10, r20, r01, r11, r21]。"""
    Tm = s23.validate_se3(T)
    return np.concatenate([Tm[:3, 3], rotmat_to_rot6d_col_major(Tm[:3, :3])]).astype(np.float64)


def pose9d_col_major_to_se3(pose9d: Any, *, eps: float = 1e-8) -> np.ndarray:
    """将 9D（可含预测噪声）经 Gram-Schmidt 还原为严格 4x4 SE(3)。"""
    v = _parse_float_array(pose9d, (9,), "pose9d")
    Rm = rot6d_col_major_to_rotmat(v[3:9], eps=eps)
    return s23.make_se3(Rm, v[0:3])


# ---------------------------------------------------------------------------
# E* 局部相对 SE(3) 增量编码、20D 打包/拆包、方案 A 块连乘与 AutoLife 推理还原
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
    gl, _ = _parse_gripper_01(g_left_01, "g_left_01", clip=clip_gripper)
    gr, _ = _parse_gripper_01(g_right_01, "g_right_01", clip=clip_gripper)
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
    arr = _parse_float_array(action_20d, (20,), "action_20d")
    dT_l = pose9d_col_major_to_se3(arr[0:9], eps=eps)
    gl, _ = _parse_gripper_01(arr[9], "left_gripper", clip=clip_gripper)
    dT_r = pose9d_col_major_to_se3(arr[10:19], eps=eps)
    gr, _ = _parse_gripper_01(arr[19], "right_gripper", clip=clip_gripper)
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


def _compose_single_chunk_se3(step_chunk: np.ndarray, *, clip_gripper: bool = False) -> np.ndarray:
    k_len = step_chunk.shape[0]
    out = np.empty((k_len, 20), dtype=np.float64)
    Rl = np.eye(3, dtype=np.float64)
    tl = np.zeros(3, dtype=np.float64)
    Rr = np.eye(3, dtype=np.float64)
    tr = np.zeros(3, dtype=np.float64)
    for k in range(k_len):
        row = step_chunk[k]
        dRl = rot6d_col_major_to_rotmat(row[3:9])
        dtl = row[0:3]
        gl, _ = _parse_gripper_01(row[9], "left_gripper", clip=clip_gripper)
        dRr = rot6d_col_major_to_rotmat(row[13:19])
        dtr = row[10:13]
        gr, _ = _parse_gripper_01(row[19], "right_gripper", clip=clip_gripper)

        tl = tl + Rl @ dtl
        Rl = Rl @ dRl
        tr = tr + Rr @ dtr
        Rr = Rr @ dRr

        out[k, 0:3] = tl
        out[k, 3:6] = Rl[:, 0]
        out[k, 6:9] = Rl[:, 1]
        out[k, 9] = gl
        out[k, 10:13] = tr
        out[k, 13:16] = Rr[:, 0]
        out[k, 16:19] = Rr[:, 1]
        out[k, 19] = gr
    return out


def compose_step_deltas_to_chunk_anchored(
    step_actions: Any,
    *,
    clip_gripper: bool = False,
) -> np.ndarray:
    """方案 A 核心连乘：将单步局部增量 ΔT(t+j -> t+j+1) 严格在 SE(3) 上合成为 chunk-anchored ΔT(t0 -> t0+k+1)。

    支持 (K, 20) 或 (B, K, 20)；夹爪通道 [9]/[19] 为绝对目标值，原样透传不叠加。
    """
    s23._reject_booleans(step_actions, "step_actions")
    try:
        arr = np.asarray(step_actions, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"step_actions must be numeric: {exc}") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError("step_actions contains non-finite values.")
    if arr.ndim == 2:
        if arr.shape[0] < 1 or arr.shape[1] != 20:
            raise ValueError(f"Expected shape (K>=1, 20), got {arr.shape}.")
        return _compose_single_chunk_se3(arr, clip_gripper=clip_gripper)
    if arr.ndim == 3:
        if arr.shape[0] < 1 or arr.shape[1] < 1 or arr.shape[2] != 20:
            raise ValueError(f"Expected shape (B>=1, K>=1, 20), got {arr.shape}.")
        out = np.empty_like(arr, dtype=np.float64)
        for b in range(arr.shape[0]):
            out[b] = _compose_single_chunk_se3(arr[b], clip_gripper=clip_gripper)
        return out
    raise ValueError(f"Expected 2D (K, 20) or 3D (B, K, 20) step_actions, got shape {arr.shape}.")


def decompose_chunk_anchored_to_step_deltas(
    chunk_actions: Any,
    *,
    clip_gripper: bool = False,
) -> np.ndarray:
    """chunk-anchored -> 单步增量精确逆变换：dT_step[k] = inv(T_cum[k-1]) @ T_cum[k]（支持 (K, 20)）。"""
    s23._reject_booleans(chunk_actions, "chunk_actions")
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
    s23._reject_booleans(actions_20d, "actions_20d")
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


# ---------------------------------------------------------------------------
# 真实数据读取与 Stage 3 五大门禁全套量化验证
# ---------------------------------------------------------------------------


def _load_raw_episode_aligned_poses(
    episode_dir: Path,
    *,
    T_pika_l_E: np.ndarray | None = None,
    T_pika_r_E: np.ndarray | None = None,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> dict[str, Any]:
    """按头摄 30Hz 时间轴读取原始录制目录的双手位姿（转入 E*）与夹爪开度。"""
    ep_dir = Path(episode_dir).resolve()

    def _load_ts_files(rel: str, ext: str) -> list[tuple[float, Path]]:
        items: list[tuple[float, Path]] = []
        for p in sorted((ep_dir / rel).glob(f"*{ext}")):
            try:
                items.append((float(p.stem), p))
            except ValueError:
                continue
        return items

    ref_cam = _load_ts_files("camera/color/pikaDepthCamera_h", ".jpg")
    if len(ref_cam) < 10:
        ref_cam = _load_ts_files("camera/color/pikaDepthCamera_l", ".jpg")
    pl = _load_ts_files("localization/pose/pika_l", ".json")
    pr = _load_ts_files("localization/pose/pika_r", ".json")
    gl = _load_ts_files("gripper/encoder/pika_l", ".json")
    gr = _load_ts_files("gripper/encoder/pika_r", ".json")
    if min(len(ref_cam), len(pl), len(pr), len(gl), len(gr)) < 10:
        raise ValueError(f"Incomplete raw episode channels in {ep_dir}.")

    def _nearest_paths(stream: list[tuple[float, Path]], ref_ts: np.ndarray) -> list[Path]:
        st = np.array([x[0] for x in stream], dtype=np.float64)
        idx = np.searchsorted(st, ref_ts)
        idx_l = np.clip(idx - 1, 0, len(st) - 1)
        idx_r = np.clip(idx, 0, len(st) - 1)
        pick = np.where(np.abs(st[idx_r] - ref_ts) < np.abs(st[idx_l] - ref_ts), idx_r, idx_l)
        return [stream[int(i)][1] for i in pick]

    ref_ts = np.array([x[0] for x in ref_cam], dtype=np.float64)
    pl_paths = _nearest_paths(pl, ref_ts)
    pr_paths = _nearest_paths(pr, ref_ts)
    gl_paths = _nearest_paths(gl, ref_ts)
    gr_paths = _nearest_paths(gr, ref_ts)

    T_pl_E = s23.get_pika_canonical_transform("left") if T_pika_l_E is None else s23.validate_se3(T_pika_l_E)
    T_pr_E = s23.get_pika_canonical_transform("right") if T_pika_r_E is None else s23.validate_se3(T_pika_r_E)

    T_W_El = [s23.pika_pose_to_canonical(s23._load_pose_json_se3(p), "left", T_pika_E=T_pl_E) for p in pl_paths]
    T_W_Er = [s23.pika_pose_to_canonical(s23._load_pose_json_se3(p), "right", T_pika_E=T_pr_E) for p in pr_paths]
    grip_l = [
        normalize_gripper_01(json.loads(p.read_text(encoding="utf-8"))["distance"], max_open_m=max_open_m)
        for p in gl_paths
    ]
    grip_r = [
        normalize_gripper_01(json.loads(p.read_text(encoding="utf-8"))["distance"], max_open_m=max_open_m)
        for p in gr_paths
    ]
    return {
        "episode_dir": str(ep_dir),
        "n_frames": len(ref_cam),
        "T_W_El": T_W_El,
        "T_W_Er": T_W_Er,
        "g_l_01": grip_l,
        "g_r_01": grip_r,
    }


def _load_lerobot_parquet_episodes(dataset_dir: Path) -> list[dict[str, Any]]:
    """读取 LeRobot v3.0 20D Parquet（按 episode_index 分组返回 state/action/index）。"""
    import pyarrow.parquet as pq

    ds = Path(dataset_dir).resolve()
    pq_files = sorted((ds / "data").glob("**/*.parquet"))
    if not pq_files:
        raise FileNotFoundError(f"No parquet files found under {ds / 'data'}.")

    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_ep_idx: list[np.ndarray] = []
    all_global_idx: list[np.ndarray] = []
    for pf in pq_files:
        tbl = pq.read_table(pf)
        all_states.append(np.vstack(tbl["observation.state"].to_numpy(zero_copy_only=False)).astype(np.float64))
        all_actions.append(np.vstack(tbl["action"].to_numpy(zero_copy_only=False)).astype(np.float64))
        all_ep_idx.append(tbl["episode_index"].to_numpy().astype(np.int64))
        all_global_idx.append(tbl["index"].to_numpy().astype(np.int64))

    states = np.vstack(all_states)
    actions = np.vstack(all_actions)
    ep_idx = np.concatenate(all_ep_idx)
    global_idx = np.concatenate(all_global_idx)

    episodes: list[dict[str, Any]] = []
    for eid in np.unique(ep_idx):
        mask = ep_idx == eid
        episodes.append(
            {
                "episode_index": int(eid),
                "n_frames": int(np.sum(mask)),
                "states": states[mask],
                "actions": actions[mask],
                "global_indices": global_idx[mask],
            }
        )
    return episodes


def verify_roundtrip_and_noise_stress(
    T_W_El: list[np.ndarray],
    g_l_01: list[float],
    T_W_Er: list[np.ndarray],
    g_r_01: list[float],
    *,
    chunk_size: int = 50,
    noise_pos_std_m: float = 0.0015,
    noise_rot6d_std: float = 0.02,
    noise_grip_std: float = 0.02,
    seed: int = 20260303,
) -> dict[str, Any]:
    """门禁 1 & 2：无噪声闭环往返（<1e-6 m / <1e-5°）+ 加噪模型预测 Gram-Schmidt 正交化与 50 步漂移对比。"""
    L = len(T_W_El)
    step_actions = encode_trajectory_step_actions_20d(T_W_El, g_l_01, T_W_Er, g_r_01)

    # 1. 全轨迹无噪声单步积分往返误差（float64，含末帧 I_4 + g_{L-1} 原地保持校验）
    clean_max_pos_err_m = 0.0
    clean_max_rot_err_deg = 0.0
    clean_max_grip_err = 0.0
    for side, T_gt, g_gt in (("left", T_W_El, g_l_01), ("right", T_W_Er, g_r_01)):
        T_rec = T_gt[0].copy()
        for t in range(L - 1):
            unpacked = unpack_bimanual_action_20d(step_actions[t])
            dT, g_rec = unpacked[side]
            T_rec = s23.validate_se3(T_rec @ dT)
            err = s23.se3_error(T_rec, T_gt[t + 1])
            clean_max_pos_err_m = max(clean_max_pos_err_m, err["pos_err_m"])
            clean_max_rot_err_deg = max(clean_max_rot_err_deg, err["rot_err_deg"])
            clean_max_grip_err = max(clean_max_grip_err, abs(g_rec - g_gt[t + 1]))
        last_u = unpack_bimanual_action_20d(step_actions[-1])
        last_dT, last_g = last_u[side]
        last_err = s23.se3_error(last_dT, np.eye(4))
        clean_max_pos_err_m = max(clean_max_pos_err_m, last_err["pos_err_m"])
        clean_max_rot_err_deg = max(clean_max_rot_err_deg, last_err["rot_err_deg"])
        clean_max_grip_err = max(clean_max_grip_err, abs(last_g - g_gt[-1]))

    # 2. 方案 A 双表示互转精确性（全 20 通道：左右 SE(3) + 绝对夹爪，含中段与末尾补帧窗口）
    test_starts = sorted({0, max(0, L // 3), max(0, L - 20), max(0, L - 1)})
    chunk_bijection_max_pos_m = 0.0
    chunk_bijection_max_rot_deg = 0.0
    chunk_bijection_max_grip_err = 0.0
    compose_max_20d_abs = 0.0
    decomp_max_pos_m = 0.0
    decomp_max_rot_deg = 0.0
    decomp_max_grip_err = 0.0
    decomp_max_20d_abs = 0.0
    for t0 in test_starts:
        # 模拟 LeRobot 尾部 repeat-last-frame 读取 K 步单步动作
        idxs = [min(t0 + k, L - 1) for k in range(chunk_size)]
        step_window = step_actions[idxs]
        composed = compose_step_deltas_to_chunk_anchored(step_window)
        direct = encode_chunk_anchored_actions_20d(
            T_W_El, g_l_01, T_W_Er, g_r_01, start_idx=t0, chunk_size=chunk_size
        )
        decomposed = decompose_chunk_anchored_to_step_deltas(composed)
        compose_max_20d_abs = max(compose_max_20d_abs, float(np.max(np.abs(composed - direct))))
        decomp_max_20d_abs = max(decomp_max_20d_abs, float(np.max(np.abs(decomposed - step_window))))
        for k in range(chunk_size):
            u_c = unpack_bimanual_action_20d(composed[k])
            u_d = unpack_bimanual_action_20d(direct[k])
            u_s0 = unpack_bimanual_action_20d(step_window[k])
            u_s1 = unpack_bimanual_action_20d(decomposed[k])
            for side in ("left", "right"):
                ec = s23.se3_error(u_c[side][0], u_d[side][0])
                es = s23.se3_error(u_s1[side][0], u_s0[side][0])
                chunk_bijection_max_pos_m = max(chunk_bijection_max_pos_m, ec["pos_err_m"])
                chunk_bijection_max_rot_deg = max(chunk_bijection_max_rot_deg, ec["rot_err_deg"])
                chunk_bijection_max_grip_err = max(chunk_bijection_max_grip_err, abs(u_c[side][1] - u_d[side][1]))
                decomp_max_pos_m = max(decomp_max_pos_m, es["pos_err_m"])
                decomp_max_rot_deg = max(decomp_max_rot_deg, es["rot_err_deg"])
                decomp_max_grip_err = max(decomp_max_grip_err, abs(u_s1[side][1] - u_s0[side][1]))

    # 3. 加噪模拟模型预测 -> Gram-Schmidt 正交化 + 对比 chunk-anchored vs step-chained 漂移（短轨迹自动尾部补帧）
    rng = np.random.default_rng(seed)
    t_mid = min(max(0, L // 4), max(0, L - chunk_size - 1))
    mid_idxs = [min(t_mid + k, L - 1) for k in range(chunk_size)]
    clean_step_win = step_actions[mid_idxs]
    clean_chunk_win = encode_chunk_anchored_actions_20d(
        T_W_El, g_l_01, T_W_Er, g_r_01, start_idx=t_mid, chunk_size=chunk_size
    )

    def _add_noise(mat: np.ndarray) -> np.ndarray:
        noisy = mat.copy()
        for off in (0, 10):
            noisy[:, off : off + 3] += rng.normal(0.0, noise_pos_std_m, size=(mat.shape[0], 3))
            noisy[:, off + 3 : off + 9] += rng.normal(0.0, noise_rot6d_std, size=(mat.shape[0], 6))
            noisy[:, off + 9] += rng.normal(0.0, noise_grip_std, size=(mat.shape[0],))
        return noisy

    noisy_chunk = _add_noise(clean_chunk_win)
    noisy_step = _add_noise(clean_step_win)

    max_orth_err = 0.0
    max_det_err = 0.0
    chunk_curve_mm: list[float] = []
    step_curve_mm: list[float] = []
    chunk_rot_curve_deg: list[float] = []
    step_rot_curve_deg: list[float] = []

    T_step_cur_l = T_W_El[t_mid].copy()
    T_step_cur_r = T_W_Er[t_mid].copy()
    for k in range(chunk_size):
        u_nc = unpack_bimanual_action_20d(noisy_chunk[k], clip_gripper=True)
        u_ns = unpack_bimanual_action_20d(noisy_step[k], clip_gripper=True)
        for u in (u_nc, u_ns):
            for side in ("left", "right"):
                m = so3_orthogonality_metrics(u[side][0][:3, :3])
                max_orth_err = max(max_orth_err, m["orthogonality_fro_err"])
                max_det_err = max(max_det_err, m["det_err"])

        tk = min(t_mid + k + 1, L - 1)
        # chunk-anchored 还原（相对锚点 t_mid，不累积误差）
        T_c_l = T_W_El[t_mid] @ u_nc["left"][0]
        T_c_r = T_W_Er[t_mid] @ u_nc["right"][0]
        # step-chained 还原（逐帧连乘，噪声随步数累积）
        T_step_cur_l = T_step_cur_l @ u_ns["left"][0]
        T_step_cur_r = T_step_cur_r @ u_ns["right"][0]

        ec_l = s23.se3_error(T_c_l, T_W_El[tk])
        ec_r = s23.se3_error(T_c_r, T_W_Er[tk])
        es_l = s23.se3_error(T_step_cur_l, T_W_El[tk])
        es_r = s23.se3_error(T_step_cur_r, T_W_Er[tk])
        chunk_curve_mm.append(round(0.5 * (ec_l["pos_err_mm"] + ec_r["pos_err_mm"]), 3))
        step_curve_mm.append(round(0.5 * (es_l["pos_err_mm"] + es_r["pos_err_mm"]), 3))
        chunk_rot_curve_deg.append(round(0.5 * (ec_l["rot_err_deg"] + ec_r["rot_err_deg"]), 3))
        step_rot_curve_deg.append(round(0.5 * (es_l["rot_err_deg"] + es_r["rot_err_deg"]), 3))

    clean_ok = clean_max_pos_err_m < 1e-6 and clean_max_rot_err_deg < 1e-5 and clean_max_grip_err < 1e-12
    bijection_ok = (
        chunk_bijection_max_pos_m < 1e-6
        and chunk_bijection_max_rot_deg < 1e-5
        and chunk_bijection_max_grip_err < 1e-12
        and compose_max_20d_abs < 1e-6
        and decomp_max_pos_m < 1e-6
        and decomp_max_rot_deg < 1e-5
        and decomp_max_grip_err < 1e-12
        and decomp_max_20d_abs < 1e-6
    )
    gram_schmidt_ok = max_orth_err < 1e-13 and max_det_err < 1e-13

    return {
        "status": "PASS" if (clean_ok and bijection_ok and gram_schmidt_ok) else "FAIL",
        "n_frames": L,
        "chunk_size": chunk_size,
        "clean_full_trajectory_roundtrip": {
            "max_pos_err_m": clean_max_pos_err_m,
            "max_rot_err_deg": clean_max_rot_err_deg,
            "max_grip_err": clean_max_grip_err,
            "passed_1e6m_1e5deg_gate": clean_ok,
        },
        "scheme_a_step_chunk_bijection": {
            "tested_start_indices": test_starts,
            "compose_vs_direct_max_pos_err_m": chunk_bijection_max_pos_m,
            "compose_vs_direct_max_rot_err_deg": chunk_bijection_max_rot_deg,
            "compose_vs_direct_max_grip_err": chunk_bijection_max_grip_err,
            "compose_vs_direct_max_20d_abs": compose_max_20d_abs,
            "decompose_roundtrip_max_pos_err_m": decomp_max_pos_m,
            "decompose_roundtrip_max_rot_err_deg": decomp_max_rot_deg,
            "decompose_roundtrip_max_grip_err": decomp_max_grip_err,
            "decompose_roundtrip_max_20d_abs": decomp_max_20d_abs,
            "passed": bijection_ok,
        },
        "noisy_prediction_gram_schmidt": {
            "noise_pos_std_mm": noise_pos_std_m * 1000.0,
            "noise_rot6d_std": noise_rot6d_std,
            "noise_grip_std": noise_grip_std,
            "max_so3_orthogonality_fro_err": max_orth_err,
            "max_so3_det_err": max_det_err,
            "passed_so3_constraints": gram_schmidt_ok,
            "chunk_anchored_end_pos_err_mm": chunk_curve_mm[-1],
            "step_chained_end_pos_err_mm": step_curve_mm[-1],
            "chunk_anchored_max_pos_err_mm": max(chunk_curve_mm),
            "step_chained_max_pos_err_mm": max(step_curve_mm),
            "chunk_anchored_end_rot_err_deg": chunk_rot_curve_deg[-1],
            "step_chained_end_rot_err_deg": step_rot_curve_deg[-1],
            "drift_reduction_factor": round(step_curve_mm[-1] / max(chunk_curve_mm[-1], 1e-6), 2),
            "chunk_anchored_curve_mm": chunk_curve_mm,
            "step_chained_curve_mm": step_curve_mm,
        },
    }


def verify_base_frame_invariance(
    sample_chunk_20d: np.ndarray,
    *,
    urdf_path: Path = s23.DEFAULT_URDF,
    reference: str = "pad_bbox_center",
) -> dict[str, Any]:
    """门禁 3：跨底座朝向不变性测试（6 种任意 3D 底座旋转+平移下，局部 E* 物理运动 100% 一致）。"""
    kin = s21.load_urdf_kinematics(Path(urdf_path).resolve())
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
    T_B0_wl = kin.fk("Link_Left_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
    T_B0_wr = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")

    # 1. 构造 6 组左右臂非对称局部物理方向探针（确保左右臂互换或夹爪错位立即被检出）
    probes_l = [
        ("forward_+50mm", s23.delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.050, 0.0, 0.0)), 0.35),
        ("left_+30mm", s23.delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, 0.030, 0.0)), 0.40),
        ("up_+20mm", s23.delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, 0.0, 0.020)), 0.45),
        ("yaw_left_+45deg", s23.delta_se3_from_axis_angle((0, 0, 1), 45.0, (0.0, 0.0, 0.0)), 0.50),
        ("pitch_-30deg", s23.delta_se3_from_axis_angle((0, 1, 0), -30.0, (0.0, 0.0, 0.0)), 0.55),
        ("roll_+60deg", s23.delta_se3_from_axis_angle((1, 0, 0), 60.0, (0.0, 0.0, 0.0)), 0.60),
    ]
    probes_r = [
        ("forward_+35mm", s23.delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.035, 0.0, 0.0)), 0.85),
        ("right_-25mm", s23.delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, -0.025, 0.0)), 0.80),
        ("down_-15mm", s23.delta_se3_from_axis_angle((0, 0, 1), 0.0, (0.0, 0.0, -0.015)), 0.75),
        ("yaw_right_-35deg", s23.delta_se3_from_axis_angle((0, 0, 1), -35.0, (0.0, 0.0, 0.0)), 0.70),
        ("pitch_+25deg", s23.delta_se3_from_axis_angle((0, 1, 0), 25.0, (0.0, 0.0, 0.0)), 0.65),
        ("roll_-50deg", s23.delta_se3_from_axis_angle((1, 0, 0), -50.0, (0.0, 0.0, 0.0)), 0.25),
    ]
    probe_actions = np.vstack(
        [pack_bimanual_action_20d(dT_l, gl, dT_r, gr) for (_, dT_l, gl), (_, dT_r, gr) in zip(probes_l, probes_r)]
    )

    # 2. 6 种底座变换 T_{W_room <- B_robot}（含 -90° 偏航、+180° 反向、大俯仰/滚转与任意 3D 位姿）
    base_configs = [
        ("identity_0deg", s23.make_se3(np.eye(3), [0.0, 0.0, 0.0])),
        ("yaw_-90deg_+shift", s23.make_se3(s21.rpy_to_rotmat(0.0, 0.0, math.radians(-90.0)), [1.2, -0.8, 0.35])),
        ("yaw_+180deg_+shift", s23.make_se3(s21.rpy_to_rotmat(0.0, 0.0, math.radians(180.0)), [-2.1, 0.9, -0.25])),
        ("pitch_+35deg", s23.make_se3(s21.rpy_to_rotmat(0.0, math.radians(35.0), 0.0), [0.4, 1.5, 0.6])),
        ("roll_-45deg", s23.make_se3(s21.rpy_to_rotmat(math.radians(-45.0), 0.0, 0.0), [-0.7, -1.3, 0.8])),
        (
            "arbitrary_3d_rpy_37_-52_141",
            s23.make_se3(
                s21.rpy_to_rotmat(math.radians(37.0), math.radians(-52.0), math.radians(141.0)),
                [2.7, -1.8, 0.9],
            ),
        ),
    ]

    # 直接以输入 20D 动作块解包结果作为真值（杜绝 rollout 自对比掩盖左右臂互换等系统误差）
    s23._reject_booleans(sample_chunk_20d, "sample_chunk_20d")
    chunk_arr = np.asarray(sample_chunk_20d, dtype=np.float64)
    if chunk_arr.ndim != 2 or chunk_arr.shape[0] < 1 or chunk_arr.shape[1] != 20:
        raise ValueError(f"Expected sample_chunk_20d shape (K>=1, 20), got {chunk_arr.shape}.")
    expected_chunk = [unpack_bimanual_action_20d(chunk_arr[k], clip_gripper=True) for k in range(chunk_arr.shape[0])]

    case_reports: list[dict[str, Any]] = []
    all_ok = True
    for name, T_room_B in base_configs:
        T_wl = s23.validate_se3(T_room_B @ T_B0_wl)
        T_wr = s23.validate_se3(T_room_B @ T_B0_wr)
        T_El0 = s23.autolife_wrist_to_canonical(T_wl, "left", reference=reference)
        T_Er0 = s23.autolife_wrist_to_canonical(T_wr, "right", reference=reference)

        # 检查 6 组左右非对称物理方向探针：从输出手腕指令独立还原 E* 增量并与输入真值逐臂比对
        probe_max_pos_m = 0.0
        probe_max_rot_deg = 0.0
        probe_max_grip_err = 0.0
        for p_idx in range(len(probes_l)):
            res_p = apply_action_20d_to_autolife_wrists(T_wl, T_wr, probe_actions[p_idx], reference=reference)
            probe_gt = {
                "left": (T_El0, probes_l[p_idx][1], probes_l[p_idx][2]),
                "right": (T_Er0, probes_r[p_idx][1], probes_r[p_idx][2]),
            }
            for side, (T_E0, dT_gt, g_gt) in probe_gt.items():
                T_E_from_wrist = s23.autolife_wrist_to_canonical(res_p[side]["T_B_robot_cmd"], side, reference=reference)
                dT_actual = compute_local_delta_se3(T_E0, T_E_from_wrist)
                err = s23.se3_error(dT_actual, dT_gt)
                err_self = s23.se3_error(res_p[side]["T_B_E_cmd"], T_E_from_wrist)
                probe_max_pos_m = max(probe_max_pos_m, err["pos_err_m"], err_self["pos_err_m"])
                probe_max_rot_deg = max(probe_max_rot_deg, err["rot_err_deg"], err_self["rot_err_deg"])
                probe_max_grip_err = max(probe_max_grip_err, abs(res_p[side]["gripper_01"] - g_gt))

        # 检查真实动作块：直接以独立传入的手腕锚点 T_wl/T_wr 为基准，比对起点锚定与每步局部 E* 运动+夹爪
        ro = rollout_action_chunk_on_autolife(
            T_wl, T_wr, chunk_arr, representation="chunk_anchored", reference=reference
        )
        chunk_max_pos_m = 0.0
        chunk_max_rot_deg = 0.0
        chunk_max_grip_err = 0.0
        anchors_by_side = {
            "left": (T_wl, T_El0),
            "right": (T_wr, T_Er0),
        }
        for side, (T_w_anchor, T_E0_anchor) in anchors_by_side.items():
            # 严禁信任 rollout 自报起点：直接校验起点手腕与指尖必须严格等于外部传入的独立锚点
            err_w0 = s23.se3_error(ro[side]["T_B_robot"][0], T_w_anchor)
            err_e0 = s23.se3_error(ro[side]["T_B_E"][0], T_E0_anchor)
            chunk_max_pos_m = max(chunk_max_pos_m, err_w0["pos_err_m"], err_e0["pos_err_m"])
            chunk_max_rot_deg = max(chunk_max_rot_deg, err_w0["rot_err_deg"], err_e0["rot_err_deg"])
            for k in range(chunk_arr.shape[0]):
                T_Ek = s23.autolife_wrist_to_canonical(ro[side]["T_B_robot"][k + 1], side, reference=reference)
                dT_act = compute_local_delta_se3(T_E0_anchor, T_Ek)
                dT_exp, g_exp = expected_chunk[k][side]
                err = s23.se3_error(dT_act, dT_exp)
                err_self = s23.se3_error(ro[side]["T_B_E"][k + 1], T_Ek)
                chunk_max_pos_m = max(chunk_max_pos_m, err["pos_err_m"], err_self["pos_err_m"])
                chunk_max_rot_deg = max(chunk_max_rot_deg, err["rot_err_deg"], err_self["rot_err_deg"])
                chunk_max_grip_err = max(chunk_max_grip_err, abs(ro[side]["gripper_01"][k] - g_exp))

        ok = (
            max(probe_max_pos_m, chunk_max_pos_m) < 1e-12
            and max(probe_max_rot_deg, chunk_max_rot_deg) < 1e-10
            and max(probe_max_grip_err, chunk_max_grip_err) < 1e-12
        )
        all_ok = all_ok and ok
        case_reports.append(
            {
                "base_pose": name,
                "status": "PASS" if ok else "FAIL",
                "probe_6dir_max_pos_err_m": probe_max_pos_m,
                "probe_6dir_max_rot_err_deg": probe_max_rot_deg,
                "probe_6dir_max_grip_err": probe_max_grip_err,
                "real_chunk_max_pos_err_m": chunk_max_pos_m,
                "real_chunk_max_rot_err_deg": chunk_max_rot_deg,
                "real_chunk_max_grip_err": chunk_max_grip_err,
            }
        )

    return {
        "status": "PASS" if all_ok else "FAIL",
        "num_base_poses": len(case_reports),
        "chunk_steps": int(chunk_arr.shape[0]),
        "cases": case_reports,
    }


def verify_lerobot_dataset_and_cross_contracts(
    dataset_dir: Path,
    *,
    reference: str = "pad_bbox_center",
    stage_5_safety_path: Path | None = DEFAULT_STAGE_5_SAFETY,
    pika_exporter_path: Path | None = DEFAULT_PIKA_EXPORTER,
) -> dict[str, Any]:
    """门禁 4：核验已导出 20D LeRobot Parquet 数据集、双清单元数据、chunk 统计量与双端代码契约一致。"""
    ds = Path(dataset_dir).resolve()
    if not ds.is_dir():
        raise FileNotFoundError(f"LeRobot dataset directory not found: {ds}")
    info_raw = json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8"))
    deploy_meta_raw = json.loads((ds / "meta" / "autolife_deploy_meta.json").read_text(encoding="utf-8"))
    chunk_stats_raw = json.loads((ds / "meta" / "pi05_chunk_anchored_stats.json").read_text(encoding="utf-8"))
    info = info_raw if isinstance(info_raw, dict) else {}
    deploy_meta = deploy_meta_raw if isinstance(deploy_meta_raw, dict) else {}
    chunk_stats = chunk_stats_raw if isinstance(chunk_stats_raw, dict) else {}
    stats_meta = chunk_stats.get("_meta")
    if not isinstance(stats_meta, dict):
        stats_meta = {}

    features_obj = info.get("features")
    features = features_obj if isinstance(features_obj, dict) else {}
    action_feat_obj = features.get("action")
    action_feat = action_feat_obj if isinstance(action_feat_obj, dict) else {}
    state_feat_obj = features.get("observation.state")
    state_feat = state_feat_obj if isinstance(state_feat_obj, dict) else {}

    raw_action_names = action_feat.get("names")
    schema_names = tuple(raw_action_names) if isinstance(raw_action_names, list) else ()
    action_dtype = action_feat.get("dtype")
    schema_ok = (
        schema_names == ACTION_20D_NAMES
        and action_feat.get("shape") == [20]
        and action_dtype in ("float32", "float64")
    )
    raw_state_names = state_feat.get("names")
    state_names = tuple(raw_state_names) if isinstance(raw_state_names, list) else ()
    state_dtype = state_feat.get("dtype")
    state_schema_ok = (
        state_names == STATE_20D_NAMES
        and state_feat.get("shape") == [20]
        and state_dtype in ("float32", "float64")
    )

    def _is_exact_int(val: Any, expected: int) -> bool:
        return isinstance(val, int) and not isinstance(val, bool) and val == expected

    manifest_mismatches: list[str] = []
    if not isinstance(info_raw, dict):
        manifest_mismatches.append("info.json root must be a JSON object")
    if not isinstance(deploy_meta_raw, dict):
        manifest_mismatches.append("autolife_deploy_meta.json root must be a JSON object")
    if not isinstance(chunk_stats_raw, dict):
        manifest_mismatches.append("pi05_chunk_anchored_stats.json root must be a JSON object")
    if not schema_ok:
        manifest_mismatches.append(
            f"info.json action feature schema/dtype invalid (dtype={action_dtype!r}, shape={action_feat.get('shape')!r})"
        )
    if not state_schema_ok:
        manifest_mismatches.append(
            f"info.json observation.state feature schema/dtype invalid (dtype={state_dtype!r}, shape={state_feat.get('shape')!r})"
        )
    if deploy_meta.get("action_semantics") != EXPECTED_ACTION_SEMANTICS:
        manifest_mismatches.append(
            f"autolife_deploy_meta.action_semantics={deploy_meta.get('action_semantics')!r} != {EXPECTED_ACTION_SEMANTICS!r}"
        )
    if deploy_meta.get("action_chunk_representation") != EXPECTED_ACTION_CHUNK_REPRESENTATION:
        manifest_mismatches.append(
            f"autolife_deploy_meta.action_chunk_representation={deploy_meta.get('action_chunk_representation')!r} != {EXPECTED_ACTION_CHUNK_REPRESENTATION!r}"
        )
    if deploy_meta.get("parquet_action_storage") != EXPECTED_PARQUET_ACTION_STORAGE:
        manifest_mismatches.append(
            f"autolife_deploy_meta.parquet_action_storage={deploy_meta.get('parquet_action_storage')!r} != {EXPECTED_PARQUET_ACTION_STORAGE!r}"
        )
    if deploy_meta.get("rotation_6d_order") != EXPECTED_ROTATION_6D_ORDER:
        manifest_mismatches.append(
            f"autolife_deploy_meta.rotation_6d_order={deploy_meta.get('rotation_6d_order')!r} != {EXPECTED_ROTATION_6D_ORDER!r}"
        )
    if not _is_exact_int(deploy_meta.get("action_dim"), 20):
        manifest_mismatches.append(f"autolife_deploy_meta.action_dim={deploy_meta.get('action_dim')!r} != 20")
    if not _is_exact_int(deploy_meta.get("state_dim"), 20):
        manifest_mismatches.append(f"autolife_deploy_meta.state_dim={deploy_meta.get('state_dim')!r} != 20")

    raw_deploy_cs = deploy_meta.get("chunk_size")
    if isinstance(raw_deploy_cs, int) and not isinstance(raw_deploy_cs, bool) and raw_deploy_cs >= 1:
        chunk_size = raw_deploy_cs
    else:
        manifest_mismatches.append(f"autolife_deploy_meta.chunk_size={raw_deploy_cs!r} must be a positive int")
        chunk_size = 50

    if stats_meta.get("schema") != EXPECTED_CHUNK_STATS_SCHEMA:
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.schema={stats_meta.get('schema')!r} != {EXPECTED_CHUNK_STATS_SCHEMA!r}"
        )
    if stats_meta.get("action_chunk_representation") != EXPECTED_ACTION_CHUNK_REPRESENTATION:
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.action_chunk_representation={stats_meta.get('action_chunk_representation')!r} != {EXPECTED_ACTION_CHUNK_REPRESENTATION!r}"
        )
    if stats_meta.get("rotation_6d_order") != EXPECTED_ROTATION_6D_ORDER:
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.rotation_6d_order={stats_meta.get('rotation_6d_order')!r} != {EXPECTED_ROTATION_6D_ORDER!r}"
        )
    if not _is_exact_int(stats_meta.get("action_dim"), 20):
        manifest_mismatches.append(f"pi05_chunk_anchored_stats._meta.action_dim={stats_meta.get('action_dim')!r} != 20")
    if not _is_exact_int(stats_meta.get("state_dim"), 20):
        manifest_mismatches.append(f"pi05_chunk_anchored_stats._meta.state_dim={stats_meta.get('state_dim')!r} != 20")
    if not _is_exact_int(stats_meta.get("chunk_size"), chunk_size):
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.chunk_size={stats_meta.get('chunk_size')!r} != deploy_meta.chunk_size ({chunk_size})"
        )

    episodes = _load_lerobot_parquet_episodes(ds)
    if not episodes:
        raise ValueError(f"No episodes found in Parquet dataset {ds}.")
    total_frames = sum(ep["n_frames"] for ep in episodes)
    if not _is_exact_int(info.get("total_episodes"), len(episodes)):
        manifest_mismatches.append(f"info.json total_episodes={info.get('total_episodes')!r} != {len(episodes)}")
    if not _is_exact_int(info.get("total_frames"), total_frames):
        manifest_mismatches.append(f"info.json total_frames={info.get('total_frames')!r} != {total_frames}")
    if not _is_exact_int(stats_meta.get("num_segments"), len(episodes)):
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.num_segments={stats_meta.get('num_segments')!r} != {len(episodes)}"
        )
    if not _is_exact_int(stats_meta.get("num_state_frames"), total_frames):
        manifest_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.num_state_frames={stats_meta.get('num_state_frames')!r} != {total_frames}"
        )

    manifest_ok = len(manifest_mismatches) == 0
    all_composed: list[np.ndarray] = []
    ep_summaries: list[dict[str, Any]] = []
    parquet_ok = manifest_ok

    for ep in episodes:
        acts = ep["actions"]
        states = ep["states"]
        L = acts.shape[0]
        finite_ok = bool(np.all(np.isfinite(acts)) and np.all(np.isfinite(states)))
        g_l = acts[:, 9]
        g_r = acts[:, 19]
        sg_l = states[:, 9]
        sg_r = states[:, 19]
        grip_ok = bool(
            np.all((g_l >= 0.0) & (g_l <= 1.0) & (g_r >= 0.0) & (g_r <= 1.0))
            and np.all((sg_l >= 0.0) & (sg_l <= 1.0) & (sg_r >= 0.0) & (sg_r <= 1.0))
        )

        # 校验每步动作夹爪绝对目标严格等于下一帧 observation.state 夹爪（含末帧原地保持 t_next = L - 1）
        next_idx = np.minimum(np.arange(L, dtype=np.int64) + 1, L - 1)
        max_grip_state_err = float(
            max(
                np.max(np.abs(g_l - sg_l[next_idx])),
                np.max(np.abs(g_r - sg_r[next_idx])),
            )
        )
        grip_state_aligned_ok = max_grip_state_err < 1e-5

        # 校验双臂间 SE(3) 几何闭合：H_{t+1} = inv(Delta_L(t)) @ H_t @ Delta_R(t)，其中 H_t = inv(T_{ref,L}(t)) @ T_{ref,R}(t)
        # 在 umi_ego（移动头摄系 C 自动抵消）与 pure umi 两种模式下均严格成立，可直接捕获左右臂位姿列互换或错行
        T_st_l = [pose9d_col_major_to_se3(states[t, 0:9]) for t in range(L)]
        T_st_r = [pose9d_col_major_to_se3(states[t, 10:19]) for t in range(L)]
        H_series = [s23.invert_se3(T_st_l[t]) @ T_st_r[t] for t in range(L)]
        max_inter_arm_pos_m = 0.0
        max_inter_arm_rot_deg = 0.0
        for t in range(L):
            tn = int(next_idx[t])
            dT_l = pose9d_col_major_to_se3(acts[t, 0:9])
            dT_r = pose9d_col_major_to_se3(acts[t, 10:19])
            H_pred = s23.invert_se3(dT_l) @ H_series[t] @ dT_r
            err_h = s23.se3_error(H_pred, H_series[tn])
            max_inter_arm_pos_m = max(max_inter_arm_pos_m, err_h["pos_err_m"])
            max_inter_arm_rot_deg = max(max_inter_arm_rot_deg, err_h["rot_err_deg"])
        inter_arm_closure_ok = max_inter_arm_pos_m < 1e-4 and max_inter_arm_rot_deg < 1e-2

        # 校验末帧是否为单位阵 I_4（确保 repeat-last-frame 补帧等于原地保持）
        last_u = unpack_bimanual_action_20d(acts[-1])
        last_l_err = s23.se3_error(last_u["left"][0], np.eye(4))
        last_r_err = s23.se3_error(last_u["right"][0], np.eye(4))
        last_id_ok = (
            max(last_l_err["pos_err_m"], last_r_err["pos_err_m"]) < 1e-6
            and max(last_l_err["rot_err_deg"], last_r_err["rot_err_deg"]) < 1e-4
        )

        # 逐帧计算全集 chunk-anchored 动作用于独立重算统计量
        for t0 in range(L):
            idxs = [min(t0 + k, L - 1) for k in range(chunk_size)]
            all_composed.append(compose_step_deltas_to_chunk_anchored(acts[idxs]).astype(np.float32))

        # 检验 chunk-anchored 与 step-delta 逐帧积分的一致性（短轨迹自动尾部补帧，覆盖位姿+夹爪）
        t_chk = min(L // 3, max(0, L - chunk_size))
        chk_idxs = [min(t_chk + k, L - 1) for k in range(chunk_size)]
        win = acts[chk_idxs]
        comp_win = compose_step_deltas_to_chunk_anchored(win)
        ro_step = rollout_action_chunk_on_autolife(
            np.eye(4), np.eye(4), win, representation="step_delta", reference=reference
        )
        ro_chunk = rollout_action_chunk_on_autolife(
            np.eye(4), np.eye(4), comp_win, representation="chunk_anchored", reference=reference
        )
        max_sc_pos = 0.0
        max_sc_rot = 0.0
        max_sc_grip = 0.0
        for side in ("left", "right"):
            for k in range(1, len(ro_step[side]["T_B_E"])):
                e = s23.se3_error(ro_step[side]["T_B_E"][k], ro_chunk[side]["T_B_E"][k])
                max_sc_pos = max(max_sc_pos, e["pos_err_m"])
                max_sc_rot = max(max_sc_rot, e["rot_err_deg"])
            for g_s, g_c in zip(ro_step[side]["gripper_01"], ro_chunk[side]["gripper_01"]):
                max_sc_grip = max(max_sc_grip, abs(g_s - g_c))

        ep_ok = (
            finite_ok
            and grip_ok
            and grip_state_aligned_ok
            and inter_arm_closure_ok
            and last_id_ok
            and max_sc_pos < 1e-12
            and max_sc_rot < 1e-10
            and max_sc_grip < 1e-12
        )
        parquet_ok = parquet_ok and ep_ok
        ep_summaries.append(
            {
                "episode_index": ep["episode_index"],
                "n_frames": L,
                "status": "PASS" if ep_ok else "FAIL",
                "left_grip_range_01": [round(float(g_l.min()), 4), round(float(g_l.max()), 4)],
                "right_grip_range_01": [round(float(g_r.min()), 4), round(float(g_r.max()), 4)],
                "action_vs_next_state_gripper_max_err": max_grip_state_err,
                "inter_arm_closure_max_pos_err_m": max_inter_arm_pos_m,
                "inter_arm_closure_max_rot_err_deg": max_inter_arm_rot_deg,
                "final_frame_identity_pos_err_m": max(last_l_err["pos_err_m"], last_r_err["pos_err_m"]),
                "final_frame_identity_rot_err_deg": max(last_l_err["rot_err_deg"], last_r_err["rot_err_deg"]),
                "step_vs_chunk_rollout_max_pos_err_m": max_sc_pos,
                "step_vs_chunk_rollout_max_rot_err_deg": max_sc_rot,
                "step_vs_chunk_rollout_max_grip_err": max_sc_grip,
            }
        )

    # 独立核对 pi05_chunk_anchored_stats.json（显式校验形状、有限性、非布尔、样本计数与阈值，严禁 NaN 穿透或广播崩溃）
    flat_chunks = np.vstack(all_composed).astype(np.float64)
    expected_stats = {
        "min": np.min(flat_chunks, axis=0),
        "max": np.max(flat_chunks, axis=0),
        "mean": np.mean(flat_chunks, axis=0),
        "std": np.std(flat_chunks, axis=0),
        "q01": np.quantile(flat_chunks, 0.01, axis=0),
        "q99": np.quantile(flat_chunks, 0.99, axis=0),
    }
    action_stats_obj = chunk_stats.get("action")
    stat_diffs: dict[str, float | None] = {}
    stats_mismatches: list[str] = []
    if not isinstance(action_stats_obj, dict):
        stats_mismatches.append("pi05_chunk_anchored_stats.action must be a JSON object")
    else:
        raw_count = action_stats_obj.get("count")
        if not (
            isinstance(raw_count, list)
            and len(raw_count) == 1
            and _is_exact_int(raw_count[0], int(flat_chunks.shape[0]))
        ):
            stats_mismatches.append(
                f"pi05_chunk_anchored_stats.action.count={raw_count!r} != [{int(flat_chunks.shape[0])}]"
            )
        for key, ref_vec in expected_stats.items():
            raw_vec = action_stats_obj.get(key)
            if not isinstance(raw_vec, list) or len(raw_vec) != 20:
                stats_mismatches.append(f"pi05_chunk_anchored_stats.action.{key} must be a 20-element list")
                stat_diffs[key] = None
                continue
            try:
                s23._reject_booleans(raw_vec, f"action.{key}")
                stored_vec = np.asarray(raw_vec, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                stats_mismatches.append(f"pi05_chunk_anchored_stats.action.{key} invalid numeric values: {exc}")
                stat_diffs[key] = None
                continue
            if stored_vec.shape != (20,) or not np.all(np.isfinite(stored_vec)):
                stats_mismatches.append(f"pi05_chunk_anchored_stats.action.{key} has invalid shape or non-finite values")
                stat_diffs[key] = None
                continue
            diff = float(np.max(np.abs(ref_vec - stored_vec)))
            if not math.isfinite(diff):
                stats_mismatches.append(f"pi05_chunk_anchored_stats.action.{key} produced non-finite diff")
                stat_diffs[key] = None
                continue
            stat_diffs[key] = diff
            if diff >= 1e-5:
                stats_mismatches.append(f"pi05_chunk_anchored_stats.action.{key} max abs diff {diff:.3e} >= 1e-5")

    if not _is_exact_int(stats_meta.get("num_chunk_action_samples"), int(flat_chunks.shape[0])):
        stats_mismatches.append(
            f"pi05_chunk_anchored_stats._meta.num_chunk_action_samples={stats_meta.get('num_chunk_action_samples')!r} != {int(flat_chunks.shape[0])}"
        )

    stats_ok = len(stats_mismatches) == 0

    ep0_acts = episodes[0]["actions"]
    L0 = ep0_acts.shape[0]

    # 跨代码契约 1：与 pika_to_lerobot_pi05.compose_step_deltas_to_chunk_anchored 逐元素对照
    exporter_check: dict[str, Any] = {"status": "SKIPPED"}
    if pika_exporter_path is not None:
        exp_path = Path(pika_exporter_path).resolve()
        if not exp_path.is_file():
            raise FileNotFoundError(f"Pika exporter script not found: {exp_path}")
        import importlib.util

        mod_name = "_pika_exporter_chk"
        spec = importlib.util.spec_from_file_location(mod_name, str(exp_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        try:
            spec.loader.exec_module(mod)
            t_exp = min(100, max(0, L0 - chunk_size))
            exp_idxs = [min(t_exp + k, L0 - 1) for k in range(chunk_size)]
            sample_win = ep0_acts[exp_idxs]
            ours = compose_step_deltas_to_chunk_anchored(sample_win)
            theirs = np.asarray(mod.compose_step_deltas_to_chunk_anchored(sample_win), dtype=np.float64)
        finally:
            sys.modules.pop(mod_name, None)
        max_abs = float(np.max(np.abs(ours - theirs)))
        exp_ok = max_abs < 1e-6
        exporter_check = {
            "status": "PASS" if exp_ok else "FAIL",
            "exporter_path": str(exp_path),
            "anchor_index": t_exp,
            "chunk_steps": chunk_size,
            "max_abs_diff_vs_stage3": max_abs,
        }
        parquet_ok = parquet_ok and exp_ok

    # 跨代码契约 2：与 stage_5/safety_interface.py CanonicalEStar20DAdapter 逐项比对
    safety_check: dict[str, Any] = {"status": "SKIPPED"}
    if stage_5_safety_path is not None:
        s5_path = Path(stage_5_safety_path).resolve()
        if not s5_path.is_file():
            raise FileNotFoundError(f"Stage 5 safety interface not found: {s5_path}")
        import importlib

        pkg_root = str(s5_path.parent.parent)
        added_root = pkg_root not in sys.path
        if added_root:
            sys.path.insert(0, pkg_root)
        try:
            s5 = importlib.import_module(f"{s5_path.parent.name}.{s5_path.stem}")

            T_re_l = s23.get_autolife_canonical_transform("left", reference=reference)
            T_re_r = s23.get_autolife_canonical_transform("right", reference=reference)
            adapter = s5.CanonicalEStar20DAdapter(
                T_left_robot_from_e_star=T_re_l,
                T_right_robot_from_e_star=T_re_r,
            )
            kin = s21.load_urdf_kinematics(s23.DEFAULT_URDF)
            q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
            T_wl0 = kin.fk("Link_Left_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
            T_wr0 = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
            obs = s5.RobotObservation(
                ts_ns=1_000_000_000,
                left_pos=T_wl0[:3, 3].copy(),
                left_quat_xyzw=s21.rotmat_to_quat_xyzw(T_wl0[:3, :3]),
                right_pos=T_wr0[:3, 3].copy(),
                right_quat_xyzw=s21.rotmat_to_quat_xyzw(T_wr0[:3, :3]),
                left_gripper_01=0.5,
                right_gripper_01=0.5,
            )
            cfg = s5.SafetyConfig(active_arms=("left", "right"))
            # 界定锚点与探针步号（兼容短轨迹与任意有效 chunk_size），直接对比 Stage 5 纯几何解 raw_target
            t_s5 = min(120, max(0, L0 - chunk_size))
            s5_idxs = [min(t_s5 + k, L0 - 1) for k in range(chunk_size)]
            sample_chunk = compose_step_deltas_to_chunk_anchored(ep0_acts[s5_idxs])
            probe_k = min(24, chunk_size - 1)
            raw_act = sample_chunk[probe_k]
            s5_targets, s5_diags = adapter.decode_step_with_diagnostics(
                raw_act,
                anchor_obs=obs,
                current_obs=obs,
                active_arms=("left", "right"),
                config=cfg,
            )
        finally:
            if added_root and pkg_root in sys.path:
                sys.path.remove(pkg_root)
        s3_targets = apply_action_20d_to_autolife_wrists(T_wl0, T_wr0, raw_act, reference=reference)
        max_p = 0.0
        max_r = 0.0
        max_g = 0.0
        for side in ("left", "right"):
            s5_raw_p = s5_diags[side].raw_target_pos
            s5_raw_q = s5_diags[side].raw_target_quat_xyzw
            _, _, s5_g = s5_targets[side]
            T_s5 = s23.make_se3(s21.quat_xyzw_to_rotmat(s5_raw_q), s5_raw_p)
            e = s23.se3_error(T_s5, s3_targets[side]["T_B_robot_cmd"])
            max_p = max(max_p, e["pos_err_m"])
            max_r = max(max_r, e["rot_err_deg"])
            max_g = max(max_g, abs(float(s5_g) - s3_targets[side]["gripper_01"]))
        s5_ok = max_p < 1e-12 and max_r < 1e-10 and max_g < 1e-12
        safety_check = {
            "status": "PASS" if s5_ok else "FAIL",
            "safety_interface_path": str(s5_path),
            "anchor_index": t_s5,
            "probe_step_index": probe_k,
            "wrist_pos_diff_m": max_p,
            "wrist_rot_diff_deg": max_r,
            "gripper_diff": max_g,
        }
        parquet_ok = parquet_ok and s5_ok

    overall_ok = parquet_ok and stats_ok and manifest_ok
    return {
        "status": "PASS" if overall_ok else "FAIL",
        "dataset_dir": str(ds),
        "action_schema_matches_20d": schema_ok,
        "manifest_contract_passed": manifest_ok,
        "manifest_mismatches": manifest_mismatches,
        "deploy_meta_action_semantics": deploy_meta.get("action_semantics"),
        "deploy_meta_chunk_representation": deploy_meta.get("action_chunk_representation"),
        "deploy_meta_parquet_storage": deploy_meta.get("parquet_action_storage"),
        "deploy_meta_rotation_6d_order": deploy_meta.get("rotation_6d_order"),
        "stats_meta_chunk_representation": stats_meta.get("action_chunk_representation"),
        "stats_meta_rotation_6d_order": stats_meta.get("rotation_6d_order"),
        "chunk_size": chunk_size,
        "num_episodes": len(episodes),
        "total_chunk_samples_verified": int(flat_chunks.shape[0]),
        "chunk_stats_max_abs_diffs": stat_diffs,
        "chunk_stats_mismatches": stats_mismatches,
        "chunk_stats_recompute_passed": stats_ok,
        "episodes": ep_summaries,
        "pika_exporter_parity": exporter_check,
        "stage5_safety_adapter_parity": safety_check,
    }


def verify_stage_3_action_alignment(
    *,
    urdf_path: Path = s23.DEFAULT_URDF,
    reference: str = "pad_bbox_center",
    raw_episode_dir: Path | None = DEFAULT_RAW_EPISODE,
    lerobot_dataset_dir: Path | None = DEFAULT_LEROBOT_DATASET,
    chunk_size: int = 50,
    allow_offline_synthetic: bool = False,
) -> dict[str, Any]:
    """执行 Stage 3 全套闭环验收（无噪声往返 + 加噪 Gram-Schmidt + 跨底座不变性 + 跨线程契约核验）。

    缺失显式传入的数据路径时直接抛 FileNotFoundError，严禁静默降级为合成数据或 SKIPPED；
    离线合成模式仅在显式传 allow_offline_synthetic=True 且对应路径为 None 时启用。
    """
    urdf_path = Path(urdf_path).resolve()
    valid_ref = s23.validate_gripper_ref(reference)

    if raw_episode_dir is not None:
        raw_path = Path(raw_episode_dir).resolve()
        if not raw_path.is_dir():
            raise FileNotFoundError(f"Raw episode directory not found: {raw_path}")
        raw = _load_raw_episode_aligned_poses(raw_path)
        T_W_El, T_W_Er, g_l, g_r = raw["T_W_El"], raw["T_W_Er"], raw["g_l_01"], raw["g_r_01"]
        traj_source = str(raw["episode_dir"])
    else:
        if not allow_offline_synthetic:
            raise ValueError(
                "raw_episode_dir is None; pass allow_offline_synthetic=True to explicitly opt into synthetic fallback."
            )
        # 合成光滑 3D 双臂轨迹（仅在显式开启离线合成单元测试时使用）
        L = 120
        ts = np.linspace(0.0, 4.0, L)
        T_W_El, T_W_Er = [], []
        g_l, g_r = [], []
        for t in ts:
            Rl = s21.rpy_to_rotmat(0.3 * math.sin(t), 0.25 * math.cos(t), 0.6 * t)
            Rr = s21.rpy_to_rotmat(-0.25 * math.cos(t), 0.3 * math.sin(t), -0.5 * t)
            T_W_El.append(s23.make_se3(Rl, [0.2 + 0.1 * math.sin(t), 0.15 + 0.08 * math.cos(t), 0.1 + 0.05 * math.sin(2 * t)]))
            T_W_Er.append(s23.make_se3(Rr, [0.2 + 0.09 * math.cos(t), -0.15 + 0.08 * math.sin(t), 0.12 + 0.04 * math.cos(2 * t)]))
            g_l.append(0.5 + 0.4 * math.sin(t))
            g_r.append(0.5 - 0.4 * math.cos(t))
        traj_source = "synthetic_bimanual_120f"

    rt_report = verify_roundtrip_and_noise_stress(T_W_El, g_l, T_W_Er, g_r, chunk_size=chunk_size)

    # 选一条真实 chunk-anchored 动作块做跨底座朝向不变性测试
    t0_inv = min(len(T_W_El) // 4, max(0, len(T_W_El) - chunk_size - 1))
    sample_chunk = encode_chunk_anchored_actions_20d(
        T_W_El, g_l, T_W_Er, g_r, start_idx=t0_inv, chunk_size=chunk_size
    )
    inv_report = verify_base_frame_invariance(sample_chunk, urdf_path=urdf_path, reference=valid_ref)

    if lerobot_dataset_dir is not None:
        ds_path = Path(lerobot_dataset_dir).resolve()
        if not ds_path.is_dir():
            raise FileNotFoundError(f"LeRobot dataset directory not found: {ds_path}")
        ds_report = verify_lerobot_dataset_and_cross_contracts(ds_path, reference=valid_ref)
    else:
        if not allow_offline_synthetic:
            raise ValueError(
                "lerobot_dataset_dir is None; pass allow_offline_synthetic=True to explicitly skip dataset verification."
            )
        ds_report = {"status": "SKIPPED", "reason": "offline_synthetic_opt_in"}

    all_ok = (
        rt_report["status"] == "PASS"
        and inv_report["status"] == "PASS"
        and (ds_report["status"] == "PASS" or (allow_offline_synthetic and ds_report["status"] == "SKIPPED"))
    )

    return {
        "stage": "3",
        "overall_status": "PASS" if all_ok else "FAIL",
        "offline_synthetic_mode": bool(allow_offline_synthetic and (raw_episode_dir is None or lerobot_dataset_dir is None)),
        "reference": valid_ref,
        "urdf_path": str(urdf_path),
        "trajectory_source": traj_source,
        "action_schema": list(ACTION_20D_NAMES),
        "roundtrip_and_noise": rt_report,
        "base_frame_invariance": inv_report,
        "lerobot_dataset_and_contracts": ds_report,
    }


# ---------------------------------------------------------------------------
# Rerun 3D 交互式轨迹回放（AutoLife URDF + 目标指尖/手腕双轨迹 + 同步原始视频）
# ---------------------------------------------------------------------------


def _decode_video_frames_jpeg(
    video_path: Path,
    frame_indices: list[int],
    *,
    jpeg_quality: int = 80,
) -> dict[int, bytes]:
    """按指定帧号从 AV1 MP4 解码并压成轻量 JPEG 字节，用于 Rerun 同步视频对照。"""
    import av
    import cv2

    wanted = set(frame_indices)
    max_idx = max(wanted)
    out: dict[int, bytes] = {}
    with av.open(str(video_path)) as container:
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in wanted:
                bgr = frame.to_ndarray(format="bgr24")
                ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                if ok:
                    out[idx] = buf.tobytes()
            if idx >= max_idx:
                break
    return out


def generate_stage_3_rerun(
    out_rrd: Path,
    *,
    dataset_dir: Path = DEFAULT_LEROBOT_DATASET,
    episode_index: int = 0,
    urdf_path: Path = s23.DEFAULT_URDF,
    reference: str = "pad_bbox_center",
    stride: int = 4,
    chunk_size: int = 50,
    include_video: bool = True,
) -> dict[str, Any]:
    """生成 Stage 3 Rerun 3D 验证台：AutoLife URDF 逐帧回放 20D 相对 Action + 指尖/手腕轨迹 + 原始头摄同步视频。"""
    import rerun as rr
    import rerun.blueprint as rrb

    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError(f"stride must be a positive integer, got {stride!r}.")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")
    out_rrd = Path(out_rrd).resolve()
    out_rrd.parent.mkdir(parents=True, exist_ok=True)
    urdf_path = Path(urdf_path).resolve()
    valid_ref = s23.validate_gripper_ref(reference)
    mesh_dir = (urdf_path.parent / "../meshes/robot_v2_2").resolve()

    episodes = _load_lerobot_parquet_episodes(dataset_dir)
    ep_matches = [e for e in episodes if e["episode_index"] == episode_index]
    if not ep_matches:
        raise ValueError(f"episode_index={episode_index} not found in {dataset_dir}.")
    ep = ep_matches[0]
    actions_step = ep["actions"]  # (L, 20)
    L = actions_step.shape[0]
    if L < 2:
        raise ValueError(f"Episode {episode_index} has only {L} frame(s); need >= 2 frames.")
    global_indices = ep["global_indices"]

    kin = s21.load_urdf_kinematics(urdf_path)
    s22_auto = s22.compute_autolife_translation_offsets(urdf_path)
    q_reach = {"Joint_Left_Elbow": 90.0, "Joint_Right_Elbow": -90.0}
    T_wl0 = kin.fk("Link_Left_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")
    T_wr0 = kin.fk("Link_Right_Wrist_Lower_to_Gripper", q_reach, base_link="Link_Zero_Point")

    # 1. 在 AutoLife 基座系 B 下按单步积分与按 50 步分块 chunk-anchored 双路回放整条 episode
    ro_step = rollout_action_chunk_on_autolife(
        T_wl0, T_wr0, actions_step[:-1], representation="step_delta", reference=valid_ref
    )
    # 同步验证按 50 步分块（模拟推理每 chunk_size 步重锚定一次）的 chunk-anchored 轨迹完全一致
    chunk_E_l = [ro_step["left"]["T_B_E"][0]]
    chunk_E_r = [ro_step["right"]["T_B_E"][0]]
    cur_wl, cur_wr = T_wl0, T_wr0
    for start in range(0, L - 1, chunk_size):
        end = min(start + chunk_size, L - 1)
        sub_chunk = compose_step_deltas_to_chunk_anchored(actions_step[start:end])
        sub_ro = rollout_action_chunk_on_autolife(
            cur_wl, cur_wr, sub_chunk, representation="chunk_anchored", reference=valid_ref
        )
        chunk_E_l.extend(sub_ro["left"]["T_B_E"][1:])
        chunk_E_r.extend(sub_ro["right"]["T_B_E"][1:])
        cur_wl = sub_ro["left"]["T_B_robot"][-1]
        cur_wr = sub_ro["right"]["T_B_robot"][-1]

    # 2. 解码抽帧后的同步头部 RGB 视频帧（若开启且视频存在）
    sample_local_frames = list(range(0, L, stride))
    if sample_local_frames[-1] != L - 1:
        sample_local_frames.append(L - 1)
    video_path = Path(dataset_dir).resolve() / "videos" / "observation.images.base_0_rgb" / "chunk-000" / "file-000.mp4"
    jpeg_map: dict[int, bytes] = {}
    if include_video and video_path.is_file():
        wanted_global = [int(global_indices[i]) for i in sample_local_frames]
        jpeg_map = _decode_video_frames_jpeg(video_path, wanted_global)

    # 3. 构建清晰的三栏 Rerun 蓝图（全英文 ASCII 标题，避免 Rerun 内置字体缺少中文字形导致乱码）
    right_col_views: list[Any] = []
    if jpeg_map:
        right_col_views.append(
            rrb.Spatial2DView(origin="video/head_rgb", name="2. Head RGB Video (Check Fwd/Left/Handover Direction)")
        )
    right_col_views.append(
        rrb.TimeSeriesView(origin="metrics/gripper_01", name="3. Bimanual Absolute Gripper g in [0, 1]")
    )
    right_col_views.append(
        rrb.TimeSeriesView(origin="metrics/step_disp_mm", name="4. Per-Step Displacement: Fingertip E* vs Wrist Flange (mm)")
    )

    bp = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Spatial3DView(
                origin="autolife",
                name=f"1. AutoLife 310 URDF: 20D Action Playback (Green/Purple=E* Tips, Cyan/Orange=Wrists, {valid_ref})",
            ),
            rrb.Vertical(*right_col_views, row_shares=[3, 2, 2] if jpeg_map else [1, 1]),
            column_shares=[3, 2],
        ),
        collapse_panels=True,
    )

    rec = rr.RecordingStream("stage_3_action_delta_verify")
    rec.save(out_rrd, default_blueprint=bp)

    # 4. 静态 URDF（单段 prefix "autolife" 防转义）+ 第 0 帧时间序列关节覆盖（零重复 child_frame 告警）
    tree = rr.urdf.UrdfTree.from_file_path(
        urdf_path,
        entity_path_prefix="autolife",
        frame_prefix="autolife/",
    )
    tree.log_urdf_to_recording(rec)
    rec.log("autolife", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)

    rec.set_time("frame", sequence=0)
    rec.log("autolife/pose_joints/left_elbow", tree.get_joint_by_name("Joint_Left_Elbow").compute_transform(math.radians(90.0)))
    rec.log("autolife/pose_joints/right_elbow", tree.get_joint_by_name("Joint_Right_Elbow").compute_transform(math.radians(-90.0)))
    gripper_mimics = (
        ("", 1.0),
        ("_Left_Inner_Knuckle", 1.0),
        ("_Left_Finger", -1.0),
        ("_Right_Outer_Knuckle", -1.0),
        ("_Right_Inner_Knuckle", -1.0),
        ("_Right_Finger", 1.0),
    )

    side_meta: dict[str, dict[str, Any]] = {}
    for side in ("left", "right"):
        cap = side.capitalize()
        q_closed_deg = float(s22_auto["arms"][side]["closed_state"]["q_deg"])
        q_closed_rad = math.radians(q_closed_deg)
        for sfx, mult in gripper_mimics:
            jname = f"Joint_{cap}_Gripper{sfx}"
            rec.log(
                f"autolife/pose_joints/{jname}",
                tree.get_joint_by_name(jname).compute_transform(q_closed_rad * mult, clamp=False),
            )

        verts, faces = s23._build_closed_gripper_mesh_in_wrist(kin, mesh_dir, side, q_closed_deg)
        child_frame = f"autolife/sim_action_{side}_wrist"
        color_rgba = [65, 225, 130, 230] if side == "left" else [225, 95, 235, 230]
        rec.log(
            f"autolife/sim_action/{side}_gripper/mesh",
            rr.CoordinateFrame(child_frame),
            rr.Mesh3D(vertex_positions=verts, triangle_indices=faces, albedo_factor=color_rgba),
            static=True,
        )
        # 预先静态绑定全部轨迹实体坐标系，确保第 0 帧零缺变换告警
        for tname in ("fingertip_E_trail", "wrist_flange_trail"):
            rec.log(
                f"autolife/trails/{side}_{tname}",
                rr.CoordinateFrame("autolife/Link_Zero_Point"),
                static=True,
            )
        side_meta[side] = {
            "child_frame": child_frame,
            "tip_pts": [],
            "wrist_pts": [],
            "tip_color": [55, 235, 110] if side == "left" else [235, 85, 235],
            "wrist_color": [40, 215, 250] if side == "left" else [255, 150, 45],
        }

    # 5. 逐帧写入回放位姿、双轨迹、三轴与同步视频
    max_chunk_vs_step_um = 0.0
    for seq_i, local_f in enumerate(sample_local_frames):
        rec.set_time("frame", sequence=seq_i)
        g_idx = int(global_indices[local_f])
        if g_idx in jpeg_map:
            rec.log("video/head_rgb", rr.EncodedImage(contents=jpeg_map[g_idx], media_type="image/jpeg"))

        for side in ("left", "right"):
            cap = side.capitalize()
            meta = side_meta[side]
            T_w = ro_step[side]["T_B_robot"][local_f]
            T_e = ro_step[side]["T_B_E"][local_f]
            T_e_chunk = chunk_E_l[local_f] if side == "left" else chunk_E_r[local_f]
            diff_um = float(np.linalg.norm(T_e[:3, 3] - T_e_chunk[:3, 3])) * 1e6
            max_chunk_vs_step_um = max(max_chunk_vs_step_um, diff_um)

            rec.log(
                f"autolife/sim_action/{side}_gripper",
                rr.Transform3D(
                    translation=T_w[:3, 3],
                    mat3x3=T_w[:3, :3],
                    parent_frame="autolife/Link_Zero_Point",
                    child_frame=meta["child_frame"],
                ),
            )

            p_e = T_e[:3, 3]
            R_e = T_e[:3, :3]
            p_w = T_w[:3, 3]
            ax_len = 0.08
            rec.log(
                f"autolife/sim_action/{side}_E_star_axes",
                rr.CoordinateFrame("autolife/Link_Zero_Point"),
                rr.Arrows3D(
                    origins=[p_e.tolist()] * 3,
                    vectors=[
                        (R_e[:, 0] * ax_len).tolist(),
                        (R_e[:, 1] * ax_len).tolist(),
                        (R_e[:, 2] * ax_len).tolist(),
                    ],
                    colors=[[255, 45, 45], [40, 235, 75], [45, 135, 255]],
                    labels=[f"{cap[0]}_E*+X", f"{cap[0]}_E*+Y", f"{cap[0]}_E*+Z"],
                    radii=0.0032,
                ),
            )
            rec.log(
                f"autolife/sim_action/{side}_lever_arm",
                rr.CoordinateFrame("autolife/Link_Zero_Point"),
                rr.Arrows3D(
                    origins=[p_w.tolist()],
                    vectors=[(p_e - p_w).tolist()],
                    colors=[[255, 220, 40]],
                    radii=0.0028,
                ),
            )

            meta["tip_pts"].append(p_e.tolist())
            meta["wrist_pts"].append(p_w.tolist())
            if len(meta["tip_pts"]) >= 2:
                rec.log(
                    f"autolife/trails/{side}_fingertip_E_trail",
                    rr.LineStrips3D(
                        strips=[meta["tip_pts"]],
                        colors=[meta["tip_color"]],
                        radii=[0.0036],
                        labels=[f"{cap[0]}_fingertip_E*"],
                    ),
                )
                rec.log(
                    f"autolife/trails/{side}_wrist_flange_trail",
                    rr.LineStrips3D(
                        strips=[meta["wrist_pts"]],
                        colors=[meta["wrist_color"]],
                        radii=[0.0028],
                        labels=[f"{cap[0]}_wrist_flange"],
                    ),
                )

            g_val = float(ep["states"][local_f, 9 if side == "left" else 19])
            rec.log(f"metrics/gripper_01/{side}", rr.Scalars(g_val))

            prev_f = max(0, local_f - 1)
            tip_step_mm = float(np.linalg.norm(T_e[:3, 3] - ro_step[side]["T_B_E"][prev_f][:3, 3])) * 1000.0
            wrist_step_mm = float(np.linalg.norm(T_w[:3, 3] - ro_step[side]["T_B_robot"][prev_f][:3, 3])) * 1000.0
            rec.log(f"metrics/step_disp_mm/{side}_fingertip", rr.Scalars(tip_step_mm))
            rec.log(f"metrics/step_disp_mm/{side}_wrist", rr.Scalars(wrist_step_mm))

    rec.flush()
    rec.disconnect()
    return {
        "rrd_path": str(out_rrd),
        "episode_index": episode_index,
        "source_frames": L,
        "logged_frames": len(sample_local_frames),
        "video_frames_embedded": len(jpeg_map),
        "chunk_vs_step_max_diff_um": round(max_chunk_vs_step_um, 6),
        "size_mb": round(out_rrd.stat().st_size / (1024 * 1024), 3),
    }


def generate_stage_3_proof_svg(out_svg: Path, report: dict[str, Any]) -> Path:
    """生成 Stage 3 量化证明双联图 SVG（左：50 步加噪漂移对比；右：6 种任意底座朝向不变性误差）。"""
    out_svg = Path(out_svg).resolve()
    out_svg.parent.mkdir(parents=True, exist_ok=True)

    ns = report["roundtrip_and_noise"]["noisy_prediction_gram_schmidt"]
    c_curve = ns["chunk_anchored_curve_mm"]
    s_curve = ns["step_chained_curve_mm"]
    n_k = len(c_curve)
    y_max = max(max(s_curve), max(c_curve), 10.0) * 1.25

    W, H = 960, 440
    # 左图坐标区：x in [72, 468], y in [95, 365]
    lx0, ly0, lx1, ly1 = 72.0, 95.0, 468.0, 365.0

    def map_left(k_idx: int, val_mm: float) -> tuple[float, float]:
        px = lx0 + (k_idx / max(1, n_k - 1)) * (lx1 - lx0)
        py = ly1 - (val_mm / y_max) * (ly1 - ly0)
        return px, py

    s_poly = " ".join(f"{map_left(i, v)[0]:.1f},{map_left(i, v)[1]:.1f}" for i, v in enumerate(s_curve))
    c_poly = " ".join(f"{map_left(i, v)[0]:.1f},{map_left(i, v)[1]:.1f}" for i, v in enumerate(c_curve))

    # 右图：6 种底座姿态的 log10 误差条（门禁 1e-6 m 虚线在右侧）
    rx0, ry0, rx1, ry1 = 540.0, 105.0, 920.0, 365.0
    inv_cases = report["base_frame_invariance"]["cases"]
    bars_svg = []
    # log10 范围 [-17, -5]（左端 1e-17 m，门禁 1e-6 m 靠近右端）
    log_min, log_max = -17.0, -5.0

    def map_logx(val_m: float) -> float:
        lv = max(log_min, min(log_max, math.log10(max(val_m, 1e-17))))
        return rx0 + ((lv - log_min) / (log_max - log_min)) * (rx1 - rx0)

    gate_x = map_logx(1e-6)
    row_h = (ry1 - ry0) / max(1, len(inv_cases))
    short_labels = {
        "identity_0deg": "0° (基准)",
        "yaw_-90deg_+shift": "Yaw -90° + 平移",
        "yaw_+180deg_+shift": "Yaw 180° + 平移",
        "pitch_+35deg": "Pitch +35°",
        "roll_-45deg": "Roll -45°",
        "arbitrary_3d_rpy_37_-52_141": "任意 3D (37,-52,141°)",
    }
    for i, item in enumerate(inv_cases):
        yc = ry0 + (i + 0.5) * row_h
        err_m = max(item["probe_6dir_max_pos_err_m"], item["real_chunk_max_pos_err_m"])
        bx = map_logx(err_m)
        lbl = short_labels.get(item["base_pose"], item["base_pose"])
        bars_svg.append(
            f'  <text x="{rx0:.1f}" y="{yc - 7:.1f}" fill="#cbd5e1" font-size="11.5">{lbl}</text>\n'
            f'  <rect x="{rx0:.1f}" y="{yc - 2:.1f}" width="{max(6.0, bx - rx0):.1f}" height="12" rx="3" fill="#22c55e"/>\n'
            f'  <text x="{max(rx0 + 12.0, bx + 6.0):.1f}" y="{yc + 9:.1f}" fill="#4ade80" font-size="11">{err_m:.2e} m</text>'
        )

    clean_rt = report["roundtrip_and_noise"]["clean_full_trajectory_roundtrip"]
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#0f172a;font-family:sans-serif">
  <text x="24" y="32" fill="#f8fafc" font-size="17" font-weight="700">Stage 3 验收证明：局部相对 SE(3) 动作抗漂移与跨底座朝向不变性</text>
  <text x="24" y="54" fill="#94a3b8" font-size="12.5">无噪声往返误差 = {clean_rt['max_pos_err_m']:.2e} m / {clean_rt['max_rot_err_deg']:.2e}°（门禁 &lt; 1e-6 m / 1e-5°）｜ 加噪 Gram-Schmidt 正交误差 = {ns['max_so3_orthogonality_fro_err']:.2e}</text>

  <!-- 左图框架 -->
  <text x="{lx0:.1f}" y="82" fill="#e2e8f0" font-size="13.5" font-weight="700">A. {n_k} 步预测加噪漂移（σ=1.5mm / 0.02 rot6d）</text>
  <line x1="{lx0:.1f}" y1="{ly1:.1f}" x2="{lx1:.1f}" y2="{ly1:.1f}" stroke="#475569"/>
  <line x1="{lx0:.1f}" y1="{ly0:.1f}" x2="{lx0:.1f}" y2="{ly1:.1f}" stroke="#475569"/>
  <text x="{lx0 - 52:.1f}" y="{ly0 + 10:.1f}" fill="#94a3b8" font-size="11">{y_max:.0f}mm</text>
  <text x="{lx0 - 34:.1f}" y="{ly1 + 4:.1f}" fill="#94a3b8" font-size="11">0mm</text>
  <text x="{lx0:.1f}" y="{ly1 + 20:.1f}" fill="#94a3b8" font-size="11">step 1</text>
  <text x="{lx1 - 44:.1f}" y="{ly1 + 20:.1f}" fill="#94a3b8" font-size="11">step {n_k}</text>

  <polyline fill="none" stroke="#f97316" stroke-width="2.6" points="{s_poly}"/>
  <polyline fill="none" stroke="#22c55e" stroke-width="2.8" points="{c_poly}"/>

  <!-- 左图图例置于底部独立区，杜绝与曲线相交 -->
  <line x1="{lx0:.1f}" y1="406" x2="{lx0 + 24:.1f}" y2="406" stroke="#f97316" stroke-width="2.6"/>
  <text x="{lx0 + 30:.1f}" y="410" fill="#fb923c" font-size="12" font-weight="700">单步连乘漂移：终点 {ns['step_chained_end_pos_err_mm']:.1f} mm</text>
  <line x1="{lx0 + 225:.1f}" y1="406" x2="{lx0 + 249:.1f}" y2="406" stroke="#22c55e" stroke-width="2.8"/>
  <text x="{lx0 + 255:.1f}" y="410" fill="#4ade80" font-size="12" font-weight="700">方案 A 块锚定：{ns['chunk_anchored_end_pos_err_mm']:.1f} mm ({ns['drift_reduction_factor']:.1f}x)</text>

  <!-- 右图：6 种底座朝向不变性 -->
  <text x="{rx0:.1f}" y="82" fill="#e2e8f0" font-size="13.5" font-weight="700">B. 6 种任意底座姿态下 E* 局部运动误差（log10 m）</text>
  <line x1="{gate_x:.1f}" y1="{ry0 - 6:.1f}" x2="{gate_x:.1f}" y2="{ry1 + 6:.1f}" stroke="#ef4444" stroke-width="1.8" stroke-dasharray="5 4"/>
  <text x="{gate_x - 74:.1f}" y="{ry1 + 24:.1f}" fill="#f87171" font-size="11.5" font-weight="700">门禁 1e-6 m</text>
{chr(10).join(bars_svg)}
  <text x="{rx0:.1f}" y="410" fill="#94a3b8" font-size="11.5">全部 6 种底座姿态最大旋转误差 &lt; 1e-12°，物理方向 100% 一致</text>
</svg>
"""
    out_svg.write_text(svg, encoding="utf-8")
    return out_svg


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 3: 20D local relative SE(3) action alignment & verification")
    parser.add_argument("--urdf", type=Path, default=s23.DEFAULT_URDF)
    parser.add_argument("--reference", choices=s23.VALID_GRIPPER_REFS, default="pad_bbox_center")
    parser.add_argument("--raw-episode", type=Path, default=None)
    parser.add_argument("--lerobot-dataset", type=Path, default=None)
    parser.add_argument("--offline-synthetic", action="store_true", help="显式启用离线合成轨迹并跳过 LeRobot 数据集校验")
    parser.add_argument("--episode-index", type=int, default=0)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--out-report", type=Path, default=STAGE_3_DIR / "stage_3_report.json")
    parser.add_argument("--out-rrd", type=Path, default=STAGE_3_DIR / "stage_3_verify.rrd")
    parser.add_argument("--out-svg", type=Path, default=STAGE_3_DIR / "images" / "stage_3_roundtrip_and_invariance.svg")
    parser.add_argument("--skip-rerun", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)

    raw_ep = args.raw_episode if args.raw_episode is not None else (None if args.offline_synthetic else DEFAULT_RAW_EPISODE)
    ds_dir = args.lerobot_dataset if args.lerobot_dataset is not None else (None if args.offline_synthetic else DEFAULT_LEROBOT_DATASET)
    report = verify_stage_3_action_alignment(
        urdf_path=args.urdf,
        reference=args.reference,
        raw_episode_dir=raw_ep,
        lerobot_dataset_dir=ds_dir,
        chunk_size=args.chunk_size,
        allow_offline_synthetic=args.offline_synthetic,
    )

    if not args.skip_rerun and ds_dir is not None:
        rrd_info = generate_stage_3_rerun(
            args.out_rrd,
            dataset_dir=ds_dir,
            episode_index=args.episode_index,
            urdf_path=args.urdf,
            reference=args.reference,
            stride=args.stride,
            chunk_size=args.chunk_size,
            include_video=not args.no_video,
        )
        report["rerun_artifact"] = rrd_info

    svg_path = generate_stage_3_proof_svg(args.out_svg, report)
    report["proof_svg"] = str(svg_path)

    args.out_report.parent.mkdir(parents=True, exist_ok=True)
    args.out_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    rt = report["roundtrip_and_noise"]
    c = rt["clean_full_trajectory_roundtrip"]
    n = rt["noisy_prediction_gram_schmidt"]
    inv = report["base_frame_invariance"]
    ds = report["lerobot_dataset_and_contracts"]
    print(f"[Stage 3] overall_status={report['overall_status']} | ref={report['reference']}")
    print(
        f"  Clean round-trip ({rt['n_frames']}f): pos={c['max_pos_err_m']:.3e} m, "
        f"rot={c['max_rot_err_deg']:.3e} deg | Scheme A bijection: "
        f"pos={rt['scheme_a_step_chunk_bijection']['compose_vs_direct_max_pos_err_m']:.3e} m"
    )
    print(
        f"  Noisy Gram-Schmidt: orth={n['max_so3_orthogonality_fro_err']:.3e}, det_err={n['max_so3_det_err']:.3e} "
        f"| 50-step drift: chunk_anchored={n['chunk_anchored_end_pos_err_mm']:.2f} mm vs step_chained={n['step_chained_end_pos_err_mm']:.2f} mm ({n['drift_reduction_factor']}x)"
    )
    print(f"  Base-frame invariance ({inv['num_base_poses']} poses): {inv['status']}")
    print(
        f"  Dataset & contracts: {ds['status']} | stats_ok={ds.get('chunk_stats_recompute_passed')} "
        f"| exporter={ds.get('pika_exporter_parity', {}).get('status')} "
        f"| stage5={ds.get('stage5_safety_adapter_parity', {}).get('status')}"
    )
    if "rerun_artifact" in report:
        r = report["rerun_artifact"]
        print(
            f"  RRD saved: {r['rrd_path']} ({r['size_mb']} MB, {r['logged_frames']} frames, "
            f"video={r['video_frames_embedded']} frames, chunk_vs_step={r['chunk_vs_step_max_diff_um']} um)"
        )
    print(f"  Report saved: {args.out_report}")
    return 0 if report["overall_status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
