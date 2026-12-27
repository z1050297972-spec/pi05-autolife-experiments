"""逐维精确向量统计量（锁定左爪常数 ``I_4``）与方案 A 块锚定动作统计量重算。"""

from __future__ import annotations

from typing import Any

import numpy as np

from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M
from policy_contract import (
    REQUIRED_STAT_KEYS as ALL_STAT_KEYS,
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_ROTATION_6D_ORDER,
    IDENTITY_POSE9D_F64,
    compose_step_deltas_to_chunk_anchored,
)
from se3_math import (
    as_positive_int,
    as_real_numeric_array,
    as_strict_bool,
    geodesic_angle_deg_batch,
    rot6d_col_major_to_rotmat_batch,
)

STAT_VALUE_KEYS = tuple(key for key in ALL_STAT_KEYS if key != "count")

_COMPOSE_POS_TOL_M = 5e-4
_COMPOSE_ROT_TOL_DEG = 5e-2


def compute_exact_vector_stats(
    arr: np.ndarray, *, lock_identity_left_pose: bool = False
) -> dict[str, list[Any]]:
    """以 float64 精确计算逐维统计量。

    ``lock_identity_left_pose=True`` 时把常数左爪 ``I_4`` 维 ``[0:9]`` 锁成精确常数、``std=0``，
    使 LeRobot ``QUANTILES`` 归一化中 ``(tensor - q01)`` 恰为 0。
    """
    as_strict_bool(lock_identity_left_pose, "lock_identity_left_pose")
    a = as_real_numeric_array(arr, "stats", ndim=2)
    if a.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D array for stats, got shape={a.shape}")

    quantile_keys = [key for key in STAT_VALUE_KEYS if key.startswith("q")]
    quantiles = np.quantile(a, [int(key[1:]) / 100 for key in quantile_keys], axis=0)
    stats: dict[str, list[Any]] = {
        "min": np.min(a, axis=0).tolist(),
        "max": np.max(a, axis=0).tolist(),
        "mean": np.mean(a, axis=0).tolist(),
        "std": np.std(a, axis=0).tolist(),
        "count": [int(a.shape[0])],
        **dict(zip(quantile_keys, quantiles.tolist())),
    }
    if lock_identity_left_pose and a.shape[1] == 20:
        if np.max(np.abs(a[:, 0:9] - IDENTITY_POSE9D_F64[None, :])) > 0.0:
            raise ValueError("Left pose dims [0:9] are not exact I_4 in pure UMI state.")
        for key in STAT_VALUE_KEYS:
            stats[key][:9] = [0.0] * 9 if key == "std" else IDENTITY_POSE9D_F64.tolist()
    return stats


def _integrate_step_deltas_to_se3_chain(
    step_actions: np.ndarray, offset: int
) -> tuple[np.ndarray, np.ndarray]:
    """由 ``(L, 20)`` 单步增量动作积分出单臂相对轨迹 ``(p[L, 3], R[L, 3, 3])``。"""
    L = int(step_actions.shape[0])
    dp_all = np.asarray(step_actions[:, offset : offset + 3], dtype=np.float64)
    dR_all = rot6d_col_major_to_rotmat_batch(step_actions[:, offset + 3 : offset + 9])
    p_chain = np.zeros((L, 3), dtype=np.float64)
    R_chain = np.empty((L, 3, 3), dtype=np.float64)
    R_chain[0] = np.eye(3, dtype=np.float64)
    for t in range(L - 1):
        p_chain[t + 1] = p_chain[t] + R_chain[t] @ dp_all[t]
        R_chain[t + 1] = R_chain[t] @ dR_all[t]
    return p_chain, R_chain


def _closed_form_anchored_chunks(
    states_f32: np.ndarray, actions_f32: np.ndarray, chunk_size: int
) -> np.ndarray:
    """闭式计算一条 episode 每个锚点 ``t0`` 的块锚定动作 ``(L, chunk_size, 20)``（尾部截断到末帧）。"""
    L = int(states_f32.shape[0])
    p_l, R_l = _integrate_step_deltas_to_se3_chain(actions_f32, 0)
    p_r, R_r = _integrate_step_deltas_to_se3_chain(actions_f32, 10)
    g_l = states_f32[:, 9].astype(np.float64)
    g_r = states_f32[:, 19].astype(np.float64)

    k_offsets = np.arange(1, chunk_size + 1, dtype=np.int64)[None, :]
    t0 = np.arange(L, dtype=np.int64)[:, None]
    t1 = np.minimum(t0 + k_offsets, L - 1)

    chunks_20d = np.empty((L, chunk_size, 20), dtype=np.float64)
    for p_arr, R_arr, g_arr, offset in ((p_l, R_l, g_l, 0), (p_r, R_r, g_r, 10)):
        inv_R = np.swapaxes(R_arr, 1, 2)
        dp = np.einsum("lij,lkj->lki", inv_R, p_arr[t1] - p_arr[:, None, :])
        dR = np.einsum("lij,lkjm->lkim", inv_R, R_arr[t1])
        chunks_20d[:, :, offset : offset + 3] = dp
        chunks_20d[:, :, offset + 3 : offset + 6] = dR[:, :, :, 0]
        chunks_20d[:, :, offset + 6 : offset + 9] = dR[:, :, :, 1]
        chunks_20d[:, :, offset + 9] = g_arr[t1]
    return chunks_20d


def _compose_parity_errors(
    actions_f32: np.ndarray,
    chunks_20d: np.ndarray,
    chunk_size: int,
    *,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> tuple[float, float]:
    """在关键探针锚点上比对 ``policy_contract.compose_step_deltas_to_chunk_anchored`` 在线连乘与闭式块锚定。"""
    L = int(actions_f32.shape[0])
    max_pos_err_m = 0.0
    max_rot_err_deg = 0.0
    for a_idx in sorted({0, L // 2, max(0, L - 3), L - 1}):
        idx_slice = np.minimum(a_idx + np.arange(chunk_size, dtype=np.int64), L - 1)
        composed = compose_step_deltas_to_chunk_anchored(actions_f32[idx_slice], max_open_m=max_open_m)
        ref_chunk = chunks_20d[a_idx]
        for offset in (0, 10):
            pos_diff = np.linalg.norm(
                composed[:, offset : offset + 3] - ref_chunk[:, offset : offset + 3],
                axis=1,
            )
            max_pos_err_m = max(max_pos_err_m, float(np.max(pos_diff)))
            R_c = rot6d_col_major_to_rotmat_batch(composed[:, offset + 3 : offset + 9])
            R_ref = rot6d_col_major_to_rotmat_batch(ref_chunk[:, offset + 3 : offset + 9])
            max_rot_err_deg = max(
                max_rot_err_deg, float(np.max(geodesic_angle_deg_batch(R_c, R_ref)))
            )
    return max_pos_err_m, max_rot_err_deg


def compute_chunk_anchored_stats_from_episodes(
    episodes_data: list[tuple[int, np.ndarray, np.ndarray]],
    *,
    chunk_size: int = 50,
    lock_identity_left_pose: bool = True,
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
) -> dict[str, Any]:
    """由剥离或导出后的 episode 数组精确重算方案 A 50 步块锚定统计量。"""
    k_size = as_positive_int(chunk_size, "chunk_size")
    as_strict_bool(lock_identity_left_pose, "lock_identity_left_pose")
    if not episodes_data:
        raise ValueError("No episodes provided for chunk-anchored stats computation.")

    all_states: list[np.ndarray] = []
    all_anchored_actions: list[np.ndarray] = []
    max_compose_pos_err_m = 0.0
    max_compose_rot_err_deg = 0.0

    for ep_idx, states_f32, actions_f32 in episodes_data:
        L = int(states_f32.shape[0])
        if L < 2:
            raise ValueError(f"Episode {ep_idx} has fewer than 2 frames (L={L}).")
        chunks_20d = _closed_form_anchored_chunks(states_f32, actions_f32, k_size)
        pos_err, rot_err = _compose_parity_errors(actions_f32, chunks_20d, k_size, max_open_m=max_open_m)
        max_compose_pos_err_m = max(max_compose_pos_err_m, pos_err)
        max_compose_rot_err_deg = max(max_compose_rot_err_deg, rot_err)

        all_states.append(states_f32.astype(np.float64))
        all_anchored_actions.append(chunks_20d.reshape(-1, 20))

    if max_compose_pos_err_m > _COMPOSE_POS_TOL_M or max_compose_rot_err_deg > _COMPOSE_ROT_TOL_DEG:
        raise RuntimeError(
            "Chunk-anchored step-delta composition check failed: "
            f"pos_err={max_compose_pos_err_m:.3e} m, rot_err={max_compose_rot_err_deg:.3e} deg"
        )

    states_cat = np.concatenate(all_states, axis=0)
    actions_cat = np.concatenate(all_anchored_actions, axis=0)
    return {
        "observation.state": compute_exact_vector_stats(
            states_cat, lock_identity_left_pose=lock_identity_left_pose
        ),
        "action": compute_exact_vector_stats(actions_cat, lock_identity_left_pose=False),
        "_meta": {
            "schema": EXPECTED_CHUNK_STATS_SCHEMA,
            "chunk_size": k_size,
            "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,
            "state_dim": 20,
            "action_dim": 20,
            "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,
            "num_segments": len(episodes_data),
            "num_state_frames": int(states_cat.shape[0]),
            "num_chunk_action_samples": int(actions_cat.shape[0]),
            "compose_verify_max_pos_err_m": round(max_compose_pos_err_m, 9),
            "compose_verify_max_rot_err_deg": round(max_compose_rot_err_deg, 7),
        },
    }


__all__ = [
    "ALL_STAT_KEYS",
    "STAT_VALUE_KEYS",
    "compute_chunk_anchored_stats_from_episodes",
    "compute_exact_vector_stats",
]
