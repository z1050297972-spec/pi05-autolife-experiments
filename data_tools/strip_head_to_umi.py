#!/usr/bin/env python3
"""Losslessly strip head camera & head-frame state from a 3-camera ``umi_ego``
LeRobot v3.0 dataset to produce a training-ready 2-camera pure ``umi`` dataset.

Scheme 1 (exact algebraic head cancellation, zero video re-encoding):
1. Videos: keeps ONLY ``observation.images.left_wrist_0_rgb`` and
   ``observation.images.right_wrist_0_rgb`` (copy or hardlink; drops ``base_0_rgb``).
2. ``data/chunk-*/file-*.parquet``:
   - Preserves ``action`` (already local SE(3) step-deltas in canonical fingertip
     frame ``E*`` + absolute grippers), ``timestamp``, ``frame_index``,
     ``episode_index``, ``index``, ``task_index`` bit-for-bit.
   - Transforms 20D ``observation.state`` from head-camera optical frame ``C``
     (``canonical_c_e_star_20d``) to inter-hand relative frame
     (``canonical_inter_hand_e_star_20d``):
       * left [0:9]  = exact I_4 ([0, 0, 0, 1, 0, 0, 0, 1, 0]), [9] = g_L
       * right[10:19] = T_{E*_L <- E*_R} = inv(T_{C <- E*_L}) @ T_{C <- E*_R}, [19] = g_R
     Head pose T_{W <- C}(t) and hand-eye extrinsics cancel out identically.
   - Verifies inter-hand SE(3) geometric closure H_{t+1} == inv(Delta_L) @ H_t @ Delta_R
     and gripper/terminal-hold invariants across every transition of every episode.
3. ``meta/``:
   - Updates ``info.json`` (removes ``observation.images.base_0_rgb``).
   - Updates ``episodes/chunk-*/file-*.parquet`` (drops all ``base_0_rgb`` video &
     stats columns; recomputes per-episode ``stats/observation.state/*``).
   - Updates ``stats.json`` (drops ``base_0_rgb``; recomputes ``observation.state``).
   - Updates ``pi05_chunk_anchored_stats.json`` (recomputes ``observation.state`` &
     verifies ``action`` chunk-anchored stats from Parquet).
   - Updates ``autolife_deploy_meta.json`` (``mode="umi"``,
     ``expected_state_format="canonical_inter_hand_e_star_20d"``,
     ``handeye_yaml=null``, wrist-only ``camera_feature_map``, recomputed
     ``calibration_fingerprint`` matching ``pika_to_lerobot_pi05.py --mode umi``).
   - Preserves provenance (``tasks.parquet``, ``episode_list.txt``,
     ``source_episode_mapping.json``) and writes ``pi05_export_report.json`` +
     ``strip_to_umi_report.json``.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

HEAD_CAM_KEY = "observation.images.base_0_rgb"
LEFT_WRIST_CAM_KEY = "observation.images.left_wrist_0_rgb"
RIGHT_WRIST_CAM_KEY = "observation.images.right_wrist_0_rgb"
HEAD_RAW_CHANNEL = "camera/color/pikaDepthCamera_h"
LEFT_RAW_CHANNEL = "camera/color/pikaDepthCamera_l"
RIGHT_RAW_CHANNEL = "camera/color/pikaDepthCamera_r"

EXPECTED_ROT6D_ORDER = "column_major_r00_r10_r20_r01_r11_r21"
EXPECTED_ACTION_SEMANTICS = "canonical_e_star_20d"
EXPECTED_ACTION_CHUNK_REP = "chunk_anchored_se3"
EXPECTED_PARQUET_STORAGE = "step_delta_e_star_20d_composable_to_chunk_anchored"
EXPECTED_CHUNK_STATS_SCHEMA = "pika_pi05_chunk_anchored_stats_v1"

IDENTITY_POSE9D_F32 = np.array(
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32
)
IDENTITY_POSE9D_F64 = IDENTITY_POSE9D_F32.astype(np.float64)

_CHUNK_FILE_RE = re.compile(r"chunk-(\d+)/file-(\d+)\.parquet$")

STAT_VALUE_KEYS: tuple[str, ...] = (
    "min",
    "max",
    "mean",
    "std",
    "q01",
    "q10",
    "q50",
    "q90",
    "q99",
)
ALL_STAT_KEYS: tuple[str, ...] = (
    "min",
    "max",
    "mean",
    "std",
    "count",
    "q01",
    "q10",
    "q50",
    "q90",
    "q99",
)


# ---------------------------------------------------------------------------
# Pure-NumPy SE(3) & Column-Major 6D Rotation Primitives
# ---------------------------------------------------------------------------


def rot6d_col_major_to_rotmat_batch(
    rot6d: np.ndarray, *, input_ortho_tol: float = 1e-3
) -> np.ndarray:
    """Convert ``(..., 6)`` column-major rot6d ``[c0, c1]`` to proper ``SO(3)`` matrices.

    Uses scale-invariant 2-pass Gram-Schmidt orthonormalization + cross product,
    and rejects non-finite, degenerate, or severely non-orthonormal inputs.
    """
    arr = np.asarray(rot6d, dtype=np.float64)
    if arr.shape[-1] != 6:
        raise ValueError(f"Expected last dim 6 for rot6d, got shape={arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Non-finite values detected in rot6d array.")

    c0_raw = arr[..., 0:3]
    c1_raw = arr[..., 3:6]
    n0 = np.linalg.norm(c0_raw, axis=-1, keepdims=True)
    n1 = np.linalg.norm(c1_raw, axis=-1, keepdims=True)
    if np.any(n0 < 1e-6) or np.any(n1 < 1e-6):
        raise ValueError("Degenerate near-zero column in rot6d input.")

    # Fail-fast if raw input columns deviate noticeably from unit/orthogonal vectors
    c0_unit_check = c0_raw / n0
    c1_unit_check = c1_raw / n1
    dot_raw = np.abs(np.sum(c0_unit_check * c1_unit_check, axis=-1))
    norm_err = np.maximum(np.abs(n0[..., 0] - 1.0), np.abs(n1[..., 0] - 1.0))
    if np.any(norm_err > input_ortho_tol) or np.any(dot_raw > input_ortho_tol):
        raise ValueError(
            f"Input rot6d violates orthonormality tolerance ({input_ortho_tol}): "
            f"max_norm_err={float(np.max(norm_err)):.3e}, max_dot={float(np.max(dot_raw)):.3e}"
        )

    # 2-pass Gram-Schmidt (matches Stage 3 & pika_to_lerobot_pi05.py)
    b0 = c0_raw / n0
    v1 = c1_raw - np.sum(b0 * c1_raw, axis=-1, keepdims=True) * b0
    nv1 = np.linalg.norm(v1, axis=-1, keepdims=True)
    if np.any(nv1 < 1e-6):
        raise ValueError("Collinear columns in rot6d input.")
    b1 = v1 / nv1
    v1 = b1 - np.sum(b0 * b1, axis=-1, keepdims=True) * b0
    nv1 = np.linalg.norm(v1, axis=-1, keepdims=True)
    if np.any(nv1 < 1e-6):
        raise ValueError("Degenerate second Gram-Schmidt pass in rot6d input.")
    b1 = v1 / nv1
    b2 = np.cross(b0, b1)

    R = np.stack([b0, b1, b2], axis=-1)  # (..., 3, 3)
    # Verify proper SO(3)
    eye3 = np.eye(3, dtype=np.float64)
    ortho_err = np.linalg.norm(np.matmul(np.swapaxes(R, -1, -2), R) - eye3, axis=(-2, -1))
    dets = np.linalg.det(R)
    if np.any(ortho_err > 1e-10) or np.any(np.abs(dets - 1.0) > 1e-10):
        raise ValueError(
            f"Orthonormalized rot6d failed SO(3) check: "
            f"max_ortho_err={float(np.max(ortho_err)):.3e}, min_det={float(np.min(dets)):.6f}"
        )
    return R


def so3_geodesic_deg_batch(R_a: np.ndarray, R_b: np.ndarray) -> np.ndarray:
    """Compute geodesic rotation angle in degrees between batches of SO(3) matrices."""
    R_rel = np.matmul(np.swapaxes(R_a, -1, -2), R_b)
    tr = R_rel[..., 0, 0] + R_rel[..., 1, 1] + R_rel[..., 2, 2]
    cos_val = np.clip((tr - 1.0) * 0.5, -1.0, 1.0)
    return np.degrees(np.arccos(cos_val))


def compose_step_deltas_to_chunk_anchored(step_actions: np.ndarray) -> np.ndarray:
    """Compose ``(H, 20)`` step-deltas ``Delta_T(t -> t+1)`` into chunk-anchored
    ``Delta_T(t0 -> t0+k+1)`` on SE(3), keeping absolute grippers untouched.
    """
    arr = np.asarray(step_actions, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 20 or arr.shape[0] < 1:
        raise ValueError(f"Expected (H, 20) step_actions, got shape={arr.shape}")
    H = arr.shape[0]
    out = np.empty((H, 20), dtype=np.float64)
    for offset in (0, 10):
        dp_all = arr[:, offset : offset + 3]
        dR_all = rot6d_col_major_to_rotmat_batch(arr[:, offset + 3 : offset + 9])
        cur_R = np.eye(3, dtype=np.float64)
        cur_p = np.zeros(3, dtype=np.float64)
        for k in range(H):
            cur_p = cur_p + cur_R @ dp_all[k]
            cur_R = cur_R @ dR_all[k]
            out[k, offset : offset + 3] = cur_p
            out[k, offset + 3 : offset + 6] = cur_R[:, 0]
            out[k, offset + 6 : offset + 9] = cur_R[:, 1]
            out[k, offset + 9] = arr[k, offset + 9]
    return out


def transform_state_umi_ego_to_umi(states_ego: np.ndarray) -> np.ndarray:
    """Convert ``(N, 20)`` ``canonical_c_e_star_20d`` states to ``canonical_inter_hand_e_star_20d``.

    Left arm becomes exact ``I_4`` (with original ``g_L``); right arm becomes
    ``T_{E*_L <- E*_R} = inv(T_{C <- E*_L}) @ T_{C <- E*_R}`` (with original ``g_R``).
    Head camera pose ``T_{W <- C}`` cancels out algebraically.
    """
    s = np.asarray(states_ego, dtype=np.float32)
    if s.ndim != 2 or s.shape[1] != 20 or s.shape[0] == 0:
        raise ValueError(f"Expected non-empty (N, 20) states, got shape={s.shape}")
    if not np.all(np.isfinite(s)):
        raise ValueError("Non-finite values in source observation.state.")

    p_l = s[:, 0:3].astype(np.float64)
    R_l = rot6d_col_major_to_rotmat_batch(s[:, 3:9])
    p_r = s[:, 10:13].astype(np.float64)
    R_r = rot6d_col_major_to_rotmat_batch(s[:, 13:19])

    R_l_T = np.swapaxes(R_l, -1, -2)
    R_rel = np.matmul(R_l_T, R_r)  # (N, 3, 3)
    p_rel = np.einsum("nij,nj->ni", R_l_T, p_r - p_l)  # (N, 3)

    # Sanity-check resulting SO(3)
    eye3 = np.eye(3, dtype=np.float64)
    ortho_err = np.linalg.norm(
        np.matmul(np.swapaxes(R_rel, -1, -2), R_rel) - eye3, axis=(-2, -1)
    )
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


# ---------------------------------------------------------------------------
# Statistics & Fingerprint Helpers
# ---------------------------------------------------------------------------


def compute_exact_vector_stats(
    arr: np.ndarray, *, lock_identity_left_pose: bool = False
) -> dict[str, list[Any]]:
    """Compute exact float64 statistics matching ``pika_to_lerobot_pi05.py`` & LeRobot v3."""
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D array for stats, got shape={a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("Non-finite values in stats array.")

    stats: dict[str, list[Any]] = {
        "min": np.min(a, axis=0).tolist(),
        "max": np.max(a, axis=0).tolist(),
        "mean": np.mean(a, axis=0).tolist(),
        "std": np.std(a, axis=0).tolist(),
        "count": [int(a.shape[0])],
        "q01": np.quantile(a, 0.01, axis=0).tolist(),
        "q10": np.quantile(a, 0.10, axis=0).tolist(),
        "q50": np.quantile(a, 0.50, axis=0).tolist(),
        "q90": np.quantile(a, 0.90, axis=0).tolist(),
        "q99": np.quantile(a, 0.99, axis=0).tolist(),
    }
    if lock_identity_left_pose and a.shape[1] == 20:
        # Ensure zero floating-point drift on constant I_4 left pose dims [0:9]
        # so LeRobot's QUANTILES normalizer sees exact (tensor - q01) == 0.0.
        if np.max(np.abs(a[:, 0:9] - IDENTITY_POSE9D_F64[None, :])) > 0.0:
            raise ValueError("Left pose dims [0:9] are not exact I_4 in pure UMI state.")
        for key in ("min", "max", "mean", "q01", "q10", "q50", "q90", "q99"):
            stats[key][0:9] = IDENTITY_POSE9D_F64.tolist()
        stats["std"][0:9] = [0.0] * 9
    return stats


def compute_umi_calibration_fingerprint(
    *,
    pika_left_offset_m: tuple[float, float, float],
    pika_right_offset_m: tuple[float, float, float],
    max_open_m: float,
) -> str:
    """Exact match to ``pika_to_lerobot_pi05.compute_calibration_fingerprint(mode='umi', handeye_yaml=None, ...)``."""
    h = hashlib.sha256()
    h.update(f"mode=umi;max_open_m={max_open_m:.6f};".encode())
    h.update(
        f"left={pika_left_offset_m[0]:.6f},{pika_left_offset_m[1]:.6f},{pika_left_offset_m[2]:.6f};".encode()
    )
    h.update(
        f"right={pika_right_offset_m[0]:.6f},{pika_right_offset_m[1]:.6f},{pika_right_offset_m[2]:.6f};".encode()
    )
    return h.hexdigest()[:24]


def _integrate_step_deltas_to_se3_chain(
    step_actions: np.ndarray, offset: int
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct relative trajectory (p[L,3], R[L,3,3]) from (L, 20) step-delta actions."""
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


def compute_chunk_anchored_stats_from_episodes(
    episodes_data: list[tuple[int, np.ndarray, np.ndarray]],
    *,
    chunk_size: int = 50,
) -> dict[str, Any]:
    """Recompute exact Scheme A chunk-anchored stats directly from stripped episodes.

    Args:
        episodes_data: list of ``(episode_index, states_f32 [L,20], actions_f32 [L,20])``
            ordered by ascending ``frame_index``.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if not episodes_data:
        raise ValueError("No episodes provided for chunk-anchored stats computation.")

    all_states: list[np.ndarray] = []
    all_anchored_actions: list[np.ndarray] = []
    max_compose_pos_err_m = 0.0
    max_compose_rot_err_deg = 0.0
    k_offsets = np.arange(1, chunk_size + 1, dtype=np.int64)[None, :]

    for _ep_idx, states_f32, actions_f32 in episodes_data:
        L = int(states_f32.shape[0])
        if L < 2:
            raise ValueError(f"Episode {_ep_idx} has fewer than 2 frames (L={L}).")
        p_l, R_l = _integrate_step_deltas_to_se3_chain(actions_f32, 0)
        p_r, R_r = _integrate_step_deltas_to_se3_chain(actions_f32, 10)
        g_l = states_f32[:, 9].astype(np.float64)
        g_r = states_f32[:, 19].astype(np.float64)

        t0 = np.arange(L, dtype=np.int64)[:, None]
        t1 = np.minimum(t0 + k_offsets, L - 1)  # (L, chunk_size)

        chunks_20d = np.empty((L, chunk_size, 20), dtype=np.float64)
        for p_arr, R_arr, g_arr, offset in ((p_l, R_l, g_l, 0), (p_r, R_r, g_r, 10)):
            inv_R = np.swapaxes(R_arr, 1, 2)  # (L, 3, 3)
            dp = np.einsum("lij,lkj->lki", inv_R, p_arr[t1] - p_arr[:, None, :])
            dR = np.einsum("lij,lkjm->lkim", inv_R, R_arr[t1])
            chunks_20d[:, :, offset : offset + 3] = dp
            chunks_20d[:, :, offset + 3 : offset + 6] = dR[:, :, :, 0]
            chunks_20d[:, :, offset + 6 : offset + 9] = dR[:, :, :, 1]
            chunks_20d[:, :, offset + 9] = g_arr[t1]

        # Cross-verify online composition matches closed-form anchor chunks
        probe_anchors = sorted({0, L // 2, max(0, L - 3), L - 1})
        for a_idx in probe_anchors:
            idx_slice = np.minimum(a_idx + np.arange(chunk_size, dtype=np.int64), L - 1)
            composed = compose_step_deltas_to_chunk_anchored(actions_f32[idx_slice])
            ref_chunk = chunks_20d[a_idx]
            for offset in (0, 10):
                pos_diff = np.linalg.norm(
                    composed[:, offset : offset + 3] - ref_chunk[:, offset : offset + 3],
                    axis=1,
                )
                max_compose_pos_err_m = max(max_compose_pos_err_m, float(np.max(pos_diff)))
                R_c = rot6d_col_major_to_rotmat_batch(composed[:, offset + 3 : offset + 9])
                R_r = rot6d_col_major_to_rotmat_batch(ref_chunk[:, offset + 3 : offset + 9])
                max_compose_rot_err_deg = max(
                    max_compose_rot_err_deg, float(np.max(so3_geodesic_deg_batch(R_c, R_r)))
                )

        all_states.append(states_f32.astype(np.float64))
        all_anchored_actions.append(chunks_20d.reshape(-1, 20))

    if max_compose_pos_err_m > 5e-4 or max_compose_rot_err_deg > 5e-2:
        raise RuntimeError(
            "Chunk-anchored step-delta composition check failed: "
            f"pos_err={max_compose_pos_err_m:.3e} m, rot_err={max_compose_rot_err_deg:.3e} deg"
        )

    states_cat = np.concatenate(all_states, axis=0)
    actions_cat = np.concatenate(all_anchored_actions, axis=0)
    return {
        "observation.state": compute_exact_vector_stats(
            states_cat, lock_identity_left_pose=True
        ),
        "action": compute_exact_vector_stats(actions_cat, lock_identity_left_pose=False),
        "_meta": {
            "schema": EXPECTED_CHUNK_STATS_SCHEMA,
            "chunk_size": int(chunk_size),
            "action_chunk_representation": EXPECTED_ACTION_CHUNK_REP,
            "state_dim": 20,
            "action_dim": 20,
            "rotation_6d_order": EXPECTED_ROT6D_ORDER,
            "num_segments": len(episodes_data),
            "num_state_frames": int(states_cat.shape[0]),
            "num_chunk_action_samples": int(actions_cat.shape[0]),
            "compose_verify_max_pos_err_m": round(max_compose_pos_err_m, 9),
            "compose_verify_max_rot_err_deg": round(max_compose_rot_err_deg, 7),
        },
    }


def verify_episode_geometric_invariants(
    episodes_data: list[tuple[int, np.ndarray, np.ndarray]],
    *,
    max_closure_pos_err_m: float = 1e-4,
    max_closure_rot_err_deg: float = 1e-2,
) -> dict[str, Any]:
    """Verify SE(3) inter-hand closure, gripper alignment, and terminal-hold across all episodes.

    Checks on every consecutive transition ``t -> t+1``:
        ``H_{t+1} == inv(Delta_L(t)) @ H_t @ Delta_R(t)``
    where ``H_t = T_{E*_L <- E*_R}(t)`` is encoded in ``state[t, 10:19]`` and
    ``Delta_L(t), Delta_R(t)`` are encoded in ``action[t, 0:9]`` and ``action[t, 10:19]``.
    """
    max_pos_err_m = 0.0
    max_rot_err_deg = 0.0
    max_grip_err = 0.0
    max_term_pos_err_m = 0.0
    max_term_rot_err_deg = 0.0
    max_left_id_err = 0.0
    total_transitions = 0

    for ep_idx, states_f32, actions_f32 in episodes_data:
        L = int(states_f32.shape[0])
        left_id_err = float(
            np.max(np.abs(states_f32[:, 0:9] - IDENTITY_POSE9D_F32[None, :]))
        )
        max_left_id_err = max(max_left_id_err, left_id_err)

        p_H = states_f32[:, 10:13].astype(np.float64)
        R_H = rot6d_col_major_to_rotmat_batch(states_f32[:, 13:19])

        if L >= 2:
            dp_L = actions_f32[:-1, 0:3].astype(np.float64)
            dR_L = rot6d_col_major_to_rotmat_batch(actions_f32[:-1, 3:9])
            dp_R = actions_f32[:-1, 10:13].astype(np.float64)
            dR_R = rot6d_col_major_to_rotmat_batch(actions_f32[:-1, 13:19])

            # H_pred_{t+1} = inv(Delta_L) @ H_t @ Delta_R
            dR_L_T = np.swapaxes(dR_L, -1, -2)
            p_mid = p_H[:-1] + np.einsum("nij,nj->ni", R_H[:-1], dp_R)
            R_mid = np.matmul(R_H[:-1], dR_R)
            p_pred = np.einsum("nij,nj->ni", dR_L_T, p_mid - dp_L)
            R_pred = np.matmul(dR_L_T, R_mid)

            pos_err = float(np.max(np.linalg.norm(p_pred - p_H[1:], axis=-1)))
            rot_err = float(np.max(so3_geodesic_deg_batch(R_pred, R_H[1:])))
            max_pos_err_m = max(max_pos_err_m, pos_err)
            max_rot_err_deg = max(max_rot_err_deg, rot_err)
            total_transitions += L - 1

            g_err_l = float(np.max(np.abs(actions_f32[:-1, 9] - states_f32[1:, 9])))
            g_err_r = float(np.max(np.abs(actions_f32[:-1, 19] - states_f32[1:, 19])))
            max_grip_err = max(max_grip_err, g_err_l, g_err_r)

        # Terminal frame hold check: action[L-1] == [I_4, g_L[L-1], I_4, g_R[L-1]]
        term_act = actions_f32[-1]
        for off in (0, 10):
            t_pos = float(np.linalg.norm(term_act[off : off + 3]))
            t_R = rot6d_col_major_to_rotmat_batch(term_act[off + 3 : off + 9])
            t_rot = float(so3_geodesic_deg_batch(t_R, np.eye(3, dtype=np.float64)))
            max_term_pos_err_m = max(max_term_pos_err_m, t_pos)
            max_term_rot_err_deg = max(max_term_rot_err_deg, t_rot)
        max_grip_err = max(
            max_grip_err,
            abs(float(term_act[9]) - float(states_f32[-1, 9])),
            abs(float(term_act[19]) - float(states_f32[-1, 19])),
        )

        if left_id_err > 0.0:
            raise AssertionError(f"Episode {ep_idx}: left pose not exact I_4 (err={left_id_err})")

    if max_pos_err_m > max_closure_pos_err_m or max_rot_err_deg > max_closure_rot_err_deg:
        raise AssertionError(
            f"Inter-hand SE(3) closure check failed: "
            f"max_pos_err={max_pos_err_m:.3e} m (limit {max_closure_pos_err_m}), "
            f"max_rot_err={max_rot_err_deg:.3e} deg (limit {max_closure_rot_err_deg})"
        )
    if max_grip_err > 1e-6:
        raise AssertionError(f"Gripper action/state parity failed: max_err={max_grip_err:.3e}")
    if max_term_pos_err_m > 1e-6 or max_term_rot_err_deg > 1e-4:
        raise AssertionError(
            f"Terminal hold check failed: pos={max_term_pos_err_m:.3e} m, rot={max_term_rot_err_deg:.3e} deg"
        )

    return {
        "status": "PASS",
        "episodes_checked": len(episodes_data),
        "transitions_checked": total_transitions,
        "left_identity_max_abs_err": max_left_id_err,
        "inter_hand_closure_max_pos_err_m": max_pos_err_m,
        "inter_hand_closure_max_rot_err_deg": max_rot_err_deg,
        "gripper_action_state_max_abs_err": max_grip_err,
        "terminal_hold_max_pos_err_m": max_term_pos_err_m,
        "terminal_hold_max_rot_err_deg": max_term_rot_err_deg,
    }


# ---------------------------------------------------------------------------
# Path & Schema Utilities
# ---------------------------------------------------------------------------


def _sorted_chunk_parquets(base_dir: Path) -> list[Path]:
    files = list(base_dir.glob("chunk-*/file-*.parquet"))

    def _sort_key(p: Path) -> tuple[int, int, str]:
        m = _CHUNK_FILE_RE.search(p.as_posix())
        if m:
            return (int(m.group(1)), int(m.group(2)), p.as_posix())
        return (10**9, 10**9, p.as_posix())

    return sorted(files, key=_sort_key)


def _check_non_overlapping_paths(src: Path, dst: Path) -> None:
    if src == dst:
        raise ValueError(f"Destination must differ from source: {dst}")
    try:
        dst.relative_to(src)
        raise ValueError(f"Destination {dst} must not be inside source {src}")
    except ValueError as exc:
        if "must not be inside" in str(exc):
            raise
    try:
        src.relative_to(dst)
        raise ValueError(f"Source {src} must not be inside destination {dst}")
    except ValueError as exc:
        if "must not be inside" in str(exc):
            raise


def _sanitize_schema_metadata_drop_columns(
    metadata: dict[bytes, bytes] | None, dropped_cols: set[str]
) -> dict[bytes, bytes] | None:
    """Prune dropped column descriptors from both HuggingFace and pandas Parquet metadata."""
    if not metadata or not dropped_cols:
        return metadata
    new_md = dict(metadata)
    if b"huggingface" in new_md:
        try:
            hf = json.loads(new_md[b"huggingface"].decode("utf-8"))
            feats = hf.get("info", {}).get("features")
            if isinstance(feats, dict):
                for col in dropped_cols:
                    feats.pop(col, None)
                new_md[b"huggingface"] = json.dumps(hf).encode("utf-8")
        except (ValueError, UnicodeDecodeError):
            pass
    if b"pandas" in new_md:
        try:
            pd_meta = json.loads(new_md[b"pandas"].decode("utf-8"))
            if isinstance(pd_meta, dict):
                cols = pd_meta.get("columns")
                if isinstance(cols, list):
                    pd_meta["columns"] = [
                        c
                        for c in cols
                        if not (
                            isinstance(c, dict)
                            and (
                                c.get("name") in dropped_cols
                                or c.get("field_name") in dropped_cols
                            )
                        )
                    ]
                idx_cols = pd_meta.get("index_columns")
                if isinstance(idx_cols, list):
                    pd_meta["index_columns"] = [
                        ic
                        for ic in idx_cols
                        if not (
                            (isinstance(ic, str) and ic in dropped_cols)
                            or (
                                isinstance(ic, dict)
                                and (
                                    ic.get("name") in dropped_cols
                                    or ic.get("field_name") in dropped_cols
                                )
                            )
                        )
                    ]
                new_md[b"pandas"] = json.dumps(pd_meta).encode("utf-8")
        except (ValueError, UnicodeDecodeError):
            pass
    return new_md


def _check_metadata_no_head_camera(metadata: dict[bytes, bytes] | None, context: str) -> None:
    """Assert no Parquet schema metadata entry retains any reference to ``base_0_rgb``."""
    if not metadata:
        return
    needles = (b"base_0_rgb", HEAD_CAM_KEY.encode("utf-8"))
    for k, v in metadata.items():
        if any(n in k or n in v for n in needles):
            raise AssertionError(
                f"Residual 'base_0_rgb' found in Parquet schema metadata key {k!r} of {context}"
            )


def _copy_or_link_file(
    src_file: Path, dst_file: Path, video_mode: Literal["copy", "hardlink"]
) -> None:
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    if video_mode == "hardlink":
        os.link(src_file, dst_file)
    elif video_mode == "copy":
        shutil.copy2(src_file, dst_file)
    else:
        raise ValueError(f"Unsupported video_mode={video_mode!r}; expected 'copy' or 'hardlink'.")


# ---------------------------------------------------------------------------
# Main Stripping Pipeline
# ---------------------------------------------------------------------------


def strip_umi_ego_dataset_to_umi(
    src_dir: Path | str,
    dst_dir: Path | str,
    *,
    video_mode: Literal["copy", "hardlink"] = "copy",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Losslessly convert a 3-camera ``umi_ego`` LeRobot v3.0 dataset into a 2-camera pure ``umi`` dataset."""
    src = Path(src_dir).expanduser().resolve()
    dst = Path(dst_dir).expanduser().resolve()
    _check_non_overlapping_paths(src, dst)

    if not src.is_dir():
        raise FileNotFoundError(f"Source dataset directory not found: {src}")
    if dst.exists() and not overwrite:
        raise FileExistsError(
            f"Destination directory already exists (pass --overwrite to replace): {dst}"
        )

    # 1. Fail-fast validation of source dataset metadata & contracts
    src_meta = src / "meta"
    required_files = (
        src_meta / "info.json",
        src_meta / "stats.json",
        src_meta / "tasks.parquet",
        src_meta / "autolife_deploy_meta.json",
        src_meta / "pi05_chunk_anchored_stats.json",
    )
    for req in required_files:
        if not req.is_file():
            raise FileNotFoundError(f"Missing required source metadata file: {req}")

    src_info = json.loads((src_meta / "info.json").read_text(encoding="utf-8"))
    src_stats = json.loads((src_meta / "stats.json").read_text(encoding="utf-8"))
    src_deploy = json.loads((src_meta / "autolife_deploy_meta.json").read_text(encoding="utf-8"))
    src_chunk_stats = json.loads(
        (src_meta / "pi05_chunk_anchored_stats.json").read_text(encoding="utf-8")
    )

    if src_info.get("codebase_version") != "v3.0":
        raise ValueError(f"Expected LeRobot v3.0 dataset, got {src_info.get('codebase_version')!r}")
    if src_deploy.get("mode") != "umi_ego":
        raise ValueError(
            f"Source dataset mode must be 'umi_ego', got {src_deploy.get('mode')!r} ({src})"
        )
    if src_deploy.get("expected_state_format") != "canonical_c_e_star_20d":
        raise ValueError(
            f"Source expected_state_format must be 'canonical_c_e_star_20d', "
            f"got {src_deploy.get('expected_state_format')!r}"
        )
    if src_deploy.get("action_semantics") != EXPECTED_ACTION_SEMANTICS:
        raise ValueError(f"Unsupported action_semantics: {src_deploy.get('action_semantics')!r}")
    if src_deploy.get("action_chunk_representation") != EXPECTED_ACTION_CHUNK_REP:
        raise ValueError(
            f"Unsupported action_chunk_representation: {src_deploy.get('action_chunk_representation')!r}"
        )
    if src_deploy.get("parquet_action_storage") != EXPECTED_PARQUET_STORAGE:
        raise ValueError(
            f"Unsupported parquet_action_storage: {src_deploy.get('parquet_action_storage')!r}"
        )
    if src_deploy.get("rotation_6d_order") != EXPECTED_ROT6D_ORDER:
        raise ValueError(f"Unsupported rotation_6d_order: {src_deploy.get('rotation_6d_order')!r}")
    if int(src_deploy.get("state_dim", -1)) != 20 or int(src_deploy.get("action_dim", -1)) != 20:
        raise ValueError("Source dataset must have 20D state and 20D action.")

    src_features = src_info.get("features", {})
    for key in (
        "observation.state",
        "action",
        HEAD_CAM_KEY,
        LEFT_WRIST_CAM_KEY,
        RIGHT_WRIST_CAM_KEY,
    ):
        if key not in src_features:
            raise ValueError(f"Source info.json missing expected feature {key!r}")

    data_parquets = _sorted_chunk_parquets(src / "data")
    ep_parquets = _sorted_chunk_parquets(src_meta / "episodes")
    if not data_parquets:
        raise FileNotFoundError(f"No data parquet files found under {src / 'data'}")
    if not ep_parquets:
        raise FileNotFoundError(f"No episode metadata parquet files found under {src_meta / 'episodes'}")

    for cam_key in (LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY):
        cam_dir = src / "videos" / cam_key
        if not cam_dir.is_dir() or not list(cam_dir.glob("chunk-*/file-*.mp4")):
            raise FileNotFoundError(f"Missing wrist camera videos under {cam_dir}")

    # Stage into a sibling temporary directory for atomic swap
    dst.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{dst.name}.staging_", dir=dst.parent))
    try:
        # 2. Transform data/chunk-*/file-*.parquet (exact schema & metadata preservation)
        per_ep_chunks: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
        total_rows = 0
        last_ep_seen = -1
        finished_eps: set[int] = set()

        for pf in data_parquets:
            rel = pf.relative_to(src)
            tbl = pq.read_table(pf)
            col_names = tbl.column_names
            if "observation.state" not in col_names or "action" not in col_names:
                raise ValueError(f"Data parquet {pf} missing observation.state or action.")

            state_idx = col_names.index("observation.state")
            state_field = tbl.schema.field(state_idx)
            state_in = np.stack(tbl["observation.state"].to_numpy(zero_copy_only=False)).astype(
                np.float32, copy=False
            )
            action_in = np.stack(tbl["action"].to_numpy(zero_copy_only=False)).astype(
                np.float32, copy=False
            )
            ep_idx_col = tbl["episode_index"].to_numpy(zero_copy_only=False).astype(np.int64)
            frame_idx_col = tbl["frame_index"].to_numpy(zero_copy_only=False).astype(np.int64)
            global_idx_col = tbl["index"].to_numpy(zero_copy_only=False).astype(np.int64)

            if not np.all(np.isfinite(action_in)):
                raise ValueError(f"Non-finite values in action column of {pf}")

            # Enforce strict physical row order: global index == total_rows..total_rows+n-1
            n_pf = int(state_in.shape[0])
            expected_pf_gidx = np.arange(total_rows, total_rows + n_pf, dtype=np.int64)
            if not np.array_equal(global_idx_col, expected_pf_gidx):
                raise ValueError(
                    f"Data parquet {pf} global 'index' is not physically contiguous "
                    f"{total_rows}..{total_rows + n_pf - 1}."
                )

            # Enforce monotonic, non-interleaved episode_index order across physical rows
            if n_pf > 0:
                ep_changes = np.flatnonzero(np.diff(ep_idx_col) != 0) + 1
                run_starts = np.concatenate(([0], ep_changes))
                run_ends = np.concatenate((ep_changes, [n_pf]))
                for rs, re_idx in zip(run_starts, run_ends):
                    ep_i = int(ep_idx_col[rs])
                    if ep_i < last_ep_seen or ep_i in finished_eps:
                        raise ValueError(
                            f"Non-monotonic or interleaved episode_index={ep_i} in {pf} "
                            f"(previous={last_ep_seen})."
                        )
                    if last_ep_seen != -1 and ep_i != last_ep_seen:
                        if ep_i != last_ep_seen + 1:
                            raise ValueError(
                                f"Episode index gap in {pf}: jumped from {last_ep_seen} to {ep_i}."
                            )
                        finished_eps.add(last_ep_seen)
                    elif last_ep_seen == -1 and ep_i != 0:
                        raise ValueError(
                            f"First episode_index in {pf} must be 0, got {ep_i}."
                        )
                    last_ep_seen = ep_i

            state_new = transform_state_umi_ego_to_umi(state_in)
            total_rows += n_pf

            # Group rows by episode for per-episode stats, closure check, and chunk-anchored stats
            for ep_val in np.unique(ep_idx_col):
                ep_i = int(ep_val)
                mask = ep_idx_col == ep_i
                per_ep_chunks.setdefault(ep_i, []).append(
                    (frame_idx_col[mask], global_idx_col[mask], state_new[mask], action_in[mask])
                )

            # Build exact Arrow array matching source schema (preserving FixedSizeList child nullability)
            flat_values = pa.array(state_new.reshape(-1), type=pa.float32())
            if pa.types.is_fixed_size_list(state_field.type):
                new_state_arr = pa.FixedSizeListArray.from_arrays(flat_values, type=state_field.type)
            else:
                new_state_arr = pa.array(state_new.tolist(), type=state_field.type)
            new_tbl = tbl.set_column(state_idx, state_field, new_state_arr)

            out_pf = staging_dir / rel
            out_pf.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(new_tbl, out_pf)

        expected_total_frames = int(src_info.get("total_frames", -1))
        expected_total_episodes = int(src_info.get("total_episodes", -1))
        if total_rows != expected_total_frames:
            raise ValueError(
                f"Data parquet row count ({total_rows}) != info.json total_frames ({expected_total_frames})"
            )
        if len(per_ep_chunks) != expected_total_episodes:
            raise ValueError(
                f"Unique episodes in data ({len(per_ep_chunks)}) != info.json total_episodes ({expected_total_episodes})"
            )

        # Assemble sorted per-episode arrays & validate frame/global index continuity
        episodes_data: list[tuple[int, np.ndarray, np.ndarray]] = []
        ep_index_ranges: dict[int, tuple[int, int, int]] = {}
        ep_state_stats_map: dict[int, dict[str, list[Any]]] = {}

        for ep_i in sorted(per_ep_chunks.keys()):
            parts = per_ep_chunks[ep_i]
            f_idx = np.concatenate([p[0] for p in parts])
            g_idx = np.concatenate([p[1] for p in parts])
            st_ep = np.concatenate([p[2] for p in parts], axis=0)
            ac_ep = np.concatenate([p[3] for p in parts], axis=0)

            order = np.argsort(f_idx, kind="stable")
            f_idx = f_idx[order]
            g_idx = g_idx[order]
            st_ep = st_ep[order]
            ac_ep = ac_ep[order]

            L = int(st_ep.shape[0])
            expected_f = np.arange(L, dtype=np.int64)
            if not np.array_equal(f_idx, expected_f):
                raise ValueError(f"Episode {ep_i} frame_index is not contiguous 0..{L-1}.")
            expected_g = np.arange(int(g_idx[0]), int(g_idx[0]) + L, dtype=np.int64)
            if not np.array_equal(g_idx, expected_g):
                raise ValueError(f"Episode {ep_i} global index is not contiguous.")

            episodes_data.append((ep_i, st_ep, ac_ep))
            ep_index_ranges[ep_i] = (int(g_idx[0]), int(g_idx[0]) + L, L)
            ep_state_stats_map[ep_i] = compute_exact_vector_stats(
                st_ep, lock_identity_left_pose=True
            )

        # 3. Verify SE(3) inter-hand closure, gripper parity & terminal hold on ALL episodes
        geom_metrics = verify_episode_geometric_invariants(episodes_data)

        # 4. Copy/hardlink wrist videos ONLY (strictly exclude base_0_rgb)
        copied_videos: list[str] = []
        copied_videos_set: set[str] = set()
        for cam_key in (LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY):
            cam_src = src / "videos" / cam_key
            for vf in sorted(cam_src.rglob("*.mp4")):
                rel = vf.relative_to(src)
                _copy_or_link_file(vf, staging_dir / rel, video_mode=video_mode)
                rel_s = rel.as_posix()
                copied_videos.append(rel_s)
                copied_videos_set.add(rel_s)

        # 5. Update meta/episodes/chunk-*/file-*.parquet
        dropped_ep_cols_all: set[str] = set()
        expected_ep_pos = 0
        for ep_pf in ep_parquets:
            rel = ep_pf.relative_to(src)
            ep_tbl = pq.read_table(ep_pf)

            drop_cols = [
                c
                for c in ep_tbl.column_names
                if c.startswith(f"videos/{HEAD_CAM_KEY}/")
                or c.startswith(f"stats/{HEAD_CAM_KEY}/")
            ]
            dropped_ep_cols_all.update(drop_cols)
            keep_cols = [c for c in ep_tbl.column_names if c not in drop_cols]
            ep_tbl = ep_tbl.select(keep_cols)

            ep_col_vals = [int(x) for x in ep_tbl["episode_index"].to_pylist()]
            len_col_vals = [int(x) for x in ep_tbl["length"].to_pylist()]
            from_col_vals = [int(x) for x in ep_tbl["dataset_from_index"].to_pylist()]
            to_col_vals = [int(x) for x in ep_tbl["dataset_to_index"].to_pylist()]

            # Enforce strict positional 0..E-1 episode ordering (LeRobot indexes episodes positionally)
            expected_slice = list(range(expected_ep_pos, expected_ep_pos + len(ep_col_vals)))
            if ep_col_vals != expected_slice:
                raise ValueError(
                    f"Episode metadata rows in {ep_pf} are not strictly ordered "
                    f"{expected_slice[0]}..{expected_slice[-1]}: got {ep_col_vals[:10]}"
                )
            expected_ep_pos += len(ep_col_vals)

            for ep_i, ep_len, d_from, d_to in zip(
                ep_col_vals, len_col_vals, from_col_vals, to_col_vals
            ):
                if ep_i not in ep_index_ranges:
                    raise ValueError(f"Episode {ep_i} in {ep_pf} not found in data parquet.")
                exp_from, exp_to, exp_len = ep_index_ranges[ep_i]
                if (d_from, d_to, ep_len) != (exp_from, exp_to, exp_len):
                    raise ValueError(
                        f"Episode {ep_i} index bounds mismatch in {ep_pf}: "
                        f"meta=({d_from},{d_to},{ep_len}) vs data=({exp_from},{exp_to},{exp_len})"
                    )

            # Verify every wrist video (chunk_index, file_index) referenced in meta/episodes exists
            for cam_key in (LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY):
                c_col = f"videos/{cam_key}/chunk_index"
                f_col = f"videos/{cam_key}/file_index"
                if c_col not in ep_tbl.column_names or f_col not in ep_tbl.column_names:
                    raise ValueError(f"Episode metadata {ep_pf} missing {c_col} or {f_col}.")
                for ep_i, c_idx, f_idx in zip(
                    ep_col_vals,
                    ep_tbl[c_col].to_pylist(),
                    ep_tbl[f_col].to_pylist(),
                ):
                    expected_v = f"videos/{cam_key}/chunk-{int(c_idx):03d}/file-{int(f_idx):03d}.mp4"
                    if expected_v not in copied_videos_set:
                        raise FileNotFoundError(
                            f"Episode {ep_i} in {ep_pf} references missing wrist video: {expected_v}"
                        )

            # Replace per-episode stats/observation.state/* columns with exact new UMI stats
            for stat_k in ALL_STAT_KEYS:
                col_name = f"stats/observation.state/{stat_k}"
                if col_name not in ep_tbl.column_names:
                    continue
                col_idx = ep_tbl.column_names.index(col_name)
                field = ep_tbl.schema.field(col_idx)
                vals = [ep_state_stats_map[ep_i][stat_k] for ep_i in ep_col_vals]
                new_col = pa.array(vals, type=field.type)
                ep_tbl = ep_tbl.set_column(col_idx, field, new_col)

            new_md = _sanitize_schema_metadata_drop_columns(ep_tbl.schema.metadata, set(drop_cols))
            if new_md != ep_tbl.schema.metadata:
                ep_tbl = ep_tbl.replace_schema_metadata(new_md)
            _check_metadata_no_head_camera(ep_tbl.schema.metadata, str(rel))

            out_ep_pf = staging_dir / rel
            out_ep_pf.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(ep_tbl, out_ep_pf)

        if expected_ep_pos != expected_total_episodes:
            raise ValueError(
                f"Episode metadata covered {expected_ep_pos} episodes, "
                f"expected {expected_total_episodes}."
            )

        # 6. Write updated meta/info.json
        dst_meta = staging_dir / "meta"
        dst_meta.mkdir(parents=True, exist_ok=True)
        new_info = json.loads(json.dumps(src_info))
        new_info["features"].pop(HEAD_CAM_KEY, None)
        if "total_videos" in new_info:
            new_info["total_videos"] = len(copied_videos)
        (dst_meta / "info.json").write_text(
            json.dumps(new_info, ensure_ascii=False, indent=4) + "\n",
            encoding="utf-8",
        )

        # 7. Copy meta/tasks.parquet & provenance files
        shutil.copy2(src_meta / "tasks.parquet", dst_meta / "tasks.parquet")
        for extra_name in ("episode_list.txt", "source_episode_mapping.json"):
            extra_src = src_meta / extra_name
            if extra_src.is_file():
                shutil.copy2(extra_src, dst_meta / extra_name)

        # 8. Recompute exact chunk-anchored stats & reuse identical observation.state stats for stats.json
        chunk_size = int(src_deploy["chunk_size"])
        new_chunk_stats = compute_chunk_anchored_stats_from_episodes(
            episodes_data, chunk_size=chunk_size
        )

        new_stats = json.loads(json.dumps(src_stats))
        new_stats.pop(HEAD_CAM_KEY, None)
        new_stats["observation.state"] = json.loads(
            json.dumps(new_chunk_stats["observation.state"])
        )
        (dst_meta / "stats.json").write_text(
            json.dumps(new_stats, ensure_ascii=False, indent=4, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        # Cross-verify action chunk-anchored stats against source (must be invariant!)
        action_stats_max_diff = 0.0
        for stat_k in STAT_VALUE_KEYS:
            src_v = np.asarray(src_chunk_stats["action"][stat_k], dtype=np.float64)
            new_v = np.asarray(new_chunk_stats["action"][stat_k], dtype=np.float64)
            action_stats_max_diff = max(
                action_stats_max_diff, float(np.max(np.abs(src_v - new_v)))
            )
        if action_stats_max_diff > 1e-4:
            raise AssertionError(
                f"Recomputed chunk-anchored action stats drifted from source by {action_stats_max_diff:.3e}"
            )
        (dst_meta / "pi05_chunk_anchored_stats.json").write_text(
            json.dumps(new_chunk_stats, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        # 9. Build & write meta/autolife_deploy_meta.json for pure UMI
        left_off = tuple(float(v) for v in src_deploy.get("pika_left_offset_m", [0.0, 0.0, 0.0]))
        right_off = tuple(float(v) for v in src_deploy.get("pika_right_offset_m", [0.0, 0.0, 0.0]))
        max_open_m = float(src_deploy.get("gripper_max_open_m", 0.0967))
        umi_cam_map = {
            k: v
            for k, v in src_deploy.get("camera_feature_map", {}).items()
            if v != HEAD_CAM_KEY and k != HEAD_RAW_CHANNEL
        }
        if set(umi_cam_map.values()) != {LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY}:
            umi_cam_map = {
                LEFT_RAW_CHANNEL: LEFT_WRIST_CAM_KEY,
                RIGHT_RAW_CHANNEL: RIGHT_WRIST_CAM_KEY,
            }
        umi_fingerprint = compute_umi_calibration_fingerprint(
            pika_left_offset_m=left_off,  # type: ignore[arg-type]
            pika_right_offset_m=right_off,  # type: ignore[arg-type]
            max_open_m=max_open_m,
        )

        new_deploy = json.loads(json.dumps(src_deploy))
        new_deploy["mode"] = "umi"
        new_deploy["expected_state_format"] = "canonical_inter_hand_e_star_20d"
        new_deploy["handeye_yaml"] = None
        new_deploy["camera_feature_map"] = umi_cam_map
        new_deploy["calibration_fingerprint"] = umi_fingerprint
        (dst_meta / "autolife_deploy_meta.json").write_text(
            json.dumps(new_deploy, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        # 10. Write updated pi05_export_report.json & dedicated strip_to_umi_report.json
        src_report_path = src_meta / "pi05_export_report.json"
        if src_report_path.is_file():
            new_export_rep = json.loads(src_report_path.read_text(encoding="utf-8"))
        else:
            new_export_rep = {"schema": "pika_pi05_canonical_e_star_20d_v1"}
        new_export_rep["stripped_from"] = str(src)
        new_export_rep["target_dir"] = str(dst)
        new_export_rep["mode"] = "umi"
        new_export_rep["state_frame"] = "inter_hand_relative_E_left"
        new_export_rep["handeye_yaml"] = None
        new_export_rep["camera_feature_map"] = umi_cam_map
        new_export_rep["calibration_fingerprint"] = umi_fingerprint
        new_export_rep["chunk_anchored_stats_meta"] = new_chunk_stats["_meta"]
        new_export_rep["autolife_deploy_meta"] = new_deploy
        (dst_meta / "pi05_export_report.json").write_text(
            json.dumps(new_export_rep, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        strip_report: dict[str, Any] = {
            "schema": "strip_head_to_umi_v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "source_dir": str(src),
            "target_dir": str(dst),
            "video_mode": video_mode,
            "mode": "umi",
            "expected_state_format": "canonical_inter_hand_e_star_20d",
            "expected_empty_cameras": 1,
            "total_episodes": expected_total_episodes,
            "total_frames": total_rows,
            "fps": int(src_info["fps"]),
            "chunk_size": chunk_size,
            "copied_videos": copied_videos,
            "dropped_episode_meta_columns": sorted(dropped_ep_cols_all),
            "source_calibration_fingerprint": src_deploy.get("calibration_fingerprint"),
            "umi_calibration_fingerprint": umi_fingerprint,
            "action_chunk_stats_parity_max_abs_diff": action_stats_max_diff,
            "geometric_invariants": geom_metrics,
            "chunk_anchored_stats_meta": new_chunk_stats["_meta"],
        }
        (dst_meta / "strip_to_umi_report.json").write_text(
            json.dumps(strip_report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        # 11. Swap staging_dir -> dst safely (preventing clobber when overwrite=False)
        if dst.exists():
            if not overwrite:
                raise FileExistsError(
                    f"Destination directory appeared concurrently (overwrite=False): {dst}"
                )
            backup_dir = Path(tempfile.mkdtemp(prefix=f".{dst.name}.old_", dir=dst.parent))
            backup_dir.rmdir()
            dst.rename(backup_dir)
            try:
                staging_dir.rename(dst)
            except Exception:
                if backup_dir.exists() and not dst.exists():
                    backup_dir.rename(dst)
                raise
            if backup_dir.is_dir():
                shutil.rmtree(backup_dir)
            elif backup_dir.exists() or backup_dir.is_symlink():
                backup_dir.unlink()
        else:
            staging_dir.rename(dst)
        return strip_report
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


# ---------------------------------------------------------------------------
# End-to-End Verification Suite (Data Parity + Video Parity + Scheme A Dry-Run)
# ---------------------------------------------------------------------------


def verify_stripped_umi_dataset(
    src_dir: Path | str,
    dst_dir: Path | str,
    *,
    run_scheme_a_dry_run: bool = True,
    sample_video_frames: int = 3,
) -> dict[str, Any]:
    """Independently verify a stripped 2-camera pure ``umi`` dataset against its 3-camera source."""
    src = Path(src_dir).expanduser().resolve()
    dst = Path(dst_dir).expanduser().resolve()

    # 1. Zero head-camera residue on disk and in metadata
    if (dst / "videos" / HEAD_CAM_KEY).exists():
        raise AssertionError(f"Head camera video directory still exists in {dst}")

    dst_info = json.loads((dst / "meta/info.json").read_text(encoding="utf-8"))
    dst_stats = json.loads((dst / "meta/stats.json").read_text(encoding="utf-8"))
    dst_deploy = json.loads((dst / "meta/autolife_deploy_meta.json").read_text(encoding="utf-8"))
    dst_cstats = json.loads((dst / "meta/pi05_chunk_anchored_stats.json").read_text(encoding="utf-8"))

    if HEAD_CAM_KEY in dst_info["features"]:
        raise AssertionError("base_0_rgb still present in dst meta/info.json")
    if HEAD_CAM_KEY in dst_stats:
        raise AssertionError("base_0_rgb still present in dst meta/stats.json")
    if dst_deploy["mode"] != "umi":
        raise AssertionError(f"dst deploy_meta.mode={dst_deploy['mode']!r}, expected 'umi'")
    if dst_deploy["expected_state_format"] != "canonical_inter_hand_e_star_20d":
        raise AssertionError(
            f"dst expected_state_format={dst_deploy['expected_state_format']!r}"
        )
    if dst_deploy["handeye_yaml"] is not None:
        raise AssertionError("dst deploy_meta.handeye_yaml must be None in pure UMI mode")
    if HEAD_CAM_KEY in dst_deploy["camera_feature_map"].values():
        raise AssertionError("base_0_rgb still present in dst deploy_meta.camera_feature_map")

    # 2. Check meta/episodes parquet has zero base_0_rgb columns, metadata residue, or missing videos
    ep_pos = 0
    for ep_pf in _sorted_chunk_parquets(dst / "meta/episodes"):
        sc = pq.read_schema(ep_pf)
        bad_cols = [n for n in sc.names if "base_0_rgb" in n]
        if bad_cols:
            raise AssertionError(f"Residual base_0_rgb columns in {ep_pf}: {bad_cols}")
        _check_metadata_no_head_camera(sc.metadata, str(ep_pf))
        ep_t = pq.read_table(ep_pf)
        ep_vals = [int(x) for x in ep_t["episode_index"].to_pylist()]
        if ep_vals != list(range(ep_pos, ep_pos + len(ep_vals))):
            raise AssertionError(f"Non-sequential episode_index in {ep_pf}: {ep_vals[:10]}")
        ep_pos += len(ep_vals)
        for cam_key in (LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY):
            for c_idx, f_idx in zip(
                ep_t[f"videos/{cam_key}/chunk_index"].to_pylist(),
                ep_t[f"videos/{cam_key}/file_index"].to_pylist(),
            ):
                vf = dst / f"videos/{cam_key}/chunk-{int(c_idx):03d}/file-{int(f_idx):03d}.mp4"
                if not vf.is_file():
                    raise AssertionError(f"Referenced wrist video missing: {vf}")

    # 3. Full Parquet-level verification vs source
    src_pfs = _sorted_chunk_parquets(src / "data")
    dst_pfs = _sorted_chunk_parquets(dst / "data")
    if [p.relative_to(src) for p in src_pfs] != [p.relative_to(dst) for p in dst_pfs]:
        raise AssertionError("Data parquet file layout differs between src and dst.")

    max_state_recompute_err = 0.0
    max_action_diff = 0.0
    max_left_id_err = 0.0
    episodes_map: dict[int, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}

    for spf, dpf in zip(src_pfs, dst_pfs):
        st = pq.read_table(spf)
        dt = pq.read_table(dpf)
        if st.column_names != dt.column_names:
            raise AssertionError(f"Column mismatch in {dpf}")
        if st.num_rows != dt.num_rows:
            raise AssertionError(f"Row count mismatch in {dpf}")

        for unchanged in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
            s_arr = st[unchanged].to_numpy(zero_copy_only=False)
            d_arr = dt[unchanged].to_numpy(zero_copy_only=False)
            if not np.array_equal(s_arr, d_arr):
                raise AssertionError(f"Column {unchanged!r} altered in {dpf}")

        s_act = np.stack(st["action"].to_numpy(zero_copy_only=False)).astype(np.float32)
        d_act = np.stack(dt["action"].to_numpy(zero_copy_only=False)).astype(np.float32)
        if not np.all(np.isfinite(d_act)):
            raise AssertionError(f"Non-finite values found in destination action of {dpf}")
        max_action_diff = max(max_action_diff, float(np.max(np.abs(s_act - d_act))))
        if not np.array_equal(s_act, d_act):
            raise AssertionError(f"action column is not bit-for-bit identical in {dpf}")

        s_state = np.stack(st["observation.state"].to_numpy(zero_copy_only=False)).astype(np.float32)
        d_state = np.stack(dt["observation.state"].to_numpy(zero_copy_only=False)).astype(np.float32)
        if not np.all(np.isfinite(d_state)):
            raise AssertionError(f"Non-finite values found in destination observation.state of {dpf}")
        ref_state = transform_state_umi_ego_to_umi(s_state)
        state_diff = float(np.max(np.abs(d_state - ref_state)))
        left_diff = float(np.max(np.abs(d_state[:, 0:9] - IDENTITY_POSE9D_F32[None, :])))
        if not np.isfinite(state_diff) or not np.isfinite(left_diff):
            raise AssertionError(f"Non-finite state diff in {dpf}")
        max_state_recompute_err = max(max_state_recompute_err, state_diff)
        max_left_id_err = max(max_left_id_err, left_diff)
        ep_col = dt["episode_index"].to_numpy(zero_copy_only=False).astype(np.int64)
        fr_col = dt["frame_index"].to_numpy(zero_copy_only=False).astype(np.int64)
        for ep_v in np.unique(ep_col):
            m = ep_col == int(ep_v)
            episodes_map.setdefault(int(ep_v), []).append((fr_col[m], d_state[m], d_act[m]))

    if max_state_recompute_err > 0.0:
        raise AssertionError(f"State recompute diff {max_state_recompute_err} > 0")
    if max_left_id_err > 0.0:
        raise AssertionError(f"Left identity pose err {max_left_id_err} > 0")

    episodes_data: list[tuple[int, np.ndarray, np.ndarray]] = []
    for ep_i in sorted(episodes_map.keys()):
        parts = episodes_map[ep_i]
        fr = np.concatenate([p[0] for p in parts])
        order = np.argsort(fr, kind="stable")
        st_ep = np.concatenate([p[1] for p in parts], axis=0)[order]
        ac_ep = np.concatenate([p[2] for p in parts], axis=0)[order]
        episodes_data.append((ep_i, st_ep, ac_ep))

    geom = verify_episode_geometric_invariants(episodes_data)

    # 4. Verify stats.json == pi05_chunk_anchored_stats.json for observation.state
    stats_state_parity_err = 0.0
    for k in STAT_VALUE_KEYS:
        a = np.asarray(dst_stats["observation.state"][k], dtype=np.float64)
        b = np.asarray(dst_cstats["observation.state"][k], dtype=np.float64)
        stats_state_parity_err = max(stats_state_parity_err, float(np.max(np.abs(a - b))))
    if stats_state_parity_err > 1e-12:
        raise AssertionError(
            f"stats.json vs chunk_anchored_stats observation.state mismatch: {stats_state_parity_err:.3e}"
        )

    # 5. LeRobotDataset sample & decoded wrist-frame pixel parity check
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    src_ds = LeRobotDataset(f"verify_src/{src.name}", root=src, return_uint8=True)
    dst_ds = LeRobotDataset(f"verify_dst/{dst.name}", root=dst, return_uint8=True)
    if len(src_ds) != len(dst_ds) or src_ds.num_episodes != dst_ds.num_episodes:
        raise AssertionError("LeRobotDataset frame/episode count mismatch.")
    if dst_ds.meta.camera_keys != [LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY]:
        raise AssertionError(f"Unexpected dst camera_keys: {dst_ds.meta.camera_keys}")

    n_total = len(dst_ds)
    probe_ids = sorted({0, n_total // 2, n_total - 1})[: max(1, sample_video_frames)]
    max_video_pixel_diff = 0
    for idx in probe_ids:
        s_item = src_ds[idx]
        d_item = dst_ds[idx]
        if HEAD_CAM_KEY in d_item:
            raise AssertionError(f"Sample {idx} still contains {HEAD_CAM_KEY}")
        for cam_k in (LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY):
            diff = int((s_item[cam_k].to(dtype=s_item[cam_k].dtype) - d_item[cam_k]).abs().max().item())
            max_video_pixel_diff = max(max_video_pixel_diff, diff)
        if d_item["task"] != s_item["task"]:
            raise AssertionError(f"Task text mismatch at sample {idx}: {d_item['task']!r} != {s_item['task']!r}")
    if max_video_pixel_diff != 0:
        raise AssertionError(f"Wrist video frames differ by max {max_video_pixel_diff} pixel levels.")

    # 6. Scheme A training dry-run check (zero GPU, verifies PI05 empty_cameras=1 + normalizer)
    dry_run_report: dict[str, Any] | None = None
    if run_scheme_a_dry_run:
        train_dir = Path(__file__).resolve().parent.parent / "train"
        if str(train_dir) not in sys.path:
            sys.path.insert(0, str(train_dir))
        import train_pi05_scheme_a as tsa

        dry_run_report = tsa.run_dry_run_check(dst, chunk_size=int(dst_deploy["chunk_size"]))
        if dry_run_report.get("status") != "PASS":
            raise AssertionError(f"Scheme A dry-run check failed: {dry_run_report}")
        if dry_run_report.get("expected_empty_cameras") != 1:
            raise AssertionError(
                f"Expected empty_cameras=1, got {dry_run_report.get('expected_empty_cameras')}"
            )

    return {
        "status": "PASS",
        "source_dir": str(src),
        "target_dir": str(dst),
        "num_episodes": int(dst_ds.num_episodes),
        "num_frames": int(len(dst_ds)),
        "camera_keys": list(dst_ds.meta.camera_keys),
        "max_action_diff": max_action_diff,
        "max_state_recompute_err": max_state_recompute_err,
        "max_left_identity_err": max_left_id_err,
        "stats_state_parity_err": stats_state_parity_err,
        "video_probes_checked": probe_ids,
        "max_video_pixel_diff": max_video_pixel_diff,
        "geometric_invariants": geom,
        "scheme_a_dry_run": dry_run_report,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Losslessly strip head camera & head-frame state from a 3-camera umi_ego "
            "LeRobot v3.0 dataset into a 2-camera pure umi dataset ready for pi0.5 fine-tuning."
        )
    )
    parser.add_argument(
        "--src",
        type=Path,
        required=True,
        help="Source 3-camera umi_ego LeRobot v3.0 dataset directory.",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        required=True,
        help="Output 2-camera pure umi LeRobot v3.0 dataset directory.",
    )
    parser.add_argument(
        "--video-mode",
        choices=("copy", "hardlink"),
        default="copy",
        help="How to transfer wrist .mp4 videos without re-encoding (default: copy).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace --dst if it already exists.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run full post-strip verification (data parity, wrist video pixel parity, Scheme A dry-run).",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip stripping and only run verification on existing --src and --dst.",
    )
    parser.add_argument(
        "--skip-scheme-a-dry-run",
        action="store_true",
        help="Skip train_pi05_scheme_a.run_dry_run_check during --verify.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.verify_only:
        ver = verify_stripped_umi_dataset(
            args.src,
            args.dst,
            run_scheme_a_dry_run=not args.skip_scheme_a_dry_run,
        )
        print(json.dumps(ver, indent=2, ensure_ascii=False))
        return 0

    strip_rep = strip_umi_ego_dataset_to_umi(
        args.src,
        args.dst,
        video_mode=args.video_mode,
        overwrite=args.overwrite,
    )
    out: dict[str, Any] = {"strip_report": strip_rep}
    if args.verify:
        out["verification"] = verify_stripped_umi_dataset(
            args.src,
            args.dst,
            run_scheme_a_dry_run=not args.skip_scheme_a_dry_run,
        )
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
