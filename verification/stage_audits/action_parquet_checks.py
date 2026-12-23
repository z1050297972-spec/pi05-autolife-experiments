"""Stage 3 LeRobot Parquet 读取、动作清单与 50 步块锚定统计量核验辅助。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from relative_pose import (
    ACTION_20D_NAMES,
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_PARQUET_ACTION_STORAGE,
    EXPECTED_ROTATION_6D_ORDER,
    STATE_20D_NAMES,
)
from se3_math import reject_booleans


def is_exact_int(val: Any, expected: int) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val == expected


def load_lerobot_parquet_episodes(dataset_dir: Path) -> list[dict[str, Any]]:
    """读取 LeRobot v3.0 20D Parquet（按 ``episode_index`` 分组返回 state/action/index）。"""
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


def check_action_manifest(
    info_raw: Any,
    deploy_meta_raw: Any,
    chunk_stats_raw: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], bool, int, list[str]]:
    """校验 ``info.json``、``autolife_deploy_meta.json`` 与 ``pi05_chunk_anchored_stats._meta`` 动作契约。"""
    info = info_raw if isinstance(info_raw, dict) else {}
    deploy_meta = deploy_meta_raw if isinstance(deploy_meta_raw, dict) else {}
    chunk_stats = chunk_stats_raw if isinstance(chunk_stats_raw, dict) else {}
    stats_meta = chunk_stats.get("_meta") if isinstance(chunk_stats.get("_meta"), dict) else {}

    features = info.get("features") if isinstance(info.get("features"), dict) else {}
    action_feat = features.get("action") if isinstance(features.get("action"), dict) else {}
    state_feat = features.get("observation.state") if isinstance(features.get("observation.state"), dict) else {}

    raw_action_names = action_feat.get("names")
    schema_ok = (
        (tuple(raw_action_names) if isinstance(raw_action_names, list) else ()) == ACTION_20D_NAMES
        and action_feat.get("shape") == [20]
        and action_feat.get("dtype") in ("float32", "float64")
    )
    raw_state_names = state_feat.get("names")
    state_schema_ok = (
        (tuple(raw_state_names) if isinstance(raw_state_names, list) else ()) == STATE_20D_NAMES
        and state_feat.get("shape") == [20]
        and state_feat.get("dtype") in ("float32", "float64")
    )

    mismatches: list[str] = []
    for label, obj in (
        ("info.json", info_raw),
        ("autolife_deploy_meta.json", deploy_meta_raw),
        ("pi05_chunk_anchored_stats.json", chunk_stats_raw),
    ):
        if not isinstance(obj, dict):
            mismatches.append(f"{label} root must be a JSON object")
    if not schema_ok:
        mismatches.append(
            f"info.json action feature schema/dtype invalid (dtype={action_feat.get('dtype')!r}, shape={action_feat.get('shape')!r})"
        )
    if not state_schema_ok:
        mismatches.append(
            f"info.json observation.state feature schema/dtype invalid (dtype={state_feat.get('dtype')!r}, shape={state_feat.get('shape')!r})"
        )
    for field, exp in (
        ("action_semantics", EXPECTED_ACTION_SEMANTICS),
        ("action_chunk_representation", EXPECTED_ACTION_CHUNK_REPRESENTATION),
        ("parquet_action_storage", EXPECTED_PARQUET_ACTION_STORAGE),
        ("rotation_6d_order", EXPECTED_ROTATION_6D_ORDER),
    ):
        if deploy_meta.get(field) != exp:
            mismatches.append(f"autolife_deploy_meta.{field}={deploy_meta.get(field)!r} != {exp!r}")
    for field in ("action_dim", "state_dim"):
        if not is_exact_int(deploy_meta.get(field), 20):
            mismatches.append(f"autolife_deploy_meta.{field}={deploy_meta.get(field)!r} != 20")

    raw_deploy_cs = deploy_meta.get("chunk_size")
    if isinstance(raw_deploy_cs, int) and not isinstance(raw_deploy_cs, bool) and raw_deploy_cs >= 1:
        chunk_size = raw_deploy_cs
    else:
        mismatches.append(f"autolife_deploy_meta.chunk_size={raw_deploy_cs!r} must be a positive int")
        chunk_size = 50

    for field, exp in (
        ("schema", EXPECTED_CHUNK_STATS_SCHEMA),
        ("action_chunk_representation", EXPECTED_ACTION_CHUNK_REPRESENTATION),
        ("rotation_6d_order", EXPECTED_ROTATION_6D_ORDER),
    ):
        if stats_meta.get(field) != exp:
            mismatches.append(f"pi05_chunk_anchored_stats._meta.{field}={stats_meta.get(field)!r} != {exp!r}")
    for field, exp_int in (("action_dim", 20), ("state_dim", 20), ("chunk_size", chunk_size)):
        if not is_exact_int(stats_meta.get(field), exp_int):
            mismatches.append(f"pi05_chunk_anchored_stats._meta.{field}={stats_meta.get(field)!r} != {exp_int}")

    return info, deploy_meta, chunk_stats, stats_meta, schema_ok, chunk_size, mismatches


def verify_chunk_action_stats(
    flat_chunks: np.ndarray,
    chunk_stats: dict[str, Any],
    stats_meta: dict[str, Any],
) -> tuple[bool, dict[str, float | None], list[str]]:
    """独立重算并核对 50 步块锚定动作 6 项统计量与样本计数。"""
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
    mismatches: list[str] = []
    if not isinstance(action_stats_obj, dict):
        mismatches.append("pi05_chunk_anchored_stats.action must be a JSON object")
    else:
        raw_count = action_stats_obj.get("count")
        if not (isinstance(raw_count, list) and len(raw_count) == 1 and is_exact_int(raw_count[0], int(flat_chunks.shape[0]))):
            mismatches.append(f"pi05_chunk_anchored_stats.action.count={raw_count!r} != [{int(flat_chunks.shape[0])}]")
        for key, ref_vec in expected_stats.items():
            raw_vec = action_stats_obj.get(key)
            if not isinstance(raw_vec, list) or len(raw_vec) != 20:
                mismatches.append(f"pi05_chunk_anchored_stats.action.{key} must be a 20-element list")
                stat_diffs[key] = None
                continue
            try:
                reject_booleans(raw_vec, f"action.{key}")
                stored_vec = np.asarray(raw_vec, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                mismatches.append(f"pi05_chunk_anchored_stats.action.{key} invalid numeric values: {exc}")
                stat_diffs[key] = None
                continue
            if stored_vec.shape != (20,) or not np.all(np.isfinite(stored_vec)):
                mismatches.append(f"pi05_chunk_anchored_stats.action.{key} has invalid shape or non-finite values")
                stat_diffs[key] = None
                continue
            diff = float(np.max(np.abs(ref_vec - stored_vec)))
            if not math.isfinite(diff):
                mismatches.append(f"pi05_chunk_anchored_stats.action.{key} produced non-finite diff")
                stat_diffs[key] = None
                continue
            stat_diffs[key] = diff
            if diff >= 1e-5:
                mismatches.append(f"pi05_chunk_anchored_stats.action.{key} max abs diff {diff:.3e} >= 1e-5")

    if not is_exact_int(stats_meta.get("num_chunk_action_samples"), int(flat_chunks.shape[0])):
        mismatches.append(
            f"pi05_chunk_anchored_stats._meta.num_chunk_action_samples={stats_meta.get('num_chunk_action_samples')!r} != {int(flat_chunks.shape[0])}"
        )
    return not mismatches, stat_diffs, mismatches


__all__ = [
    "check_action_manifest",
    "is_exact_int",
    "load_lerobot_parquet_episodes",
    "verify_chunk_action_stats",
]
