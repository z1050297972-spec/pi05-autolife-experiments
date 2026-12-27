"""Stage 3/4 与闭环仿真的数据集读取、元数据和独立数值对照。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M
from policy_contract import (
    ACTION_20D_NAMES,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_ROTATION_6D_ORDER,
    STATE_20D_NAMES,
)
from se3_math import as_finite_float, as_real_numeric_array, invert_se3, pose9d_col_major_to_se3, se3_error


def first_export_segment(
    mod: Any, ep_dir: Path, mode: str
) -> tuple[list[np.ndarray], list[np.ndarray], list[float], list[float]]:
    from data_pipeline.pi05_export import exporter

    config = mod.Stage1Config(mode=mode)
    plan = mod.align_trim_and_segment_episode(ep_dir, config, mod.DoubleClickTrimConfig())
    kept = plan.get("kept_segments")
    if not kept:
        raise ValueError(f"No kept segments produced from raw episode {ep_dir}")
    return exporter.load_segment_measurements(
        ep_dir, kept[0].matched_files,
        pose_loader=mod.load_pose_json_se3, grip_loader=mod.load_gripper_json_distance_m,
    )


def load_verified_capture_table(dataset_dir: Path) -> np.ndarray:
    """按逐帧索引、状态值和标定指纹核对导出报告，返回采集端 W←T。"""
    from data_pipeline.table_poses import load_verified_table_report

    report = load_verified_table_report(dataset_dir / "meta")
    return np.asarray(report["table_calibration"]["T_world_from_table"], dtype=np.float64)


def read_audit_metadata(ds: Path) -> tuple[Any, Any, Any]:
    meta = ds / "meta"
    return (
        json.loads((meta / "info.json").read_text(encoding="utf-8")),
        json.loads((meta / "autolife_deploy_meta.json").read_text(encoding="utf-8")),
        json.loads((meta / "pi05_chunk_anchored_stats.json").read_text(encoding="utf-8")),
    )


def is_exact_int(val: Any, expected: int) -> bool:
    return type(val) is int and val == expected


class AuditManifest:
    """Stage 3/4 共享清单解析，保留全部不匹配项供报告展示。"""

    def __init__(self, info: Any, deploy: Any, stats: Any) -> None:
        self.mismatches: list[str] = []
        for name, obj in (("info.json", info), ("autolife_deploy_meta.json", deploy), ("pi05_chunk_anchored_stats.json", stats)):
            if not isinstance(obj, dict):
                self.mismatches.append(f"{name} root must be a JSON object")
        self.info = info if isinstance(info, dict) else {}
        self.deploy = deploy if isinstance(deploy, dict) else {}
        self.stats = stats if isinstance(stats, dict) else {}
        self.stats_meta = self.stats["_meta"] if isinstance(self.stats.get("_meta"), dict) else {}
        self.features = self.info["features"] if isinstance(self.info.get("features"), dict) else {}
        self.schema_ok: dict[str, bool] = {}
        self.dtypes: dict[str, Any] = {}
        for key, names in (("observation.state", STATE_20D_NAMES), ("action", ACTION_20D_NAMES)):
            feat = self.features[key] if isinstance(self.features.get(key), dict) else {}
            dtype, shape = feat.get("dtype"), feat.get("shape")
            self.dtypes[key] = dtype
            self.schema_ok[key] = (
                isinstance(feat.get("names"), list) and tuple(feat["names"]) == names
                and shape == [20] and dtype in ("float32", "float64")
            )
            if not self.schema_ok[key]:
                self.mismatches.append(f"info.json {key} schema/dtype invalid (dtype={dtype!r}, shape={shape!r})")

    def check_fields(self, deploy: dict[str, Any], stats: dict[str, Any]) -> None:
        dims = {"state_dim": 20, "action_dim": 20}
        expected_stats = {"schema": EXPECTED_CHUNK_STATS_SCHEMA, "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER}
        for prefix, data, expected in (
            ("autolife_deploy_meta", self.deploy, {**deploy, **dims}),
            ("pi05_chunk_anchored_stats._meta", self.stats_meta, {**expected_stats, **dims, **stats}),
        ):
            for key, value in expected.items():
                actual = data.get(key)
                ok = is_exact_int(actual, value) if isinstance(value, int) else actual == value
                if not ok:
                    self.mismatches.append(f"{prefix}.{key}={actual!r} != {value!r}")


def check_dataset_counts(
    info: dict[str, Any], stats: dict[str, Any], episodes: list[dict[str, Any]], mismatches: list[str]
) -> int:
    total = sum(ep["n_frames"] for ep in episodes)
    for label, val, expected in (
        ("info.json total_episodes", info.get("total_episodes"), len(episodes)),
        ("info.json total_frames", info.get("total_frames"), total),
        ("pi05_chunk_anchored_stats._meta.num_segments", stats.get("num_segments"), len(episodes)),
        ("pi05_chunk_anchored_stats._meta.num_state_frames", stats.get("num_state_frames"), total),
    ):
        if not is_exact_int(val, expected):
            mismatches.append(f"{label}={val!r} != {expected}")
    return total


def dataset_gripper_limit(deploy: dict[str, Any], mismatches: list[str]) -> float:
    try:
        value = as_finite_float(deploy.get("gripper_max_open_m", DEFAULT_PIKA_MAX_OPEN_M), "gripper_max_open_m")
        if value > 0:
            return value
    except (ValueError, OverflowError):
        pass
    mismatches.append(f"Invalid gripper_max_open_m={deploy.get('gripper_max_open_m')!r}")
    return DEFAULT_PIKA_MAX_OPEN_M


def verify_vector_stats(
    samples: np.ndarray, feature: str, count: int, chunk_stats: dict[str, Any]
) -> tuple[dict[str, float | None], list[str]]:
    """独立重算统计量，避免复用被测导出器的统计实现。"""
    stored = chunk_stats.get(feature)
    if not isinstance(stored, dict):
        return {}, [f"pi05_chunk_anchored_stats.{feature} must be a JSON object"]
    diffs: dict[str, float | None] = {}
    mismatches: list[str] = []
    raw_count = stored.get("count")
    if not (isinstance(raw_count, list) and len(raw_count) == 1 and is_exact_int(raw_count[0], count)):
        mismatches.append(f"pi05_chunk_anchored_stats.{feature}.count={raw_count!r} != [{count}]")
    expected = {
        "min": np.min(samples, axis=0),
        "max": np.max(samples, axis=0),
        "mean": np.mean(samples, axis=0),
        "std": np.std(samples, axis=0),
        "q01": np.quantile(samples, 0.01, axis=0),
        "q99": np.quantile(samples, 0.99, axis=0),
    }
    for key, ref_vec in expected.items():
        raw = stored.get(key)
        label = f"pi05_chunk_anchored_stats.{feature}.{key}"
        try:
            if not isinstance(raw, list) or len(raw) != 20:
                raise ValueError("expected a 20-element list")
            vec = as_real_numeric_array(raw, label, ndim=1)
            diff = float(np.max(np.abs(ref_vec - vec)))
            if not math.isfinite(diff):
                raise ValueError("non-finite difference")
        except (TypeError, ValueError) as exc:
            mismatches.append(f"{label}: {exc}")
            diffs[key] = None
            continue
        diffs[key] = diff
        if diff >= 1e-5:
            mismatches.append(f"{label} max abs diff {diff:.3e} >= 1e-5")
    return diffs, mismatches


def inter_hand_closure_errors(poses: list[np.ndarray], actions: np.ndarray) -> tuple[float, float]:
    pos_m = rot_deg = 0.0
    for t, row in enumerate(actions):
        dl = pose9d_col_major_to_se3(row[:9])
        dr = pose9d_col_major_to_se3(row[10:19])
        err = se3_error(invert_se3(dl) @ poses[t] @ dr, poses[min(t + 1, len(poses) - 1)])
        pos_m = max(pos_m, err["pos_err_m"])
        rot_deg = max(rot_deg, err["rot_err_deg"])
    return pos_m, rot_deg


def load_lerobot_parquet_episodes_strict(dataset_dir: Path) -> dict[str, Any]:
    """严格读取 LeRobot v3.0 Parquet，校验 PyArrow 元素 dtype、20D 列宽、非空整数索引与连续段序。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    ds = Path(dataset_dir).resolve()
    pq_files = sorted((ds / "data").glob("**/*.parquet"))
    if not pq_files:
        raise FileNotFoundError(f"No parquet files found under {ds / 'data'}.")

    schema_mismatches: list[str] = []
    state_dtypes: set[str] = set()
    action_dtypes: set[str] = set()
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    all_ep_idx: list[np.ndarray] = []
    all_global_idx: list[np.ndarray] = []

    def _list_elem_dtype(arrow_type: Any, col: str) -> str:
        if pa.types.is_fixed_size_list(arrow_type) or pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type):
            return str(arrow_type.value_type)
        schema_mismatches.append(f"Parquet column {col!r} expected list/fixed_size_list, got {arrow_type}")
        return str(arrow_type)

    def _empty(msg: str | None = None) -> dict[str, Any]:
        return {
            "episodes": [],
            "all_global_indices": np.empty((0,), dtype=np.int64),
            "state_arrow_dtypes": sorted(state_dtypes),
            "action_arrow_dtypes": sorted(action_dtypes),
            "schema_mismatches": schema_mismatches or ([msg] if msg else []),
        }

    for pf in pq_files:
        tbl = pq.read_table(pf)
        for req_col in ("observation.state", "action", "episode_index", "index"):
            if req_col not in tbl.column_names:
                schema_mismatches.append(f"Parquet file {pf.name} missing required column {req_col!r}")
                return _empty()

        state_dtypes.add(_list_elem_dtype(tbl.schema.field("observation.state").type, "observation.state"))
        action_dtypes.add(_list_elem_dtype(tbl.schema.field("action").type, "action"))

        s_rows, a_rows = tbl["observation.state"].to_pylist(), tbl["action"].to_pylist()
        if not s_rows or not a_rows or len(s_rows) != len(a_rows):
            schema_mismatches.append(f"Parquet file {pf.name} has empty or mismatched row counts")
            continue
        s_lens = {len(r) if isinstance(r, list) else -1 for r in s_rows}
        a_lens = {len(r) if isinstance(r, list) else -1 for r in a_rows}
        if s_lens != {20}:
            schema_mismatches.append(f"Parquet file {pf.name} observation.state row width(s)={sorted(s_lens)} != [20]")
        if a_lens != {20}:
            schema_mismatches.append(f"Parquet file {pf.name} action row width(s)={sorted(a_lens)} != [20]")
        if s_lens != {20} or a_lens != {20}:
            continue

        idx_ok = True
        for col_name in ("episode_index", "index"):
            col = tbl[col_name]
            if not pa.types.is_integer(col.type) or col.null_count > 0:
                schema_mismatches.append(
                    f"Parquet file {pf.name} {col_name} dtype={col.type} (nulls={col.null_count}) must be non-null integer"
                )
                idx_ok = False
        if not idx_ok:
            continue

        all_states.append(np.asarray(s_rows, dtype=np.float64))
        all_actions.append(np.asarray(a_rows, dtype=np.float64))
        all_ep_idx.append(tbl["episode_index"].to_numpy(zero_copy_only=False).astype(np.int64))
        all_global_idx.append(tbl["index"].to_numpy(zero_copy_only=False).astype(np.int64))

    if not all_states:
        return _empty("No valid 20D rows loaded from Parquet files")

    states, actions = np.vstack(all_states), np.vstack(all_actions)
    ep_idx, global_idx = np.concatenate(all_ep_idx), np.concatenate(all_global_idx)

    run_starts = np.flatnonzero(np.concatenate(([True], ep_idx[1:] != ep_idx[:-1])))
    run_ends = np.concatenate((run_starts[1:], [len(ep_idx)]))
    run_eids = [int(ep_idx[s]) for s in run_starts]
    if run_eids != list(range(len(run_eids))):
        schema_mismatches.append(
            f"Parquet episode_index contiguous runs {run_eids} must be strictly ordered 0..{len(run_eids) - 1} without swapping or interleaving"
        )

    if not np.array_equal(global_idx, np.arange(len(global_idx), dtype=np.int64)):
        schema_mismatches.append(f"Parquet global index column must be contiguous 0..{len(global_idx) - 1}")
    episodes = [
        {
            "episode_index": int(ep_idx[s_i]),
            "n_frames": int(e_i - s_i),
            "states": states[s_i:e_i],
            "actions": actions[s_i:e_i],
            "global_indices": global_idx[s_i:e_i],
        }
        for s_i, e_i in zip(run_starts, run_ends)
    ]
    return {
        "episodes": episodes,
        "all_global_indices": global_idx,
        "state_arrow_dtypes": sorted(state_dtypes),
        "action_arrow_dtypes": sorted(action_dtypes),
        "schema_mismatches": schema_mismatches,
    }
