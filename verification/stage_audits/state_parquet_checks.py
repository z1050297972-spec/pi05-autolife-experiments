"""Stage 4 Gate 4 Parquet 严格读取、清单契约、统计量重算与逐 episode 几何闭合辅助。"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from relative_pose import (
    ACTION_20D_NAMES,
    EXPECTED_CAMERA_FEATURE_MAP_BY_MODE,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_ROTATION_6D_ORDER,
    EXPECTED_STATE_FORMAT_BY_MODE,
    HEAD_CAM_KEY,
    STATE_20D_NAMES,
    StateMode,
    VALID_STATE_MODES,
    encode_pika_state_20d,
    unpack_state_20d,
)
from se3_math import (
    invert_se3,
    pose9d_col_major_to_se3,
    reject_booleans,
    se3_error,
    so3_orthogonality_metrics,
)


def is_exact_int(val: Any, expected: int) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val == expected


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


def check_state_manifest_metadata(
    info_raw: Any,
    deploy_meta_raw: Any,
    chunk_stats_raw: Any,
    *,
    raw_episode_dir: Path | None,
    handeye_yaml: Path | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], StateMode, bool, Any, Any, list[str]]:
    mismatches: list[str] = []
    for fname, raw_obj in (
        ("info.json", info_raw),
        ("autolife_deploy_meta.json", deploy_meta_raw),
        ("pi05_chunk_anchored_stats.json", chunk_stats_raw),
    ):
        if not isinstance(raw_obj, dict):
            mismatches.append(f"{fname} root must be a JSON object")

    info = info_raw if isinstance(info_raw, dict) else {}
    deploy_meta = deploy_meta_raw if isinstance(deploy_meta_raw, dict) else {}
    chunk_stats = chunk_stats_raw if isinstance(chunk_stats_raw, dict) else {}
    stats_meta = chunk_stats.get("_meta") if isinstance(chunk_stats.get("_meta"), dict) else {}
    features = info.get("features") if isinstance(info.get("features"), dict) else {}

    schema_ok: dict[str, bool] = {}
    dtypes: dict[str, Any] = {}
    for feat_key, exp_names in (("observation.state", STATE_20D_NAMES), ("action", ACTION_20D_NAMES)):
        feat = features.get(feat_key) if isinstance(features.get(feat_key), dict) else {}
        raw_names = feat.get("names")
        dt = feat.get("dtype")
        ok = (
            (tuple(raw_names) if isinstance(raw_names, list) else ()) == exp_names
            and feat.get("shape") == [20]
            and dt in ("float32", "float64")
        )
        schema_ok[feat_key], dtypes[feat_key] = ok, dt
        if not ok:
            mismatches.append(f"info.json {feat_key} schema/dtype invalid (dtype={dt!r}, shape={feat.get('shape')!r})")

    raw_mode = deploy_meta.get("mode")
    if raw_mode in VALID_STATE_MODES:
        mode: StateMode = raw_mode
    else:
        mismatches.append(f"autolife_deploy_meta.mode={raw_mode!r} not in {VALID_STATE_MODES}")
        mode = "umi_ego"

    if raw_episode_dir is not None and mode == "umi_ego" and handeye_yaml is None:
        raise ValueError("handeye_yaml is required when raw_episode_dir is provided for a umi_ego dataset.")

    for prefix, mapping, checks in (
        (
            "autolife_deploy_meta",
            deploy_meta,
            (
                ("expected_state_format", EXPECTED_STATE_FORMAT_BY_MODE[mode]),
                ("rotation_6d_order", EXPECTED_ROTATION_6D_ORDER),
                ("state_dim", 20),
                ("action_dim", 20),
            ),
        ),
        (
            "pi05_chunk_anchored_stats._meta",
            stats_meta,
            (
                ("schema", EXPECTED_CHUNK_STATS_SCHEMA),
                ("rotation_6d_order", EXPECTED_ROTATION_6D_ORDER),
                ("state_dim", 20),
                ("action_dim", 20),
            ),
        ),
    ):
        for field, expected in checks:
            val = mapping.get(field)
            ok_v = is_exact_int(val, expected) if isinstance(expected, int) else (val == expected)
            if not ok_v:
                mismatches.append(f"{prefix}.{field}={val!r} != {expected!r}")

    expected_cam_map = EXPECTED_CAMERA_FEATURE_MAP_BY_MODE[mode]
    actual_cam_map = deploy_meta.get("camera_feature_map")
    if not isinstance(actual_cam_map, dict) or actual_cam_map != expected_cam_map:
        mismatches.append(f"autolife_deploy_meta.camera_feature_map={actual_cam_map!r} != {expected_cam_map!r}")
    else:
        for feat_key in expected_cam_map.values():
            cam_desc = features.get(feat_key)
            if not isinstance(cam_desc, dict):
                mismatches.append(
                    f"info.json camera feature {feat_key!r} must be a non-null dict descriptor, got {type(cam_desc).__name__}"
                )
            elif cam_desc.get("dtype") not in ("video", "image") or not isinstance(cam_desc.get("shape"), list):
                mismatches.append(f"info.json camera feature {feat_key!r} has invalid dtype/shape: {cam_desc!r}")
        if mode == "umi" and HEAD_CAM_KEY in features:
            mismatches.append(f"Pure umi dataset info.json must not include {HEAD_CAM_KEY}")

    return info, deploy_meta, chunk_stats, features, mode, schema_ok["observation.state"], dtypes["observation.state"], dtypes["action"], mismatches


def verify_state_stats_recompute(
    episodes: list[dict[str, Any]],
    total_frames: int,
    chunk_stats: dict[str, Any],
) -> tuple[bool, dict[str, float | None], list[str]]:
    all_states = np.vstack([ep["states"] for ep in episodes]).astype(np.float64)
    expected = {
        "min": np.min(all_states, axis=0),
        "max": np.max(all_states, axis=0),
        "mean": np.mean(all_states, axis=0),
        "std": np.std(all_states, axis=0),
        "q01": np.quantile(all_states, 0.01, axis=0),
        "q99": np.quantile(all_states, 0.99, axis=0),
    }
    state_stats_obj = chunk_stats.get("observation.state")
    stat_diffs: dict[str, float | None] = {}
    mismatches: list[str] = []
    if not isinstance(state_stats_obj, dict):
        return False, stat_diffs, ["pi05_chunk_anchored_stats['observation.state'] must be a JSON object"]

    raw_count = state_stats_obj.get("count")
    if not (isinstance(raw_count, list) and len(raw_count) == 1 and is_exact_int(raw_count[0], total_frames)):
        mismatches.append(f"pi05_chunk_anchored_stats['observation.state'].count={raw_count!r} != [{total_frames}]")

    for key, ref_vec in expected.items():
        raw_vec = state_stats_obj.get(key)
        if not isinstance(raw_vec, list) or len(raw_vec) != 20:
            mismatches.append(f"observation.state.{key} must be a 20-element list")
            stat_diffs[key] = None
            continue
        try:
            reject_booleans(raw_vec, f"observation.state.{key}")
            stored_vec = np.asarray(raw_vec, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            mismatches.append(f"observation.state.{key} invalid numeric values: {exc}")
            stat_diffs[key] = None
            continue
        if stored_vec.shape != (20,) or not np.all(np.isfinite(stored_vec)):
            mismatches.append(f"observation.state.{key} has invalid shape or non-finite values")
            stat_diffs[key] = None
            continue
        diff = float(np.max(np.abs(ref_vec - stored_vec)))
        if not math.isfinite(diff):
            mismatches.append(f"observation.state.{key} produced non-finite diff")
            stat_diffs[key] = None
            continue
        stat_diffs[key] = diff
        if diff >= 1e-5:
            mismatches.append(f"observation.state.{key} max abs diff {diff:.3e} >= 1e-5")
    return not mismatches, stat_diffs, mismatches


def evaluate_episodes_and_umi_slice(
    episodes: list[dict[str, Any]],
    mode: StateMode,
) -> tuple[bool, list[dict[str, Any]], dict[str, float]]:
    ep_summaries: list[dict[str, Any]] = []
    parquet_ok = True
    u_id_pos = u_id_rot = u_h_pos = u_h_rot = u_grip = 0.0

    for ep in episodes:
        states, acts = ep["states"], ep["actions"]
        L = states.shape[0]
        len_ok = bool(L >= 2 and states.shape == (L, 20) and acts.shape == (L, 20))
        finite_ok = bool(np.all(np.isfinite(states)) and np.all(np.isfinite(acts)))
        sg_l, sg_r, ag_l, ag_r = states[:, 9], states[:, 19], acts[:, 9], acts[:, 19]
        grip_ok = bool(
            np.all((sg_l >= 0.0) & (sg_l <= 1.0) & (sg_r >= 0.0) & (sg_r <= 1.0))
            and np.all((ag_l >= 0.0) & (ag_l <= 1.0) & (ag_r >= 0.0) & (ag_r <= 1.0))
        )
        next_idx = np.minimum(np.arange(L, dtype=np.int64) + 1, L - 1)
        if finite_ok and L >= 1:
            max_grip_action_err: float | None = float(
                max(np.max(np.abs(ag_l - sg_l[next_idx])), np.max(np.abs(ag_r - sg_r[next_idx])))
            )
            grip_action_aligned_ok = max_grip_action_err < 1e-5
        else:
            max_grip_action_err, grip_action_aligned_ok = None, False

        max_orth = max_det = max_col_norm = max_col_dot = 0.0
        left_id_pos = left_id_rot = closure_pos = closure_rot = 0.0
        positive_z_ok = True
        lz_min, lz_max, rz_min, rz_max = float("inf"), float("-inf"), float("inf"), float("-inf")
        H_series: list[np.ndarray] = []

        for t in range(L):
            row = states[t]
            if not np.all(np.isfinite(row)):
                finite_ok = False
                continue
            for off in (0, 10):
                c0, c1 = row[off + 3 : off + 6], row[off + 6 : off + 9]
                max_col_norm = max(max_col_norm, abs(float(np.linalg.norm(c0)) - 1.0), abs(float(np.linalg.norm(c1)) - 1.0))
                max_col_dot = max(max_col_dot, abs(float(np.dot(c0, c1))))
            try:
                T_l, T_r = pose9d_col_major_to_se3(row[0:9]), pose9d_col_major_to_se3(row[10:19])
            except ValueError:
                finite_ok = False
                continue
            for Tm in (T_l, T_r):
                m = so3_orthogonality_metrics(Tm[:3, :3])
                max_orth, max_det = max(max_orth, m["orthogonality_fro_err"]), max(max_det, m["det_err"])

            H_t = invert_se3(T_l) @ T_r
            H_series.append(H_t)
            zl, zr = float(T_l[2, 3]), float(T_r[2, 3])
            lz_min, lz_max, rz_min, rz_max = min(lz_min, zl), max(lz_max, zl), min(rz_min, zr), max(rz_max, zr)

            if mode == "umi_ego":
                if not (zl > 0.0 and zr > 0.0):
                    positive_z_ok = False
                gl_t, gr_t = float(row[9]), float(row[19])
                if 0.0 <= gl_t <= 1.0 and 0.0 <= gr_t <= 1.0:
                    u_umi = unpack_state_20d(encode_pika_state_20d(T_l, gl_t, T_r, gr_t, mode="umi"))
                    id_e, h_e = se3_error(u_umi["left"][0], np.eye(4)), se3_error(u_umi["right"][0], H_t)
                    u_id_pos, u_id_rot = max(u_id_pos, id_e["pos_err_m"]), max(u_id_rot, id_e["rot_err_deg"])
                    u_h_pos, u_h_rot = max(u_h_pos, h_e["pos_err_m"]), max(u_h_rot, h_e["rot_err_deg"])
                    u_grip = max(u_grip, abs(u_umi["left"][1] - gl_t), abs(u_umi["right"][1] - gr_t))
                else:
                    grip_ok = False
            else:
                id_e = se3_error(T_l, np.eye(4))
                left_id_pos, left_id_rot = max(left_id_pos, id_e["pos_err_m"]), max(left_id_rot, id_e["rot_err_deg"])

        if finite_ok and len_ok and len(H_series) == L:
            for t in range(L):
                try:
                    dT_l, dT_r = pose9d_col_major_to_se3(acts[t, 0:9]), pose9d_col_major_to_se3(acts[t, 10:19])
                except ValueError:
                    finite_ok = False
                    break
                eh = se3_error(invert_se3(dT_l) @ H_series[t] @ dT_r, H_series[int(next_idx[t])])
                closure_pos, closure_rot = max(closure_pos, eh["pos_err_m"]), max(closure_rot, eh["rot_err_deg"])

        if mode == "umi_ego" and finite_ok and L >= 1:
            med_lx_ep: float | None = float(np.median(states[:, 0]))
            med_rx_ep: float | None = float(np.median(states[:, 10]))
            handedness_ep_ok = bool(med_lx_ep < med_rx_ep)
        else:
            med_lx_ep, med_rx_ep, handedness_ep_ok = None, None, (mode == "umi")

        rot_ok = max_col_norm < 1e-4 and max_col_dot < 1e-4 and max_orth < 1e-10 and max_det < 1e-10
        closure_ok = closure_pos < 1e-4 and closure_rot < 1e-2
        mode_geom_ok = (positive_z_ok and handedness_ep_ok) if mode == "umi_ego" else (left_id_pos < 1e-6 and left_id_rot < 1e-4)
        ep_ok = len_ok and finite_ok and grip_ok and grip_action_aligned_ok and rot_ok and mode_geom_ok and closure_ok
        parquet_ok = parquet_ok and ep_ok
        ep_summaries.append(
            {
                "episode_index": ep["episode_index"],
                "n_frames": L,
                "status": "PASS" if ep_ok else "FAIL",
                "all_finite": finite_ok,
                "gripper_in_01_all_frames": grip_ok,
                "action_vs_next_state_gripper_max_err": max_grip_action_err,
                "gripper_action_aligned_ok": grip_action_aligned_ok,
                "left_z_range_m": [round(lz_min, 4), round(lz_max, 4)] if finite_ok and math.isfinite(lz_min) else None,
                "right_z_range_m": [round(rz_min, 4), round(rz_max, 4)] if finite_ok and math.isfinite(rz_min) else None,
                "positive_z_all_frames": positive_z_ok if mode == "umi_ego" else None,
                "handedness_ok": handedness_ep_ok if mode == "umi_ego" else None,
                "median_left_x_c_m": round(med_lx_ep, 4) if med_lx_ep is not None else None,
                "median_right_x_c_m": round(med_rx_ep, 4) if med_rx_ep is not None else None,
                "umi_left_identity_max_pos_err_m": left_id_pos if mode == "umi" else None,
                "umi_left_identity_max_rot_err_deg": left_id_rot if mode == "umi" else None,
                "inter_hand_closure_max_pos_err_m": closure_pos,
                "inter_hand_closure_max_rot_err_deg": closure_rot,
                "max_rot6d_col_norm_err": max_col_norm,
                "max_rot6d_col_dot_err": max_col_dot,
                "max_so3_orth_err": max_orth,
                "max_so3_det_err": max_det,
            }
        )

    return parquet_ok, ep_summaries, {
        "left_identity_max_pos_err_m": u_id_pos,
        "left_identity_max_rot_err_deg": u_id_rot,
        "inter_hand_max_pos_err_m": u_h_pos,
        "inter_hand_max_rot_err_deg": u_h_rot,
        "gripper_max_diff": u_grip,
    }


__all__ = [
    "check_state_manifest_metadata",
    "evaluate_episodes_and_umi_slice",
    "is_exact_int",
    "load_lerobot_parquet_episodes_strict",
    "verify_state_stats_recompute",
]
