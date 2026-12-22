"""Stage 4 Gate 4 与全流程门禁编排：LeRobot Parquet 严格读取、双模式契约核验与总门禁汇总。

职责边界：
- Parquet 严格加载：``_load_lerobot_parquet_episodes_strict``（校验 PyArrow 元素 dtype、20D 列宽、非空整数索引与原始连续段序）；
- Gate 4 核验：``verify_lerobot_state_and_umi_ablation``（清单契约、统计量独立重算、逐帧 SO(3)/正深度/手性/双臂闭合、
  纯 UMI 消融切片兼容与 ``pika_to_lerobot_pi05.py`` 双模式逐元素对齐）；
- Stage 4 总编排：``verify_stage_4_state_alignment``（严格路径 fail-fast + 串行执行 Gate 1~4 并汇总报告）。
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

from common.contract import (
    ACTION_20D_NAMES,
    EXPECTED_CAMERA_FEATURE_MAP_BY_MODE,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_EMPTY_CAMERAS_BY_MODE,
    EXPECTED_ROTATION_6D_ORDER,
    EXPECTED_STATE_FORMAT_BY_MODE,
    HEAD_CAM_KEY,
    HEAD_RAW_CHANNEL,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
    STATE_20D_NAMES,
    StateMode,
    VALID_STATE_MODES,
)
from common.geometry import reject_booleans, so3_orthogonality_metrics
from stage_2 import se3_alignment as s23
from stage_3 import action_delta as s3
from stage_4 import encoding as enc
from stage_4 import kinematics_gates as kg
from stage_4 import reprojection_gate as rg

# ---------------------------------------------------------------------------
# LeRobot v3.0 Parquet 严格读取
# ---------------------------------------------------------------------------


def _load_lerobot_parquet_episodes_strict(dataset_dir: Path) -> dict[str, Any]:
    """严格读取 LeRobot v3.0 Parquet，同时提取实际 PyArrow 元素 dtype 与真实列宽，拒绝错维/畸形列。"""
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

    def _empty_result(fallback_msg: str | None = None) -> dict[str, Any]:
        return {
            "episodes": [],
            "all_global_indices": np.empty((0,), dtype=np.int64),
            "state_arrow_dtypes": sorted(state_dtypes),
            "action_arrow_dtypes": sorted(action_dtypes),
            "schema_mismatches": schema_mismatches or ([fallback_msg] if fallback_msg else []),
        }

    for pf in pq_files:
        tbl = pq.read_table(pf)
        for req_col in ("observation.state", "action", "episode_index", "index"):
            if req_col not in tbl.column_names:
                schema_mismatches.append(f"Parquet file {pf.name} missing required column {req_col!r}")
                return _empty_result()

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

        idx_type_ok = True
        for col_name in ("episode_index", "index"):
            col = tbl[col_name]
            if not pa.types.is_integer(col.type) or col.null_count > 0:
                schema_mismatches.append(
                    f"Parquet file {pf.name} {col_name} dtype={col.type} (nulls={col.null_count}) must be non-null integer"
                )
                idx_type_ok = False
        if not idx_type_ok:
            continue

        all_states.append(np.asarray(s_rows, dtype=np.float64))
        all_actions.append(np.asarray(a_rows, dtype=np.float64))
        all_ep_idx.append(tbl["episode_index"].to_numpy(zero_copy_only=False).astype(np.int64))
        all_global_idx.append(tbl["index"].to_numpy(zero_copy_only=False).astype(np.int64))

    if not all_states:
        return _empty_result("No valid 20D rows loaded from Parquet files")

    states, actions = np.vstack(all_states), np.vstack(all_actions)
    ep_idx, global_idx = np.concatenate(all_ep_idx), np.concatenate(all_global_idx)

    # 按原始行序切分连续 episode 段（严禁使用 np.unique 预排序掩盖交换 [0,2,1] 或交错 [0,1,2,1,2]）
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


# ---------------------------------------------------------------------------
# Gate 4 子核验：清单契约、统计量重算、逐 episode 几何闭合、导出器双模式比对
# ---------------------------------------------------------------------------


def _check_manifest_metadata(
    info_raw: Any,
    deploy_meta_raw: Any,
    chunk_stats_raw: Any,
    *,
    raw_episode_dir: Path | None,
    handeye_yaml: Path | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], StateMode, bool, Any, Any, list[str]]:
    """校验 info.json、autolife_deploy_meta.json 与 pi05_chunk_anchored_stats._meta 静态契约。"""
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
        ok = (tuple(raw_names) if isinstance(raw_names, list) else ()) == exp_names and feat.get("shape") == [20] and dt in ("float32", "float64")
        schema_ok[feat_key] = ok
        dtypes[feat_key] = dt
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
            ok_v = enc._is_exact_int(val, expected) if isinstance(expected, int) else (val == expected)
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
                mismatches.append(f"info.json camera feature {feat_key!r} must be a non-null dict descriptor, got {type(cam_desc).__name__}")
            elif cam_desc.get("dtype") not in ("video", "image") or not isinstance(cam_desc.get("shape"), list):
                mismatches.append(f"info.json camera feature {feat_key!r} has invalid dtype/shape: {cam_desc!r}")
        if mode == "umi" and HEAD_CAM_KEY in features:
            mismatches.append(f"Pure umi dataset info.json must not include {HEAD_CAM_KEY}")

    return info, deploy_meta, chunk_stats, features, mode, schema_ok["observation.state"], dtypes["observation.state"], dtypes["action"], mismatches


def _verify_state_stats_recompute(
    episodes: list[dict[str, Any]],
    total_frames: int,
    chunk_stats: dict[str, Any],
) -> tuple[bool, dict[str, float | None], list[str]]:
    """独立重算 observation.state 全集 6 项统计量与 count 并严格比对（拒 NaN / 错维 / bool / 错 count）。"""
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
    if not (isinstance(raw_count, list) and len(raw_count) == 1 and enc._is_exact_int(raw_count[0], total_frames)):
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


def _evaluate_episodes_and_umi_slice(
    episodes: list[dict[str, Any]],
    mode: StateMode,
) -> tuple[bool, list[dict[str, Any]], dict[str, float]]:
    """逐 episode 检查有限性、夹爪对齐、SO(3) 列正交性、正深度、手性、双臂闭合及纯 UMI 切片误差。"""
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
            max_grip_action_err: float | None = float(max(np.max(np.abs(ag_l - sg_l[next_idx])), np.max(np.abs(ag_r - sg_r[next_idx]))))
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
                T_l, T_r = s3.pose9d_col_major_to_se3(row[0:9]), s3.pose9d_col_major_to_se3(row[10:19])
            except ValueError:
                finite_ok = False
                continue
            for Tm in (T_l, T_r):
                m = so3_orthogonality_metrics(Tm[:3, :3])
                max_orth, max_det = max(max_orth, m["orthogonality_fro_err"]), max(max_det, m["det_err"])

            H_t = s23.invert_se3(T_l) @ T_r
            H_series.append(H_t)
            zl, zr = float(T_l[2, 3]), float(T_r[2, 3])
            lz_min, lz_max, rz_min, rz_max = min(lz_min, zl), max(lz_max, zl), min(rz_min, zr), max(rz_max, zr)

            if mode == "umi_ego":
                if not (zl > 0.0 and zr > 0.0):
                    positive_z_ok = False
                gl_t, gr_t = float(row[9]), float(row[19])
                if 0.0 <= gl_t <= 1.0 and 0.0 <= gr_t <= 1.0:
                    u_umi = enc.unpack_state_20d(enc.encode_pika_state_20d(T_l, gl_t, T_r, gr_t, mode="umi"))
                    id_e, h_e = s23.se3_error(u_umi["left"][0], np.eye(4)), s23.se3_error(u_umi["right"][0], H_t)
                    u_id_pos, u_id_rot = max(u_id_pos, id_e["pos_err_m"]), max(u_id_rot, id_e["rot_err_deg"])
                    u_h_pos, u_h_rot = max(u_h_pos, h_e["pos_err_m"]), max(u_h_rot, h_e["rot_err_deg"])
                    u_grip = max(u_grip, abs(u_umi["left"][1] - gl_t), abs(u_umi["right"][1] - gr_t))
                else:
                    grip_ok = False
            else:
                id_e = s23.se3_error(T_l, np.eye(4))
                left_id_pos, left_id_rot = max(left_id_pos, id_e["pos_err_m"]), max(left_id_rot, id_e["rot_err_deg"])

        # 双臂相对 SE(3) 闭合校验：H_{t+1} == inv(dT_L(t)) @ H_t @ dT_R(t)
        if finite_ok and len_ok and len(H_series) == L:
            for t in range(L):
                try:
                    dT_l, dT_r = s3.pose9d_col_major_to_se3(acts[t, 0:9]), s3.pose9d_col_major_to_se3(acts[t, 10:19])
                except ValueError:
                    finite_ok = False
                    break
                eh = s23.se3_error(s23.invert_se3(dT_l) @ H_series[t] @ dT_r, H_series[int(next_idx[t])])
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


def _verify_pika_exporter_parity(
    *,
    pika_exporter_path: Path,
    episodes: list[dict[str, Any]],
    mode: StateMode,
    raw_episode_dir: Path | None,
    handeye_yaml: Path | None,
) -> tuple[bool, dict[str, Any]]:
    """动态加载 pika_to_lerobot_pi05.py，逐元素核对 umi_ego / umi 双模式状态、ep0 Parquet 与 deploy_meta 契约。"""
    exp_path = Path(pika_exporter_path).resolve()
    mod_name = "_pika_exporter_s4_chk"
    spec = importlib.util.spec_from_file_location(mod_name, str(exp_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        spec.loader.exec_module(mod)
        parquet_ep0_diff: float | None = None
        parquet_ep0_mismatch_reason: str | None = None
        ep0_ok = True
        world_vs_cam_umi_max_pos_m = 0.0
        world_vs_cam_umi_max_rot_deg = 0.0

        if raw_episode_dir is not None:
            ep_dir = Path(raw_episode_dir).resolve()
            plan_mode = "umi_ego" if (mode == "umi_ego" or handeye_yaml is not None) else "umi"
            seg = mod.align_trim_and_segment_episode(
                ep_dir, mod.Stage1Config(mode=plan_mode), mod.DoubleClickTrimConfig()
            )["kept_segments"][0]
            T_pl = [mod.load_pose_json_se3(ep_dir / "localization/pose/pika_l" / fn) for fn in seg.matched_files["localization/pose/pika_l"]]
            T_pr = [mod.load_pose_json_se3(ep_dir / "localization/pose/pika_r" / fn) for fn in seg.matched_files["localization/pose/pika_r"]]
            gl_m = [mod.load_gripper_json_distance_m(ep_dir / "gripper/encoder/pika_l" / fn) for fn in seg.matched_files["gripper/encoder/pika_l"]]
            gr_m = [mod.load_gripper_json_distance_m(ep_dir / "gripper/encoder/pika_r" / fn) for fn in seg.matched_files["gripper/encoder/pika_r"]]
            if plan_mode == "umi_ego" and handeye_yaml is not None:
                T_hC_use: np.ndarray | None = enc.load_ego_extrinsics_se3(handeye_yaml)
                T_ph: list[np.ndarray] | None = [
                    mod.load_pose_json_se3(ep_dir / "localization/pose/pika_h" / fn) for fn in seg.matched_files["localization/pose/pika_h"]
                ]
            else:
                T_hC_use, T_ph = None, None
        else:
            syn = kg._build_synthetic_pika_sequence(n_frames=40)
            T_hC_use, T_pl, T_pr, T_ph = syn["T_head_C"], syn["T_W_El"], syn["T_W_Er"], syn["T_W_head"]
            gl_m = [g * enc.DEFAULT_PIKA_MAX_OPEN_M for g in syn["g_l_01"]]
            gr_m = [g * enc.DEFAULT_PIKA_MAX_OPEN_M for g in syn["g_r_01"]]

        exp_st_umi, _, _ = mod.compute_pi05_segment_state_action(T_pl, T_pr, gl_m, gr_m, mode="umi")
        ours_umi = np.vstack([
            enc.encode_pika_state_20d(T_pl[t], s3.normalize_gripper_01(gl_m[t]), T_pr[t], s3.normalize_gripper_01(gr_m[t]), mode="umi")
            for t in range(len(T_pl))
        ]).astype(np.float32)

        if T_ph is not None and T_hC_use is not None:
            exp_st_ego: np.ndarray | None = mod.compute_pi05_segment_state_action(
                T_pl, T_pr, gl_m, gr_m, mode="umi_ego", T_W_head=T_ph, T_head_from_C=T_hC_use
            )[0]
            ours_ego = np.vstack([
                enc.encode_pika_state_20d(
                    T_pl[t], s3.normalize_gripper_01(gl_m[t]), T_pr[t], s3.normalize_gripper_01(gr_m[t]),
                    mode="umi_ego", T_W_head=T_ph[t], T_head_C=T_hC_use,
                )
                for t in range(len(T_pl))
            ]).astype(np.float32)
            ego_max_diff: float | None = float(np.max(np.abs(ours_ego.astype(np.float64) - exp_st_ego.astype(np.float64))))
            for t in range(len(T_pl)):
                u_ego_t, u_umi_t = enc.unpack_state_20d(exp_st_ego[t]), enc.unpack_state_20d(exp_st_umi[t])
                eh = s23.se3_error(u_umi_t["right"][0], s23.invert_se3(u_ego_t["left"][0]) @ u_ego_t["right"][0])
                world_vs_cam_umi_max_pos_m = max(world_vs_cam_umi_max_pos_m, eh["pos_err_m"])
                world_vs_cam_umi_max_rot_deg = max(world_vs_cam_umi_max_rot_deg, eh["rot_err_deg"])
        else:
            exp_st_ego, ego_max_diff = None, None

        # 当显式提供 raw_episode_dir 时，强制按 episode_index == 0 核对 Parquet ep0（缺 ep0 / 帧数错配 / NaN 均直接 FAIL）
        if raw_episode_dir is not None:
            exp_target = exp_st_ego if mode == "umi_ego" else exp_st_umi
            assert exp_target is not None
            ep0_matches = [ep for ep in episodes if ep["episode_index"] == 0]
            if not ep0_matches:
                ep0_ok, parquet_ep0_mismatch_reason = False, "Missing episode_index == 0 in Parquet dataset"
            elif ep0_matches[0]["n_frames"] != len(exp_target):
                ep0_ok = False
                parquet_ep0_mismatch_reason = (
                    f"Frame count mismatch: Parquet ep0 has {ep0_matches[0]['n_frames']} frames "
                    f"vs exporter {len(exp_target)} frames (mode={mode})"
                )
            else:
                raw_diff = float(np.max(np.abs(ep0_matches[0]["states"] - exp_target.astype(np.float64))))
                if not math.isfinite(raw_diff):
                    ep0_ok, parquet_ep0_mismatch_reason = False, "Parquet ep0 contains non-finite values (NaN/Inf)"
                else:
                    parquet_ep0_diff = raw_diff
                    ep0_ok = raw_diff < 1e-6
                    if not ep0_ok:
                        parquet_ep0_mismatch_reason = f"Parquet ep0 vs exporter ({mode}) max abs diff {raw_diff:.3e} >= 1e-6"

        umi_deploy_meta = mod.build_autolife_deploy_meta(
            mode="umi", fps=30, chunk_size=50, handeye_yaml=None,
            pika_left_offset_m=(0.0, 0.0, 0.0), pika_right_offset_m=(0.0, 0.0, 0.0),
            pika_offset_calibrated=False, max_open_m=enc.DEFAULT_PIKA_MAX_OPEN_M,
            camera_feature_map=EXPECTED_CAMERA_FEATURE_MAP_BY_MODE["umi"],
        )
        umi_meta_ok = (
            umi_deploy_meta.get("expected_state_format") == EXPECTED_STATE_FORMAT_BY_MODE["umi"]
            and umi_deploy_meta.get("mode") == "umi"
            and HEAD_RAW_CHANNEL not in umi_deploy_meta.get("camera_feature_map", {})
        )
    finally:
        sys.modules.pop(mod_name, None)

    umi_max_diff = float(np.max(np.abs(ours_umi.astype(np.float64) - exp_st_umi.astype(np.float64))))
    exp_ok = (
        (ego_max_diff is None or ego_max_diff < 1e-6)
        and umi_max_diff < 1e-6
        and world_vs_cam_umi_max_pos_m < 1e-6
        and world_vs_cam_umi_max_rot_deg < 1e-4
        and ep0_ok
        and umi_meta_ok
    )
    return exp_ok, {
        "status": "PASS" if exp_ok else "FAIL",
        "exporter_path": str(exp_path),
        "frames_checked": len(T_pl),
        "umi_ego_max_abs_diff_f32": ego_max_diff,
        "umi_max_abs_diff_f32": umi_max_diff,
        "world_vs_camera_umi_inter_hand_max_pos_err_m": world_vs_cam_umi_max_pos_m,
        "world_vs_camera_umi_inter_hand_max_rot_err_deg": world_vs_cam_umi_max_rot_deg,
        "parquet_ep0_vs_recomputed_max_abs_diff": parquet_ep0_diff,
        "parquet_ep0_mismatch_reason": parquet_ep0_mismatch_reason,
        "umi_deploy_meta_expected_state_format": umi_deploy_meta.get("expected_state_format"),
        "umi_deploy_meta_contract_ok": umi_meta_ok,
    }


# ---------------------------------------------------------------------------
# Gate 4 主入口：LeRobot 20D State 与纯 UMI 消融验收
# ---------------------------------------------------------------------------


def verify_lerobot_state_and_umi_ablation(
    dataset_dir: Path,
    *,
    raw_episode_dir: Path | None = None,
    handeye_yaml: Path | None = None,
    pika_exporter_path: Path | None = enc.DEFAULT_PIKA_EXPORTER,
) -> dict[str, Any]:
    """门禁 4：核验 20D LeRobot Parquet observation.state、实际 dtype/列宽、统计量重算、纯 UMI 消融与导出器双模式一致。"""
    ds = Path(dataset_dir).resolve()
    if not ds.is_dir():
        raise FileNotFoundError(f"LeRobot dataset directory not found: {ds}")
    if raw_episode_dir is not None and not Path(raw_episode_dir).resolve().is_dir():
        raise FileNotFoundError(f"Raw episode directory not found: {Path(raw_episode_dir).resolve()}")
    if handeye_yaml is not None and not Path(handeye_yaml).resolve().is_file():
        raise FileNotFoundError(f"Hand-eye extrinsics YAML not found: {Path(handeye_yaml).resolve()}")
    if pika_exporter_path is not None and not Path(pika_exporter_path).resolve().is_file():
        raise FileNotFoundError(f"Pika exporter script not found: {Path(pika_exporter_path).resolve()}")

    info, deploy_meta, chunk_stats, features, mode, state_schema_ok, state_dtype, action_dtype, manifest_mismatches = (
        _check_manifest_metadata(
            json.loads((ds / "meta" / "info.json").read_text(encoding="utf-8")),
            json.loads((ds / "meta" / "autolife_deploy_meta.json").read_text(encoding="utf-8")),
            json.loads((ds / "meta" / "pi05_chunk_anchored_stats.json").read_text(encoding="utf-8")),
            raw_episode_dir=raw_episode_dir,
            handeye_yaml=handeye_yaml,
        )
    )
    stats_meta = chunk_stats.get("_meta") if isinstance(chunk_stats.get("_meta"), dict) else {}

    pq_loaded = _load_lerobot_parquet_episodes_strict(ds)
    manifest_mismatches.extend(pq_loaded["schema_mismatches"])
    arrow_to_info = {"float": "float32", "halffloat": "float16", "double": "float64"}
    actual_state_dtypes = [arrow_to_info.get(dt, dt) for dt in pq_loaded["state_arrow_dtypes"]]
    actual_action_dtypes = [arrow_to_info.get(dt, dt) for dt in pq_loaded["action_arrow_dtypes"]]
    for col_name, decl_dt, actual_dts in (
        ("observation.state", state_dtype, actual_state_dtypes),
        ("action", action_dtype, actual_action_dtypes),
    ):
        if decl_dt in ("float32", "float64") and actual_dts and actual_dts != [decl_dt]:
            manifest_mismatches.append(f"Parquet {col_name} dtype {actual_dts} != info.json declared dtype {decl_dt!r}")

    episodes = pq_loaded["episodes"]
    if not episodes:
        return {
            "status": "FAIL",
            "dataset_dir": str(ds),
            "mode": mode,
            "expected_state_format": deploy_meta.get("expected_state_format"),
            "state_schema_matches_20d": False,
            "manifest_contract_passed": False,
            "manifest_mismatches": manifest_mismatches or ["No valid 20D episodes in Parquet dataset"],
            "num_episodes": 0,
            "total_frames": 0,
            "state_stats_recompute_passed": False,
            "state_stats_max_abs_diffs": {},
            "state_stats_mismatches": ["Parquet schema invalid; stats check skipped"],
            "episodes": [],
            "pure_umi_ablation_slice": {"status": "FAIL"},
            "pika_exporter_parity": {"status": "SKIPPED"},
        }

    total_frames = sum(ep["n_frames"] for ep in episodes)
    ep_ids = [int(ep["episode_index"]) for ep in episodes]
    if ep_ids != list(range(len(episodes))):
        manifest_mismatches.append(f"Parquet episode_index values {ep_ids} must be contiguous 0..{len(episodes) - 1}")
    if not np.array_equal(pq_loaded["all_global_indices"], np.arange(total_frames, dtype=np.int64)):
        manifest_mismatches.append(f"Parquet global index column must be contiguous 0..{total_frames - 1}")
    for label, actual_val, exp_val in (
        ("info.json total_episodes", info.get("total_episodes"), len(episodes)),
        ("info.json total_frames", info.get("total_frames"), total_frames),
        ("pi05_chunk_anchored_stats._meta.num_segments", stats_meta.get("num_segments"), len(episodes)),
        ("pi05_chunk_anchored_stats._meta.num_state_frames", stats_meta.get("num_state_frames"), total_frames),
    ):
        if not enc._is_exact_int(actual_val, exp_val):
            manifest_mismatches.append(f"{label}={actual_val!r} != {exp_val}")

    manifest_ok = not manifest_mismatches
    stats_ok, stat_diffs, stats_mismatches = _verify_state_stats_recompute(episodes, total_frames, chunk_stats)
    parquet_ok, ep_summaries, umi_errs = _evaluate_episodes_and_umi_slice(episodes, mode)

    cam_keys_present = sorted(k for k in features if k.startswith("observation.images."))
    cam_keys_after_strip = [k for k in cam_keys_present if k != HEAD_CAM_KEY]
    umi_empty_cameras = 3 - len(cam_keys_after_strip)
    umi_slice_ok = (
        cam_keys_after_strip == [LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY]
        and umi_empty_cameras == EXPECTED_EMPTY_CAMERAS_BY_MODE["umi"]
        and umi_errs["left_identity_max_pos_err_m"] < 1e-14
        and umi_errs["left_identity_max_rot_err_deg"] < 1e-12
        and umi_errs["inter_hand_max_pos_err_m"] < 1e-14
        and umi_errs["inter_hand_max_rot_err_deg"] < 1e-12
        and umi_errs["gripper_max_diff"] == 0.0
    )

    exporter_check: dict[str, Any] = {"status": "SKIPPED"}
    if pika_exporter_path is not None:
        exp_ok, exporter_check = _verify_pika_exporter_parity(
            pika_exporter_path=pika_exporter_path, episodes=episodes, mode=mode,
            raw_episode_dir=raw_episode_dir, handeye_yaml=handeye_yaml,
        )
        parquet_ok = parquet_ok and exp_ok

    return {
        "status": "PASS" if (manifest_ok and stats_ok and parquet_ok and umi_slice_ok) else "FAIL",
        "dataset_dir": str(ds),
        "mode": mode,
        "expected_state_format": deploy_meta.get("expected_state_format"),
        "state_schema_matches_20d": state_schema_ok,
        "parquet_state_dtypes": actual_state_dtypes,
        "parquet_action_dtypes": actual_action_dtypes,
        "manifest_contract_passed": manifest_ok,
        "manifest_mismatches": manifest_mismatches,
        "num_episodes": len(episodes),
        "total_frames": total_frames,
        "state_stats_recompute_passed": stats_ok,
        "state_stats_max_abs_diffs": stat_diffs,
        "state_stats_mismatches": stats_mismatches,
        "episodes": ep_summaries,
        "pure_umi_ablation_slice": {
            "status": "PASS" if umi_slice_ok else "FAIL",
            "expected_state_format": EXPECTED_STATE_FORMAT_BY_MODE["umi"],
            "camera_keys_before_strip": cam_keys_present,
            "camera_keys_after_strip": cam_keys_after_strip,
            "empty_cameras": umi_empty_cameras,
            **umi_errs,
        },
        "pika_exporter_parity": exporter_check,
    }


# ---------------------------------------------------------------------------
# Stage 4 全流程门禁编排
# ---------------------------------------------------------------------------


def verify_stage_4_state_alignment(
    *,
    urdf_path: Path = enc.DEFAULT_URDF,
    reference: str = "pad_bbox_center",
    handeye_yaml: Path | None = enc.DEFAULT_HANDEYE_YAML,
    raw_episode_dir: Path | None = enc.DEFAULT_RAW_EPISODE,
    lerobot_dataset_dir: Path | None = enc.DEFAULT_LEROBOT_DATASET,
    live_joints_json: Path | None = enc.DEFAULT_LIVE_JOINTS_JSON,
    live_eef_json: Path | None = enc.DEFAULT_LIVE_EEF_JSON,
    pika_exporter_path: Path | None = enc.DEFAULT_PIKA_EXPORTER,
    stage_5_safety_path: Path | None = enc.DEFAULT_STAGE_5_SAFETY,
    out_contact_sheet: Path | None = None,
    allow_offline_synthetic: bool = False,
    raw_data: dict[str, Any] | None = None,
    visual_signoff_status_override: str | None = None,
    visual_signoff_note: str | None = None,
) -> dict[str, Any]:
    """执行 Stage 4 全部四大门禁验收（严格路径 fail-fast；离线合成仅在显式启用时触发）。"""
    up = Path(urdf_path).resolve()
    if not up.is_file():
        raise FileNotFoundError(f"AutoLife URDF not found: {up}")
    valid_ref = s23.validate_gripper_ref(reference)

    for label, path_val, is_dir in (
        ("handeye_yaml", handeye_yaml, False),
        ("raw_episode_dir", raw_episode_dir, True),
        ("lerobot_dataset_dir", lerobot_dataset_dir, True),
        ("live_joints_json", live_joints_json, False),
        ("live_eef_json", live_eef_json, False),
        ("pika_exporter_path", pika_exporter_path, False),
        ("stage_5_safety_path", stage_5_safety_path, False),
    ):
        if path_val is not None:
            p = Path(path_val).resolve()
            if (is_dir and not p.is_dir()) or (not is_dir and not p.is_file()):
                raise FileNotFoundError(f"{label} not found: {p}")

    offline_any = any(x is None for x in (handeye_yaml, raw_episode_dir, lerobot_dataset_dir))
    if offline_any and not allow_offline_synthetic:
        raise ValueError(
            "handeye_yaml, raw_episode_dir, and lerobot_dataset_dir must be provided unless allow_offline_synthetic=True."
        )
    if (raw_episode_dir is None) != (handeye_yaml is None):
        raise ValueError("raw_episode_dir and handeye_yaml must both be set or both be None.")

    gate2 = kg.verify_autolife_head_camera_and_live_snapshot(
        urdf_path=up, reference=valid_ref,
        live_joints_json=live_joints_json, live_eef_json=live_eef_json,
        stage_5_safety_path=stage_5_safety_path,
    )

    if raw_episode_dir is not None and handeye_yaml is not None:
        raw_loaded = raw_data if raw_data is not None else kg._load_raw_episode_with_head(raw_episode_dir)
        T_hC = enc.load_ego_extrinsics_se3(handeye_yaml)
        mid = raw_loaded["n_frames"] // 2
        gate1 = kg.verify_frame_invariance_and_roundtrip(
            raw_loaded["T_W_head"][mid], T_hC,
            raw_loaded["T_W_El"][mid], raw_loaded["g_l_01"][mid],
            raw_loaded["T_W_Er"][mid], raw_loaded["g_r_01"][mid],
            urdf_path=up, reference=valid_ref,
        )
        gate3 = rg.verify_real_episode_reprojection_and_chest_mapping(
            raw_episode_dir, handeye_yaml,
            urdf_path=up, reference=valid_ref, live_joints_json=live_joints_json,
            out_contact_sheet=out_contact_sheet, raw_data=raw_loaded,
            visual_signoff_status_override=visual_signoff_status_override,
            visual_signoff_note=visual_signoff_note,
        )
    else:
        syn = kg._build_synthetic_pika_sequence(n_frames=120)
        mid = syn["n_frames"] // 2
        gate1 = kg.verify_frame_invariance_and_roundtrip(
            syn["T_W_head"][mid], syn["T_head_C"],
            syn["T_W_El"][mid], syn["g_l_01"][mid],
            syn["T_W_Er"][mid], syn["g_r_01"][mid],
            urdf_path=up, reference=valid_ref,
        )
        gate3 = rg._verify_synthetic_episode_reprojection_and_chest_mapping(syn, urdf_path=up, valid_ref=valid_ref)

    gate4 = (
        verify_lerobot_state_and_umi_ablation(
            lerobot_dataset_dir, raw_episode_dir=raw_episode_dir,
            handeye_yaml=handeye_yaml, pika_exporter_path=pika_exporter_path,
        )
        if lerobot_dataset_dir is not None
        else {"status": "SKIPPED", "reason": "offline_synthetic_opt_in"}
    )

    all_ok = (
        gate1["status"] == "PASS"
        and gate2["status"] == "PASS"
        and gate3["status"] == "PASS"
        and (gate4["status"] == "PASS" or (allow_offline_synthetic and gate4["status"] == "SKIPPED"))
    )
    return {
        "stage": "4",
        "overall_status": "PASS" if all_ok else "FAIL",
        "visual_reprojection_signoff_status": gate3.get("visual_reprojection_signoff_status"),
        "offline_synthetic_mode": bool(allow_offline_synthetic and offline_any),
        "reference": valid_ref,
        "urdf_path": str(up),
        "state_schema": list(STATE_20D_NAMES),
        "gate_1_frame_invariance_and_roundtrip": gate1,
        "gate_2_autolife_head_camera_and_live_snapshot": gate2,
        "gate_3_reprojection_and_chest_mapping": gate3,
        "gate_4_lerobot_state_and_umi_ablation": gate4,
    }


__all__ = [
    "_load_lerobot_parquet_episodes_strict",
    "verify_lerobot_state_and_umi_ablation",
    "verify_stage_4_state_alignment",
]
