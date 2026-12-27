"""改写 ``meta/``：episodes 元数据 Parquet、``info.json``、``stats.json``、块锚定统计量、部署元数据与标定指纹。"""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pyarrow as pa

from data_pipeline.table_poses import TABLE_POSES, check_table_poses
from data_pipeline.umi_strip.chunk_stats import (
    ALL_STAT_KEYS,
    STAT_VALUE_KEYS,
    compute_chunk_anchored_stats_from_episodes,
)
from data_pipeline.umi_strip.data_pass import StrippedEpisodes
from data_pipeline.umi_strip.parquet_io import (
    WRIST_CAM_KEYS,
    check_metadata_no_head_camera,
    json_deepcopy,
    read_json,
    read_parquet_table,
    sanitize_schema_metadata_drop_columns,
    write_json,
    write_parquet_atomic,
)
from data_pipeline.umi_strip.source_discovery import UmiEgoSource
from embodiment_specs import HEAD_RAW_CHANNEL
from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M
from policy_contract import (
    CANONICAL_C_STATE_FORMAT,
    CANONICAL_INTER_HAND_STATE_FORMAT,
    EXPECTED_CAMERA_FEATURE_MAP_BY_MODE,
    EXPECTED_EMPTY_CAMERAS_BY_MODE,
    EXPECTED_GRIPPER_UNIT,
    EXPECTED_STATE_FORMAT_BY_MODE,
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
    validate_state_mode,
)
from se3_math import as_finite_float

UMI_STATE_FORMAT = EXPECTED_STATE_FORMAT_BY_MODE["umi"]
_ACTION_STATS_PARITY_TOL = 1e-4
_PROVENANCE_FILES: tuple[str, ...] = ("episode_list.txt", "source_episode_mapping.json")


def _drop_head_camera_columns(ep_tbl: pa.Table) -> tuple[pa.Table, list[str]]:
    drop_cols = [
        c
        for c in ep_tbl.column_names
        if c.startswith(f"videos/{HEAD_CAM_KEY}/") or c.startswith(f"stats/{HEAD_CAM_KEY}/")
    ]
    keep_cols = [c for c in ep_tbl.column_names if c not in drop_cols]
    return ep_tbl.select(keep_cols), drop_cols


def _check_episode_bounds(
    ep_tbl: pa.Table, ep_col_vals: list[int], episodes: StrippedEpisodes, ep_pf: Path
) -> None:
    len_col_vals = [int(x) for x in ep_tbl["length"].to_pylist()]
    from_col_vals = [int(x) for x in ep_tbl["dataset_from_index"].to_pylist()]
    to_col_vals = [int(x) for x in ep_tbl["dataset_to_index"].to_pylist()]
    for ep_i, ep_len, d_from, d_to in zip(ep_col_vals, len_col_vals, from_col_vals, to_col_vals):
        if ep_i not in episodes.index_ranges:
            raise ValueError(f"Episode {ep_i} in {ep_pf} not found in data parquet.")
        exp_from, exp_to, exp_len = episodes.index_ranges[ep_i]
        if (d_from, d_to, ep_len) != (exp_from, exp_to, exp_len):
            raise ValueError(
                f"Episode {ep_i} index bounds mismatch in {ep_pf}: "
                f"meta=({d_from},{d_to},{ep_len}) vs data=({exp_from},{exp_to},{exp_len})"
            )


def _check_referenced_wrist_videos(
    ep_tbl: pa.Table, ep_col_vals: list[int], copied_videos: set[str], ep_pf: Path
) -> None:
    for cam_key in WRIST_CAM_KEYS:
        c_col = f"videos/{cam_key}/chunk_index"
        f_col = f"videos/{cam_key}/file_index"
        if c_col not in ep_tbl.column_names or f_col not in ep_tbl.column_names:
            raise ValueError(f"Episode metadata {ep_pf} missing {c_col} or {f_col}.")
        for ep_i, c_idx, f_idx in zip(ep_col_vals, ep_tbl[c_col].to_pylist(), ep_tbl[f_col].to_pylist()):
            expected_v = f"videos/{cam_key}/chunk-{int(c_idx):03d}/file-{int(f_idx):03d}.mp4"
            if expected_v not in copied_videos:
                raise FileNotFoundError(
                    f"Episode {ep_i} in {ep_pf} references missing wrist video: {expected_v}"
                )


def _replace_state_stats_columns(
    ep_tbl: pa.Table, ep_col_vals: list[int], episodes: StrippedEpisodes
) -> pa.Table:
    for stat_k in ALL_STAT_KEYS:
        col_name = f"stats/observation.state/{stat_k}"
        if col_name not in ep_tbl.column_names:
            continue
        col_idx = ep_tbl.column_names.index(col_name)
        field = ep_tbl.schema.field(col_idx)
        vals = [episodes.state_stats[ep_i][stat_k] for ep_i in ep_col_vals]
        ep_tbl = ep_tbl.set_column(col_idx, field, pa.array(vals, type=field.type))
    return ep_tbl


def rewrite_episode_meta(
    source: UmiEgoSource,
    staging_dir: Path,
    episodes: StrippedEpisodes,
    copied_videos: set[str],
) -> set[str]:
    """改写全部 episodes 元数据 Parquet（删头摄列、校验区间与视频、重算状态统计），返回被删列名集合。"""
    dropped_cols_all: set[str] = set()
    expected_ep_pos = 0
    for ep_pf in source.episode_parquets:
        rel = ep_pf.relative_to(source.root)
        ep_tbl, drop_cols = _drop_head_camera_columns(read_parquet_table(ep_pf))
        dropped_cols_all.update(drop_cols)

        ep_col_vals = [int(x) for x in ep_tbl["episode_index"].to_pylist()]
        expected_slice = list(range(expected_ep_pos, expected_ep_pos + len(ep_col_vals)))
        if ep_col_vals != expected_slice:
            raise ValueError(
                f"Episode metadata rows in {ep_pf} are not strictly ordered "
                f"{expected_slice[0]}..{expected_slice[-1]}: got {ep_col_vals[:10]}"
            )
        expected_ep_pos += len(ep_col_vals)

        _check_episode_bounds(ep_tbl, ep_col_vals, episodes, ep_pf)
        _check_referenced_wrist_videos(ep_tbl, ep_col_vals, copied_videos, ep_pf)
        ep_tbl = _replace_state_stats_columns(ep_tbl, ep_col_vals, episodes)

        new_md = sanitize_schema_metadata_drop_columns(ep_tbl.schema.metadata, set(drop_cols))
        if new_md != ep_tbl.schema.metadata:
            ep_tbl = ep_tbl.replace_schema_metadata(new_md)
        check_metadata_no_head_camera(ep_tbl.schema.metadata, str(rel))

        write_parquet_atomic(ep_tbl, staging_dir / rel)

    if expected_ep_pos != source.expected_total_episodes:
        raise ValueError(
            f"Episode metadata covered {expected_ep_pos} episodes, "
            f"expected {source.expected_total_episodes}."
        )
    return dropped_cols_all


def write_info_json(source: UmiEgoSource, dst_meta: Path, *, n_videos: int) -> None:
    """改写 ``info.json``：删除头摄特征并更新 ``total_videos``。"""
    new_info = json_deepcopy(source.info)
    new_info["features"].pop(HEAD_CAM_KEY, None)
    if "total_videos" in new_info:
        new_info["total_videos"] = n_videos
    write_json(dst_meta / "info.json", new_info, indent=4)


def copy_tasks_and_provenance(source: UmiEgoSource, dst_meta: Path) -> None:
    shutil.copy2(source.meta_dir / "tasks.parquet", dst_meta / "tasks.parquet")
    for extra_name in _PROVENANCE_FILES:
        extra_src = source.meta_dir / extra_name
        if extra_src.is_file():
            shutil.copy2(extra_src, dst_meta / extra_name)


def _action_stats_max_diff(src_chunk_stats: dict[str, Any], new_chunk_stats: dict[str, Any]) -> float:
    max_diff = 0.0
    for stat_k in STAT_VALUE_KEYS:
        src_v = np.asarray(src_chunk_stats["action"][stat_k], dtype=np.float64)
        new_v = np.asarray(new_chunk_stats["action"][stat_k], dtype=np.float64)
        max_diff = max(max_diff, float(np.max(np.abs(src_v - new_v))))
    return max_diff


def _parse_positive_max_open_m(deploy: dict[str, Any]) -> float:
    raw = deploy.get("gripper_max_open_m", DEFAULT_PIKA_MAX_OPEN_M)
    val = as_finite_float(raw, "gripper_max_open_m")
    if val <= 0.0:
        raise ValueError(f"Invalid gripper_max_open_m in source deploy_meta: {raw!r}")
    return val


def write_stats_files(
    source: UmiEgoSource, dst_meta: Path, episodes: StrippedEpisodes, *, chunk_size: int
) -> tuple[dict[str, Any], float]:
    """重算块锚定统计量，写出 ``stats.json`` 与 ``pi05_chunk_anchored_stats.json`` 并校验动作统计漂移。"""
    max_open_m = _parse_positive_max_open_m(source.deploy)
    new_chunk_stats = compute_chunk_anchored_stats_from_episodes(
        episodes.episodes_data, chunk_size=chunk_size, max_open_m=max_open_m
    )
    new_stats = json_deepcopy(source.stats)
    new_stats.pop(HEAD_CAM_KEY, None)
    new_stats["observation.state"] = json_deepcopy(new_chunk_stats["observation.state"])
    write_json(dst_meta / "stats.json", new_stats, indent=4, allow_nan=False)

    action_stats_max_diff = _action_stats_max_diff(source.chunk_stats, new_chunk_stats)
    if action_stats_max_diff > _ACTION_STATS_PARITY_TOL:
        raise AssertionError(
            f"Recomputed chunk-anchored action stats drifted from source by {action_stats_max_diff:.3e}"
        )
    write_json(dst_meta / "pi05_chunk_anchored_stats.json", new_chunk_stats, indent=2, allow_nan=False)
    return new_chunk_stats, action_stats_max_diff


def compute_calibration_fingerprint(
    *,
    mode: str,
    handeye_yaml: Path | None = None,
    pika_left_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    pika_right_offset_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M,
    state_format: str | None = CANONICAL_INTER_HAND_STATE_FORMAT,
    virtual_camera_mode: str = "none",
    virtual_head_fx_star: float | None = None,
) -> str:
    """统一 24 位 SHA-256 标定指纹计算（``pi05_export`` 与 ``umi_strip`` 共用唯一实现）。"""
    validate_state_mode(mode)
    h = hashlib.sha256()
    h.update(f"mode={mode};gripper_unit={EXPECTED_GRIPPER_UNIT};max_open_m={max_open_m:.6f};".encode())
    if state_format is not None and not (
        (mode == "umi_ego" and state_format == CANONICAL_C_STATE_FORMAT)
        or (mode == "umi" and state_format == CANONICAL_INTER_HAND_STATE_FORMAT)
    ):
        h.update(f"state_format={state_format};".encode())
    if virtual_camera_mode and virtual_camera_mode != "none":
        fx_tag = "" if virtual_head_fx_star is None else f":{virtual_head_fx_star:.2f}"
        h.update(f"vc={virtual_camera_mode}{fx_tag};".encode())
    h.update(f"left={pika_left_offset_m[0]:.6f},{pika_left_offset_m[1]:.6f},{pika_left_offset_m[2]:.6f};".encode())
    h.update(f"right={pika_right_offset_m[0]:.6f},{pika_right_offset_m[1]:.6f},{pika_right_offset_m[2]:.6f};".encode())
    if handeye_yaml is not None and Path(handeye_yaml).is_file():
        h.update(Path(handeye_yaml).read_bytes())
    return h.hexdigest()[:24]


def compute_umi_calibration_fingerprint(
    *,
    pika_left_offset_m: tuple[float, float, float],
    pika_right_offset_m: tuple[float, float, float],
    max_open_m: float,
    virtual_camera_mode: str = "none",
) -> str:
    """纯 ``umi`` 标定指纹，直接复用 ``compute_calibration_fingerprint``。"""
    return compute_calibration_fingerprint(
        mode="umi",
        pika_left_offset_m=pika_left_offset_m,
        pika_right_offset_m=pika_right_offset_m,
        max_open_m=max_open_m,
        virtual_camera_mode=virtual_camera_mode,
        virtual_head_fx_star=None,
    )


def umi_camera_feature_map(src_deploy: dict[str, Any]) -> dict[str, str]:
    cam_map = {
        k: v
        for k, v in src_deploy.get("camera_feature_map", {}).items()
        if v != HEAD_CAM_KEY and k != HEAD_RAW_CHANNEL
    }
    if set(cam_map.values()) != {LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY}:
        cam_map = dict(EXPECTED_CAMERA_FEATURE_MAP_BY_MODE["umi"])
    return cam_map


def build_umi_deploy_meta(src_deploy: dict[str, Any]) -> dict[str, Any]:
    """由源 ``umi_ego`` 部署元数据生成纯 ``umi`` 版本（不修改入参）。"""
    left_off = tuple(float(v) for v in src_deploy.get("pika_left_offset_m", [0.0, 0.0, 0.0]))
    right_off = tuple(float(v) for v in src_deploy.get("pika_right_offset_m", [0.0, 0.0, 0.0]))
    max_open_m = _parse_positive_max_open_m(src_deploy)
    cam_map = umi_camera_feature_map(src_deploy)
    vc_mode = (
        str(src_deploy.get("virtual_camera_mode") or "none")
        if src_deploy.get("virtual_camera_enabled")
        else "none"
    )
    fingerprint = compute_umi_calibration_fingerprint(
        pika_left_offset_m=left_off,  # type: ignore[arg-type]
        pika_right_offset_m=right_off,  # type: ignore[arg-type]
        max_open_m=max_open_m,
        virtual_camera_mode=vc_mode,
    )
    new_deploy = json_deepcopy(src_deploy)
    new_deploy["mode"] = "umi"
    new_deploy["expected_state_format"] = UMI_STATE_FORMAT
    new_deploy["gripper_unit"] = EXPECTED_GRIPPER_UNIT
    if "head_pose_used" in new_deploy:
        new_deploy["head_pose_used"] = False
    if "empty_cameras" in new_deploy:
        new_deploy["empty_cameras"] = EXPECTED_EMPTY_CAMERAS_BY_MODE["umi"]
    new_deploy["handeye_yaml"] = None
    new_deploy["camera_feature_map"] = cam_map
    new_deploy["calibration_fingerprint"] = fingerprint
    if isinstance(new_deploy.get("virtual_camera_summary"), dict):
        new_deploy["virtual_camera_summary"]["head_fx_star"] = None
        new_deploy["virtual_camera_summary"]["head_gravity_roll_leveled"] = False
    return new_deploy


def write_deploy_meta(source: UmiEgoSource, dst_meta: Path) -> dict[str, Any]:
    new_deploy = build_umi_deploy_meta(source.deploy)
    write_json(dst_meta / "autolife_deploy_meta.json", new_deploy, indent=2, allow_nan=False)
    return new_deploy


def write_export_report(
    source: UmiEgoSource,
    dst: Path,
    dst_meta: Path,
    *,
    new_deploy: dict[str, Any],
    chunk_stats_meta: dict[str, Any],
) -> None:
    """基于源 ``pi05_export_report.json``（若存在）更新生成纯 UMI 导出报告。"""
    src_report_path = source.meta_dir / "pi05_export_report.json"
    report = read_json(src_report_path) if src_report_path.is_file() else {"schema": "pika_pi05_canonical_e_star_20d_v1"}
    if check_table_poses(source.meta_dir, report):
        shutil.copy2(source.meta_dir / TABLE_POSES, dst_meta / TABLE_POSES)
    report["stripped_from"] = str(source.root)
    report["target_dir"] = str(dst)
    report["mode"] = "umi"
    if "expected_state_format" in report:
        report["expected_state_format"] = UMI_STATE_FORMAT
    if "head_pose_used" in report:
        report["head_pose_used"] = False
    if "empty_cameras" in report:
        report["empty_cameras"] = EXPECTED_EMPTY_CAMERAS_BY_MODE["umi"]
    report["state_frame"] = "inter_hand_relative_E_left"
    report["handeye_yaml"] = None
    report["camera_feature_map"] = new_deploy["camera_feature_map"]
    report["calibration_fingerprint"] = new_deploy["calibration_fingerprint"]
    if "virtual_camera_summary" in report and isinstance(new_deploy.get("virtual_camera_summary"), dict):
        report["virtual_camera_summary"] = json_deepcopy(new_deploy["virtual_camera_summary"])
    report["chunk_anchored_stats_meta"] = chunk_stats_meta
    report["autolife_deploy_meta"] = new_deploy
    write_json(dst_meta / "pi05_export_report.json", report, indent=2, allow_nan=False)


__all__ = [
    "UMI_STATE_FORMAT",
    "build_umi_deploy_meta",
    "compute_calibration_fingerprint",
    "compute_umi_calibration_fingerprint",
    "copy_tasks_and_provenance",
    "rewrite_episode_meta",
    "umi_camera_feature_map",
    "write_deploy_meta",
    "write_export_report",
    "write_info_json",
    "write_stats_files",
]
