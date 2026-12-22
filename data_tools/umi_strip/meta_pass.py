"""改写 ``meta/``：episodes 元数据 Parquet、``info.json``、``stats.json``、块锚定统计量、部署元数据与导出报告。"""

from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from common.contract import (
    EXPECTED_CAMERA_FEATURE_MAP_BY_MODE,
    EXPECTED_STATE_FORMAT_BY_MODE,
    HEAD_CAM_KEY,
    HEAD_RAW_CHANNEL,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
)
from data_tools.umi_strip.data_pass import StrippedEpisodes
from data_tools.umi_strip.io import (
    WRIST_CAM_KEYS,
    UmiEgoSource,
    check_metadata_no_head_camera,
    json_deepcopy,
    read_json,
    sanitize_schema_metadata_drop_columns,
    write_json,
)
from data_tools.umi_strip.stats import (
    ALL_STAT_KEYS,
    STAT_VALUE_KEYS,
    compute_chunk_anchored_stats_from_episodes,
)

UMI_STATE_FORMAT = EXPECTED_STATE_FORMAT_BY_MODE["umi"]

# 重算的块锚定 action 统计量相对源文件允许的最大漂移（剥离不应改变 action）
_ACTION_STATS_PARITY_TOL = 1e-4

_PROVENANCE_FILES: tuple[str, ...] = ("episode_list.txt", "source_episode_mapping.json")


# ---------------------------------------------------------------------------
# meta/episodes/chunk-*/file-*.parquet
# ---------------------------------------------------------------------------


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
    """每行 ``(dataset_from_index, dataset_to_index, length)`` 必须与数据 Parquet 实际区间一致。"""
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
    """episodes 元数据引用的每个腕摄 (chunk_index, file_index) 视频都必须已复制。"""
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
    """用纯 UMI 状态的精确统计量替换 ``stats/observation.state/*`` 列。"""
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
    """改写全部 episodes 元数据 Parquet（删头摄列、校验区间与视频、重算状态统计），返回被删除的列名。"""
    dropped_cols_all: set[str] = set()
    expected_ep_pos = 0
    for ep_pf in source.episode_parquets:
        rel = ep_pf.relative_to(source.root)
        ep_tbl, drop_cols = _drop_head_camera_columns(pq.read_table(ep_pf))
        dropped_cols_all.update(drop_cols)

        # LeRobot 按位置索引 episode：元数据行必须严格为 0..E-1 顺序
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

        out_ep_pf = staging_dir / rel
        out_ep_pf.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(ep_tbl, out_ep_pf)

    if expected_ep_pos != source.expected_total_episodes:
        raise ValueError(
            f"Episode metadata covered {expected_ep_pos} episodes, "
            f"expected {source.expected_total_episodes}."
        )
    return dropped_cols_all


# ---------------------------------------------------------------------------
# meta/*.json（info / stats / deploy_meta / export_report）与溯源文件
# ---------------------------------------------------------------------------


def write_info_json(source: UmiEgoSource, dst_meta: Path, *, n_videos: int) -> None:
    """``info.json``：删除头摄特征，并同步 ``total_videos``。"""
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


def write_stats_files(
    source: UmiEgoSource,
    dst_meta: Path,
    episodes: StrippedEpisodes,
    *,
    chunk_size: int,
) -> tuple[dict[str, Any], float]:
    """重算块锚定统计量，写 ``stats.json`` 与 ``pi05_chunk_anchored_stats.json``。

    ``stats.json`` 的 ``observation.state`` 复用块锚定统计量中的同一份结果；块锚定 ``action``
    统计量必须与源文件一致（剥离不改变 action）。返回 (新块锚定统计量, action 统计量最大漂移)。
    """
    new_chunk_stats = compute_chunk_anchored_stats_from_episodes(
        episodes.episodes_data, chunk_size=chunk_size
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


def compute_umi_calibration_fingerprint(
    *,
    pika_left_offset_m: tuple[float, float, float],
    pika_right_offset_m: tuple[float, float, float],
    max_open_m: float,
) -> str:
    """与 ``pika_to_lerobot_pi05.compute_calibration_fingerprint(mode='umi', handeye_yaml=None, ...)`` 逐位一致。"""
    h = hashlib.sha256()
    h.update(f"mode=umi;max_open_m={max_open_m:.6f};".encode())
    h.update(
        f"left={pika_left_offset_m[0]:.6f},{pika_left_offset_m[1]:.6f},{pika_left_offset_m[2]:.6f};".encode()
    )
    h.update(
        f"right={pika_right_offset_m[0]:.6f},{pika_right_offset_m[1]:.6f},{pika_right_offset_m[2]:.6f};".encode()
    )
    return h.hexdigest()[:24]


def umi_camera_feature_map(src_deploy: dict[str, Any]) -> dict[str, str]:
    """从源相机映射中剔除头摄；若剩余不是恰好两路腕摄则回退为标准腕摄映射。"""
    cam_map = {
        k: v
        for k, v in src_deploy.get("camera_feature_map", {}).items()
        if v != HEAD_CAM_KEY and k != HEAD_RAW_CHANNEL
    }
    if set(cam_map.values()) != {LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY}:
        cam_map = dict(EXPECTED_CAMERA_FEATURE_MAP_BY_MODE["umi"])
    return cam_map


def build_umi_deploy_meta(src_deploy: dict[str, Any]) -> dict[str, Any]:
    """由源 ``umi_ego`` 部署元数据生成纯 ``umi`` 版本（深拷贝，不改动入参）。"""
    left_off = tuple(float(v) for v in src_deploy.get("pika_left_offset_m", [0.0, 0.0, 0.0]))
    right_off = tuple(float(v) for v in src_deploy.get("pika_right_offset_m", [0.0, 0.0, 0.0]))
    max_open_m = float(src_deploy.get("gripper_max_open_m", 0.0967))
    cam_map = umi_camera_feature_map(src_deploy)
    fingerprint = compute_umi_calibration_fingerprint(
        pika_left_offset_m=left_off,  # type: ignore[arg-type]
        pika_right_offset_m=right_off,  # type: ignore[arg-type]
        max_open_m=max_open_m,
    )

    new_deploy = json_deepcopy(src_deploy)
    new_deploy["mode"] = "umi"
    new_deploy["expected_state_format"] = UMI_STATE_FORMAT
    new_deploy["handeye_yaml"] = None
    new_deploy["camera_feature_map"] = cam_map
    new_deploy["calibration_fingerprint"] = fingerprint
    return new_deploy


def write_deploy_meta(source: UmiEgoSource, dst_meta: Path) -> dict[str, Any]:
    """生成并写入纯 ``umi`` 版本的 ``autolife_deploy_meta.json``，返回新部署元数据字典。"""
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
    """在源 ``pi05_export_report.json``（若有）基础上更新为纯 UMI 版本。"""
    src_report_path = source.meta_dir / "pi05_export_report.json"
    if src_report_path.is_file():
        report = read_json(src_report_path)
    else:
        report = {"schema": "pika_pi05_canonical_e_star_20d_v1"}
    report["stripped_from"] = str(source.root)
    report["target_dir"] = str(dst)
    report["mode"] = "umi"
    report["state_frame"] = "inter_hand_relative_E_left"
    report["handeye_yaml"] = None
    report["camera_feature_map"] = new_deploy["camera_feature_map"]
    report["calibration_fingerprint"] = new_deploy["calibration_fingerprint"]
    report["chunk_anchored_stats_meta"] = chunk_stats_meta
    report["autolife_deploy_meta"] = new_deploy
    write_json(dst_meta / "pi05_export_report.json", report, indent=2, allow_nan=False)
