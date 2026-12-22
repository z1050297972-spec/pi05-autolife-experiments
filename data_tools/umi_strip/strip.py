"""剥离主流程：校验源 → 暂存目录中逐步生成纯 ``umi`` 数据集 → 原子替换到目标目录。

方案一（精确代数消元，零视频重编码）：

1. 视频：仅复制 / 硬链接左右腕摄，丢弃 ``base_0_rgb``；
2. ``data/``：``observation.state`` 由头摄系转换为双爪相对系，其余列逐位保留，并校验全量几何不变量；
3. ``meta/``：删除头摄相关列与特征，重算状态统计与块锚定统计，改写部署元数据并写剥离报告。
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import shutil
import tempfile
from typing import Any

from common.contract import EXPECTED_EMPTY_CAMERAS_BY_MODE, EXPECTED_STATE_FORMAT_BY_MODE
from data_tools.umi_strip.data_pass import StrippedEpisodes, rewrite_data_parquets
from data_tools.umi_strip.geometry import verify_episode_geometric_invariants
from data_tools.umi_strip.io import (
    WRIST_CAM_KEYS,
    UmiEgoSource,
    VideoMode,
    check_non_overlapping_paths,
    copy_or_link_file,
    load_and_validate_source,
    write_json,
)
from data_tools.umi_strip.meta_pass import (
    copy_tasks_and_provenance,
    rewrite_episode_meta,
    write_deploy_meta,
    write_export_report,
    write_info_json,
    write_stats_files,
)


def strip_umi_ego_dataset_to_umi(
    src_dir: Path | str,
    dst_dir: Path | str,
    *,
    video_mode: VideoMode = "copy",
    overwrite: bool = False,
) -> dict[str, Any]:
    """将 3 路相机 ``umi_ego`` LeRobot v3.0 数据集无损转换为 2 路相机纯 ``umi`` 数据集，返回剥离报告。"""
    src = Path(src_dir).expanduser().resolve()
    dst = Path(dst_dir).expanduser().resolve()
    check_non_overlapping_paths(src, dst)
    if not src.is_dir():
        raise FileNotFoundError(f"Source dataset directory not found: {src}")
    if dst.exists() and not overwrite:
        raise FileExistsError(
            f"Destination directory already exists (pass --overwrite to replace): {dst}"
        )
    source = load_and_validate_source(src)

    # 在目标的同级临时目录中生成，完成后原子替换
    dst.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{dst.name}.staging_", dir=dst.parent))
    try:
        strip_report = _build_stripped_dataset(source, staging_dir, dst, video_mode=video_mode)
        _swap_into_place(staging_dir, dst, overwrite=overwrite)
        return strip_report
    except Exception:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def _build_stripped_dataset(
    source: UmiEgoSource, staging_dir: Path, dst: Path, *, video_mode: VideoMode
) -> dict[str, Any]:
    """在 ``staging_dir`` 中按步骤生成完整的纯 ``umi`` 数据集，返回剥离报告。"""
    episodes = rewrite_data_parquets(source, staging_dir)
    geom_metrics = verify_episode_geometric_invariants(episodes.episodes_data)
    copied_videos = _copy_wrist_videos(source.root, staging_dir, video_mode=video_mode)
    dropped_ep_cols = rewrite_episode_meta(source, staging_dir, episodes, set(copied_videos))

    dst_meta = staging_dir / "meta"
    dst_meta.mkdir(parents=True, exist_ok=True)
    write_info_json(source, dst_meta, n_videos=len(copied_videos))
    copy_tasks_and_provenance(source, dst_meta)

    chunk_size = int(source.deploy["chunk_size"])
    new_chunk_stats, action_stats_max_diff = write_stats_files(
        source, dst_meta, episodes, chunk_size=chunk_size
    )
    new_deploy = write_deploy_meta(source, dst_meta)
    write_export_report(
        source, dst, dst_meta, new_deploy=new_deploy, chunk_stats_meta=new_chunk_stats["_meta"]
    )

    strip_report = _build_strip_report(
        source,
        dst,
        episodes,
        video_mode=video_mode,
        chunk_size=chunk_size,
        copied_videos=copied_videos,
        dropped_ep_cols=dropped_ep_cols,
        umi_fingerprint=new_deploy["calibration_fingerprint"],
        action_stats_max_diff=action_stats_max_diff,
        geom_metrics=geom_metrics,
        chunk_stats_meta=new_chunk_stats["_meta"],
    )
    write_json(dst_meta / "strip_to_umi_report.json", strip_report, indent=2, allow_nan=False)
    return strip_report


def _copy_wrist_videos(src: Path, staging_dir: Path, *, video_mode: VideoMode) -> list[str]:
    """仅复制 / 硬链接两路腕摄视频（严格排除 ``base_0_rgb``），返回相对路径列表。"""
    copied: list[str] = []
    for cam_key in WRIST_CAM_KEYS:
        for vf in sorted((src / "videos" / cam_key).rglob("*.mp4")):
            rel = vf.relative_to(src)
            copy_or_link_file(vf, staging_dir / rel, video_mode=video_mode)
            copied.append(rel.as_posix())
    return copied


def _build_strip_report(
    source: UmiEgoSource,
    dst: Path,
    episodes: StrippedEpisodes,
    *,
    video_mode: VideoMode,
    chunk_size: int,
    copied_videos: list[str],
    dropped_ep_cols: set[str],
    umi_fingerprint: str,
    action_stats_max_diff: float,
    geom_metrics: dict[str, Any],
    chunk_stats_meta: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema": "strip_head_to_umi_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_dir": str(source.root),
        "target_dir": str(dst),
        "video_mode": video_mode,
        "mode": "umi",
        "expected_state_format": EXPECTED_STATE_FORMAT_BY_MODE["umi"],
        "expected_empty_cameras": EXPECTED_EMPTY_CAMERAS_BY_MODE["umi"],
        "total_episodes": source.expected_total_episodes,
        "total_frames": episodes.total_rows,
        "fps": int(source.info["fps"]),
        "chunk_size": chunk_size,
        "copied_videos": copied_videos,
        "dropped_episode_meta_columns": sorted(dropped_ep_cols),
        "source_calibration_fingerprint": source.deploy.get("calibration_fingerprint"),
        "umi_calibration_fingerprint": umi_fingerprint,
        "action_chunk_stats_parity_max_abs_diff": action_stats_max_diff,
        "geometric_invariants": geom_metrics,
        "chunk_anchored_stats_meta": chunk_stats_meta,
    }


def _swap_into_place(staging_dir: Path, dst: Path, *, overwrite: bool) -> None:
    """把暂存目录替换为 ``dst``；覆盖时先改名备份旧目录，失败则回滚（``overwrite=False`` 时绝不覆盖）。"""
    if not dst.exists():
        staging_dir.rename(dst)
        return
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
