"""源 3 路 ``umi_ego`` LeRobot v3.0 数据集清单核验与分片路径扫描。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from data_pipeline.table_poses import TABLE_POSES, load_verified_table_report
from data_pipeline.umi_strip.parquet_io import (
    WRIST_CAM_KEYS,
    read_json,
    sorted_chunk_parquets,
)
from policy_contract import (
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
    validate_canonical_20d_metadata,
    validate_table_state_metadata,
)

REQUIRED_META_FILES: tuple[str, ...] = (
    "info.json",
    "stats.json",
    "tasks.parquet",
    "autolife_deploy_meta.json",
    "pi05_chunk_anchored_stats.json",
    "pi05_export_report.json",
    TABLE_POSES,
)
REQUIRED_FEATURES: tuple[str, ...] = (
    "observation.state",
    "action",
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
)


@dataclass(frozen=True)
class UmiEgoSource:
    """通过契约校验的源数据集：根目录、元数据与桌面标定 与分片 Parquet 路径清单。"""

    root: Path
    info: dict[str, Any]
    stats: dict[str, Any]
    deploy: dict[str, Any]
    chunk_stats: dict[str, Any]
    export_report: dict[str, Any]
    data_parquets: list[Path]
    episode_parquets: list[Path]

    @property
    def meta_dir(self) -> Path:
        return self.root / "meta"

    @property
    def expected_total_frames(self) -> int:
        return int(self.info.get("total_frames", -1))

    @property
    def expected_total_episodes(self) -> int:
        return int(self.info.get("total_episodes", -1))


def validate_strip_format(deploy: dict[str, Any]) -> None:
    validate_table_state_metadata(deploy)


def _validate_deploy_contract(info: dict[str, Any], deploy: dict[str, Any], src: Path) -> None:
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"Expected LeRobot v3.0 dataset, got {info.get('codebase_version')!r}")
    if deploy.get("mode") != "umi_ego":
        raise ValueError(
            f"Source dataset mode must be 'umi_ego', got {deploy.get('mode')!r} ({src})"
        )
    validate_strip_format(deploy)

    src_features = info.get("features", {})
    for key in REQUIRED_FEATURES:
        if key not in src_features:
            raise ValueError(f"Source info.json missing expected feature {key!r}")


def load_and_validate_source(src: Path) -> UmiEgoSource:
    """加载源数据集元数据并 fail-fast 校验 LeRobot v3.0 契约、分片 Parquet 与双腕视频。"""
    meta_dir = src / "meta"
    for name in REQUIRED_META_FILES:
        req = meta_dir / name
        if not req.is_file():
            raise FileNotFoundError(f"Missing required source metadata file: {req}")

    info = read_json(meta_dir / "info.json")
    stats = read_json(meta_dir / "stats.json")
    deploy = read_json(meta_dir / "autolife_deploy_meta.json")
    chunk_stats = read_json(meta_dir / "pi05_chunk_anchored_stats.json")
    _validate_deploy_contract(info, deploy, src)
    validate_canonical_20d_metadata(info, deploy, chunk_stats)

    data_parquets = sorted_chunk_parquets(src / "data")
    episode_parquets = sorted_chunk_parquets(meta_dir / "episodes")
    if not data_parquets:
        raise FileNotFoundError(f"No data parquet files found under {src / 'data'}")
    if not episode_parquets:
        raise FileNotFoundError(f"No episode metadata parquet files found under {meta_dir / 'episodes'}")

    for cam_key in WRIST_CAM_KEYS:
        cam_dir = src / "videos" / cam_key
        if not cam_dir.is_dir() or not list(cam_dir.glob("chunk-*/file-*.mp4")):
            raise FileNotFoundError(f"Missing wrist camera videos under {cam_dir}")

    return UmiEgoSource(
        root=src,
        info=info,
        stats=stats,
        deploy=deploy,
        chunk_stats=chunk_stats,
        export_report=load_verified_table_report(meta_dir),
        data_parquets=data_parquets,
        episode_parquets=episode_parquets,
    )


__all__ = [
    "REQUIRED_FEATURES",
    "REQUIRED_META_FILES",
    "validate_strip_format",
    "UmiEgoSource",
    "load_and_validate_source",
]
