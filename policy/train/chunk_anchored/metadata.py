"""20D 块锚定数据集元数据：fail-fast 加载并校验部署契约、块锚定统计量与 ``info.json``。"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any

import numpy as np

from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M
from policy_contract import REQUIRED_STAT_KEYS, validate_canonical_20d_metadata
from train.domain_adapt import AutolifeDomainAdaptConfig


@dataclass(frozen=True)
class ChunkAnchoredMetadataBundle:
    """经过 fail-fast 校验的 20D 数据集契约与块锚定统计量。"""

    dataset_root: Path
    mode: str
    expected_state_format: str
    expected_empty_cameras: int
    chunk_size: int
    state_dim: int
    action_dim: int
    fps: float
    deploy_meta_path: Path
    chunk_stats_path: Path
    deploy_meta: dict[str, Any]
    chunk_stats_numpy: dict[str, dict[str, np.ndarray]]
    stats_meta: dict[str, Any]
    gripper_max_open_m: float = DEFAULT_PIKA_MAX_OPEN_M


def effective_domain_adapt_config(
    bundle: ChunkAnchoredMetadataBundle, cfg: AutolifeDomainAdaptConfig | None
) -> AutolifeDomainAdaptConfig | None:
    if (
        cfg is not None
        and "gripper_max_open_m" in bundle.deploy_meta
        and cfg.state_gripper_max_open_m == DEFAULT_PIKA_MAX_OPEN_M
    ):
        return replace(cfg, state_gripper_max_open_m=bundle.gripper_max_open_m)
    return cfg


def load_and_validate_chunk_anchored_metadata(
    dataset_root: Path | str,
    *,
    expected_chunk_size: int | None = None,
) -> ChunkAnchoredMetadataBundle:
    """加载并严格校验 20D 数据集的 deploy_meta、chunk_anchored 统计量与 info.json。"""
    root = Path(dataset_root).resolve()
    meta_dir = root / "meta"
    info_path = meta_dir / "info.json"
    deploy_meta_path = meta_dir / "autolife_deploy_meta.json"
    chunk_stats_path = meta_dir / "pi05_chunk_anchored_stats.json"

    for path in (info_path, deploy_meta_path, chunk_stats_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required chunk-anchored metadata file missing (meta/{path.name}): {path}")
    deploy_meta = json.loads(deploy_meta_path.read_text(encoding="utf-8"))
    contract = validate_canonical_20d_metadata(
        json.loads(info_path.read_text(encoding="utf-8")),
        deploy_meta,
        json.loads(chunk_stats_path.read_text(encoding="utf-8")),
        expected_chunk_size=expected_chunk_size,
    )
    return ChunkAnchoredMetadataBundle(
        dataset_root=root,
        deploy_meta_path=deploy_meta_path,
        chunk_stats_path=chunk_stats_path,
        deploy_meta=deploy_meta,
        **contract,
    )


__all__ = [
    "ChunkAnchoredMetadataBundle",
    "REQUIRED_STAT_KEYS",
    "load_and_validate_chunk_anchored_metadata",
]
