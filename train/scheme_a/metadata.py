"""方案 A 数据集元数据：fail-fast 加载并校验部署契约、块锚定统计量与 ``info.json``。"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from relative_pose.contract_20d import (
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_EMPTY_CAMERAS_BY_MODE,
    EXPECTED_PARQUET_ACTION_STORAGE,
    EXPECTED_ROTATION_6D_ORDER,
    EXPECTED_STATE_FORMAT_BY_MODE,
)
from train.domain_adapt import (
    AutolifeDomainAdaptConfig,
    expand_state_stats_for_domain_adapt,
)

REQUIRED_STAT_KEYS: tuple[str, ...] = (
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


@dataclass(frozen=True)
class SchemeAMetadataBundle:
    """经过 fail-fast 校验的方案 A 数据集契约与块锚定统计量。"""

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


def _convert_stats_feature_to_numpy(
    raw_feature_stats: Mapping[str, Any],
    *,
    feature_name: str,
    expected_dim: int,
) -> dict[str, np.ndarray]:
    """把单个特征的 JSON 统计量转为 numpy，并校验字段齐全、形状与有限性。"""
    if not isinstance(raw_feature_stats, Mapping):
        raise ValueError(f"Chunk stats for {feature_name!r} must be a mapping.")
    missing = [k for k in REQUIRED_STAT_KEYS if k not in raw_feature_stats]
    if missing:
        raise ValueError(f"Chunk stats for {feature_name!r} missing required keys: {missing}")

    out: dict[str, np.ndarray] = {}
    for key, val in raw_feature_stats.items():
        if key == "count":
            arr = np.asarray(val, dtype=np.int64).reshape(-1)
            if arr.shape != (1,) or int(arr[0]) <= 0:
                raise ValueError(f"Invalid count stat for {feature_name!r}: {val!r}")
            out[key] = arr
            continue
        arr = np.asarray(val, dtype=np.float64).reshape(-1)
        if arr.shape != (expected_dim,):
            raise ValueError(
                f"Stat {feature_name!r}.{key} expected shape ({expected_dim},), got {arr.shape}"
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Stat {feature_name!r}.{key} contains NaN/Inf.")
        out[key] = arr
    return out


def _validate_action_contract(deploy_meta: Mapping[str, Any]) -> None:
    """动作语义 / 块表示 / Parquet 存储 / rot6d 列序必须与 20D 冻结契约一致。"""
    for key, expected in (
        ("action_semantics", EXPECTED_ACTION_SEMANTICS),
        ("action_chunk_representation", EXPECTED_ACTION_CHUNK_REPRESENTATION),
        ("parquet_action_storage", EXPECTED_PARQUET_ACTION_STORAGE),
        ("rotation_6d_order", EXPECTED_ROTATION_6D_ORDER),
    ):
        if deploy_meta.get(key) != expected:
            raise ValueError(
                f"Unsupported {key}={deploy_meta.get(key)!r}; expected {expected!r}."
            )


def _validate_mode(deploy_meta: Mapping[str, Any]) -> tuple[str, str]:
    """返回 ``(mode, expected_state_format)``，二者必须匹配。"""
    mode = str(deploy_meta.get("mode", ""))
    if mode not in EXPECTED_STATE_FORMAT_BY_MODE:
        raise ValueError(
            f"Unsupported dataset mode={mode!r}; expected one of {tuple(EXPECTED_STATE_FORMAT_BY_MODE)}."
        )
    expected_state_format = EXPECTED_STATE_FORMAT_BY_MODE[mode]
    if deploy_meta.get("expected_state_format") != expected_state_format:
        raise ValueError(
            f"expected_state_format={deploy_meta.get('expected_state_format')!r} "
            f"does not match mode={mode!r} ({expected_state_format!r})."
        )
    return mode, expected_state_format


def _validate_dims(
    deploy_meta: Mapping[str, Any], expected_chunk_size: int | None
) -> tuple[int, int, int]:
    """返回 ``(state_dim, action_dim, chunk_size)``；方案 A 要求 20D 状态与 20D 动作。"""
    state_dim = int(deploy_meta.get("state_dim", -1))
    action_dim = int(deploy_meta.get("action_dim", -1))
    chunk_size = int(deploy_meta.get("chunk_size", -1))
    if state_dim != 20 or action_dim != 20:
        raise ValueError(f"Scheme A requires state_dim=20 and action_dim=20, got {state_dim}/{action_dim}.")
    if chunk_size <= 0:
        raise ValueError(f"Invalid chunk_size in autolife_deploy_meta.json: {chunk_size}")
    if expected_chunk_size is not None and chunk_size != int(expected_chunk_size):
        raise ValueError(
            f"Dataset chunk_size={chunk_size} mismatches expected_chunk_size={expected_chunk_size}."
        )
    return state_dim, action_dim, chunk_size


def _validate_chunk_stats_meta(
    raw_chunk_stats: Mapping[str, Any], *, chunk_size: int, state_dim: int, action_dim: int
) -> dict[str, Any]:
    """块锚定统计量 ``_meta`` 的 schema、chunk_size 与维度必须与部署元数据一致。"""
    stats_meta = raw_chunk_stats.get("_meta", {})
    if not isinstance(stats_meta, dict):
        raise ValueError("pi05_chunk_anchored_stats.json missing '_meta' object.")
    if stats_meta.get("schema") != EXPECTED_CHUNK_STATS_SCHEMA:
        raise ValueError(
            f"Unsupported chunk stats schema={stats_meta.get('schema')!r}; "
            f"expected {EXPECTED_CHUNK_STATS_SCHEMA!r}."
        )
    if int(stats_meta.get("chunk_size", -1)) != chunk_size:
        raise ValueError(
            f"Chunk stats chunk_size={stats_meta.get('chunk_size')} != deploy_meta chunk_size={chunk_size}."
        )
    if int(stats_meta.get("action_dim", -1)) != action_dim or int(stats_meta.get("state_dim", -1)) != state_dim:
        raise ValueError("Chunk stats state_dim/action_dim mismatch deploy_meta.")
    return stats_meta


def _validate_info_features(info: Mapping[str, Any]) -> None:
    features = info.get("features", {})
    if features.get("observation.state", {}).get("shape") != [20]:
        raise ValueError(
            f"info.json observation.state shape={features.get('observation.state', {}).get('shape')}; expected [20]."
        )
    if features.get("action", {}).get("shape") != [20]:
        raise ValueError(f"info.json action shape={features.get('action', {}).get('shape')}; expected [20].")


def load_and_validate_scheme_a_metadata(
    dataset_root: Path | str,
    *,
    expected_chunk_size: int | None = None,
    domain_adapt_cfg: AutolifeDomainAdaptConfig | None = None,
) -> SchemeAMetadataBundle:
    """加载并严格校验方案 A 数据集的 deploy_meta、chunk_anchored 统计量与 info.json。"""
    root = Path(dataset_root).resolve()
    meta_dir = root / "meta"
    info_path = meta_dir / "info.json"
    deploy_meta_path = meta_dir / "autolife_deploy_meta.json"
    chunk_stats_path = meta_dir / "pi05_chunk_anchored_stats.json"

    for label, p in (
        ("meta/info.json", info_path),
        ("meta/autolife_deploy_meta.json", deploy_meta_path),
        ("meta/pi05_chunk_anchored_stats.json", chunk_stats_path),
    ):
        if not p.is_file():
            raise FileNotFoundError(f"Required Scheme A metadata file missing ({label}): {p}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    deploy_meta = json.loads(deploy_meta_path.read_text(encoding="utf-8"))
    raw_chunk_stats = json.loads(chunk_stats_path.read_text(encoding="utf-8"))

    _validate_action_contract(deploy_meta)
    mode, expected_state_format = _validate_mode(deploy_meta)
    state_dim, action_dim, chunk_size = _validate_dims(deploy_meta, expected_chunk_size)
    stats_meta = _validate_chunk_stats_meta(
        raw_chunk_stats, chunk_size=chunk_size, state_dim=state_dim, action_dim=action_dim
    )
    _validate_info_features(info)

    chunk_stats_numpy = {
        "observation.state": _convert_stats_feature_to_numpy(
            raw_chunk_stats.get("observation.state"),
            feature_name="observation.state",
            expected_dim=state_dim,
        ),
        "action": _convert_stats_feature_to_numpy(
            raw_chunk_stats.get("action"),
            feature_name="action",
            expected_dim=action_dim,
        ),
    }
    if domain_adapt_cfg is not None:
        chunk_stats_numpy["observation.state"] = expand_state_stats_for_domain_adapt(
            chunk_stats_numpy["observation.state"],
            domain_adapt_cfg,
            mode=mode,
        )

    return SchemeAMetadataBundle(
        dataset_root=root,
        mode=mode,
        expected_state_format=expected_state_format,
        expected_empty_cameras=EXPECTED_EMPTY_CAMERAS_BY_MODE[mode],
        chunk_size=chunk_size,
        state_dim=state_dim,
        action_dim=action_dim,
        fps=float(info.get("fps", deploy_meta.get("control_hz", 30.0))),
        deploy_meta_path=deploy_meta_path,
        chunk_stats_path=chunk_stats_path,
        deploy_meta=deploy_meta,
        chunk_stats_numpy=chunk_stats_numpy,
        stats_meta=stats_meta,
    )


__all__ = [
    "REQUIRED_STAT_KEYS",
    "SchemeAMetadataBundle",
    "load_and_validate_scheme_a_metadata",
]
