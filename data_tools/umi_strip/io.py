"""Parquet / JSON / 文件 IO 工具与源 ``umi_ego`` 数据集契约加载校验。

- 路径与文件：分块 Parquet 数值排序、非重叠路径校验、零重编码复制/硬链接；
- Parquet 页脚元数据：清理 ``b"huggingface"`` / ``b"pandas"`` 中被删列的描述并断言无头摄残留；
- 源数据集加载：``load_and_validate_source`` fail-fast 校验 LeRobot v3.0 契约、分块 Parquet 与双腕视频。
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any, Literal

import numpy as np
import pyarrow as pa

from common.contract import (
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_PARQUET_ACTION_STORAGE,
    EXPECTED_ROTATION_6D_ORDER,
    EXPECTED_STATE_FORMAT_BY_MODE,
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
)

VideoMode = Literal["copy", "hardlink"]

WRIST_CAM_KEYS: tuple[str, str] = (LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY)

_CHUNK_FILE_RE = re.compile(r"chunk-(\d+)/file-(\d+)\.parquet$")

_REQUIRED_META_FILES: tuple[str, ...] = (
    "info.json",
    "stats.json",
    "tasks.parquet",
    "autolife_deploy_meta.json",
    "pi05_chunk_anchored_stats.json",
)
_REQUIRED_FEATURES: tuple[str, ...] = (
    "observation.state",
    "action",
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
)


# ---------------------------------------------------------------------------
# 路径与文件操作
# ---------------------------------------------------------------------------


def sorted_chunk_parquets(base_dir: Path) -> list[Path]:
    """按 (chunk, file) 数值序列出 ``base_dir/chunk-*/file-*.parquet``。"""
    files = list(base_dir.glob("chunk-*/file-*.parquet"))

    def _sort_key(p: Path) -> tuple[int, int, str]:
        m = _CHUNK_FILE_RE.search(p.as_posix())
        if m:
            return (int(m.group(1)), int(m.group(2)), p.as_posix())
        return (10**9, 10**9, p.as_posix())

    return sorted(files, key=_sort_key)


def check_non_overlapping_paths(src: Path, dst: Path) -> None:
    """源与目标目录必须互不相同且互不嵌套。"""
    if src == dst:
        raise ValueError(f"Destination must differ from source: {dst}")
    if dst.is_relative_to(src):
        raise ValueError(f"Destination {dst} must not be inside source {src}")
    if src.is_relative_to(dst):
        raise ValueError(f"Source {src} must not be inside destination {dst}")


def copy_or_link_file(src_file: Path, dst_file: Path, video_mode: VideoMode) -> None:
    """按 ``video_mode`` 复制或硬链接单个文件（零重编码）。"""
    dst_file.parent.mkdir(parents=True, exist_ok=True)
    if video_mode == "hardlink":
        os.link(src_file, dst_file)
    elif video_mode == "copy":
        shutil.copy2(src_file, dst_file)
    else:
        raise ValueError(f"Unsupported video_mode={video_mode!r}; expected 'copy' or 'hardlink'.")


# ---------------------------------------------------------------------------
# JSON 与 Arrow 列读取
# ---------------------------------------------------------------------------


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_deepcopy(obj: Any) -> Any:
    """经 JSON 往返得到的深拷贝（同时确保对象可 JSON 序列化）。"""
    return json.loads(json.dumps(obj))


def write_json(path: Path, obj: Any, *, indent: int, allow_nan: bool = True) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=indent, allow_nan=allow_nan) + "\n",
        encoding="utf-8",
    )


def read_vector_column(tbl: pa.Table, name: str) -> np.ndarray:
    """把定长列表列读为 ``(N, D)`` float32 数组。"""
    return np.stack(tbl[name].to_numpy(zero_copy_only=False)).astype(np.float32, copy=False)


def read_int_column(tbl: pa.Table, name: str) -> np.ndarray:
    return tbl[name].to_numpy(zero_copy_only=False).astype(np.int64)


# ---------------------------------------------------------------------------
# Parquet 页脚元数据清理与头摄残留守卫
# ---------------------------------------------------------------------------


def _names_dropped_column(entry: Any, dropped_cols: set[str]) -> bool:
    return isinstance(entry, dict) and (
        entry.get("name") in dropped_cols or entry.get("field_name") in dropped_cols
    )


def _prune_huggingface_features(raw: bytes, dropped_cols: set[str]) -> bytes:
    hf = json.loads(raw.decode("utf-8"))
    feats = hf.get("info", {}).get("features")
    if not isinstance(feats, dict):
        return raw
    for col in dropped_cols:
        feats.pop(col, None)
    return json.dumps(hf).encode("utf-8")


def _prune_pandas_columns(raw: bytes, dropped_cols: set[str]) -> bytes:
    pd_meta = json.loads(raw.decode("utf-8"))
    if not isinstance(pd_meta, dict):
        return raw
    cols = pd_meta.get("columns")
    if isinstance(cols, list):
        pd_meta["columns"] = [c for c in cols if not _names_dropped_column(c, dropped_cols)]
    idx_cols = pd_meta.get("index_columns")
    if isinstance(idx_cols, list):
        pd_meta["index_columns"] = [
            ic
            for ic in idx_cols
            if not (
                (isinstance(ic, str) and ic in dropped_cols)
                or _names_dropped_column(ic, dropped_cols)
            )
        ]
    return json.dumps(pd_meta).encode("utf-8")


def sanitize_schema_metadata_drop_columns(
    metadata: dict[bytes, bytes] | None, dropped_cols: set[str]
) -> dict[bytes, bytes] | None:
    """从 HuggingFace 与 pandas 两类 Parquet 页脚元数据中删除已丢弃列的描述（解析失败则原样保留）。"""
    if not metadata or not dropped_cols:
        return metadata
    new_md = dict(metadata)
    for key, prune in ((b"huggingface", _prune_huggingface_features), (b"pandas", _prune_pandas_columns)):
        if key not in new_md:
            continue
        try:
            new_md[key] = prune(new_md[key], dropped_cols)
        except (ValueError, UnicodeDecodeError):
            pass
    return new_md


def check_metadata_no_head_camera(metadata: dict[bytes, bytes] | None, context: str) -> None:
    """断言 Parquet 页脚元数据中不再残留任何 ``base_0_rgb`` 引用。"""
    if not metadata:
        return
    needles = (b"base_0_rgb", HEAD_CAM_KEY.encode("utf-8"))
    for k, v in metadata.items():
        if any(n in k or n in v for n in needles):
            raise AssertionError(
                f"Residual 'base_0_rgb' found in Parquet schema metadata key {k!r} of {context}"
            )


# ---------------------------------------------------------------------------
# 源 umi_ego 数据集加载与契约校验
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UmiEgoSource:
    """通过校验的源数据集：根目录、四份元数据 JSON 与分块 Parquet 列表。"""

    root: Path
    info: dict[str, Any]
    stats: dict[str, Any]
    deploy: dict[str, Any]
    chunk_stats: dict[str, Any]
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


def _validate_deploy_contract(info: dict[str, Any], deploy: dict[str, Any], src: Path) -> None:
    if info.get("codebase_version") != "v3.0":
        raise ValueError(f"Expected LeRobot v3.0 dataset, got {info.get('codebase_version')!r}")
    if deploy.get("mode") != "umi_ego":
        raise ValueError(
            f"Source dataset mode must be 'umi_ego', got {deploy.get('mode')!r} ({src})"
        )
    expected_ego_fmt = EXPECTED_STATE_FORMAT_BY_MODE["umi_ego"]
    if deploy.get("expected_state_format") != expected_ego_fmt:
        raise ValueError(
            f"Source expected_state_format must be {expected_ego_fmt!r}, "
            f"got {deploy.get('expected_state_format')!r}"
        )
    for key, expected in (
        ("action_semantics", EXPECTED_ACTION_SEMANTICS),
        ("action_chunk_representation", EXPECTED_ACTION_CHUNK_REPRESENTATION),
        ("parquet_action_storage", EXPECTED_PARQUET_ACTION_STORAGE),
        ("rotation_6d_order", EXPECTED_ROTATION_6D_ORDER),
    ):
        if deploy.get(key) != expected:
            raise ValueError(f"Unsupported {key}: {deploy.get(key)!r}")
    if int(deploy.get("state_dim", -1)) != 20 or int(deploy.get("action_dim", -1)) != 20:
        raise ValueError("Source dataset must have 20D state and 20D action.")

    src_features = info.get("features", {})
    for key in _REQUIRED_FEATURES:
        if key not in src_features:
            raise ValueError(f"Source info.json missing expected feature {key!r}")


def load_and_validate_source(src: Path) -> UmiEgoSource:
    """加载源数据集元数据并 fail-fast 校验契约、分块 Parquet 与腕摄视频是否齐全。"""
    meta_dir = src / "meta"
    for name in _REQUIRED_META_FILES:
        req = meta_dir / name
        if not req.is_file():
            raise FileNotFoundError(f"Missing required source metadata file: {req}")

    info = read_json(meta_dir / "info.json")
    stats = read_json(meta_dir / "stats.json")
    deploy = read_json(meta_dir / "autolife_deploy_meta.json")
    chunk_stats = read_json(meta_dir / "pi05_chunk_anchored_stats.json")
    _validate_deploy_contract(info, deploy, src)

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
        data_parquets=data_parquets,
        episode_parquets=episode_parquets,
    )
