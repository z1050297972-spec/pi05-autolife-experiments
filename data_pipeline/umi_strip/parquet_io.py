"""Parquet 表/列读取、原子写出、JSON/文件 IO 与页脚元数据头摄清理。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from relative_pose.contract_20d import (
    HEAD_CAM_KEY,
    LEFT_WRIST_CAM_KEY,
    RIGHT_WRIST_CAM_KEY,
)

VideoMode = Literal["copy", "hardlink"]
WRIST_CAM_KEYS: tuple[str, str] = (LEFT_WRIST_CAM_KEY, RIGHT_WRIST_CAM_KEY)
_CHUNK_FILE_RE = re.compile(r"chunk-(\d+)/file-(\d+)\.parquet$")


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


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_deepcopy(obj: Any) -> Any:
    """经 JSON 往返得到的深拷贝（同时验证可 JSON 序列化）。"""
    return json.loads(json.dumps(obj))


def write_json(path: Path, obj: Any, *, indent: int, allow_nan: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=indent, allow_nan=allow_nan) + "\n",
        encoding="utf-8",
    )


def read_parquet_table(path: Path) -> pa.Table:
    return pq.read_table(path)


def read_parquet_schema(path: Path) -> pa.Schema:
    return pq.read_schema(path)


def write_parquet_atomic(table: pa.Table, path: Path) -> None:
    """先写入同目录临时文件再 ``os.replace`` 原子替换，防止半写损坏 Parquet。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        pq.write_table(table, tmp_path)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def read_vector_column(tbl: pa.Table, name: str) -> np.ndarray:
    """将定长列表列读为 ``(N, D)`` float32 数组。"""
    return np.stack(tbl[name].to_numpy(zero_copy_only=False)).astype(np.float32, copy=False)


def read_int_column(tbl: pa.Table, name: str) -> np.ndarray:
    return tbl[name].to_numpy(zero_copy_only=False).astype(np.int64)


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
    """从 ``b"huggingface"`` 与 ``b"pandas"`` 页脚元数据中删除已丢弃列的描述。"""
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


__all__ = [
    "WRIST_CAM_KEYS",
    "VideoMode",
    "check_metadata_no_head_camera",
    "check_non_overlapping_paths",
    "copy_or_link_file",
    "json_deepcopy",
    "read_int_column",
    "read_json",
    "read_parquet_schema",
    "read_parquet_table",
    "read_vector_column",
    "sanitize_schema_metadata_drop_columns",
    "sorted_chunk_parquets",
    "write_json",
    "write_parquet_atomic",
]
