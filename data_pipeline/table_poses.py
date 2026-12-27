"""与 LeRobot 数据按三列索引一一对应的桌面系双手轨迹，独立于策略输入。"""

import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data_pipeline.umi_strip.parquet_io import sorted_chunk_parquets, write_parquet_atomic
from policy_contract import STATE_20D_NAMES

TABLE_POSES = "table_poses.parquet"
_INDICES = ["index", "episode_index", "frame_index"]


def table_segment_summary(poses: np.ndarray) -> dict:
    return {
        "table_start_20d": poses[0].tolist(),
        "table_min_z_m": {"left": float(poses[:, 2].min()), "right": float(poses[:, 12].min())},
        "table_poses_sha256": hashlib.sha256(np.ascontiguousarray(poses, dtype="<f8")).hexdigest(),
    }


def _frame_indices(meta_dir: Path) -> pa.Table:
    return pa.concat_tables([
        pq.read_table(p, columns=_INDICES) for p in sorted_chunk_parquets(meta_dir.parent / "data")
    ]).replace_schema_metadata(None)


def write_table_poses(meta_dir: Path, segments: list[dict], calibration: dict) -> None:
    indices = _frame_indices(meta_dir)
    poses = np.concatenate([seg["table_poses"] for seg in segments])
    lengths = [seg["length"] for seg in segments]
    if (not np.array_equal(indices["index"], np.arange(len(poses)))
            or not np.array_equal(indices["episode_index"], np.repeat(np.arange(len(segments)), lengths))
            or not np.array_equal(indices["frame_index"], np.concatenate([np.arange(n) for n in lengths]))):
        raise ValueError("LeRobot frame indices do not match the aligned table poses")
    table = pa.table({
        **{name: indices[name] for name in _INDICES},
        **dict(zip(STATE_20D_NAMES, poses.T, strict=True)),
    }).replace_schema_metadata({b"table_fingerprint": calibration["fingerprint"].encode(), b"unit": b"m"})
    write_parquet_atomic(table, meta_dir / TABLE_POSES)


def check_table_poses(meta_dir: Path, report: dict) -> bool:
    path = meta_dir / TABLE_POSES
    segments = [seg for ep in report.get("episodes", []) for seg in ep.get("exported_segments", [])]
    if "table_calibration" not in report and not path.exists() and not any("table_poses_sha256" in s for s in segments):
        return False
    if "table_calibration" not in report or not path.is_file():
        raise ValueError(f"Missing table calibration or {path}")
    from data_pipeline.table_calibration import validate_table_record

    calibration = report["table_calibration"]
    validate_table_record(calibration)
    table = pq.read_table(path)
    metadata = table.schema.metadata or {}
    if (metadata.get(b"unit") != b"m" or table.column_names != [*_INDICES, *STATE_20D_NAMES]
            or metadata.get(b"table_fingerprint") != calibration["fingerprint"].encode()
            or not table.select(_INDICES).equals(_frame_indices(meta_dir))
            or any(not np.isfinite(table[k].to_numpy()).all() for k in STATE_20D_NAMES)):
        raise ValueError(f"Invalid table trajectory or frame indices in {path}")
    offset = 0
    for i, seg in enumerate(segments):
        length = seg["length"]
        part = table.slice(offset, length)
        if (len(part) != length or not length or seg["export_episode_index"] != i
                or not np.all(part["episode_index"].to_numpy() == i)):
            raise ValueError(f"Invalid episode {i} in {path}")
        poses = np.column_stack([part[k].to_numpy() for k in STATE_20D_NAMES])
        if any(seg.get(k) != v for k, v in table_segment_summary(poses).items()):
            raise ValueError(f"Episode {i} trajectory does not match report: {path}")
        offset += length
    if offset != len(table):
        raise ValueError(f"Missing episode metadata for {path}")
    return True
