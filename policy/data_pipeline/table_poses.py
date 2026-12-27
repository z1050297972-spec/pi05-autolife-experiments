"""桌面系策略状态的高精度记录，按 LeRobot 三列索引逐帧对应。"""

import hashlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from policy_contract import CANONICAL_TABLE_STATE_FORMAT, STATE_20D_NAMES, validate_table_state_metadata

TABLE_POSES = "table_poses.parquet"
_INDICES = ["index", "episode_index", "frame_index"]


def table_segment_summary(poses: np.ndarray) -> dict:
    return {
        "table_start_20d": poses[0].tolist(),
        "table_min_z_m": {"left": float(poses[:, 2].min()), "right": float(poses[:, 12].min())},
        "table_poses_sha256": hashlib.sha256(np.ascontiguousarray(poses, dtype="<f8")).hexdigest(),
    }


def _frame_indices(meta_dir: Path, poses: np.ndarray) -> pa.Table:
    from data_pipeline.umi_strip.parquet_io import read_vector_column, sorted_chunk_parquets

    data = pa.concat_tables([
        pq.read_table(p, columns=[*_INDICES, "observation.state"])
        for p in sorted_chunk_parquets(meta_dir.parent / "data")
    ])
    if not np.array_equal(read_vector_column(data, "observation.state"), poses.astype(np.float32)):
        raise ValueError(f"observation.state does not match {meta_dir / TABLE_POSES}")
    return data.select(_INDICES).replace_schema_metadata(None)


def write_table_poses(meta_dir: Path, segments: list[dict], calibration: dict) -> None:
    from data_pipeline.umi_strip.parquet_io import write_parquet_atomic

    poses = np.concatenate([seg["table_poses"] for seg in segments])
    indices = _frame_indices(meta_dir, poses)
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


def load_verified_table_report(meta_dir: Path) -> dict:
    from data_pipeline.umi_strip.parquet_io import read_json

    report = read_json(meta_dir / "pi05_export_report.json")
    if not isinstance(report, dict):
        raise ValueError("Expected a table export report object")
    check_table_poses(meta_dir, report)
    return report


def check_table_poses(meta_dir: Path, report: dict) -> bool:
    path = meta_dir / TABLE_POSES
    segments = [seg for ep in report.get("episodes", []) for seg in ep.get("exported_segments", [])]
    if "table_calibration" not in report or not path.is_file():
        raise ValueError(f"Missing table calibration or {path}")
    from data_pipeline.table_calibration import validate_table_record

    calibration = report["table_calibration"]
    validate_table_record(calibration)
    from data_pipeline.umi_strip.parquet_io import read_json

    deploy = read_json(meta_dir / "autolife_deploy_meta.json")
    if (validate_table_state_metadata(deploy) != calibration["fingerprint"]
            or report.get("expected_state_format") != CANONICAL_TABLE_STATE_FORMAT
            or report.get("state_frame") != "table"
            or report.get("autolife_deploy_meta") != deploy):
        raise ValueError(f"Table calibration or state metadata mismatch: {path}")
    table = pq.read_table(path)
    metadata = table.schema.metadata or {}
    if (metadata.get(b"unit") != b"m" or table.column_names != [*_INDICES, *STATE_20D_NAMES]
            or metadata.get(b"table_fingerprint") != calibration["fingerprint"].encode()
            or any(not np.isfinite(table[k].to_numpy()).all() for k in STATE_20D_NAMES)):
        raise ValueError(f"Invalid table trajectory or frame indices in {path}")
    states = np.column_stack([table[k].to_numpy() for k in STATE_20D_NAMES])
    if not table.select(_INDICES).equals(_frame_indices(meta_dir, states)):
        raise ValueError(f"Invalid frame indices in {path}")
    offset = 0
    for i, seg in enumerate(segments):
        length = seg["length"]
        part = table.slice(offset, length)
        if (len(part) != length or not length or seg["export_episode_index"] != i
                or not np.all(part["episode_index"].to_numpy() == i)):
            raise ValueError(f"Invalid episode {i} in {path}")
        poses = states[offset : offset + length]
        if any(seg.get(k) != v for k, v in table_segment_summary(poses).items()):
            raise ValueError(f"Episode {i} trajectory does not match report: {path}")
        offset += length
    if offset != len(table):
        raise ValueError(f"Missing episode metadata for {path}")
    return True
