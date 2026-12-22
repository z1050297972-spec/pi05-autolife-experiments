"""Structured JSONL rollout logger and optional frame dumper for pi0.5 evaluation.

Records every synchronous control cycle into ``<log_dir>/session.jsonl`` using
strict JSON (``allow_nan=False``) with immediate flushes, enabling quantitative
comparison between uncalibrated ``pi05_base`` and fine-tuned checkpoints.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import json
from pathlib import Path
import time
from typing import Any, Mapping

import cv2
import numpy as np

import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from inference.shared.protocol import CAMERA_NAMES  # type: ignore[no-redef]
else:
    from ..shared.protocol import CAMERA_NAMES


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses, enums, and numpy arrays to JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _to_jsonable(obj.to_dict())
    if is_dataclass(obj) and not isinstance(obj, type):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return str(obj)


class RolloutLogger:
    """Append-only ``session.jsonl`` telemetry logger with optional RGB frame saving."""

    def __init__(
        self,
        log_dir: str | Path,
        *,
        save_frames: bool = False,
        frame_ext: str = "jpg",
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / "session.jsonl"
        self.save_frames = bool(save_frames)
        self.frame_ext = frame_ext.lstrip(".").lower()
        if self.frame_ext not in ("jpg", "jpeg", "png"):
            raise ValueError(f"Unsupported frame_ext: {frame_ext!r}")
        self.frames_dir = self.log_dir / "frames"
        if self.save_frames:
            self.frames_dir.mkdir(parents=True, exist_ok=True)

        self._fh = self.jsonl_path.open("a", encoding="utf-8")
        self._rtts_ms: list[float] = []
        self._infers_ms: list[float] = []
        self._steps_logged = 0
        self._total_clipped = 0
        self._total_rejected = 0

    def _write_record(self, record: dict[str, Any]) -> None:
        line = json.dumps(
            _to_jsonable(record),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        self._fh.write(line + "\n")
        self._fh.flush()

    def log_session_start(self, metadata: Mapping[str, Any]) -> None:
        record = {
            "event": "session_start",
            "ts_ns": time.time_ns(),
            **dict(metadata),
        }
        self._write_record(record)

    def _save_step_frames(
        self, frame_seq: int, images: Mapping[str, np.ndarray]
    ) -> dict[str, str]:
        saved: dict[str, str] = {}
        for cam in CAMERA_NAMES:
            if cam not in images:
                continue
            fname = f"step_{frame_seq:06d}_{cam}.{self.frame_ext}"
            out_path = self.frames_dir / fname
            bgr = cv2.cvtColor(images[cam], cv2.COLOR_RGB2BGR)
            if not cv2.imwrite(str(out_path), bgr):
                raise OSError(f"cv2.imwrite failed for {out_path}")
            saved[cam] = str(Path("frames") / fname)
        return saved

    def log_step(
        self,
        *,
        frame_seq: int,
        request_id: str,
        client_ts_ns: int,
        server_ts_ns: int,
        image_encoding: str,
        payload_bytes: int,
        capture_ms: float,
        rtt_ms: float,
        infer_ms: float,
        decode_ms: float,
        preprocess_ms: float,
        postprocess_ms: float,
        server_total_ms: float,
        exec_ms: float,
        loop_total_ms: float,
        camera_timestamps_ns: Mapping[str, int],
        camera_max_age_ms: float,
        camera_skew_ms: float,
        state: np.ndarray,
        chunk: np.ndarray,
        has_norm_stats: bool,
        action_semantics: str,
        model_id: str,
        stage5_report: Any,
        images: Mapping[str, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        network_overhead_ms = max(0.0, float(rtt_ms) - float(server_total_ms))
        saved_frames: dict[str, str] | None = None
        if self.save_frames and images is not None:
            saved_frames = self._save_step_frames(frame_seq, images)

        report_dict = _to_jsonable(stage5_report)
        clipped = int(report_dict.get("clipped_steps", 0)) if isinstance(report_dict, dict) else 0
        rejected = int(report_dict.get("rejected_steps", 0)) if isinstance(report_dict, dict) else 0

        self._steps_logged += 1
        self._rtts_ms.append(float(rtt_ms))
        self._infers_ms.append(float(infer_ms))
        self._total_clipped += clipped
        self._total_rejected += rejected

        record: dict[str, Any] = {
            "event": "step",
            "frame_seq": int(frame_seq),
            "request_id": request_id,
            "client_ts_ns": int(client_ts_ns),
            "server_ts_ns": int(server_ts_ns),
            "image_encoding": image_encoding,
            "payload_bytes": int(payload_bytes),
            "timing_ms": {
                "capture_ms": round(float(capture_ms), 3),
                "rtt_ms": round(float(rtt_ms), 3),
                "infer_ms": round(float(infer_ms), 3),
                "decode_ms": round(float(decode_ms), 3),
                "preprocess_ms": round(float(preprocess_ms), 3),
                "postprocess_ms": round(float(postprocess_ms), 3),
                "server_total_ms": round(float(server_total_ms), 3),
                "network_overhead_ms": round(network_overhead_ms, 3),
                "exec_ms": round(float(exec_ms), 3),
                "loop_total_ms": round(float(loop_total_ms), 3),
            },
            "cameras": {
                "timestamps_ns": dict(camera_timestamps_ns),
                "max_age_ms": round(float(camera_max_age_ms), 3),
                "skew_ms": round(float(camera_skew_ms), 3),
            },
            "state": [round(float(v), 6) for v in state.tolist()],
            "state_stats": {
                "dim": int(state.shape[0]),
                "l2": round(float(np.linalg.norm(state)), 6),
                "min": round(float(np.min(state)), 6),
                "max": round(float(np.max(state)), 6),
            },
            "chunk_stats": {
                "shape": [int(chunk.shape[0]), int(chunk.shape[1])],
                "min": round(float(np.min(chunk)), 6),
                "max": round(float(np.max(chunk)), 6),
                "mean": round(float(np.mean(chunk)), 6),
                "std": round(float(np.std(chunk)), 6),
                "step0_l2": round(float(np.linalg.norm(chunk[0])), 6),
            },
            "has_norm_stats": bool(has_norm_stats),
            "action_semantics": action_semantics,
            "model_id": model_id,
            "stage5_report": report_dict,
        }
        if saved_frames is not None:
            record["saved_frames"] = saved_frames
        self._write_record(record)
        return record

    def log_estop(
        self,
        *,
        reason: str,
        frame_seq: int,
        error_type: str | None = None,
        detail: str | None = None,
    ) -> None:
        self._write_record(
            {
                "event": "estop",
                "ts_ns": time.time_ns(),
                "frame_seq": int(frame_seq),
                "reason": reason,
                "error_type": error_type,
                "detail": detail,
            }
        )

    def log_session_end(self, *, estopped: bool, stop_reason: str | None = None) -> dict[str, Any]:
        summary: dict[str, Any] = {
            "event": "session_end",
            "ts_ns": time.time_ns(),
            "steps_completed": self._steps_logged,
            "estopped": bool(estopped),
            "stop_reason": stop_reason,
            "total_clipped_steps": self._total_clipped,
            "total_rejected_steps": self._total_rejected,
            "rtt_ms_mean": round(float(np.mean(self._rtts_ms)), 3) if self._rtts_ms else None,
            "rtt_ms_p95": round(float(np.percentile(self._rtts_ms, 95)), 3)
            if self._rtts_ms
            else None,
            "infer_ms_mean": round(float(np.mean(self._infers_ms)), 3) if self._infers_ms else None,
            "infer_ms_p95": round(float(np.percentile(self._infers_ms, 95)), 3)
            if self._infers_ms
            else None,
        }
        self._write_record(summary)
        return summary

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.flush()
            self._fh.close()
