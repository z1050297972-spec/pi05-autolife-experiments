"""协议 C2 无 pickle 响应数据类（``InferResponse``、``HealthResponse``、错误负载）与编解码器。"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from inference.shared.frame_header import (
    CAMERA_NAMES,
    PROTOCOL_VERSION,
    VALID_ACTION_SEMANTICS,
    VALID_IMAGE_ENCODINGS,
    ActionSemantics,
    ProtocolError,
    is_strict_int,
    is_strict_number,
    require_strict_bool,
    require_strict_int,
)


def make_error_payload(error: str, *, code: str = "error") -> dict[str, str]:
    """构造标准 C2 错误响应 JSON 负载。"""
    return {"error": str(error), "code": str(code)}


def validate_action_chunk(chunk: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Verify action chunk is a finite 2D float32 array of shape (K, D)."""
    if isinstance(chunk, np.ndarray):
        if chunk.dtype == np.bool_ or chunk.dtype.kind not in ("f", "i", "u"):
            raise ProtocolError(f"chunk must be numeric array, got dtype={chunk.dtype}")
        arr = np.asarray(chunk, dtype=np.float32)
    elif isinstance(chunk, Sequence) and not isinstance(chunk, (str, bytes, bytearray)):
        if len(chunk) == 0:
            raise ProtocolError("chunk must not be empty")
        rows: list[list[float]] = []
        width: int | None = None
        for r_idx, row in enumerate(chunk):
            if not isinstance(row, Sequence) or isinstance(row, (str, bytes, bytearray)):
                raise ProtocolError(f"chunk[{r_idx}] must be a numeric sequence")
            if len(row) == 0:
                raise ProtocolError(f"chunk[{r_idx}] must not be empty")
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise ProtocolError(f"chunk row {r_idx} length {len(row)} != {width}")
            parsed_row: list[float] = []
            for c_idx, val in enumerate(row):
                if not is_strict_number(val):
                    raise ProtocolError(f"chunk[{r_idx}][{c_idx}] must be numeric, got {type(val).__name__}: {val!r}")
                parsed_row.append(float(val))
            rows.append(parsed_row)
        arr = np.asarray(rows, dtype=np.float32)
    else:
        raise ProtocolError(f"chunk must be a 2D sequence or ndarray, got {type(chunk).__name__}")

    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ProtocolError(f"chunk must be 2D with positive dimensions, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ProtocolError("chunk contains NaN or Inf values")
    return np.ascontiguousarray(arr, dtype=np.float32)


@dataclass(slots=True)
class InferResponse:
    """Validated inference response returned by ``POST /infer``."""

    request_id: str
    frame_seq: int
    server_ts_ns: int
    chunk: np.ndarray  # (K, D) float32
    infer_ms: float
    decode_ms: float
    has_norm_stats: bool
    action_semantics: ActionSemantics
    model_id: str
    protocol_version: str = PROTOCOL_VERSION
    preprocess_ms: float = 0.0
    postprocess_ms: float = 0.0
    server_total_ms: float = 0.0
    device: str = ""
    dtype: str = ""
    server_generation_id: str | None = None

    def validate(self) -> None:
        if self.protocol_version != PROTOCOL_VERSION:
            raise ProtocolError(f"Unsupported response protocol_version {self.protocol_version!r}")
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ProtocolError("Response request_id must be a non-empty string")
        if not is_strict_int(self.frame_seq) or self.frame_seq < 0:
            raise ProtocolError(f"Response frame_seq must be non-negative int, got {self.frame_seq!r}")
        if not is_strict_int(self.server_ts_ns) or self.server_ts_ns <= 0:
            raise ProtocolError("Response server_ts_ns must be positive int")
        self.chunk = validate_action_chunk(self.chunk)
        for name in ("infer_ms", "decode_ms", "preprocess_ms", "postprocess_ms", "server_total_ms"):
            val = getattr(self, name)
            if not is_strict_number(val) or not math.isfinite(float(val)) or float(val) < 0.0:
                raise ProtocolError(f"Response {name} must be finite and >= 0, got {val!r}")
        if not isinstance(self.has_norm_stats, bool):
            raise ProtocolError("Response has_norm_stats must be bool")
        if self.action_semantics not in VALID_ACTION_SEMANTICS:
            raise ProtocolError(
                f"Response action_semantics must be one of {VALID_ACTION_SEMANTICS}, got {self.action_semantics!r}"
            )
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ProtocolError("Response model_id must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        out: dict[str, Any] = {
            "protocol_version": self.protocol_version,
            "request_id": self.request_id,
            "frame_seq": int(self.frame_seq),
            "server_ts_ns": int(self.server_ts_ns),
            "chunk_shape": [int(self.chunk.shape[0]), int(self.chunk.shape[1])],
            "chunk": self.chunk.tolist(),
            "infer_ms": float(self.infer_ms),
            "decode_ms": float(self.decode_ms),
            "preprocess_ms": float(self.preprocess_ms),
            "postprocess_ms": float(self.postprocess_ms),
            "server_total_ms": float(self.server_total_ms),
            "has_norm_stats": bool(self.has_norm_stats),
            "action_semantics": self.action_semantics,
            "model_id": self.model_id,
            "device": self.device,
            "dtype": self.dtype,
        }
        if self.server_generation_id is not None:
            out["server_generation_id"] = str(self.server_generation_id)
        return out


@dataclass(slots=True)
class HealthResponse:
    """Structured response for ``GET /health``."""

    status: str
    ready: bool
    busy: bool
    model_id: str
    checkpoint: str
    device: str
    dtype: str
    chunk_size: int
    action_dim: int
    expected_state_dim: int
    has_norm_stats: bool
    action_semantics: ActionSemantics
    warmup_done: bool
    requests_served: int
    server_ts_ns: int
    protocol_version: str = PROTOCOL_VERSION
    supported_encodings: tuple[str, ...] = VALID_IMAGE_ENCODINGS
    required_cameras: tuple[str, ...] = CAMERA_NAMES
    expected_state_format: str | None = None
    calibration_fingerprint: str | None = None
    state_q01: tuple[float, ...] | None = None
    state_q99: tuple[float, ...] | None = None
    num_inference_steps: int | None = None
    server_generation_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "protocol_version": self.protocol_version,
            "status": self.status,
            "ready": bool(self.ready),
            "busy": bool(self.busy),
            "model_id": self.model_id,
            "checkpoint": self.checkpoint,
            "device": self.device,
            "dtype": self.dtype,
            "chunk_size": int(self.chunk_size),
            "action_dim": int(self.action_dim),
            "expected_state_dim": int(self.expected_state_dim),
            "has_norm_stats": bool(self.has_norm_stats),
            "action_semantics": self.action_semantics,
            "supported_encodings": list(self.supported_encodings),
            "required_cameras": list(self.required_cameras),
            "warmup_done": bool(self.warmup_done),
            "requests_served": int(self.requests_served),
            "server_ts_ns": int(self.server_ts_ns),
        }
        if self.expected_state_format is not None:
            out["expected_state_format"] = str(self.expected_state_format)
        if self.calibration_fingerprint is not None:
            out["calibration_fingerprint"] = str(self.calibration_fingerprint)
        if self.state_q01 is not None:
            out["state_q01"] = [float(v) for v in self.state_q01]
        if self.state_q99 is not None:
            out["state_q99"] = [float(v) for v in self.state_q99]
        if self.num_inference_steps is not None:
            out["num_inference_steps"] = int(self.num_inference_steps)
        if self.server_generation_id is not None:
            out["server_generation_id"] = str(self.server_generation_id)
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HealthResponse:
        if not isinstance(data, Mapping):
            raise ProtocolError("Health payload must be a JSON object")
        proto = data.get("protocol_version")
        if proto != PROTOCOL_VERSION:
            raise ProtocolError(f"Health protocol_version mismatch: got {proto!r}, expected {PROTOCOL_VERSION!r}")
        semantics = data.get("action_semantics")
        if semantics not in VALID_ACTION_SEMANTICS:
            raise ProtocolError(f"Invalid health action_semantics: {semantics!r}")

        def _opt_float_tuple(key: str) -> tuple[float, ...] | None:
            raw = data.get(key)
            if raw is None:
                return None
            if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):
                raise ProtocolError(f"Health {key} must be a list of finite floats")
            vals: list[float] = []
            for idx, item in enumerate(raw):
                if not is_strict_number(item) or not math.isfinite(float(item)):
                    raise ProtocolError(f"Health {key}[{idx}] must be a finite number")
                vals.append(float(item))
            return tuple(vals)

        exp_fmt, cal_fp = data.get("expected_state_format"), data.get("calibration_fingerprint")
        raw_steps, gen_id = data.get("num_inference_steps"), data.get("server_generation_id")
        try:
            return cls(
                protocol_version=proto,
                status=str(data["status"]),
                ready=require_strict_bool(data["ready"], "health.ready"),
                busy=require_strict_bool(data["busy"], "health.busy"),
                model_id=str(data["model_id"]),
                checkpoint=str(data.get("checkpoint", "")),
                device=str(data.get("device", "")),
                dtype=str(data.get("dtype", "")),
                chunk_size=require_strict_int(data["chunk_size"], "health.chunk_size"),
                action_dim=require_strict_int(data["action_dim"], "health.action_dim"),
                expected_state_dim=require_strict_int(data["expected_state_dim"], "health.expected_state_dim"),
                has_norm_stats=require_strict_bool(data["has_norm_stats"], "health.has_norm_stats"),
                action_semantics=semantics,
                warmup_done=require_strict_bool(data.get("warmup_done", False), "health.warmup_done"),
                requests_served=require_strict_int(data.get("requests_served", 0), "health.requests_served"),
                server_ts_ns=require_strict_int(data["server_ts_ns"], "health.server_ts_ns"),
                supported_encodings=tuple(data.get("supported_encodings", VALID_IMAGE_ENCODINGS)),
                required_cameras=tuple(data.get("required_cameras", CAMERA_NAMES)),
                expected_state_format=None if exp_fmt is None else str(exp_fmt),
                calibration_fingerprint=None if cal_fp is None else str(cal_fp),
                state_q01=_opt_float_tuple("state_q01"),
                state_q99=_opt_float_tuple("state_q99"),
                num_inference_steps=None if raw_steps is None else require_strict_int(raw_steps, "health.num_inference_steps"),
                server_generation_id=None if gen_id is None else str(gen_id),
            )
        except KeyError as exc:
            raise ProtocolError(f"Health payload missing required field: {exc}") from exc


def encode_infer_response(resp: InferResponse) -> bytes:
    """Serialize ``InferResponse`` as strict UTF-8 JSON (rejecting NaN/Inf)."""
    data = resp.to_dict()
    try:
        return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except ValueError as exc:
        raise ProtocolError(f"Failed to serialize response JSON: {exc}", status_code=500) from exc


def decode_infer_response(
    payload: bytes | str | Mapping[str, Any],
    *,
    expected_request_id: str | None = None,
    expected_frame_seq: int | None = None,
) -> InferResponse:
    """Parse and validate a ``POST /infer`` JSON response."""

    def _reject_nonfinite(token: str) -> Any:
        raise ProtocolError(f"Response JSON contains non-finite value: {token}")

    if isinstance(payload, (bytes, bytearray)):
        try:
            data = json.loads(payload.decode("utf-8"), parse_constant=_reject_nonfinite)
        except ProtocolError:
            raise
        except Exception as exc:
            raise ProtocolError(f"Invalid response JSON bytes: {exc}") from exc
    elif isinstance(payload, str):
        try:
            data = json.loads(payload, parse_constant=_reject_nonfinite)
        except ProtocolError:
            raise
        except Exception as exc:
            raise ProtocolError(f"Invalid response JSON string: {exc}") from exc
    elif isinstance(payload, Mapping):
        data = dict(payload)
    else:
        raise ProtocolError(f"Unsupported response payload type: {type(payload).__name__}")

    if not isinstance(data, dict):
        raise ProtocolError("Response JSON must be an object")

    try:
        chunk_arr = validate_action_chunk(data["chunk"])
    except KeyError as exc:
        raise ProtocolError("Response JSON missing 'chunk'") from exc

    declared_shape = data.get("chunk_shape")
    if declared_shape is not None and list(chunk_arr.shape) != list(declared_shape):
        raise ProtocolError(f"Response chunk shape {list(chunk_arr.shape)} != declared chunk_shape {declared_shape}")

    try:
        def _req_num(key: str, default: float | None = None) -> float:
            val = data.get(key, default) if default is not None else data[key]
            if not is_strict_number(val):
                raise ProtocolError(f"Response {key} must be numeric, got {type(val).__name__}: {val!r}")
            return float(val)

        resp = InferResponse(
            protocol_version=data["protocol_version"],
            request_id=data["request_id"],
            frame_seq=require_strict_int(data["frame_seq"], "response.frame_seq"),
            server_ts_ns=require_strict_int(data["server_ts_ns"], "response.server_ts_ns"),
            chunk=chunk_arr,
            infer_ms=_req_num("infer_ms"),
            decode_ms=_req_num("decode_ms"),
            preprocess_ms=_req_num("preprocess_ms", 0.0),
            postprocess_ms=_req_num("postprocess_ms", 0.0),
            server_total_ms=_req_num("server_total_ms", 0.0),
            has_norm_stats=require_strict_bool(data["has_norm_stats"], "response.has_norm_stats"),
            action_semantics=data["action_semantics"],
            model_id=data["model_id"],
            device=str(data.get("device", "")),
            dtype=str(data.get("dtype", "")),
            server_generation_id=None if data.get("server_generation_id") is None else str(data.get("server_generation_id")),
        )
    except KeyError as exc:
        raise ProtocolError(f"Response JSON missing required field: {exc}") from exc

    resp.validate()
    if expected_request_id is not None and resp.request_id != expected_request_id:
        raise ProtocolError(f"Response request_id mismatch: got {resp.request_id!r}, expected {expected_request_id!r}")
    if expected_frame_seq is not None and resp.frame_seq != expected_frame_seq:
        raise ProtocolError(f"Response frame_seq mismatch: got {resp.frame_seq}, expected {expected_frame_seq}")
    return resp


__all__ = [
    "HealthResponse",
    "InferResponse",
    "decode_infer_response",
    "encode_infer_response",
    "make_error_payload",
    "validate_action_chunk",
]
