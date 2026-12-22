"""Shared HTTP + binary framing protocol for Workstation <-> AutoLife 310 pi0.5 inference.

Design invariants:
- Zero ``torch``, ``lerobot``, or ``pickle`` dependencies (safe on CPU-only AutoLife 310).
- Binary length-prefixed envelope for ``POST /infer`` carrying JSON metadata plus
  3 camera frames (lossless ``raw_rgb224`` by default, or ``jpeg_q90`` for Wi-Fi fallback).
- Strict validation of protocol version, Bearer token (constant-time), exact 3-camera set
  ``(head, left_wrist, right_wrist)`` of shape ``(224, 224, 3) uint8``, finite numeric
  ``state`` and ``chunk`` arrays (rejecting NaN/Inf), and payload size bounds.
"""

from __future__ import annotations

import hmac
import json
import math
import struct
import time
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

import cv2
import numpy as np

PROTOCOL_VERSION = "1.0"
ENVELOPE_MAGIC = b"PI05\x01\x00\x00\x00"
_HEADER_LEN_FMT = ">I"
_PREFIX_SIZE = len(ENVELOPE_MAGIC) + struct.calcsize(_HEADER_LEN_FMT)

CONTENT_TYPE_INFER = "application/vnd.autolife.pi05.infer+bin"
DEFAULT_TOKEN_ENV = "PI05_INFER_TOKEN"  # 双端 Bearer Token 默认环境变量名

CAMERA_NAMES: tuple[str, str, str] = ("head", "left_wrist", "right_wrist")
IMAGE_HEIGHT = 224
IMAGE_WIDTH = 224
IMAGE_CHANNELS = 3
RAW_RGB224_BYTES = IMAGE_HEIGHT * IMAGE_WIDTH * IMAGE_CHANNELS  # 150,528 bytes per camera

ImageEncoding = Literal["raw_rgb224", "jpeg_q90"]
VALID_IMAGE_ENCODINGS: tuple[str, str] = ("raw_rgb224", "jpeg_q90")

ActionSemantics = Literal[
    "base_uncalibrated_test",
    "delta_eef_7d",
    "canonical_e_star_20d",
]
VALID_ACTION_SEMANTICS: tuple[str, str, str] = (
    "base_uncalibrated_test",
    "delta_eef_7d",
    "canonical_e_star_20d",
)

JPEG_QUALITY = 90
MAX_HEADER_BYTES = 64 * 1024
MAX_JPEG_BYTES_PER_CAMERA = 512 * 1024
MAX_PAYLOAD_BYTES = 2 * 1024 * 1024  # 2 MiB hard cap (3x raw RGB224 + header ~= 452 KiB)
MAX_STATE_DIM = 128
MAX_TASK_LEN = 512
MAX_REQUEST_ID_LEN = 128


class ProtocolError(ValueError):
    """Raised when a wire request, response, or header violates protocol C2."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_strict_bool(value: Any) -> bool:
    return type(value) is bool


def _is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _require_strict_bool(value: Any, field_name: str) -> bool:
    if not _is_strict_bool(value):
        raise ProtocolError(f"{field_name} must be boolean, got {type(value).__name__}: {value!r}")
    return bool(value)


def _require_strict_int(value: Any, field_name: str) -> int:
    if not _is_strict_int(value):
        raise ProtocolError(f"{field_name} must be int, got {type(value).__name__}: {value!r}")
    return int(value)


def verify_bearer_token(auth_header: str | None, expected_token: str) -> bool:
    """Validate ``Authorization: Bearer <token>`` in constant time."""
    if not expected_token or not isinstance(expected_token, str):
        return False
    if not auth_header or not isinstance(auth_header, str):
        return False
    parts = auth_header.split(" ", 1)
    if len(parts) != 2:
        return False
    scheme, provided = parts[0], parts[1].strip()
    if scheme.lower() != "bearer" or not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected_token.encode("utf-8"))


def make_auth_headers(token: str) -> dict[str, str]:
    """Build standard Authorization header for client requests."""
    if not token or not isinstance(token, str) or not token.strip():
        raise ProtocolError("Bearer token must be a non-empty string", status_code=401)
    return {"Authorization": f"Bearer {token}"}


def validate_rgb224_image(image: np.ndarray, camera_name: str = "unknown") -> np.ndarray:
    """Verify an image is a contiguous ``(224, 224, 3) uint8`` RGB numpy array."""
    if not isinstance(image, np.ndarray):
        raise ProtocolError(f"Camera '{camera_name}' image must be a numpy ndarray")
    if image.dtype != np.uint8:
        raise ProtocolError(
            f"Camera '{camera_name}' image dtype must be uint8, got {image.dtype}"
        )
    if image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS):
        raise ProtocolError(
            f"Camera '{camera_name}' image shape must be "
            f"({IMAGE_HEIGHT}, {IMAGE_WIDTH}, {IMAGE_CHANNELS}), got {image.shape}"
        )
    return np.ascontiguousarray(image, dtype=np.uint8)


def validate_state_vector(state: np.ndarray | Sequence[float]) -> np.ndarray:
    """Verify state is a finite 1D float32 vector within [1, MAX_STATE_DIM]."""
    if isinstance(state, np.ndarray):
        if state.dtype == np.bool_:
            raise ProtocolError("state must be numeric, not boolean")
        arr = np.asarray(state, dtype=np.float32)
    elif isinstance(state, Sequence) and not isinstance(state, (str, bytes, bytearray)):
        if len(state) == 0:
            raise ProtocolError("state vector must not be empty")
        for idx, item in enumerate(state):
            if not _is_strict_number(item):
                raise ProtocolError(f"state[{idx}] must be numeric, got {type(item).__name__}")
        arr = np.asarray(state, dtype=np.float32)
    else:
        raise ProtocolError(f"state must be a 1D sequence or ndarray, got {type(state).__name__}")

    if arr.ndim != 1:
        raise ProtocolError(f"state must be 1D, got shape {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[0] > MAX_STATE_DIM:
        raise ProtocolError(
            f"state length must be in [1, {MAX_STATE_DIM}], got {arr.shape[0]}"
        )
    if not np.all(np.isfinite(arr)):
        raise ProtocolError("state contains NaN or Inf values")
    return np.ascontiguousarray(arr, dtype=np.float32)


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
                if not _is_strict_number(val):
                    raise ProtocolError(
                        f"chunk[{r_idx}][{c_idx}] must be numeric, got {type(val).__name__}: {val!r}"
                    )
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


def _encode_image_bytes(
    image_rgb: np.ndarray,
    encoding: ImageEncoding,
    camera_name: str,
    jpeg_quality: int = JPEG_QUALITY,
) -> bytes:
    arr = validate_rgb224_image(image_rgb, camera_name=camera_name)
    if encoding == "raw_rgb224":
        raw = arr.tobytes()
        if len(raw) != RAW_RGB224_BYTES:
            raise ProtocolError(
                f"Camera '{camera_name}' raw byte size mismatch: {len(raw)} != {RAW_RGB224_BYTES}"
            )
        return raw
    if encoding == "jpeg_q90":
        # cv2.imencode expects BGR channel order
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(
            ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
        )
        if not ok or buf is None or buf.size == 0:
            raise ProtocolError(f"Failed to JPEG-encode camera '{camera_name}'")
        payload = buf.tobytes()
        if len(payload) > MAX_JPEG_BYTES_PER_CAMERA:
            raise ProtocolError(
                f"Camera '{camera_name}' JPEG size {len(payload)} exceeds limit {MAX_JPEG_BYTES_PER_CAMERA}",
                status_code=413,
            )
        return payload
    raise ProtocolError(f"Unsupported image_encoding: {encoding!r}")


def _decode_image_bytes(
    data: bytes,
    encoding: ImageEncoding,
    camera_name: str,
) -> np.ndarray:
    if encoding == "raw_rgb224":
        if len(data) != RAW_RGB224_BYTES:
            raise ProtocolError(
                f"Camera '{camera_name}' raw payload size {len(data)} != expected {RAW_RGB224_BYTES}"
            )
        arr = np.frombuffer(data, dtype=np.uint8).reshape(
            IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS
        )
        return arr.copy()
    if encoding == "jpeg_q90":
        if len(data) == 0:
            raise ProtocolError(f"Camera '{camera_name}' JPEG payload is empty")
        if len(data) > MAX_JPEG_BYTES_PER_CAMERA:
            raise ProtocolError(
                f"Camera '{camera_name}' JPEG payload {len(data)} exceeds limit {MAX_JPEG_BYTES_PER_CAMERA}",
                status_code=413,
            )
        buf = np.frombuffer(data, dtype=np.uint8)
        bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ProtocolError(f"Camera '{camera_name}' JPEG data is corrupted or unreadable")
        if bgr.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS) or bgr.dtype != np.uint8:
            raise ProtocolError(
                f"Camera '{camera_name}' decoded JPEG shape {bgr.shape} / dtype {bgr.dtype} "
                f"does not match ({IMAGE_HEIGHT}, {IMAGE_WIDTH}, {IMAGE_CHANNELS}) uint8"
            )
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return np.ascontiguousarray(rgb, dtype=np.uint8)
    raise ProtocolError(f"Unsupported image_encoding: {encoding!r}")


@dataclass(slots=True)
class InferRequest:
    """Validated inference request passed between client and server."""

    request_id: str
    frame_seq: int
    client_ts_ns: int
    image_encoding: ImageEncoding
    task: str
    state: np.ndarray
    images: dict[str, np.ndarray]  # keys: CAMERA_NAMES, values: (224,224,3) uint8 RGB
    camera_timestamps_ns: dict[str, int] = field(default_factory=dict)
    protocol_version: str = PROTOCOL_VERSION
    decode_ms: float = 0.0

    def validate(self) -> None:
        if self.protocol_version != PROTOCOL_VERSION:
            raise ProtocolError(
                f"Unsupported protocol_version {self.protocol_version!r}; expected {PROTOCOL_VERSION!r}"
            )
        if (
            not isinstance(self.request_id, str)
            or not self.request_id.strip()
            or len(self.request_id) > MAX_REQUEST_ID_LEN
        ):
            raise ProtocolError("request_id must be a non-empty string (<= 128 chars)")
        if not _is_strict_int(self.frame_seq) or self.frame_seq < 0:
            raise ProtocolError(f"frame_seq must be a non-negative integer, got {self.frame_seq!r}")
        if not _is_strict_int(self.client_ts_ns) or self.client_ts_ns <= 0:
            raise ProtocolError(f"client_ts_ns must be a positive integer, got {self.client_ts_ns!r}")
        if self.image_encoding not in VALID_IMAGE_ENCODINGS:
            raise ProtocolError(
                f"image_encoding must be one of {VALID_IMAGE_ENCODINGS}, got {self.image_encoding!r}"
            )
        if (
            not isinstance(self.task, str)
            or not self.task.strip()
            or len(self.task) > MAX_TASK_LEN
        ):
            raise ProtocolError(f"task must be a non-empty string (<= {MAX_TASK_LEN} chars)")

        self.state = validate_state_vector(self.state)

        if not isinstance(self.images, Mapping):
            raise ProtocolError("images must be a mapping of camera_name -> ndarray")
        actual_keys = set(self.images.keys())
        expected_keys = set(CAMERA_NAMES)
        if actual_keys != expected_keys:
            missing = sorted(expected_keys - actual_keys)
            extra = sorted(actual_keys - expected_keys)
            raise ProtocolError(
                f"images must contain exact camera keys {list(CAMERA_NAMES)} "
                f"(missing={missing}, extra={extra})"
            )
        validated_images: dict[str, np.ndarray] = {}
        for cam in CAMERA_NAMES:
            validated_images[cam] = validate_rgb224_image(self.images[cam], camera_name=cam)
        self.images = validated_images

        validated_ts: dict[str, int] = {}
        for cam in CAMERA_NAMES:
            ts_val = self.camera_timestamps_ns.get(cam, self.client_ts_ns)
            if not _is_strict_int(ts_val) or ts_val <= 0:
                raise ProtocolError(f"Invalid timestamp for camera '{cam}': {ts_val!r}")
            validated_ts[cam] = int(ts_val)
        self.camera_timestamps_ns = validated_ts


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
            raise ProtocolError(
                f"Unsupported response protocol_version {self.protocol_version!r}"
            )
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ProtocolError("Response request_id must be a non-empty string")
        if not _is_strict_int(self.frame_seq) or self.frame_seq < 0:
            raise ProtocolError(f"Response frame_seq must be non-negative int, got {self.frame_seq!r}")
        if not _is_strict_int(self.server_ts_ns) or self.server_ts_ns <= 0:
            raise ProtocolError("Response server_ts_ns must be positive int")
        self.chunk = validate_action_chunk(self.chunk)
        for name in ("infer_ms", "decode_ms", "preprocess_ms", "postprocess_ms", "server_total_ms"):
            val = getattr(self, name)
            if not _is_strict_number(val) or not math.isfinite(float(val)) or float(val) < 0.0:
                raise ProtocolError(f"Response {name} must be finite and >= 0, got {val!r}")
        if not isinstance(self.has_norm_stats, bool):
            raise ProtocolError("Response has_norm_stats must be bool")
        if self.action_semantics not in VALID_ACTION_SEMANTICS:
            raise ProtocolError(
                f"Response action_semantics must be one of {VALID_ACTION_SEMANTICS}, "
                f"got {self.action_semantics!r}"
            )
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ProtocolError("Response model_id must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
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
            **(
                {"server_generation_id": str(self.server_generation_id)}
                if self.server_generation_id is not None
                else {}
            ),
        }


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
            raise ProtocolError(
                f"Health protocol_version mismatch: got {proto!r}, expected {PROTOCOL_VERSION!r}"
            )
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
                if not _is_strict_number(item) or not math.isfinite(float(item)):
                    raise ProtocolError(f"Health {key}[{idx}] must be a finite number")
                vals.append(float(item))
            return tuple(vals)

        exp_fmt = data.get("expected_state_format")
        cal_fp = data.get("calibration_fingerprint")
        raw_steps = data.get("num_inference_steps")
        gen_id = data.get("server_generation_id")
        try:
            return cls(
                protocol_version=proto,
                status=str(data["status"]),
                ready=_require_strict_bool(data["ready"], "health.ready"),
                busy=_require_strict_bool(data["busy"], "health.busy"),
                model_id=str(data["model_id"]),
                checkpoint=str(data.get("checkpoint", "")),
                device=str(data.get("device", "")),
                dtype=str(data.get("dtype", "")),
                chunk_size=_require_strict_int(data["chunk_size"], "health.chunk_size"),
                action_dim=_require_strict_int(data["action_dim"], "health.action_dim"),
                expected_state_dim=_require_strict_int(data["expected_state_dim"], "health.expected_state_dim"),
                has_norm_stats=_require_strict_bool(data["has_norm_stats"], "health.has_norm_stats"),
                action_semantics=semantics,
                warmup_done=_require_strict_bool(data.get("warmup_done", False), "health.warmup_done"),
                requests_served=_require_strict_int(data.get("requests_served", 0), "health.requests_served"),
                server_ts_ns=_require_strict_int(data["server_ts_ns"], "health.server_ts_ns"),
                supported_encodings=tuple(data.get("supported_encodings", VALID_IMAGE_ENCODINGS)),
                required_cameras=tuple(data.get("required_cameras", CAMERA_NAMES)),
                expected_state_format=None if exp_fmt is None else str(exp_fmt),
                calibration_fingerprint=None if cal_fp is None else str(cal_fp),
                state_q01=_opt_float_tuple("state_q01"),
                state_q99=_opt_float_tuple("state_q99"),
                num_inference_steps=None if raw_steps is None else _require_strict_int(raw_steps, "health.num_inference_steps"),
                server_generation_id=None if gen_id is None else str(gen_id),
            )
        except KeyError as exc:
            raise ProtocolError(f"Health payload missing required field: {exc}") from exc


def encode_infer_request(req: InferRequest, *, jpeg_quality: int = JPEG_QUALITY) -> bytes:
    """Serialize an ``InferRequest`` into the binary wire envelope (zero pickle)."""
    req.validate()

    camera_meta: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    for cam in CAMERA_NAMES:
        blob = _encode_image_bytes(
            req.images[cam],
            encoding=req.image_encoding,
            camera_name=cam,
            jpeg_quality=jpeg_quality,
        )
        blobs.append(blob)
        camera_meta.append(
            {
                "name": cam,
                "encoding": req.image_encoding,
                "shape": [IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS],
                "byte_length": len(blob),
                "ts_ns": int(req.camera_timestamps_ns[cam]),
            }
        )

    header_obj = {
        "protocol_version": req.protocol_version,
        "request_id": req.request_id,
        "frame_seq": int(req.frame_seq),
        "client_ts_ns": int(req.client_ts_ns),
        "image_encoding": req.image_encoding,
        "task": req.task,
        "state": [float(x) for x in req.state.tolist()],
        "cameras": camera_meta,
    }
    try:
        header_bytes = json.dumps(
            header_obj,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode("utf-8")
    except ValueError as exc:
        raise ProtocolError(f"Failed to serialize request header: {exc}") from exc

    if len(header_bytes) > MAX_HEADER_BYTES:
        raise ProtocolError(
            f"Header length {len(header_bytes)} exceeds limit {MAX_HEADER_BYTES}",
            status_code=413,
        )

    total_len = _PREFIX_SIZE + len(header_bytes) + sum(len(b) for b in blobs)
    if total_len > MAX_PAYLOAD_BYTES:
        raise ProtocolError(
            f"Payload size {total_len} exceeds limit {MAX_PAYLOAD_BYTES}",
            status_code=413,
        )

    prefix = ENVELOPE_MAGIC + struct.pack(_HEADER_LEN_FMT, len(header_bytes))
    return b"".join([prefix, header_bytes, *blobs])


def decode_infer_request(payload: bytes) -> InferRequest:
    """Parse and strictly validate a binary ``POST /infer`` wire envelope."""
    t0 = time.perf_counter()
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise ProtocolError("Payload must be bytes-like")
    total_len = len(payload)
    if total_len > MAX_PAYLOAD_BYTES:
        raise ProtocolError(
            f"Payload size {total_len} exceeds max limit {MAX_PAYLOAD_BYTES}",
            status_code=413,
        )
    if total_len < _PREFIX_SIZE:
        raise ProtocolError(
            f"Payload too short ({total_len} bytes < {_PREFIX_SIZE} byte prefix)"
        )

    view = memoryview(payload)
    if bytes(view[: len(ENVELOPE_MAGIC)]) != ENVELOPE_MAGIC:
        raise ProtocolError("Invalid binary envelope magic header")

    (header_len,) = struct.unpack_from(_HEADER_LEN_FMT, view, len(ENVELOPE_MAGIC))
    if header_len == 0 or header_len > MAX_HEADER_BYTES:
        raise ProtocolError(
            f"Invalid header length {header_len} (allowed 1..{MAX_HEADER_BYTES})"
        )
    header_end = _PREFIX_SIZE + header_len
    if header_end > total_len:
        raise ProtocolError(
            f"Truncated payload: declared header_len={header_len} exceeds payload size {total_len}"
        )

    def _reject_nonfinite(token: str) -> Any:
        raise ProtocolError(f"Non-finite JSON constant not allowed: {token}")

    try:
        header = json.loads(
            bytes(view[_PREFIX_SIZE:header_end]).decode("utf-8"),
            parse_constant=_reject_nonfinite,
        )
    except ProtocolError:
        raise
    except Exception as exc:
        raise ProtocolError(f"Malformed JSON header: {exc}") from exc

    if not isinstance(header, dict):
        raise ProtocolError("JSON header must be an object")

    proto = header.get("protocol_version")
    if proto != PROTOCOL_VERSION:
        raise ProtocolError(
            f"Unsupported protocol_version {proto!r}; expected {PROTOCOL_VERSION!r}"
        )

    image_encoding = header.get("image_encoding")
    if image_encoding not in VALID_IMAGE_ENCODINGS:
        raise ProtocolError(
            f"Invalid image_encoding {image_encoding!r}; expected one of {VALID_IMAGE_ENCODINGS}"
        )

    cameras_meta = header.get("cameras")
    if not isinstance(cameras_meta, list) or len(cameras_meta) != len(CAMERA_NAMES):
        raise ProtocolError(
            f"cameras must be a list of exactly {len(CAMERA_NAMES)} camera descriptors"
        )

    offset = header_end
    images: dict[str, np.ndarray] = {}
    camera_timestamps_ns: dict[str, int] = {}
    seen_names: set[str] = set()

    for idx, desc in enumerate(cameras_meta):
        if not isinstance(desc, dict):
            raise ProtocolError(f"cameras[{idx}] descriptor must be an object")
        cam_name = desc.get("name")
        if cam_name not in CAMERA_NAMES:
            raise ProtocolError(f"Unknown camera name {cam_name!r}")
        if cam_name in seen_names:
            raise ProtocolError(f"Duplicate camera name {cam_name!r}")
        seen_names.add(cam_name)

        cam_enc = desc.get("encoding", image_encoding)
        if cam_enc != image_encoding:
            raise ProtocolError(
                f"Camera '{cam_name}' encoding {cam_enc!r} != request encoding {image_encoding!r}"
            )
        cam_shape = desc.get("shape")
        if cam_shape != [IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS]:
            raise ProtocolError(
                f"Camera '{cam_name}' declared shape {cam_shape!r} != "
                f"[{IMAGE_HEIGHT}, {IMAGE_WIDTH}, {IMAGE_CHANNELS}]"
            )
        byte_length = desc.get("byte_length")
        if not _is_strict_int(byte_length) or byte_length <= 0:
            raise ProtocolError(
                f"Camera '{cam_name}' byte_length must be positive int, got {byte_length!r}"
            )
        if offset + byte_length > total_len:
            raise ProtocolError(
                f"Truncated image data for camera '{cam_name}': "
                f"need {byte_length} bytes at offset {offset}, total={total_len}"
            )

        cam_ts = desc.get("ts_ns", header.get("client_ts_ns"))
        if not _is_strict_int(cam_ts) or cam_ts <= 0:
            raise ProtocolError(f"Camera '{cam_name}' invalid ts_ns: {cam_ts!r}")
        camera_timestamps_ns[cam_name] = int(cam_ts)

        raw_slice = bytes(view[offset : offset + byte_length])
        offset += byte_length
        images[cam_name] = _decode_image_bytes(
            raw_slice, encoding=image_encoding, camera_name=cam_name
        )

    if offset != total_len:
        raise ProtocolError(
            f"Trailing unexpected bytes in payload: consumed {offset}, total {total_len}"
        )

    decode_ms = (time.perf_counter() - t0) * 1000.0

    req = InferRequest(
        protocol_version=proto,
        request_id=header.get("request_id", ""),
        frame_seq=header.get("frame_seq"),  # type: ignore[arg-type]
        client_ts_ns=header.get("client_ts_ns"),  # type: ignore[arg-type]
        image_encoding=image_encoding,
        task=header.get("task", ""),
        state=validate_state_vector(header.get("state")),  # type: ignore[arg-type]
        images=images,
        camera_timestamps_ns=camera_timestamps_ns,
        decode_ms=decode_ms,
    )
    req.validate()
    return req


def encode_infer_response(resp: InferResponse) -> bytes:
    """Serialize ``InferResponse`` as strict UTF-8 JSON (rejecting NaN/Inf)."""
    data = resp.to_dict()
    try:
        return json.dumps(
            data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        ).encode("utf-8")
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
        raise ProtocolError(
            f"Response chunk shape {list(chunk_arr.shape)} != declared chunk_shape {declared_shape}"
        )

    try:
        def _req_num(key: str, default: float | None = None) -> float:
            val = data.get(key, default) if default is not None else data[key]
            if not _is_strict_number(val):
                raise ProtocolError(f"Response {key} must be numeric, got {type(val).__name__}: {val!r}")
            return float(val)

        resp = InferResponse(
            protocol_version=data["protocol_version"],
            request_id=data["request_id"],
            frame_seq=_require_strict_int(data["frame_seq"], "response.frame_seq"),
            server_ts_ns=_require_strict_int(data["server_ts_ns"], "response.server_ts_ns"),
            chunk=chunk_arr,
            infer_ms=_req_num("infer_ms"),
            decode_ms=_req_num("decode_ms"),
            preprocess_ms=_req_num("preprocess_ms", 0.0),
            postprocess_ms=_req_num("postprocess_ms", 0.0),
            server_total_ms=_req_num("server_total_ms", 0.0),
            has_norm_stats=_require_strict_bool(data["has_norm_stats"], "response.has_norm_stats"),
            action_semantics=data["action_semantics"],
            model_id=data["model_id"],
            device=str(data.get("device", "")),
            dtype=str(data.get("dtype", "")),
            server_generation_id=(
                None if data.get("server_generation_id") is None else str(data.get("server_generation_id"))
            ),
        )
    except KeyError as exc:
        raise ProtocolError(f"Response JSON missing required field: {exc}") from exc

    resp.validate()

    if expected_request_id is not None and resp.request_id != expected_request_id:
        raise ProtocolError(
            f"Response request_id mismatch: got {resp.request_id!r}, expected {expected_request_id!r}"
        )
    if expected_frame_seq is not None and resp.frame_seq != expected_frame_seq:
        raise ProtocolError(
            f"Response frame_seq mismatch: got {resp.frame_seq}, expected {expected_frame_seq}"
        )
    return resp
