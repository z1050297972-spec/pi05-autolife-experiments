"""协议 C2 无 pickle 请求数据类 ``InferRequest`` 与二进制帧编解码器。"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import cv2
import numpy as np

from inference.shared.frame_header import (
    CAMERA_NAMES,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    JPEG_QUALITY,
    MAX_HEADER_BYTES,
    MAX_JPEG_BYTES_PER_CAMERA,
    MAX_PAYLOAD_BYTES,
    MAX_REQUEST_ID_LEN,
    MAX_STATE_DIM,
    MAX_TASK_LEN,
    PROTOCOL_VERSION,
    RAW_RGB224_BYTES,
    VALID_IMAGE_ENCODINGS,
    ImageEncoding,
    ProtocolError,
    _PREFIX_SIZE,
    is_strict_int,
    is_strict_number,
    pack_envelope_prefix,
    unpack_envelope_header,
)


def validate_rgb224_image(image: np.ndarray, camera_name: str = "unknown") -> np.ndarray:
    """Verify an image is a contiguous ``(224, 224, 3) uint8`` RGB numpy array."""
    if not isinstance(image, np.ndarray):
        raise ProtocolError(f"Camera '{camera_name}' image must be a numpy ndarray")
    if image.dtype != np.uint8:
        raise ProtocolError(f"Camera '{camera_name}' image dtype must be uint8, got {image.dtype}")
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
            if not is_strict_number(item):
                raise ProtocolError(f"state[{idx}] must be numeric, got {type(item).__name__}")
        arr = np.asarray(state, dtype=np.float32)
    else:
        raise ProtocolError(f"state must be a 1D sequence or ndarray, got {type(state).__name__}")

    if arr.ndim != 1:
        raise ProtocolError(f"state must be 1D, got shape {arr.shape}")
    if arr.shape[0] < 1 or arr.shape[0] > MAX_STATE_DIM:
        raise ProtocolError(f"state length must be in [1, {MAX_STATE_DIM}], got {arr.shape[0]}")
    if not np.all(np.isfinite(arr)):
        raise ProtocolError("state contains NaN or Inf values")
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
            raise ProtocolError(f"Camera '{camera_name}' raw byte size mismatch: {len(raw)} != {RAW_RGB224_BYTES}")
        return raw
    if encoding == "jpeg_q90":
        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])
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


def _decode_image_bytes(data: bytes, encoding: ImageEncoding, camera_name: str) -> np.ndarray:
    if encoding == "raw_rgb224":
        if len(data) != RAW_RGB224_BYTES:
            raise ProtocolError(f"Camera '{camera_name}' raw payload size {len(data)} != expected {RAW_RGB224_BYTES}")
        return np.frombuffer(data, dtype=np.uint8).reshape(IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS).copy()
    if encoding == "jpeg_q90":
        if len(data) == 0:
            raise ProtocolError(f"Camera '{camera_name}' JPEG payload is empty")
        if len(data) > MAX_JPEG_BYTES_PER_CAMERA:
            raise ProtocolError(
                f"Camera '{camera_name}' JPEG payload {len(data)} exceeds limit {MAX_JPEG_BYTES_PER_CAMERA}",
                status_code=413,
            )
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ProtocolError(f"Camera '{camera_name}' JPEG data is corrupted or unreadable")
        if bgr.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS) or bgr.dtype != np.uint8:
            raise ProtocolError(
                f"Camera '{camera_name}' decoded JPEG shape {bgr.shape} / dtype {bgr.dtype} "
                f"does not match ({IMAGE_HEIGHT}, {IMAGE_WIDTH}, {IMAGE_CHANNELS}) uint8"
            )
        return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)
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
            raise ProtocolError(f"Unsupported protocol_version {self.protocol_version!r}; expected {PROTOCOL_VERSION!r}")
        if not isinstance(self.request_id, str) or not self.request_id.strip() or len(self.request_id) > MAX_REQUEST_ID_LEN:
            raise ProtocolError("request_id must be a non-empty string (<= 128 chars)")
        if not is_strict_int(self.frame_seq) or self.frame_seq < 0:
            raise ProtocolError(f"frame_seq must be a non-negative integer, got {self.frame_seq!r}")
        if not is_strict_int(self.client_ts_ns) or self.client_ts_ns <= 0:
            raise ProtocolError(f"client_ts_ns must be a positive integer, got {self.client_ts_ns!r}")
        if self.image_encoding not in VALID_IMAGE_ENCODINGS:
            raise ProtocolError(f"image_encoding must be one of {VALID_IMAGE_ENCODINGS}, got {self.image_encoding!r}")
        if not isinstance(self.task, str) or not self.task.strip() or len(self.task) > MAX_TASK_LEN:
            raise ProtocolError(f"task must be a non-empty string (<= {MAX_TASK_LEN} chars)")

        self.state = validate_state_vector(self.state)
        if not isinstance(self.images, Mapping):
            raise ProtocolError("images must be a mapping of camera_name -> ndarray")
        actual_keys, expected_keys = set(self.images.keys()), set(CAMERA_NAMES)
        if actual_keys != expected_keys:
            raise ProtocolError(
                f"images must contain exact camera keys {list(CAMERA_NAMES)} "
                f"(missing={sorted(expected_keys - actual_keys)}, extra={sorted(actual_keys - expected_keys)})"
            )
        self.images = {cam: validate_rgb224_image(self.images[cam], camera_name=cam) for cam in CAMERA_NAMES}
        validated_ts: dict[str, int] = {}
        for cam in CAMERA_NAMES:
            ts_val = self.camera_timestamps_ns.get(cam, self.client_ts_ns)
            if not is_strict_int(ts_val) or ts_val <= 0:
                raise ProtocolError(f"Invalid timestamp for camera '{cam}': {ts_val!r}")
            validated_ts[cam] = int(ts_val)
        self.camera_timestamps_ns = validated_ts


def encode_infer_request(req: InferRequest, *, jpeg_quality: int = JPEG_QUALITY) -> bytes:
    """Serialize an ``InferRequest`` into the binary wire envelope (zero pickle)."""
    req.validate()
    camera_meta: list[dict[str, Any]] = []
    blobs: list[bytes] = []
    for cam in CAMERA_NAMES:
        blob = _encode_image_bytes(req.images[cam], encoding=req.image_encoding, camera_name=cam, jpeg_quality=jpeg_quality)
        blobs.append(blob)
        camera_meta.append({
            "name": cam,
            "encoding": req.image_encoding,
            "shape": [IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS],
            "byte_length": len(blob),
            "ts_ns": int(req.camera_timestamps_ns[cam]),
        })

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
        header_bytes = json.dumps(header_obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except ValueError as exc:
        raise ProtocolError(f"Failed to serialize request header: {exc}") from exc

    if len(header_bytes) > MAX_HEADER_BYTES:
        raise ProtocolError(f"Header length {len(header_bytes)} exceeds limit {MAX_HEADER_BYTES}", status_code=413)
    total_len = _PREFIX_SIZE + len(header_bytes) + sum(len(b) for b in blobs)
    if total_len > MAX_PAYLOAD_BYTES:
        raise ProtocolError(f"Payload size {total_len} exceeds limit {MAX_PAYLOAD_BYTES}", status_code=413)
    return b"".join([pack_envelope_prefix(len(header_bytes)), header_bytes, *blobs])


def decode_infer_request(payload: bytes) -> InferRequest:
    """Parse and strictly validate a binary ``POST /infer`` wire envelope."""
    t0 = time.perf_counter()
    header, view, offset = unpack_envelope_header(payload)
    total_len = len(payload)
    image_encoding = header.get("image_encoding")
    if image_encoding not in VALID_IMAGE_ENCODINGS:
        raise ProtocolError(f"Invalid image_encoding {image_encoding!r}; expected one of {VALID_IMAGE_ENCODINGS}")
    cameras_meta = header.get("cameras")
    if not isinstance(cameras_meta, list) or len(cameras_meta) != len(CAMERA_NAMES):
        raise ProtocolError(f"cameras must be a list of exactly {len(CAMERA_NAMES)} camera descriptors")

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
        if desc.get("encoding", image_encoding) != image_encoding:
            raise ProtocolError(f"Camera '{cam_name}' encoding {desc.get('encoding')!r} != request encoding {image_encoding!r}")
        if desc.get("shape") != [IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS]:
            raise ProtocolError(
                f"Camera '{cam_name}' declared shape {desc.get('shape')!r} != [{IMAGE_HEIGHT}, {IMAGE_WIDTH}, {IMAGE_CHANNELS}]"
            )
        byte_length = desc.get("byte_length")
        if not is_strict_int(byte_length) or byte_length <= 0:
            raise ProtocolError(f"Camera '{cam_name}' byte_length must be positive int, got {byte_length!r}")
        if offset + byte_length > total_len:
            raise ProtocolError(
                f"Truncated image data for camera '{cam_name}': need {byte_length} bytes at offset {offset}, total={total_len}"
            )
        cam_ts = desc.get("ts_ns", header.get("client_ts_ns"))
        if not is_strict_int(cam_ts) or cam_ts <= 0:
            raise ProtocolError(f"Camera '{cam_name}' invalid ts_ns: {cam_ts!r}")
        camera_timestamps_ns[cam_name] = int(cam_ts)
        raw_slice = bytes(view[offset : offset + byte_length])
        offset += byte_length
        images[cam_name] = _decode_image_bytes(raw_slice, encoding=image_encoding, camera_name=cam_name)

    if offset != total_len:
        raise ProtocolError(f"Trailing unexpected bytes in payload: consumed {offset}, total {total_len}")

    req = InferRequest(
        protocol_version=header["protocol_version"],
        request_id=header.get("request_id", ""),
        frame_seq=header.get("frame_seq"),  # type: ignore[arg-type]
        client_ts_ns=header.get("client_ts_ns"),  # type: ignore[arg-type]
        image_encoding=image_encoding,
        task=header.get("task", ""),
        state=validate_state_vector(header.get("state")),  # type: ignore[arg-type]
        images=images,
        camera_timestamps_ns=camera_timestamps_ns,
        decode_ms=(time.perf_counter() - t0) * 1000.0,
    )
    req.validate()
    return req


__all__ = [
    "InferRequest",
    "decode_infer_request",
    "encode_infer_request",
    "validate_rgb224_image",
    "validate_state_vector",
]
