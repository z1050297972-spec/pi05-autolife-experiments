"""协议 C2 公共常量、鉴权、严格类型校验与二进制信封头读写（零 torch / lerobot / pickle）。"""

from __future__ import annotations

import hmac
import json
import struct
from typing import Any, Literal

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


def is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def is_strict_bool(value: Any) -> bool:
    return type(value) is bool


def is_strict_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def require_strict_bool(value: Any, field_name: str) -> bool:
    if not is_strict_bool(value):
        raise ProtocolError(f"{field_name} must be boolean, got {type(value).__name__}: {value!r}")
    return bool(value)


def require_strict_int(value: Any, field_name: str) -> int:
    if not is_strict_int(value):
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


def pack_envelope_prefix(header_len: int) -> bytes:
    """打包二进制信封 12 字节前缀：8 字节魔数 + 4 字节大端 JSON 头长度。"""
    if not is_strict_int(header_len) or header_len <= 0 or header_len > MAX_HEADER_BYTES:
        raise ProtocolError(
            f"Header length {header_len} exceeds limit {MAX_HEADER_BYTES}",
            status_code=413 if is_strict_int(header_len) and header_len > MAX_HEADER_BYTES else 400,
        )
    return ENVELOPE_MAGIC + struct.pack(_HEADER_LEN_FMT, header_len)


def unpack_envelope_header(payload: bytes) -> tuple[dict[str, Any], memoryview, int]:
    """校验 C2 二进制帧魔数、大小与 JSON 头，返回 ``(header_dict, payload_view, header_end_offset)``。"""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise ProtocolError("Payload must be bytes-like")
    total_len = len(payload)
    if total_len > MAX_PAYLOAD_BYTES:
        raise ProtocolError(
            f"Payload size {total_len} exceeds max limit {MAX_PAYLOAD_BYTES}",
            status_code=413,
        )
    if total_len < _PREFIX_SIZE:
        raise ProtocolError(f"Payload too short ({total_len} bytes < {_PREFIX_SIZE} byte prefix)")

    view = memoryview(payload)
    if bytes(view[: len(ENVELOPE_MAGIC)]) != ENVELOPE_MAGIC:
        raise ProtocolError("Invalid binary envelope magic header")

    (header_len,) = struct.unpack_from(_HEADER_LEN_FMT, view, len(ENVELOPE_MAGIC))
    if header_len == 0 or header_len > MAX_HEADER_BYTES:
        raise ProtocolError(f"Invalid header length {header_len} (allowed 1..{MAX_HEADER_BYTES})")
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
    return header, view, header_end


__all__ = [
    "ActionSemantics", "CAMERA_NAMES", "CONTENT_TYPE_INFER", "DEFAULT_TOKEN_ENV",
    "ENVELOPE_MAGIC", "IMAGE_CHANNELS", "IMAGE_HEIGHT", "IMAGE_WIDTH", "ImageEncoding",
    "JPEG_QUALITY", "MAX_HEADER_BYTES", "MAX_JPEG_BYTES_PER_CAMERA", "MAX_PAYLOAD_BYTES",
    "MAX_REQUEST_ID_LEN", "MAX_STATE_DIM", "MAX_TASK_LEN", "PROTOCOL_VERSION",
    "ProtocolError", "RAW_RGB224_BYTES", "VALID_ACTION_SEMANTICS", "VALID_IMAGE_ENCODINGS",
    "_HEADER_LEN_FMT", "_PREFIX_SIZE", "is_strict_bool", "is_strict_int", "is_strict_number",
    "make_auth_headers", "pack_envelope_prefix", "require_strict_bool", "require_strict_int",
    "unpack_envelope_header", "verify_bearer_token",
]
