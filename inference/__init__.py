"""AutoLife 310 <-> Workstation pi0.5 Wi-Fi inference package.

Modular layout:
- ``inference/configs/``      : Hyperparameter YAML/JSON configs & loader
- ``inference/shared/``       : Shared binary C2 protocol (zero torch/lerobot/pickle)
- ``inference/workstation/``  : Local RTX 3090 GPU inference server (torch/lerobot/aiohttp)
- ``inference/robot/``        : AutoLife 310 robot client, SHM cameras, ``robot_safety`` adapter & logger (zero ML)
- ``inference/tests/``        : Integration & regression test suite

Top-level import deliberately avoids pulling in ``torch``, ``lerobot``, or ``aiohttp``.
"""

from .shared.protocol import (
    CAMERA_NAMES,
    CONTENT_TYPE_INFER,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    PROTOCOL_VERSION,
    HealthResponse,
    InferRequest,
    InferResponse,
    ProtocolError,
    decode_infer_request,
    decode_infer_response,
    encode_infer_request,
    encode_infer_response,
    verify_bearer_token,
)

__all__ = [
    "CAMERA_NAMES",
    "CONTENT_TYPE_INFER",
    "IMAGE_CHANNELS",
    "IMAGE_HEIGHT",
    "IMAGE_WIDTH",
    "PROTOCOL_VERSION",
    "HealthResponse",
    "InferRequest",
    "InferResponse",
    "ProtocolError",
    "decode_infer_request",
    "decode_infer_response",
    "encode_infer_request",
    "encode_infer_response",
    "verify_bearer_token",
]
