"""AutoLife 310 <-> Workstation pi0.5 Wi-Fi inference package.

Modular layout:
- ``inference/configs/``      : Hyperparameter YAML/JSON configs & loader
- ``inference/shared/``       : Shared binary C2 protocol (zero torch/lerobot/pickle)
- ``inference/workstation/``  : Local RTX 3090 GPU inference server (torch/lerobot/aiohttp)
- ``inference/robot/``        : AutoLife 310 robot client, SHM cameras, ``robot_safety`` adapter & logger (zero ML)
- ``tests/inference/``        : Integration & regression test suite

Top-level import deliberately avoids pulling in ``torch``, ``lerobot``, or ``aiohttp``.
"""

# 从零 ML 依赖的 shared.protocol 重导出跨端二进制 C2 协议符号。
from .shared.protocol import (
    CAMERA_NAMES,  # 固定三路相机通道名称列表
    CONTENT_TYPE_INFER,  # 推理 HTTP 请求的二进制 MIME 类型
    IMAGE_CHANNELS,  # 输入图像通道数（RGB 为 3）
    IMAGE_HEIGHT,  # 模型输入图像高度（像素）
    IMAGE_WIDTH,  # 模型输入图像宽度（像素）
    PROTOCOL_VERSION,  # 跨端通信二进制协议版本号
    HealthResponse,  # 服务端 /health 健康检查响应结构
    InferRequest,  # 机器人端发送的推理请求结构
    InferResponse,  # 工作站返回动作块的推理响应结构
    ProtocolError,  # 协议编解码或校验失败异常
    decode_infer_request,  # 解码二进制推理请求载荷
    decode_infer_response,  # 解码二进制推理响应载荷
    encode_infer_request,  # 编码推理请求为二进制载荷
    encode_infer_response,  # 编码推理响应为二进制载荷
    verify_bearer_token,  # 常量时间校验 Bearer 鉴权令牌
)

# 顶层包对外显式导出的公共协议 API 列表。
__all__ = [
    "CAMERA_NAMES",  # 导出相机名称列表
    "CONTENT_TYPE_INFER",  # 导出推理二进制 Content-Type
    "IMAGE_CHANNELS",  # 导出图像通道数常量
    "IMAGE_HEIGHT",  # 导出图像高度常量
    "IMAGE_WIDTH",  # 导出图像宽度常量
    "PROTOCOL_VERSION",  # 导出协议版本号常量
    "HealthResponse",  # 导出健康检查响应类型
    "InferRequest",  # 导出推理请求数据类型
    "InferResponse",  # 导出推理响应数据类型
    "ProtocolError",  # 导出协议异常类型
    "decode_infer_request",  # 导出推理请求解码函数
    "decode_infer_response",  # 导出推理响应解码函数
    "encode_infer_request",  # 导出推理请求编码函数
    "encode_infer_response",  # 导出推理响应编码函数
    "verify_bearer_token",  # 导出 Bearer 令牌校验函数
]
