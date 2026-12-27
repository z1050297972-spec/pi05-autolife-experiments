"""协议 C2 统一门面：聚合导出 ``frame_header``、``request_codec`` 与 ``response_codec`` 全部符号。

零 ``torch`` / ``lerobot`` / ``aiohttp`` / ``pickle`` 依赖，保持 ``from inference.shared.protocol import ...`` 100% 兼容。
"""

from __future__ import annotations  # 延迟解析类型注解，避免运行时循环或前向引用开销

from inference.shared.frame_header import (  # 聚合导入帧头常量、鉴权工具与二进制信封头编解码函数
    CAMERA_NAMES,  # 三路相机固定命名元组
    CONTENT_TYPE_INFER,  # 推理二进制载荷 MIME 类型
    DEFAULT_TOKEN_ENV,  # Bearer Token 默认环境变量名
    ENVELOPE_MAGIC,  # 8 字节二进制信封魔数
    IMAGE_CHANNELS,  # 图像通道数（3）
    IMAGE_HEIGHT,  # 图像高度（224）
    IMAGE_WIDTH,  # 图像宽度（224）
    JPEG_QUALITY,  # JPEG 编码质量参数（90）
    MAX_HEADER_BYTES,  # JSON 头部长度上限（64 KiB）
    MAX_JPEG_BYTES_PER_CAMERA,  # 单路相机 JPEG 载荷上限（512 KiB）
    MAX_PAYLOAD_BYTES,  # 整帧载荷字节数硬上限（2 MiB）
    MAX_REQUEST_ID_LEN,  # request_id 字符串长度上限
    MAX_STATE_DIM,  # 状态向量维度上限
    MAX_TASK_LEN,  # 任务指令文本长度上限
    PROTOCOL_VERSION,  # C2 协议版本号字符串
    RAW_RGB224_BYTES,  # 单路原始 RGB224 字节数（150,528）
    VALID_ACTION_SEMANTICS,  # 合法动作语义集合
    VALID_IMAGE_ENCODINGS,  # 合法图像编码集合
    ActionSemantics,  # 动作语义 Literal 类型
    ImageEncoding,  # 图像编码 Literal 类型
    ProtocolError,  # 协议校验异常类
    make_auth_headers,  # 构造客户端 Bearer 鉴权头
    pack_envelope_prefix,  # 打包 12 字节二进制信封前缀
    unpack_envelope_header,  # 校验并解包二进制信封 JSON 头
    verify_bearer_token,  # 恒定时间验证 Bearer Token
)
from inference.shared.request_codec import (  # 聚合导入推理请求结构、校验器与编解码函数
    InferRequest,  # 推理请求数据结构
    decode_infer_request,  # 解码二进制推理请求
    encode_infer_request,  # 编码推理请求为二进制载荷
    validate_rgb224_image,  # 校验 RGB224 图像数组合法性
    validate_state_vector,  # 校验状态向量维度与有限性
)
from inference.shared.response_codec import (  # 聚合导入推理响应结构、错误载荷构造与编解码函数
    HealthResponse,  # 健康检查响应数据结构
    InferResponse,  # 推理响应数据结构
    decode_infer_response,  # 解码二进制推理响应
    encode_infer_response,  # 编码推理响应为二进制载荷
    make_error_payload,  # 构造统一协议错误响应体
    validate_action_chunk,  # 校验动作块张量合法性
)

__all__ = [  # 声明对外统一暴露的 C2 协议门面符号集合
    "ActionSemantics",  # 导出动作语义类型
    "CAMERA_NAMES",  # 导出相机名称元组
    "CONTENT_TYPE_INFER",  # 导出 MIME 类型常量
    "DEFAULT_TOKEN_ENV",  # 导出 Token 环境变量名
    "ENVELOPE_MAGIC",  # 导出帧信封魔数
    "HealthResponse",  # 导出健康响应类型
    "IMAGE_CHANNELS",  # 导出图像通道数
    "IMAGE_HEIGHT",  # 导出图像高度
    "IMAGE_WIDTH",  # 导出图像宽度
    "ImageEncoding",  # 导出图像编码类型
    "InferRequest",  # 导出推理请求类型
    "InferResponse",  # 导出推理响应类型
    "JPEG_QUALITY",  # 导出 JPEG 质量常量
    "MAX_HEADER_BYTES",  # 导出头部最大字节数
    "MAX_JPEG_BYTES_PER_CAMERA",  # 导出单路 JPEG 最大字节数
    "MAX_PAYLOAD_BYTES",  # 导出载荷最大字节数
    "MAX_REQUEST_ID_LEN",  # 导出请求 ID 最大长度
    "MAX_STATE_DIM",  # 导出状态最大维度
    "MAX_TASK_LEN",  # 导出任务文本最大长度
    "PROTOCOL_VERSION",  # 导出协议版本
    "ProtocolError",  # 导出协议异常
    "RAW_RGB224_BYTES",  # 导出单路原始 RGB224 字节数
    "VALID_ACTION_SEMANTICS",  # 导出合法动作语义元组
    "VALID_IMAGE_ENCODINGS",  # 导出合法图像编码元组
    "decode_infer_request",  # 导出请求解码函数
    "decode_infer_response",  # 导出响应解码函数
    "encode_infer_request",  # 导出请求编码函数
    "encode_infer_response",  # 导出响应编码函数
    "make_auth_headers",  # 导出鉴权头构造函数
    "make_error_payload",  # 导出错误响应构造函数
    "pack_envelope_prefix",  # 导出信封前缀打包函数
    "unpack_envelope_header",  # 导出信封头解包函数
    "validate_action_chunk",  # 导出动作块校验函数
    "validate_rgb224_image",  # 导出图像校验函数
    "validate_state_vector",  # 导出状态向量校验函数
    "verify_bearer_token",  # 导出 Token 校验函数
]
