"""Shared C2 binary communication protocol between Workstation and AutoLife 310."""

from .protocol import (  # 从统一门面模块重导出 C2 通信协议的全部公共符号
    CAMERA_NAMES,  # 三路相机固定命名元组（head/left_wrist/right_wrist）
    CONTENT_TYPE_INFER,  # 推理请求与响应二进制信封的 MIME 类型
    DEFAULT_TOKEN_ENV,  # 双端鉴权 Bearer Token 的默认环境变量名
    ENVELOPE_MAGIC,  # 二进制帧信封 8 字节魔数标识
    IMAGE_CHANNELS,  # 图像通道数（RGB 为 3）
    IMAGE_HEIGHT,  # 策略输入图像高度（像素）
    IMAGE_WIDTH,  # 策略输入图像宽度（像素）
    MAX_PAYLOAD_BYTES,  # 单帧二进制载荷硬上限（字节）
    PROTOCOL_VERSION,  # C2 通信协议版本号
    RAW_RGB224_BYTES,  # 单路原始 224x224x3 uint8 图像字节数
    VALID_ACTION_SEMANTICS,  # 允许的动作语义枚举值集合
    VALID_IMAGE_ENCODINGS,  # 允许的图像编码格式枚举值集合
    ActionSemantics,  # 动作语义 Literal 类型别名
    HealthResponse,  # 服务端健康检查响应数据结构
    ImageEncoding,  # 图像编码格式 Literal 类型别名
    InferRequest,  # 推理请求数据结构
    InferResponse,  # 推理响应数据结构
    ProtocolError,  # 违反 C2 协议规范时抛出的异常
    decode_infer_request,  # 解码并校验推理请求二进制载荷
    decode_infer_response,  # 解码并校验推理响应二进制载荷
    encode_infer_request,  # 编码推理请求为二进制信封载荷
    encode_infer_response,  # 编码推理响应为二进制信封载荷
    make_auth_headers,  # 构造客户端 Bearer 鉴权 HTTP 请求头
    validate_action_chunk,  # 校验动作块形状、类型与有限值
    validate_rgb224_image,  # 校验单路 224x224x3 RGB 图像数组
    validate_state_vector,  # 校验状态向量形状、类型与有限值
    verify_bearer_token,  # 恒定时间比对 Bearer Token 鉴权头
)

__all__ = [  # 声明本包对外公开导出的符号列表（按字母序排列）
    "ActionSemantics",  # 导出动作语义类型别名
    "CAMERA_NAMES",  # 导出三路相机名称元组
    "CONTENT_TYPE_INFER",  # 导出推理二进制 Content-Type 常量
    "DEFAULT_TOKEN_ENV",  # 导出默认鉴权环境变量名常量
    "ENVELOPE_MAGIC",  # 导出二进制信封魔数常量
    "HealthResponse",  # 导出健康检查响应类型
    "IMAGE_CHANNELS",  # 导出图像通道数常量
    "IMAGE_HEIGHT",  # 导出图像高度常量
    "IMAGE_WIDTH",  # 导出图像宽度常量
    "ImageEncoding",  # 导出图像编码类型别名
    "InferRequest",  # 导出推理请求类型
    "InferResponse",  # 导出推理响应类型
    "MAX_PAYLOAD_BYTES",  # 导出最大载荷字节数常量
    "PROTOCOL_VERSION",  # 导出协议版本常量
    "ProtocolError",  # 导出协议异常类
    "RAW_RGB224_BYTES",  # 导出单路原始 RGB224 字节数常量
    "VALID_ACTION_SEMANTICS",  # 导出合法动作语义元组
    "VALID_IMAGE_ENCODINGS",  # 导出合法图像编码元组
    "decode_infer_request",  # 导出请求解码函数
    "decode_infer_response",  # 导出响应解码函数
    "encode_infer_request",  # 导出请求编码函数
    "encode_infer_response",  # 导出响应编码函数
    "make_auth_headers",  # 导出鉴权头构造函数
    "validate_action_chunk",  # 导出动作块校验函数
    "validate_rgb224_image",  # 导出图像校验函数
    "validate_state_vector",  # 导出状态向量校验函数
    "verify_bearer_token",  # 导出 Token 校验函数
]
