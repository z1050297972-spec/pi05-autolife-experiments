"""协议 C2 公共常量、鉴权、严格类型校验与二进制信封头读写（零 torch / lerobot / pickle）。"""

from __future__ import annotations  # 延迟解析类型注解，支持前置引用与轻量运行时

import hmac
import json
import struct
from typing import Any, Literal, get_args

from policy_contract import ActionSemantics, VALID_ACTION_SEMANTICS
from se3_math.validators import as_finite_float, as_finite_int, as_strict_bool

PROTOCOL_VERSION = "1.0"  # C2 线协议当前主次版本号
ENVELOPE_MAGIC = b"PI05\x01\x00\x00\x00"  # 8 字节二进制信封魔数（ASCII "PI05" + 版本字节与保留零）
_HEADER_LEN_FMT = ">I"  # JSON 头部长度编码格式：大端序 4 字节无符号整数
_PREFIX_SIZE = len(ENVELOPE_MAGIC) + struct.calcsize(_HEADER_LEN_FMT)  # 固定信封前缀总字节数（8 + 4 = 12）

CONTENT_TYPE_INFER = "application/vnd.autolife.pi05.infer+bin"  # 推理端点专用二进制媒体类型
DEFAULT_TOKEN_ENV = "PI05_INFER_TOKEN"  # 双端 Bearer Token 默认环境变量名

CAMERA_NAMES: tuple[str, str, str] = ("head", "left_wrist", "right_wrist")  # 协议约定的三路固定相机顺序
IMAGE_HEIGHT = 224  # 策略输入图像固定高度（像素）
IMAGE_WIDTH = 224  # 策略输入图像固定宽度（像素）
IMAGE_CHANNELS = 3  # 图像固定为 3 通道 RGB
RAW_RGB224_BYTES = IMAGE_HEIGHT * IMAGE_WIDTH * IMAGE_CHANNELS  # 150,528 bytes per camera（单路未压缩 RGB224 字节数）

ImageEncoding = Literal["raw_rgb224", "jpeg_q90"]  # 线协议支持的图像编码字面量类型
VALID_IMAGE_ENCODINGS: tuple[str, str] = get_args(ImageEncoding)

JPEG_QUALITY = 90  # jpeg_q90 编码对应的 JPEG 压缩质量等级
MAX_HEADER_BYTES = 64 * 1024  # JSON 头部最大允许字节数（64 KiB）
MAX_JPEG_BYTES_PER_CAMERA = 512 * 1024  # 单路相机 JPEG 字节数硬上限（512 KiB）
MAX_PAYLOAD_BYTES = 2 * 1024 * 1024  # 2 MiB hard cap (3x raw RGB224 + header ~= 452 KiB)（单帧总载荷硬上限）
MAX_STATE_DIM = 128  # 状态向量最大允许维度
MAX_TASK_LEN = 512  # 任务提示文本最大允许字符长度
MAX_REQUEST_ID_LEN = 128  # 请求追踪 ID 最大允许字符长度


class ProtocolError(ValueError):  # C2 协议校验失败专用异常，携带对应 HTTP 状态码
    """Raised when a wire request, response, or header violates protocol C2."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:  # 初始化异常信息与 HTTP 状态码（默认 400）
        super().__init__(message)  # 调用父类 ValueError 保存可读错误描述
        self.status_code = status_code  # 记录建议返回的 HTTP 状态码（如 400/401/413）


def require_strict_bool(value: Any, field_name: str) -> bool:
    try:
        return as_strict_bool(value, field_name)
    except ValueError as exc:
        raise ProtocolError(str(exc)) from exc


def require_strict_int(
    value: Any,
    field_name: str,
    *,
    min_val: int | None = None,
    max_val: int | None = None,
) -> int:
    try:
        return as_finite_int(value, field_name, min_val=min_val, max_val=max_val)
    except ValueError as exc:
        raise ProtocolError(str(exc)) from exc


def require_finite_float(
    value: Any,
    field_name: str,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
) -> float:
    try:
        return as_finite_float(value, field_name, min_val=min_val, max_val=max_val)
    except ValueError as exc:
        raise ProtocolError(str(exc)) from exc


def verify_bearer_token(auth_header: str | None, expected_token: str) -> bool:  # 校验 HTTP Authorization Bearer 令牌
    """Validate ``Authorization: Bearer <token>`` in constant time."""
    if not expected_token or not isinstance(expected_token, str):  # 服务端期望令牌为空或非字符串时拒绝
        return False  #  fail-closed 返回鉴权失败
    if not auth_header or not isinstance(auth_header, str):  # 请求头缺失或类型非法时拒绝
        return False  # fail-closed 返回鉴权失败
    parts = auth_header.split(" ", 1)  # 仅按首个空格拆分为 scheme 与凭证部分
    if len(parts) != 2:  # 缺少空格分隔的凭证时格式非法
        return False  # 返回鉴权失败
    scheme, provided = parts[0], parts[1].strip()  # 提取认证方案名与去除首尾空白的令牌
    if scheme.lower() != "bearer" or not provided:  # 仅接受不区分大小写的 Bearer 方案且令牌非空
        return False  # 返回鉴权失败
    return hmac.compare_digest(provided.encode("utf-8"), expected_token.encode("utf-8"))  # UTF-8 恒定时间比对防时序攻击


def make_auth_headers(token: str) -> dict[str, str]:  # 构造客户端请求使用的 Bearer 鉴权头
    """Build standard Authorization header for client requests."""
    if not token or not isinstance(token, str) or not token.strip():  # 拒绝空值、非字符串或纯空白令牌
        raise ProtocolError("Bearer token must be a non-empty string", status_code=401)  # 抛出 401 鉴权错误
    return {"Authorization": f"Bearer {token}"}  # 返回标准 Authorization 请求头字典


def pack_envelope_prefix(header_len: int) -> bytes:
    """打包二进制信封 12 字节前缀：8 字节魔数 + 4 字节大端 JSON 头长度。"""
    hlen = require_strict_int(header_len, "header_len")
    if hlen <= 0 or hlen > MAX_HEADER_BYTES:
        raise ProtocolError(
            f"Header length {hlen} exceeds limit {MAX_HEADER_BYTES}",
            status_code=413 if hlen > MAX_HEADER_BYTES else 400,
        )
    return ENVELOPE_MAGIC + struct.pack(_HEADER_LEN_FMT, hlen)


def unpack_envelope_header(payload: bytes) -> tuple[dict[str, Any], memoryview, int]:  # 解包并校验信封前缀与 JSON 头
    """校验 C2 二进制帧魔数、大小与 JSON 头，返回 ``(header_dict, payload_view, header_end_offset)``。"""
    if not isinstance(payload, (bytes, bytearray, memoryview)):  # 仅接受 bytes-like 缓冲区输入
        raise ProtocolError("Payload must be bytes-like")  # 非字节类载荷直接拒收
    total_len = len(payload)  # 记录完整二进制载荷字节数
    if total_len > MAX_PAYLOAD_BYTES:  # 检查总载荷是否超过 2 MiB 硬上限
        raise ProtocolError(  # 超限抛出 413 错误防止内存滥用
            f"Payload size {total_len} exceeds max limit {MAX_PAYLOAD_BYTES}",  # 报告实际字节数与硬上限
            status_code=413,  # 返回 HTTP 413 Payload Too Large
        )
    if total_len < _PREFIX_SIZE:  # 至少需包含 12 字节魔数与头长度前缀
        raise ProtocolError(f"Payload too short ({total_len} bytes < {_PREFIX_SIZE} byte prefix)")  # 拒绝截断前缀

    view = memoryview(payload)  # 构造零拷贝视图用于后续按偏移切片
    if bytes(view[: len(ENVELOPE_MAGIC)]) != ENVELOPE_MAGIC:  # 校验前 8 字节魔数是否严格匹配
        raise ProtocolError("Invalid binary envelope magic header")  # 魔数不符直接拒绝

    (header_len,) = struct.unpack_from(_HEADER_LEN_FMT, view, len(ENVELOPE_MAGIC))  # 从偏移 8 解包大端 uint32 头长度
    if header_len == 0 or header_len > MAX_HEADER_BYTES:  # 头部长度必须落在 [1, MAX_HEADER_BYTES]
        raise ProtocolError(f"Invalid header length {header_len} (allowed 1..{MAX_HEADER_BYTES})")  # 拒绝零长或超大头部
    header_end = _PREFIX_SIZE + header_len  # 计算 JSON 头部结束偏移（即二进制体起始位置）
    if header_end > total_len:  # 确保载荷包含声明的完整 JSON 头部字节
        raise ProtocolError(  # 声明头长超出总长度视为截断
            f"Truncated payload: declared header_len={header_len} exceeds payload size {total_len}"  # 输出截断详情
        )

    def _reject_nonfinite(token: str) -> Any:  # JSON 解析钩子：禁止 NaN / Infinity / -Infinity
        raise ProtocolError(f"Non-finite JSON constant not allowed: {token}")  # 发现非有限浮点常量即拒收

    try:  # 解码并严格解析 UTF-8 JSON 头部
        header = json.loads(  # 将头切片解码为 JSON 对象
            bytes(view[_PREFIX_SIZE:header_end]).decode("utf-8"),  # 截取头部字节并按 UTF-8 解码
            parse_constant=_reject_nonfinite,  # 拦截非标准非有限 JSON 常量
        )
    except ProtocolError:  # 直接透传由 _reject_nonfinite 抛出的协议异常
        raise  # 保持原始错误语义
    except Exception as exc:  # 捕获 UTF-8 解码失败或 JSON 语法错误
        raise ProtocolError(f"Malformed JSON header: {exc}") from exc  # 统一包装为 ProtocolError 并保留异常链

    if not isinstance(header, dict):  # 头部根元素必须为 JSON 对象
        raise ProtocolError("JSON header must be an object")  # 拒绝数组、标量或 null 头部

    proto = header.get("protocol_version")  # 读取协议版本号字段
    if proto != PROTOCOL_VERSION:  # 严格比对版本是否等于当前 1.0
        raise ProtocolError(  # 版本不兼容时拒绝处理
            f"Unsupported protocol_version {proto!r}; expected {PROTOCOL_VERSION!r}"  # 指明实际与期望版本
        )
    return header, view, header_end  # 返回头部字典、零拷贝视图及二进制体起始偏移


__all__ = [  # 导出本模块全部公共常量、类型、异常与工具函数
    # 导出动作语义、相机名、媒体类型与默认 Token 环境变量名
    "ActionSemantics", "CAMERA_NAMES", "CONTENT_TYPE_INFER", "DEFAULT_TOKEN_ENV",
    # 导出信封魔数、图像尺寸/通道与编码字面量类型
    "ENVELOPE_MAGIC", "IMAGE_CHANNELS", "IMAGE_HEIGHT", "IMAGE_WIDTH", "ImageEncoding",
    # 导出 JPEG 质量及各类长度/载荷字节上限常量
    "JPEG_QUALITY", "MAX_HEADER_BYTES", "MAX_JPEG_BYTES_PER_CAMERA", "MAX_PAYLOAD_BYTES",
    # 导出字段长度/维度上限与协议版本常量
    "MAX_REQUEST_ID_LEN", "MAX_STATE_DIM", "MAX_TASK_LEN", "PROTOCOL_VERSION",
    # 导出协议异常、原始图像字节数与合法枚举元组
    "ProtocolError", "RAW_RGB224_BYTES", "VALID_ACTION_SEMANTICS", "VALID_IMAGE_ENCODINGS",
    "_HEADER_LEN_FMT", "_PREFIX_SIZE",
    "make_auth_headers", "pack_envelope_prefix",
    "require_finite_float", "require_strict_bool", "require_strict_int",
    "unpack_envelope_header", "verify_bearer_token",
]
