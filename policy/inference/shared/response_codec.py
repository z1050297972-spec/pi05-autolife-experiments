"""协议 C2 无 pickle 响应数据类（``InferResponse``、``HealthResponse``、错误负载）与编解码器。"""

from __future__ import annotations  # 延迟解析类型注解以支持前向引用与联合语法

import json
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
    require_finite_float,
    require_strict_bool,
    require_strict_int,
)
from se3_math.validators import as_real_numeric_array


# 构造统一的协议 C2 JSON 错误响应负载字典
def make_error_payload(error: str, *, code: str = "error") -> dict[str, str]:
    """构造标准 C2 错误响应 JSON 负载。"""
    return {"error": str(error), "code": str(code)}  # 统一转为字符串并返回 error/code 字段


def validate_action_chunk(chunk: np.ndarray | Sequence[Sequence[float]]) -> np.ndarray:
    """Verify action chunk is a finite 2D float32 array of shape (K, D)."""
    try:
        arr = as_real_numeric_array(chunk, "chunk", ndim=2, dtype=np.float32)
    except ValueError as exc:
        raise ProtocolError(str(exc)) from exc
    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ProtocolError(f"chunk must be 2D with positive dimensions, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.float32)


def validate_server_generation_id(value: Any) -> str | None:
    if value is not None and (type(value) is not str or not value.strip()):
        raise ProtocolError("server_generation_id must be a non-empty string or null")
    return value


# 使用 slots 减少响应实例内存占用
@dataclass(slots=True)
class InferResponse:  # POST /infer 返回的已校验推理响应对象
    """Validated inference response returned by ``POST /infer``."""

    request_id: str  # 对应的请求唯一 ID，用于端到端关联校验
    frame_seq: int  # 对应的非负帧序号
    server_ts_ns: int  # 服务端完成响应的纳秒时间戳
    chunk: np.ndarray  # (K, D) float32（形状为 (动作步数, 动作维度) 的 float32 动作块）
    infer_ms: float  # 模型纯前向推理耗时（毫秒）
    decode_ms: float  # 服务端解码输入请求耗时（毫秒）
    has_norm_stats: bool  # 模型前后处理器是否加载了真实归一化统计量
    action_semantics: ActionSemantics  # 动作块坐标语义标识
    model_id: str  # 当前加载的模型标识字符串
    protocol_version: str = PROTOCOL_VERSION  # 响应协议版本标识
    preprocess_ms: float = 0.0  # 预处理耗时（毫秒）
    postprocess_ms: float = 0.0  # 后处理与反归一化耗时（毫秒）
    server_total_ms: float = 0.0  # 服务端单请求总耗时（毫秒）
    device: str = ""  # 推理设备标识（如 cuda:0）
    dtype: str = ""  # 模型推理数值精度字符串（如 bfloat16）
    server_generation_id: str | None = None  # 服务端进程/模型代际 ID，用于识别重启
    rtc_applied: bool = False

    # 校验响应各字段类型、数值有限性、动作块形状与协议枚举
    def validate(self) -> None:
        if self.protocol_version != PROTOCOL_VERSION:  # 强制协议版本号完全一致
            raise ProtocolError(f"Unsupported response protocol_version {self.protocol_version!r}")  # 报告版本不匹配
        if not isinstance(self.request_id, str) or not self.request_id.strip():  # request_id 必须为非空白字符串
            raise ProtocolError("Response request_id must be a non-empty string")  # 报告空 request_id
        self.frame_seq = require_strict_int(self.frame_seq, "response.frame_seq", min_val=0)
        self.server_ts_ns = require_strict_int(self.server_ts_ns, "response.server_ts_ns", min_val=1)
        self.chunk = validate_action_chunk(self.chunk)
        for name in ("infer_ms", "decode_ms", "preprocess_ms", "postprocess_ms", "server_total_ms"):
            setattr(self, name, require_finite_float(getattr(self, name), f"response.{name}", min_val=0.0))
        self.has_norm_stats = require_strict_bool(self.has_norm_stats, "response.has_norm_stats")
        self.rtc_applied = require_strict_bool(self.rtc_applied, "response.rtc_applied")
        validate_server_generation_id(self.server_generation_id)
        if self.action_semantics not in VALID_ACTION_SEMANTICS:  # 动作语义必须属于白名单集合
            raise ProtocolError(  # 抛出未知动作语义异常
                f"Response action_semantics must be one of {VALID_ACTION_SEMANTICS}, got {self.action_semantics!r}"  # 列出合法枚举与实际值
            )
        if not isinstance(self.model_id, str) or not self.model_id.strip():  # 模型 ID 必须为非空白字符串
            raise ProtocolError("Response model_id must be a non-empty string")  # 报告空 model_id

    # 先执行校验，再导出可 JSON 序列化的响应字典
    def to_dict(self) -> dict[str, Any]:
        self.validate()  # 导出前确保全部不变量成立
        out: dict[str, Any] = {  # 组装标准 JSON 响应字典
            "protocol_version": self.protocol_version,  # 协议版本号
            "request_id": self.request_id,  # 请求唯一标识
            "frame_seq": int(self.frame_seq),  # 帧序号
            "server_ts_ns": int(self.server_ts_ns),  # 服务端纳秒时间戳
            "chunk_shape": [int(self.chunk.shape[0]), int(self.chunk.shape[1])],  # 显式附带 [K, D] 供接收端交叉核对
            "chunk": self.chunk.tolist(),  # 将二维动作块转为嵌套 float 列表
            "infer_ms": float(self.infer_ms),  # 纯推理耗时（毫秒）
            "decode_ms": float(self.decode_ms),  # 请求解码耗时（毫秒）
            "preprocess_ms": float(self.preprocess_ms),  # 预处理耗时（毫秒）
            "postprocess_ms": float(self.postprocess_ms),  # 后处理耗时（毫秒）
            "server_total_ms": float(self.server_total_ms),  # 服务端总耗时（毫秒）
            "has_norm_stats": bool(self.has_norm_stats),  # 是否启用真实归一化统计量
            "rtc_applied": self.rtc_applied,
            "action_semantics": self.action_semantics,  # 动作语义枚举值
            "model_id": self.model_id,  # 模型标识字符串
            "device": self.device,  # 推理设备名称
            "dtype": self.dtype,  # 推理浮点精度名称
        }
        if self.server_generation_id is not None:  # 仅在存在代际 ID 时写入可选字段
            out["server_generation_id"] = self.server_generation_id
        return out  # 返回序列化字典


# 使用 slots 减少健康检查响应对象内存开销
@dataclass(slots=True)
class HealthResponse:  # GET /health 端点返回的结构化健康状态响应
    """Structured response for ``GET /health``."""

    status: str  # 服务健康状态文本（如 ok/degraded）
    ready: bool  # 是否已完成加载且可接收推理请求
    busy: bool  # 当前是否正忙于执行推理
    model_id: str  # 已加载模型标识
    checkpoint: str  # 已加载 checkpoint 路径描述
    device: str  # 运行设备名称
    dtype: str  # 推理精度字符串
    chunk_size: int  # 策略单次输出动作步数 K
    action_dim: int  # 单步动作向量维度 D
    expected_state_dim: int  # 模型期望的输入状态向量维度
    has_norm_stats: bool  # 是否具备完整 state/action 归一化统计量
    action_semantics: ActionSemantics  # 动作块坐标语义标识
    warmup_done: bool  # 是否已完成 GPU 预热前向
    requests_served: int  # 累计已服务推理请求次数
    server_ts_ns: int  # 服务端生成健康响应时的纳秒时间戳
    protocol_version: str = PROTOCOL_VERSION  # 协议版本号
    supported_encodings: tuple[str, ...] = VALID_IMAGE_ENCODINGS  # 服务端支持的图像编码元组
    required_cameras: tuple[str, ...] = CAMERA_NAMES  # 服务端要求的相机键名元组
    expected_state_format: str | None = None  # 部署元数据声明的期望状态格式标识
    calibration_fingerprint: str | None = None  # 部署元数据声明的标定指纹
    state_q01: tuple[float, ...] | None = None  # 预处理器 observation.state 第 1 百分位
    state_q99: tuple[float, ...] | None = None  # 预处理器 observation.state 第 99 百分位
    num_inference_steps: int | None = None  # 扩散/流匹配推理去噪步数
    server_generation_id: str | None = None  # 服务端进程/模型代际 ID
    rtc_enabled: bool = False

    # 将健康响应对象转换为可 JSON 序列化的字典
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {  # 组装必填健康状态字段
            "protocol_version": self.protocol_version,  # 协议版本
            "status": self.status,  # 服务状态文本
            "ready": bool(self.ready),  # 就绪标记
            "busy": bool(self.busy),  # 繁忙标记
            "model_id": self.model_id,  # 模型标识
            "checkpoint": self.checkpoint,  # 权重路径
            "device": self.device,  # 推理设备
            "dtype": self.dtype,  # 数值精度
            "chunk_size": int(self.chunk_size),  # 动作块长度 K
            "action_dim": int(self.action_dim),  # 动作维度 D
            "expected_state_dim": int(self.expected_state_dim),  # 期望状态维度
            "has_norm_stats": bool(self.has_norm_stats),  # 归一化统计量可用标记
            "rtc_enabled": require_strict_bool(self.rtc_enabled, "health.rtc_enabled"),
            "action_semantics": self.action_semantics,  # 动作语义
            "supported_encodings": list(self.supported_encodings),  # 元组转为 JSON 数组
            "required_cameras": list(self.required_cameras),  # 元组转为 JSON 数组
            "warmup_done": bool(self.warmup_done),  # 预热完成标记
            "requests_served": int(self.requests_served),  # 已服务请求计数
            "server_ts_ns": int(self.server_ts_ns),  # 服务端纳秒时间戳
        }
        if self.expected_state_format is not None:  # 仅在声明状态格式时写入
            out["expected_state_format"] = str(self.expected_state_format)  # 转为字符串写入
        if self.calibration_fingerprint is not None:  # 仅在存在标定指纹时写入
            out["calibration_fingerprint"] = str(self.calibration_fingerprint)  # 转为字符串写入
        if self.state_q01 is not None:  # 仅在存在 q01 分位数时写入
            out["state_q01"] = [float(v) for v in self.state_q01]  # 转为 float 列表写入
        if self.state_q99 is not None:  # 仅在存在 q99 分位数时写入
            out["state_q99"] = [float(v) for v in self.state_q99]  # 转为 float 列表写入
        if self.num_inference_steps is not None:  # 仅在指定推理步数时写入
            out["num_inference_steps"] = int(self.num_inference_steps)  # 转为 int 写入
        if self.server_generation_id is not None:  # 仅在存在服务端代际 ID 时写入
            out["server_generation_id"] = validate_server_generation_id(self.server_generation_id)
        return out  # 返回健康状态字典

    # 从 JSON 字典严格反序列化并校验 HealthResponse 实例
    @classmethod  # 声明类方法作为 JSON 字典反序列化入口
    def from_dict(cls, data: Mapping[str, Any]) -> HealthResponse:  # 从映射严格构造并校验 HealthResponse
        if not isinstance(data, Mapping):  # 健康响应顶层必须为 JSON 对象
            raise ProtocolError("Health payload must be a JSON object")  # 报告非对象错误
        proto = data.get("protocol_version")  # 提取协议版本字段
        if proto != PROTOCOL_VERSION:  # 拒绝协议版本不匹配的服务端响应
            raise ProtocolError(f"Health protocol_version mismatch: got {proto!r}, expected {PROTOCOL_VERSION!r}")  # 报告版本冲突
        semantics = data.get("action_semantics")  # 提取动作语义字段
        if semantics not in VALID_ACTION_SEMANTICS:  # 校验动作语义在支持枚举内
            raise ProtocolError(f"Invalid health action_semantics: {semantics!r}")  # 报告非法动作语义

        # 校验可选分位数列表（state_q01/state_q99）为有限浮点数元组
        def _opt_float_tuple(key: str) -> tuple[float, ...] | None:
            raw = data.get(key)  # 读取原始字段值
            if raw is None:  # 字段缺失或为 null 时返回 None
                return None  # 返回 None
            if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, bytearray)):  # 必须为非字符串/字节序列
                raise ProtocolError(f"Health {key} must be a list of finite floats")  # 报告序列类型错误
            vals: list[float] = [
                require_finite_float(item, f"health.{key}[{idx}]")
                for idx, item in enumerate(raw)
            ]
            return tuple(vals)  # 返回不可变浮点元组

        exp_fmt, cal_fp = data.get("expected_state_format"), data.get("calibration_fingerprint")  # 读取可选契约描述字段
        raw_steps, gen_id = data.get("num_inference_steps"), data.get("server_generation_id")  # 读取可选推理步数与代际 ID
        try:  # 捕获必填键缺失异常并统一转为 ProtocolError
            return cls(  # 构造已校验的 HealthResponse 实例
                protocol_version=proto,  # 已校验协议版本
                status=str(data["status"]),  # 必填状态字符串
                ready=require_strict_bool(data["ready"], "health.ready"),  # 严格解析就绪 bool
                busy=require_strict_bool(data["busy"], "health.busy"),  # 严格解析繁忙 bool
                model_id=str(data["model_id"]),  # 必填模型标识
                checkpoint=str(data.get("checkpoint", "")),  # 可选 checkpoint 描述，默认空串
                device=str(data.get("device", "")),  # 可选设备名称，默认空串
                dtype=str(data.get("dtype", "")),  # 可选精度名称，默认空串
                chunk_size=require_strict_int(data["chunk_size"], "health.chunk_size"),  # 严格解析动作步数 K
                action_dim=require_strict_int(data["action_dim"], "health.action_dim"),  # 严格解析动作维度 D
                expected_state_dim=require_strict_int(data["expected_state_dim"], "health.expected_state_dim"),  # 严格解析状态维度
                has_norm_stats=require_strict_bool(data["has_norm_stats"], "health.has_norm_stats"),  # 严格解析归一化标记
                action_semantics=semantics,  # 已校验动作语义
                warmup_done=require_strict_bool(data.get("warmup_done", False), "health.warmup_done"),  # 严格解析预热标记，默认 False
                requests_served=require_strict_int(data.get("requests_served", 0), "health.requests_served"),  # 严格解析请求计数，默认 0
                server_ts_ns=require_strict_int(data["server_ts_ns"], "health.server_ts_ns"),  # 严格解析服务端纳秒时间戳
                supported_encodings=tuple(data.get("supported_encodings", VALID_IMAGE_ENCODINGS)),  # 读取支持编码列表，回退默认值
                required_cameras=tuple(data.get("required_cameras", CAMERA_NAMES)),  # 读取必需相机列表，回退默认值
                expected_state_format=None if exp_fmt is None else str(exp_fmt),  # 可选期望状态格式转字符串
                calibration_fingerprint=None if cal_fp is None else str(cal_fp),  # 可选标定指纹转字符串
                state_q01=_opt_float_tuple("state_q01"),  # 解析并校验 q01 分位数元组
                state_q99=_opt_float_tuple("state_q99"),  # 解析并校验 q99 分位数元组
                num_inference_steps=None if raw_steps is None else require_strict_int(raw_steps, "health.num_inference_steps"),  # 可选严格整数推理步数
                server_generation_id=validate_server_generation_id(gen_id),
                rtc_enabled=require_strict_bool(data.get("rtc_enabled", False), "health.rtc_enabled"),
            )
        except KeyError as exc:  # 将缺键错误转为携带字段名的协议异常
            raise ProtocolError(f"Health payload missing required field: {exc}") from exc  # 向上抛出缺字段错误


# 将 InferResponse 序列化为严格 UTF-8 JSON 字节流（禁止 NaN/Inf）
def encode_infer_response(resp: InferResponse) -> bytes:
    """Serialize ``InferResponse`` as strict UTF-8 JSON (rejecting NaN/Inf)."""
    data = resp.to_dict()  # 先校验并转成标准字典
    try:  # 捕获 allow_nan=False 抛出的值错误
        return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")  # 紧凑 UTF-8 序列化
    except ValueError as exc:  # 序列化异常视为服务端内部错误（500）
        raise ProtocolError(f"Failed to serialize response JSON: {exc}", status_code=500) from exc  # 抛出 500 协议错误


# 解析并严格校验 POST /infer 的 JSON 响应负载，可选核对 request_id 与 frame_seq
def decode_infer_response(
    payload: bytes | str | Mapping[str, Any],  # 支持字节、JSON 字符串或已解析映射
    *,  # 强制期望核对参数按关键字传递
    expected_request_id: str | None = None,  # 可选期望匹配的请求 ID
    expected_frame_seq: int | None = None,  # 可选期望匹配的帧序号
) -> InferResponse:
    """Parse and validate a ``POST /infer`` JSON response."""

    # json.loads 钩子：遇到 NaN/Infinity/-Infinity 常量立即拒绝
    def _reject_nonfinite(token: str) -> Any:
        raise ProtocolError(f"Response JSON contains non-finite value: {token}")  # 报告非有限 JSON 数值常量

    if isinstance(payload, (bytes, bytearray)):  # 字节负载分支：先 UTF-8 解码再严格 JSON 解析
        try:  # 区分 ProtocolError 与普通解码/JSON 异常
            data = json.loads(payload.decode("utf-8"), parse_constant=_reject_nonfinite)  # 拒绝非有限常量的 JSON 解码
        except ProtocolError:  # 协议异常原样透传避免被二次包装
            raise  # 直接重抛
        except Exception as exc:  # 其余编码或语法错误统一转为 ProtocolError
            raise ProtocolError(f"Invalid response JSON bytes: {exc}") from exc  # 报告非法字节 JSON
    elif isinstance(payload, str):  # 字符串负载分支：直接严格解析 JSON
        try:  # 区分 ProtocolError 与普通 JSON 语法异常
            data = json.loads(payload, parse_constant=_reject_nonfinite)  # 拒绝非有限常量的 JSON 解码
        except ProtocolError:  # 协议异常原样透传
            raise  # 直接重抛
        except Exception as exc:  # 语法错误包装为协议异常
            raise ProtocolError(f"Invalid response JSON string: {exc}") from exc  # 报告非法字符串 JSON
    elif isinstance(payload, Mapping):  # 已解析字典分支：浅拷贝避免修改调用方对象
        data = dict(payload)  # 转为普通 dict 便于后续检查
    else:  # 不支持的负载类型直接拒绝
        raise ProtocolError(f"Unsupported response payload type: {type(payload).__name__}")  # 报告非法类型名

    if not isinstance(data, dict):  # JSON 顶层必须为对象而非数组或标量
        raise ProtocolError("Response JSON must be an object")  # 报告顶层类型错误

    try:  # 校验必填 chunk 字段并转换为连续 float32 二维数组
        chunk_arr = validate_action_chunk(data["chunk"])  # 提取并验证动作块
    except KeyError as exc:  # 缺失 chunk 键时返回明确提示
        raise ProtocolError("Response JSON missing 'chunk'") from exc  # 报告缺少动作块字段

    declared_shape = data.get("chunk_shape")  # 读取可选的声明形状供交叉比对
    if declared_shape is not None and list(chunk_arr.shape) != list(declared_shape):  # 若提供则须与真实矩阵形状完全相等
        raise ProtocolError(f"Response chunk shape {list(chunk_arr.shape)} != declared chunk_shape {declared_shape}")  # 报告形状不一致

    try:  # 构造 InferResponse 并统一捕获缺键异常
        def _req_num(key: str, default: float | None = None) -> float:
            val = data.get(key, default) if default is not None else data[key]
            return require_finite_float(val, f"response.{key}", min_val=0.0)

        resp = InferResponse(  # 构造待终检响应对象
            protocol_version=data["protocol_version"],  # 必填协议版本
            request_id=data["request_id"],  # 必填请求 ID
            frame_seq=require_strict_int(data["frame_seq"], "response.frame_seq"),  # 严格解析非负帧序号
            server_ts_ns=require_strict_int(data["server_ts_ns"], "response.server_ts_ns"),  # 严格解析服务端纳秒时间戳
            chunk=chunk_arr,  # 已校验的二维 float32 动作块
            infer_ms=_req_num("infer_ms"),  # 必填纯推理耗时（毫秒）
            decode_ms=_req_num("decode_ms"),  # 必填解码耗时（毫秒）
            preprocess_ms=_req_num("preprocess_ms", 0.0),  # 可选预处理耗时，默认 0.0 毫秒
            postprocess_ms=_req_num("postprocess_ms", 0.0),  # 可选后处理耗时，默认 0.0 毫秒
            server_total_ms=_req_num("server_total_ms", 0.0),  # 可选服务端总耗时，默认 0.0 毫秒
            has_norm_stats=require_strict_bool(data["has_norm_stats"], "response.has_norm_stats"),  # 严格解析归一化标记
            action_semantics=data["action_semantics"],  # 必填动作语义
            model_id=data["model_id"],  # 必填模型 ID
            device=str(data.get("device", "")),  # 可选设备字符串
            dtype=str(data.get("dtype", "")),  # 可选数值精度字符串
            server_generation_id=data.get("server_generation_id"),
            rtc_applied=data.get("rtc_applied", False),
        )
    except KeyError as exc:  # 缺必填键时转为 ProtocolError
        raise ProtocolError(f"Response JSON missing required field: {exc}") from exc  # 报告缺失字段名

    resp.validate()  # 对完整响应对象执行最终不变量验证
    if expected_request_id is not None and resp.request_id != expected_request_id:  # 按需校验响应与发送请求 ID 一致
        raise ProtocolError(f"Response request_id mismatch: got {resp.request_id!r}, expected {expected_request_id!r}")  # 防止错包串流
    if expected_frame_seq is not None and resp.frame_seq != expected_frame_seq:  # 按需校验响应帧序号匹配
        raise ProtocolError(f"Response frame_seq mismatch: got {resp.frame_seq}, expected {expected_frame_seq}")  # 防止过期帧覆盖
    return resp  # 返回完全校验通过的 InferResponse 实例


__all__ = [  # 显式声明模块对外导出的公共符号列表
    "HealthResponse",  # 健康检查响应数据类
    "InferResponse",  # 推理响应数据类
    "decode_infer_response",  # 推理响应 JSON 解码校验函数
    "encode_infer_response",  # 推理响应 JSON 编码函数
    "make_error_payload",  # 标准错误负载构造函数
    "validate_action_chunk",  # 二维动作块校验函数
]
