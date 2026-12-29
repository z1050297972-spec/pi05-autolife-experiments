"""协议 C2 无 pickle 请求数据类 ``InferRequest`` 与二进制帧编解码器。"""

from __future__ import annotations  # 延迟解析类型注解以支持前向引用与联合语法

import json  # 序列化与反序列化二进制帧中的 JSON 请求头
import time  # 使用单调高精度计时器统计请求解码耗时
from dataclasses import dataclass, field  # 定义请求数据类与可变默认字段工厂
from typing import Any, Mapping, Sequence  # 导入通用映射、序列与任意类型注解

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
    pack_envelope_prefix,
    require_strict_int,
    unpack_envelope_header,
)
from inference.shared.response_codec import validate_action_chunk
from policy_contract import ACTION_20D_NAMES
from se3_math.validators import as_real_numeric_array

_RTC_DTYPE = np.dtype("<f4")
MAX_RTC_STEPS = 50


# 校验单路相机输入图像是否为 (224, 224, 3) uint8 RGB 数组并返回内存连续副本
def validate_rgb224_image(image: np.ndarray, camera_name: str = "unknown") -> np.ndarray:
    """Verify an image is a contiguous ``(224, 224, 3) uint8`` RGB numpy array."""
    if not isinstance(image, np.ndarray):  # 拒绝非 NumPy 数组类型的图像输入
        raise ProtocolError(f"Camera '{camera_name}' image must be a numpy ndarray")  # 抛出携带相机名的类型错误
    if image.dtype != np.uint8:  # 像素值必须为 8 位无符号整数 [0, 255]
        raise ProtocolError(f"Camera '{camera_name}' image dtype must be uint8, got {image.dtype}")  # 报告实际错误 dtype
    if image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS):  # 强制形状精确匹配模型输入分辨率
        raise ProtocolError(  # 抛出图像形状不匹配协议错误
            f"Camera '{camera_name}' image shape must be "  # 拼接错误提示前缀与相机名
            f"({IMAGE_HEIGHT}, {IMAGE_WIDTH}, {IMAGE_CHANNELS}), got {image.shape}"  # 列出期望与实际维度
        )
    return np.ascontiguousarray(image, dtype=np.uint8)  # 确保返回 C 连续的 uint8 数组供后续编码


def validate_state_vector(state: np.ndarray | Sequence[float]) -> np.ndarray:
    """Verify state is a finite 1D float32 vector within [1, MAX_STATE_DIM]."""
    try:
        arr = as_real_numeric_array(state, "state", ndim=1, dtype=np.float32)
    except ValueError as exc:
        raise ProtocolError(str(exc)) from exc
    if arr.shape[0] < 1 or arr.shape[0] > MAX_STATE_DIM:
        raise ProtocolError(f"state length must be in [1, {MAX_STATE_DIM}], got {arr.shape[0]}")
    return np.ascontiguousarray(arr, dtype=np.float32)


# 将单路 RGB224 图像按指定编码格式序列化为二进制字节负载
def _encode_image_bytes(
    image_rgb: np.ndarray,  # 输入 RGB 图像数组，形状 (224, 224, 3)
    encoding: ImageEncoding,  # 目标编码格式（raw_rgb224 或 jpeg_q90）
    camera_name: str,  # 相机名，仅用于错误上下文提示
    jpeg_quality: int = JPEG_QUALITY,  # JPEG 编码质量因子 [0, 100]
) -> bytes:
    arr = validate_rgb224_image(image_rgb, camera_name=camera_name)  # 编码前先保证形状、dtype 与连续性
    if encoding == "raw_rgb224":  # 无损原始 RGB 字节流分支
        raw = arr.tobytes()  # 直接导出连续内存原始字节
        if len(raw) != RAW_RGB224_BYTES:  # 防御性核对导出长度等于 224*224*3
            raise ProtocolError(f"Camera '{camera_name}' raw byte size mismatch: {len(raw)} != {RAW_RGB224_BYTES}")  # 报告字节数异常
        return raw  # 返回原始像素字节
    if encoding == "jpeg_q90":
        import cv2

        bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
        ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)])  # 按指定质量压缩为 JPEG
        if not ok or buf is None or buf.size == 0:  # 检查编码器是否成功产出非空缓冲
            raise ProtocolError(f"Failed to JPEG-encode camera '{camera_name}'")  # 报告编码失败
        payload = buf.tobytes()  # 将一维编码缓冲转为不可变 bytes
        if len(payload) > MAX_JPEG_BYTES_PER_CAMERA:  # 防止高噪图像超出单路 JPEG 容量上限
            raise ProtocolError(  # 返回 413 Payload Too Large 错误
                f"Camera '{camera_name}' JPEG size {len(payload)} exceeds limit {MAX_JPEG_BYTES_PER_CAMERA}",  # 记录实际与阈值字节数
                status_code=413,  # 指定 HTTP 负载过大状态码
            )
        return payload  # 返回 JPEG 字节负载
    raise ProtocolError(f"Unsupported image_encoding: {encoding!r}")  # 拒绝未知编码格式


# 将单路图像字节负载按编码格式解码还原为 (224, 224, 3) uint8 RGB 数组
def _decode_image_bytes(data: bytes, encoding: ImageEncoding, camera_name: str) -> np.ndarray:
    if encoding == "raw_rgb224":  # 无损原始 RGB 字节解码分支
        if len(data) != RAW_RGB224_BYTES:  # 严格核对载荷长度避免 reshape 越界或残缺
            raise ProtocolError(f"Camera '{camera_name}' raw payload size {len(data)} != expected {RAW_RGB224_BYTES}")  # 报告长度不符
        return np.frombuffer(data, dtype=np.uint8).reshape(IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS).copy()  # 重塑并拷贝为可写独立数组
    if encoding == "jpeg_q90":
        import cv2

        if len(data) == 0:
            raise ProtocolError(f"Camera '{camera_name}' JPEG payload is empty")  # 报告空负载错误
        if len(data) > MAX_JPEG_BYTES_PER_CAMERA:  # 解码前先行限流以防解压炸弹或超限帧
            raise ProtocolError(  # 返回 413 Payload Too Large 错误
                f"Camera '{camera_name}' JPEG payload {len(data)} exceeds limit {MAX_JPEG_BYTES_PER_CAMERA}",  # 记录实际与上限字节数
                status_code=413,  # 指定 HTTP 负载过大状态码
            )
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)  # 从字节缓冲解码为三通道 BGR 图像
        if bgr is None:  # OpenCV 对损坏码流返回 None
            raise ProtocolError(f"Camera '{camera_name}' JPEG data is corrupted or unreadable")  # 报告图像损坏
        if bgr.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS) or bgr.dtype != np.uint8:  # 防止伪造尺寸或异常位深 JPEG
            raise ProtocolError(  # 抛出解码后维度/类型不匹配错误
                f"Camera '{camera_name}' decoded JPEG shape {bgr.shape} / dtype {bgr.dtype} "  # 报告实际解码属性
                f"does not match ({IMAGE_HEIGHT}, {IMAGE_WIDTH}, {IMAGE_CHANNELS}) uint8"  # 列出期望的 RGB224 规范
            )
        return np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), dtype=np.uint8)  # 转回 RGB 并保证连续 uint8 内存布局
    raise ProtocolError(f"Unsupported image_encoding: {encoding!r}")  # 拒绝未知编码格式


# 使用 slots 降低请求对象内存开销与属性查找延迟
@dataclass(slots=True)
class InferRequest:  # 客户端与工作站服务端之间传递的已校验推理请求对象
    """Validated inference request passed between client and server."""

    request_id: str  # 单次请求的唯一标识符（非空且不超过 128 字符）
    frame_seq: int  # 单调递增帧序号（>= 0）
    client_ts_ns: int  # 客户端发起请求的纳秒时间戳（> 0）
    image_encoding: ImageEncoding  # 三路图像统一的二进制编码方式
    task: str  # 自然语言任务描述指令
    state: np.ndarray  # 一维 float32 机器人本体状态向量
    images: dict[str, np.ndarray]  # keys: CAMERA_NAMES, values: (224,224,3) uint8 RGB（键为三路固定相机名，值为 RGB224 数组）
    camera_timestamps_ns: dict[str, int] = field(default_factory=dict)  # 各路相机独立采集纳秒时间戳映射
    protocol_version: str = PROTOCOL_VERSION  # 请求所属协议版本号
    decode_ms: float = 0.0  # 服务端解码本帧耗时（毫秒），仅解码路径填充
    rtc_prefix: np.ndarray | None = None  # 已换至本次起点的双手物理动作，未归一化
    rtc_delay: int = 0

    # 全面校验请求元字段、状态向量、三路相机图像与时间戳合法性并规范化字段
    def validate(self) -> None:
        if self.protocol_version != PROTOCOL_VERSION:  # 仅接受完全匹配的协议版本
            raise ProtocolError(f"Unsupported protocol_version {self.protocol_version!r}; expected {PROTOCOL_VERSION!r}")  # 拒绝版本不兼容请求
        if not isinstance(self.request_id, str) or not self.request_id.strip() or len(self.request_id) > MAX_REQUEST_ID_LEN:  # 检查 request_id 非空白且未超长
            raise ProtocolError("request_id must be a non-empty string (<= 128 chars)")  # 抛出 request_id 非法错误
        self.frame_seq = require_strict_int(self.frame_seq, "frame_seq", min_val=0)
        self.client_ts_ns = require_strict_int(self.client_ts_ns, "client_ts_ns", min_val=1)
        if self.image_encoding not in VALID_IMAGE_ENCODINGS:  # 编码格式须属于白名单集合
            raise ProtocolError(f"image_encoding must be one of {VALID_IMAGE_ENCODINGS}, got {self.image_encoding!r}")  # 报告未知编码
        if not isinstance(self.task, str) or not self.task.strip() or len(self.task) > MAX_TASK_LEN:  # 任务指令须非空白且未超过字符上限
            raise ProtocolError(f"task must be a non-empty string (<= {MAX_TASK_LEN} chars)")  # 报告非法任务文本

        self.state = validate_state_vector(self.state)  # 校验并规范化状态向量为连续 float32
        steps = 0
        if self.rtc_prefix is not None:
            prefix = self.rtc_prefix
            if not isinstance(prefix, np.ndarray) or prefix.dtype != np.float32:
                raise ProtocolError("rtc_prefix must be a float32 ndarray")
            if prefix.ndim != 2 or prefix.shape[1] != len(ACTION_20D_NAMES):
                raise ProtocolError(f"rtc_prefix must have shape (H, {len(ACTION_20D_NAMES)}), got {prefix.shape}")
            steps = require_strict_int(prefix.shape[0], "rtc_prefix_steps", min_val=1, max_val=MAX_RTC_STEPS)
            self.rtc_prefix = validate_action_chunk(prefix)
        self.rtc_delay = require_strict_int(self.rtc_delay, "rtc_delay", min_val=0, max_val=steps)
        if not isinstance(self.images, Mapping):  # images 字段必须为映射容器
            raise ProtocolError("images must be a mapping of camera_name -> ndarray")  # 拒绝非映射类型
        actual_keys, expected_keys = set(self.images.keys()), set(CAMERA_NAMES)  # 比较实际相机键集合与协议要求集合
        if actual_keys != expected_keys:  # 要求三路相机不多不少完全对齐
            raise ProtocolError(  # 抛出缺键或多余键的详细诊断信息
                f"images must contain exact camera keys {list(CAMERA_NAMES)} "  # 列出期望的相机名列表
                f"(missing={sorted(expected_keys - actual_keys)}, extra={sorted(actual_keys - expected_keys)})"  # 分别展示缺失与多余键
            )
        self.images = {cam: validate_rgb224_image(self.images[cam], camera_name=cam) for cam in CAMERA_NAMES}  # 按固定顺序逐路校验图像并重建连续字典
        validated_ts: dict[str, int] = {}  # 保存规范化后的各路相机纳秒时间戳
        for cam in CAMERA_NAMES:
            ts_val = self.camera_timestamps_ns.get(cam, self.client_ts_ns)
            validated_ts[cam] = require_strict_int(ts_val, f"camera_timestamps_ns[{cam!r}]", min_val=1)
        self.camera_timestamps_ns = validated_ts  # 写回已校验时间戳字典


# 将 InferRequest 编码为不含 pickle 的二进制帧（前缀 + JSON 头 + 三路图像字节流）
def encode_infer_request(req: InferRequest, *, jpeg_quality: int = JPEG_QUALITY) -> bytes:
    """Serialize an ``InferRequest`` into the binary wire envelope (zero pickle)."""
    req.validate()  # 序列化前先执行完整字段与数组校验
    camera_meta: list[dict[str, Any]] = []  # 收集写入 JSON 头的各路图像元数据
    blobs: list[bytes] = []  # 按 CAMERA_NAMES 顺序暂存各路编码图像字节
    for cam in CAMERA_NAMES:  # 依固定协议顺序依次编码三路图像
        blob = _encode_image_bytes(req.images[cam], encoding=req.image_encoding, camera_name=cam, jpeg_quality=jpeg_quality)  # 编码单路图像
        blobs.append(blob)  # 追加图像字节块以备零冗余拼接
        camera_meta.append({  # 登记该路图像在帧体中的元数据描述符
            "name": cam,  # 相机名称标识
            "encoding": req.image_encoding,  # 单路图像编码格式
            "shape": [IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS],  # 声明解码后的期望像素维度
            "byte_length": len(blob),  # 当前图像字节块在负载中的精确长度
            "ts_ns": int(req.camera_timestamps_ns[cam]),  # 当前图像采集纳秒时间戳
        })

    header_obj = {  # 组装协议 C2 JSON 请求头字典
        "protocol_version": req.protocol_version,  # 协议版本号
        "request_id": req.request_id,  # 请求唯一 ID
        "frame_seq": int(req.frame_seq),  # 帧序号
        "client_ts_ns": int(req.client_ts_ns),  # 客户端发送纳秒时间戳
        "image_encoding": req.image_encoding,  # 三路统一图像编码方式
        "task": req.task,  # 自然语言任务文本
        "state": [float(x) for x in req.state.tolist()],  # 机器人状态向量转为标准 Python float 列表
        "cameras": camera_meta,  # 三路相机元数据列表
    }
    if req.rtc_prefix is not None:
        # 三路图像后追加小端 float32，旧服务端会拒绝多余尾部，避免静默忽略 RTC。
        header_obj["rtc_prefix_steps"] = req.rtc_prefix.shape[0]
        header_obj["rtc_delay"] = req.rtc_delay
        blobs.append(req.rtc_prefix.astype(_RTC_DTYPE, copy=False).tobytes())
    try:  # 捕获 NaN/Inf 等导致 JSON 序列化失败的异常
        header_bytes = json.dumps(header_obj, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")  # 紧凑 UTF-8 编码并禁止 NaN/Inf
    except ValueError as exc:  # 将值错误包装为协议异常
        raise ProtocolError(f"Failed to serialize request header: {exc}") from exc  # 向上抛出序列化失败错误

    if len(header_bytes) > MAX_HEADER_BYTES:  # 校验 JSON 头长度未超出协议上限
        raise ProtocolError(f"Header length {len(header_bytes)} exceeds limit {MAX_HEADER_BYTES}", status_code=413)  # 返回 413 头部超限
    total_len = _PREFIX_SIZE + len(header_bytes) + sum(len(b) for b in blobs)  # 计算整个二进制帧总字节长度
    if total_len > MAX_PAYLOAD_BYTES:  # 校验总帧长未超过协议负载上限
        raise ProtocolError(f"Payload size {total_len} exceeds limit {MAX_PAYLOAD_BYTES}", status_code=413)  # 返回 413 总负载超限
    return b"".join([pack_envelope_prefix(len(header_bytes)), header_bytes, *blobs])  # 拼接固定前缀、JSON 头与全部图像块


# 解析并严格校验 POST /infer 收到的二进制帧负载，返回 InferRequest
def decode_infer_request(payload: bytes) -> InferRequest:
    """Parse and strictly validate a binary ``POST /infer`` wire envelope."""
    t0 = time.perf_counter()  # 记录解码起始时间以计算 decode_ms
    header, view, offset = unpack_envelope_header(payload)  # 校验帧前缀并解析 JSON 头与图像区起始偏移
    total_len = len(payload)  # 缓存帧总长度用于后续边界检查
    image_encoding = header.get("image_encoding")  # 提取声明的图像编码格式
    if image_encoding not in VALID_IMAGE_ENCODINGS:  # 拒绝不受支持的编码标识
        raise ProtocolError(f"Invalid image_encoding {image_encoding!r}; expected one of {VALID_IMAGE_ENCODINGS}")  # 报告非法编码
    cameras_meta = header.get("cameras")  # 提取相机描述符数组
    if not isinstance(cameras_meta, list) or len(cameras_meta) != len(CAMERA_NAMES):  # 必须恰好包含全部三路相机描述
        raise ProtocolError(f"cameras must be a list of exactly {len(CAMERA_NAMES)} camera descriptors")  # 报告描述符数量错误

    images: dict[str, np.ndarray] = {}  # 存放解码后的三路 RGB224 图像
    camera_timestamps_ns: dict[str, int] = {}  # 存放校验后的各路相机时间戳
    seen_names: set[str] = set()  # 跟踪已出现相机名以防止重复覆盖
    for idx, desc in enumerate(cameras_meta):  # 按元数据顺序切片并解码每路图像
        if not isinstance(desc, dict):  # 每项描述符必须为 JSON 对象
            raise ProtocolError(f"cameras[{idx}] descriptor must be an object")  # 报告非法描述符类型
        cam_name = desc.get("name")  # 读取当前描述符的相机名
        if cam_name not in CAMERA_NAMES:  # 仅允许白名单相机名称
            raise ProtocolError(f"Unknown camera name {cam_name!r}")  # 报告未知相机名
        if cam_name in seen_names:  # 禁止同一相机名在请求头中重复出现
            raise ProtocolError(f"Duplicate camera name {cam_name!r}")  # 报告重复相机名
        seen_names.add(cam_name)  # 登记已处理的相机名
        if desc.get("encoding", image_encoding) != image_encoding:  # 单路编码须与请求级 encoding 一致
            raise ProtocolError(f"Camera '{cam_name}' encoding {desc.get('encoding')!r} != request encoding {image_encoding!r}")  # 报告编码冲突
        if desc.get("shape") != [IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS]:  # 声明的像素形状必须等于 [224, 224, 3]
            raise ProtocolError(  # 抛出形状声明错误
                f"Camera '{cam_name}' declared shape {desc.get('shape')!r} != [{IMAGE_HEIGHT}, {IMAGE_WIDTH}, {IMAGE_CHANNELS}]"  # 列出实际与期望形状
            )
        byte_length = require_strict_int(desc.get("byte_length"), f"cameras[{cam_name}].byte_length", min_val=1)
        if offset + byte_length > total_len:
            raise ProtocolError(
                f"Truncated image data for camera '{cam_name}': need {byte_length} bytes at offset {offset}, total={total_len}"
            )
        cam_ts = require_strict_int(
            desc.get("ts_ns", header.get("client_ts_ns")),
            f"cameras[{cam_name}].ts_ns",
            min_val=1,
        )
        camera_timestamps_ns[cam_name] = cam_ts
        raw_slice = bytes(view[offset : offset + byte_length])  # 从 memoryview 按偏移切片提取单路图像字节
        offset += byte_length  # 前进游标至下一路图像起始位置
        images[cam_name] = _decode_image_bytes(raw_slice, encoding=image_encoding, camera_name=cam_name)  # 解码图像字节为 RGB224 数组

    rtc_prefix = None
    if any(key.startswith("rtc_") and key not in ("rtc_prefix_steps", "rtc_delay") for key in header):
        raise ProtocolError("Unsupported RTC request field")
    if "rtc_prefix_steps" in header:
        if "rtc_delay" not in header:
            raise ProtocolError("rtc_prefix_steps requires rtc_delay")
        steps = require_strict_int(header["rtc_prefix_steps"], "rtc_prefix_steps", min_val=1, max_val=MAX_RTC_STEPS)
        size = steps * len(ACTION_20D_NAMES) * _RTC_DTYPE.itemsize
        if total_len - offset != size:
            raise ProtocolError(f"rtc_prefix requires {size} bytes, got {total_len - offset}")
        rtc_prefix = np.frombuffer(view[offset:], dtype=_RTC_DTYPE).reshape(steps, len(ACTION_20D_NAMES)).astype(np.float32)
        offset += size

    if offset != total_len:  # 严禁帧尾存在未声明的多余脏字节
        raise ProtocolError(f"Trailing unexpected bytes in payload: consumed {offset}, total {total_len}")  # 报告末尾多余字节

    req = InferRequest(  # 构造待终检的推理请求对象
        protocol_version=header["protocol_version"],  # 传入已校验的协议版本
        request_id=header.get("request_id", ""),  # 读取请求唯一标识，缺失置空交由 validate 报错
        # frame_seq 已在 req.validate() 内做严格非负整数校验
        frame_seq=header.get("frame_seq"),  # type: ignore[arg-type]
        # client_ts_ns 已在 req.validate() 内做严格正整数校验
        client_ts_ns=header.get("client_ts_ns"),  # type: ignore[arg-type]
        image_encoding=image_encoding,  # 传入已校验的图像编码
        task=header.get("task", ""),  # 读取任务文本，缺失交由 validate 报错
        # state 缺失或非法时会由 validate_state_vector 立即抛出 ProtocolError
        state=validate_state_vector(header.get("state")),  # type: ignore[arg-type]
        images=images,  # 填入解码完成的三路图像字典
        camera_timestamps_ns=camera_timestamps_ns,  # 填入各路相机纳秒时间戳字典
        rtc_prefix=rtc_prefix,
        rtc_delay=header.get("rtc_delay", 0),
        decode_ms=(time.perf_counter() - t0) * 1000.0,  # 计算总解码耗时并换算为毫秒
    )
    req.validate()  # 执行最终不变量复核以确保返回对象完全合法
    return req  # 返回已校验的 InferRequest 实例


__all__ = [  # 显式声明模块对外导出的公共符号列表
    "MAX_RTC_STEPS",
    "InferRequest",  # 推理请求数据类
    "decode_infer_request",  # 二进制帧请求解码函数
    "encode_infer_request",  # 二进制帧请求编码函数
    "validate_rgb224_image",  # RGB224 图像校验函数
    "validate_state_vector",  # 状态向量校验函数
]
