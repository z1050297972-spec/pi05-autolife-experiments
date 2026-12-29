"""工作站端引擎协议 ``InferenceEngine``、输出载体 ``EngineOutput`` 与纯 CPU ``MockPI05Engine``。

零 ``torch`` / ``lerobot`` 导入，专供协议测试与无 GPU 联调。
"""

from __future__ import annotations  # 延迟求值类型注解，兼容前向引用与联合类型语法

from dataclasses import dataclass  # 引入 dataclass 以轻量定义推理输出载体
import time  # 引入高精度单调时钟与睡眠函数以测量耗时和模拟延迟
from typing import Protocol  # 引入 Protocol 定义鸭子类型推理引擎接口

import numpy as np  # 引入 NumPy 处理动作块数组与图像均值计算

from inference.shared.frame_header import ActionSemantics, ProtocolError  # 复用共享动作语义类型与协议异常定义
from inference.shared.request_codec import InferRequest  # 引入推理请求数据结构以约束引擎输入


@dataclass(slots=True)  # 启用 slots 降低单次推理输出对象的内存开销与属性查找成本
class EngineOutput:
    """推理引擎单次调用返回的动作块与各阶段耗时（ms）。"""

    chunk: np.ndarray  # 动作块数组，形状为 (chunk_size, action_dim)，dtype 为 float32
    preprocess_ms: float  # 预处理耗时（含状态校验、图像转换与 preprocessor），单位 ms
    infer_ms: float  # 模型前向推理核心耗时（纯计算或模拟睡眠），单位 ms
    postprocess_ms: float  # 后处理耗时（含反归一化与张量转 NumPy），单位 ms
    rtc_applied: bool = False


class InferenceEngine(Protocol):  # 定义工作站推理引擎的鸭子类型协议契约
    """``PI05InferenceEngine`` 与 ``MockPI05Engine`` 共同实现的引擎接口。"""

    model_id: str  # 对外上报的模型标识名称
    checkpoint: str  # 本地权重目录或模拟权重 URI
    device: str  # 推理设备标识（如 cuda:0 或 cpu）
    dtype: str  # 模型计算精度字符串（如 bfloat16 或 float32）
    chunk_size: int  # 单次预测返回的动作时间步数
    action_dim: int  # 每个时间步的动作向量维度
    expected_state_dim: int  # 模型期望接收的本体状态向量维度
    has_norm_stats: bool  # 是否已加载标定后的归一化/反归一化统计量
    action_semantics: ActionSemantics  # 动作空间语义标识，决定客户端如何解析动作块
    warmup_done: bool  # 是否已完成启动预热
    expected_state_format: str | None  # 可选的状态布局格式契约标识
    calibration_fingerprint: str | None  # 可选的标定文件指纹，用于一致性校验
    state_q01: tuple[float, ...] | None  # 标定集状态 1% 分位数，用于越界监测
    state_q99: tuple[float, ...] | None  # 标定集状态 99% 分位数，用于越界监测
    num_inference_steps: int | None  # 流匹配去噪推理步数
    rtc_enabled: bool

    def warmup(self) -> float: ...  # 执行预热并返回耗时（ms）
    def infer(self, req: InferRequest) -> EngineOutput: ...  # 对单帧请求执行推理并返回动作块及耗时
    def close(self) -> None: ...  # 释放引擎持有的模型与显存等资源


class MockPI05Engine:  # 纯 CPU 确定性模拟推理引擎实现，免 GPU 与重依赖
    """轻量级纯 CPU 确定性模拟引擎（零 ``torch`` / ``lerobot`` 导入）。"""

    rtc_enabled = False

    def __init__(  # 初始化模拟引擎参数与对外健康检查元数据
        self,
        *,  # 强制后续配置项以关键字参数传入，避免位置传参混淆
        model_id: str = "mock/pi05_base",  # 默认模拟模型标识
        checkpoint: str = "mock://pi05_base",  # 默认虚拟权重路径 URI
        device: str = "cpu",  # 模拟引擎固定运行在 CPU
        dtype: str = "float32",  # 默认使用 float32 精度标识
        chunk_size: int = 50,  # 默认动作块长度为 50 步
        action_dim: int = 32,  # 默认动作维度为 32 维（对齐 pi05_base 填充维度）
        expected_state_dim: int = 32,  # 默认最大/期望状态维度为 32 维
        has_norm_stats: bool = False,  # 默认视为未标定测试模型
        action_semantics: ActionSemantics = "base_uncalibrated_test",  # 默认动作语义为未标定基础测试
        latency_ms: float = 2.0,  # 每次模拟推理的人工延迟（ms）
        expected_state_format: str | None = None,  # 可选的状态格式元数据
        calibration_fingerprint: str | None = None,  # 可选的标定指纹元数据
        state_q01: tuple[float, ...] | None = None,  # 可选的状态 1% 分位数元组
        state_q99: tuple[float, ...] | None = None,  # 可选的状态 99% 分位数元组
        num_inference_steps: int = 10,  # 对外上报的默认去噪步数
    ) -> None:
        self.model_id = model_id  # 记录上报用模型名称
        self.checkpoint = checkpoint  # 记录上报用权重路径
        self.device = device  # 记录上报用设备名
        self.dtype = dtype  # 记录上报用精度名
        self.chunk_size = int(chunk_size)  # 转为 int 并保存动作块步数
        self.action_dim = int(action_dim)  # 转为 int 并保存动作维度
        self.expected_state_dim = int(expected_state_dim)  # 转为 int 并保存期望状态维度
        self.has_norm_stats = bool(has_norm_stats)  # 规范化为布尔值并记录标定状态
        self.action_semantics: ActionSemantics = action_semantics  # 保存动作空间语义标签
        self.latency_ms = max(0.0, float(latency_ms))  # 将模拟延迟钳位为非负浮点数（ms）
        self.warmup_done = False  # 初始状态标记为尚未完成预热
        self.expected_state_format = expected_state_format  # 保存可选状态格式契约
        self.calibration_fingerprint = calibration_fingerprint  # 保存可选标定指纹
        self.state_q01 = None if state_q01 is None else tuple(float(v) for v in state_q01)  # 规范化 q01 为不可变浮点元组
        self.state_q99 = None if state_q99 is None else tuple(float(v) for v in state_q99)  # 规范化 q99 为不可变浮点元组
        self.num_inference_steps = int(num_inference_steps)  # 转为 int 并记录去噪步数

    def warmup(self) -> float:  # 模拟引擎无需编译内核，直接置位预热完成标志
        t0 = time.perf_counter()  # 记录预热起始单调时间（s）
        self.warmup_done = True  # 标记引擎已就绪可接收 /infer 请求
        return (time.perf_counter() - t0) * 1000.0  # 返回预热总耗时（ms）

    def infer(self, req: InferRequest) -> EngineOutput:  # 校验状态维度并生成确定性正弦模拟动作块
        if req.rtc_prefix is not None or req.rtc_delay:
            raise ProtocolError("MockPI05Engine does not support RTC")
        t0 = time.perf_counter()  # 记录预处理计时起点（s）
        if self.has_norm_stats and req.state.shape[0] != self.expected_state_dim:  # 已标定模型要求状态维度严格相等
            raise ProtocolError(  # 抛出协议错误，映射为 HTTP 4xx 响应
                f"Calibrated model expects state dim {self.expected_state_dim}, got {req.state.shape[0]}"  # 报告期望维度与实收维度
            )
        if not self.has_norm_stats and req.state.shape[0] > self.expected_state_dim:  # 未标定模型禁止输入超过上限的状态维度
            raise ProtocolError(  # 抛出协议错误阻断越界状态
                f"State dim {req.state.shape[0]} exceeds max_state_dim {self.expected_state_dim}"  # 报告实收维度与上限
            )
        t_pre = (time.perf_counter() - t0) * 1000.0  # 计算预处理校验耗时（ms）

        t1 = time.perf_counter()  # 记录推理计时起点（s）
        if self.latency_ms > 0.0:  # 仅当配置正延迟时模拟 GPU 阻塞耗时
            time.sleep(self.latency_ms / 1000.0)  # 将毫秒延迟换算为秒并休眠

        head_mean = float(req.images["head"].mean()) / 255.0  # 计算头部相机归一化亮度均值 [0, 1] 作为图像相关扰动
        phase = float(req.frame_seq % 100) * 0.05 + head_mean  # 叠加帧序号周期相位与图像均值保证输出确定且随输入变化
        if self.action_semantics == "canonical_e_star_20d" and self.action_dim == 20:  # 若为双臂 20 维规范动作空间，构造合法位姿+夹爪测试块
            chunk = np.zeros((self.chunk_size, 20), dtype=np.float32)  # 预分配 (chunk_size, 20) float32 零数组
            t_steps = np.linspace(0.0, 1.0, self.chunk_size, dtype=np.float32)  # 生成动作块内归一化时间进度 [0, 1]
            chunk[:, 0] = 0.002 * np.sin(phase + t_steps * np.pi * 0.5)  # 左臂 X 方向施加 2mm 幅度微小正弦平移
            chunk[:, 3] = 1.0  # 左臂 6D 旋转第一列基准向量 e1=[1,0,0]
            chunk[:, 7] = 1.0  # 左臂 6D 旋转第二列基准向量 e2=[0,1,0]，与 e1 正交构成单位旋转
            chunk[:, 9] = 0.045  # 左臂夹爪 1:1 物理开度设为半开 0.045 m (45 mm)
            chunk[:, 10] = 0.002 * np.sin(phase + t_steps * np.pi * 0.5)  # 右臂 X 方向施加 2mm 幅度微小正弦平移
            chunk[:, 13] = 1.0  # 右臂 6D 旋转第一列基准向量 e1=[1,0,0]
            chunk[:, 17] = 1.0  # 右臂 6D 旋转第二列基准向量 e2=[0,1,0]，保证正交合法
            chunk[:, 19] = 0.045  # 右臂夹爪 1:1 物理开度设为半开 0.045 m (45 mm)
        else:  # 非 20 维规范语义下生成通用有界正弦波动作块
            steps = np.linspace(0.0, 1.0, self.chunk_size, dtype=np.float32)[:, None]  # 时间轴向量，形状 (chunk_size, 1) 便于广播
            dims = np.arange(self.action_dim, dtype=np.float32)[None, :]  # 动作维度索引向量，形状 (1, action_dim) 便于广播
            chunk = (0.25 * np.sin(phase + steps * np.pi * 0.5 + dims * 0.1)).astype(np.float32)  # 生成幅度 [-0.25, 0.25] 的 float32 测试动作块
        t_inf = (time.perf_counter() - t1) * 1000.0  # 计算模拟推理阶段总耗时（ms）

        return EngineOutput(chunk=chunk, preprocess_ms=t_pre, infer_ms=t_inf, postprocess_ms=0.05)  # 封装动作块与各阶段耗时（固定 0.05ms 模拟后处理）

    def close(self) -> None:  # 模拟引擎不持有外部资源，空实现以满足协议接口
        return  # 直接返回


__all__ = ["EngineOutput", "InferenceEngine", "MockPI05Engine"]  # 显式导出本模块的公共协议、数据类与模拟引擎
