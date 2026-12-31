"""无锁链式 OS 信号安装/恢复与 ``SyncInferenceClient`` 同步与 RTC 闭环推理主控循环。

严格零 ``torch`` / ``lerobot`` / ``aiohttp`` / ``pickle`` 依赖；网络传输委托给 ``C2HttpTransport``，
所有运动经 ``robot_safety`` C1 ``SafeMotionExecutor`` Fail-Closed 执行。
"""

from __future__ import annotations  # 启用注解延迟求值，支持前向引用与联合类型语法

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import math
import logging  # 引入日志模块记录连接、延迟、断连与急停事件
from pathlib import Path
import signal  # 引入 OS 信号模块处理 SIGINT/SIGTERM 安全停机
import threading  # 引入线程原语（主线程检查、停止事件与急停互斥锁）
import time  # 引入时钟模块用于耗时统计、节拍控制与时间戳刷新
from typing import Any, Callable  # 引入通用对象与回调类型标注
import uuid  # 引入 UUID 模块生成 8 位会话短标识

import numpy as np  # 引入 NumPy 计算动作值域与延迟均值统计

from inference.robot.camera_image import CameraCaptureError  # 导入相机采集失败异常类型
from inference.robot.client_config import ClientConfig, SessionSummary  # 导入客户端配置与会话汇总数据结构
from inference.robot.heartbeat import HeartbeatWatchdog  # 导入后台 HTTP 心跳看门狗线程
from inference.robot.http_transport import C2HttpTransport, HttpTransportError  # 导入 C2 HTTP 传输客户端与传输异常
from inference.robot.mock_camera import MockCameraRig  # 导入模拟相机类以阻止实机模式误绑 Mock 相机
from inference.robot.ood_gates import check_health_contract, check_initial_state, check_response_contract  # 导入健康契约、初态 OOD 与响应契约门禁
from inference.robot.safety_adapter import SafetyAPI  # 导入安全层接口适配器类型
from inference.robot.shm_camera import CameraFrameBundle, CameraRig, VirtualizingCameraRig  # 导入共享内存相机组协议与虚拟相机包装器
from inference.robot.state_encoder import CANONICAL_STATE_FORMATS, observation_to_state_vector
from inference.robot.telemetry_logger import RolloutLogger, RolloutStats  # 导入 JSONL 会话与帧遥测记录器
from policy_contract import (
    ACTION_20D_NAMES, ARM_OFFSETS, CANONICAL_TABLE_STATE_FORMAT, EXPECTED_ACTION_SEMANTICS,
    STATE_20D_NAMES, apply_action_20d_to_autolife_wrists, reanchor_action_chunk_20d,
)
from se3_math import pose_to_se3, se3_error
from inference.shared.frame_header import PROTOCOL_VERSION, ProtocolError  # 导入客户端与服务端共享的协议版本号常量
from inference.shared.log_writer import request_id_for_frame
from inference.shared.request_codec import InferRequest  # 导入推理请求数据契约类
from inference.shared.response_codec import HealthResponse, InferResponse  # 导入健康检查与推理响应数据契约类

_LOGGER = logging.getLogger("inference.client")  # 获取推理客户端统一日志记录器


def install_client_signal_handlers(  # 安装 SIGINT/SIGTERM 无锁链式信号处理器
    enabled: bool, on_signal: Callable[[str], None]  # 是否启用安装及信号触发时执行的无锁回调
) -> dict[int, Any]:  # 返回 {signum: 原处理器} 供退出时精确还原
    """为 SIGINT/SIGTERM 安装严格无锁的链式处理器，返回原处理器以便还原。"""
    if not enabled or threading.current_thread() is not threading.main_thread():  # 仅在启用且处于主线程时注册信号处理器
        return {}  # 非主线程或禁用时返回空映射避免 ValueError
    previous: dict[int, Any] = {}  # 保存被替换前的原始信号处理器映射

    def _make_handler(prev_handler: Any) -> Callable[[int, Any], None]:  # 闭包捕获原处理器以构造链式回调
        def _handler(signum: int, frame: Any) -> None:  # 实际响应 OS 信号的中断处理函数
            on_signal(f"signal:{signal.Signals(signum).name}")  # 先以无锁方式标记信号停机原因并通知执行器
            if callable(prev_handler):  # 若此前存在可调用处理器则按链式语义继续透传
                prev_handler(signum, frame)  # 调用原信号处理器
            elif signum == signal.SIGINT and prev_handler is signal.default_int_handler:  # 若原为默认 SIGINT 行为则补抛 KeyboardInterrupt
                raise KeyboardInterrupt  # 保持 Ctrl-C 的标准 Python 中断语义

        return _handler  # 返回生成的链式处理器闭包

    for sig in (signal.SIGINT, signal.SIGTERM):  # 仅接管中断（SIGINT）与终止（SIGTERM）两类停机信号
        try:  # 防护受限运行环境或平台差异导致的信号注册异常
            prev = signal.getsignal(sig)  # 读取当前已安装的信号处理器
            previous[sig] = prev  # 记录原处理器以便 teardown 阶段还原
            signal.signal(sig, _make_handler(prev))  # 注册链式处理器
        except (OSError, ValueError):  # 忽略无法设置信号的环境异常
            pass  # 跳过该信号而不阻断启动
    return previous  # 返回已记录的原处理器映射


def restore_client_signal_handlers(previous: dict[int, Any]) -> None:  # 恢复此前保存的原始信号处理器
    """还原 ``install_client_signal_handlers`` 返回的原处理器。"""
    for sig, handler in previous.items():  # 遍历此前接管的信号及对应原处理器
        try:  # 忽略退出阶段非主线程或非法信号句柄异常
            signal.signal(sig, handler)  # 写回原始信号处理器
        except (OSError, ValueError):  # 捕获系统或线程限制引发的异常
            pass  # 尽力恢复，避免掩盖主流程退出状态


def _validate_executor_binding(config: ClientConfig, executor: Any, camera_rig: CameraRig) -> None:  # 校验客户端配置与执行器/相机绑定安全性
    """构造边界上强制执行器模式/活动臂一致、虚拟相机绑定一致、dry_run 后端只读、实机禁用 Mock 相机。"""
    is_vc_rig = isinstance(camera_rig, VirtualizingCameraRig)
    if bool(config.virtual_camera) != is_vc_rig:
        raise ValueError(
            f"ClientConfig.virtual_camera={config.virtual_camera!r} does not match camera_rig={type(camera_rig).__name__}"
        )
    exec_cfg = getattr(executor, "config", None)  # 获取执行器内嵌配置以核对契约一致性
    if exec_cfg is not None:  # 若执行器暴露配置对象则逐项校验模式与活动臂
        ex_mode = getattr(exec_cfg, "mode", None)  # 读取执行器运行模式字段（可能是枚举或字符串）
        ex_mode_str = str(ex_mode.value if hasattr(ex_mode, "value") else ex_mode).strip().lower()  # 规范化为小写模式名便于比较
        if ex_mode_str != str(config.mode).strip().lower():  # 客户端与执行器模式不一致时拒绝启动
            raise ValueError(f"ClientConfig.mode={config.mode!r} does not match executor.config.mode={ex_mode_str!r}")  # 报告双方模式差异
        ex_arms = getattr(exec_cfg, "active_arms", None)  # 读取执行器配置的活动臂列表
        if ex_arms is not None and tuple(ex_arms) != tuple(config.active_arms):  # 活动臂集合必须完全匹配以防误动未授权臂
            raise ValueError(f"ClientConfig.active_arms={config.active_arms!r} does not match executor.config.active_arms={tuple(ex_arms)!r}")  # 报告活动臂不匹配
    ex_backend = getattr(executor, "backend", None)  # 读取执行器底层机器人后端对象
    if ex_backend is not None:  # 若暴露后端属性则核查只读与实机相机安全约束
        if config.mode == "dry_run" and not bool(getattr(ex_backend, "is_read_only", True)):  # dry_run 模式严禁连接可写实机后端
            raise ValueError("Refusing dry_run client with writable robot backend")  # 阻断潜在意外实机运动
        raw_cam: Any = camera_rig
        while hasattr(raw_cam, "base_rig"):
            raw_cam = raw_cam.base_rig
        if config.mode != "dry_run" and not bool(getattr(ex_backend, "is_mock", True)) and isinstance(raw_cam, MockCameraRig):  # 实机非 Mock 后端严禁使用模拟相机闭环
            raise ValueError("Refusing live real-robot execution with MockCameraRig")  # 阻断盲动风险


@dataclass
class _Frame:
    req: InferRequest
    anchor: Any
    bundle: CameraFrameBundle
    started: float
    capture_ms: float
    frame_paths: dict[str, dict[str, str]]


class SyncInferenceClient:
    """单执行器客户端。RTC 只将 HTTP 请求移到后台，运动和观测始终在控制线程。"""

    def __init__(  # 初始化同步推理客户端并校验配置与绑定关系
        self,  # 客户端实例自身
        config: ClientConfig,  # 推理客户端完整配置
        *,  # 以下均为关键字专用依赖注入参数
        camera_rig: CameraRig,  # 同步多视角相机采集组
        executor: Any,  # C1 安全运动执行器实例
        safety_api: SafetyAPI | None = None,  # 新命名安全层适配接口
        stage5_api: SafetyAPI | None = None,  # 向后兼容的旧命名安全层适配接口
        http_client: Any | None = None,  # 可选外部注入 HTTP 客户端（便于测试替身）
    ) -> None:  # 构造方法无返回值
        resolved_api = safety_api if safety_api is not None else stage5_api  # 优先使用 safety_api，兼容回退 stage5_api
        if resolved_api is None:  # 必须注入安全层适配接口以落实 Fail-Closed
            raise TypeError("SyncInferenceClient requires safety_api (or stage5_api)")  # 缺失安全 API 时立即报错
        config.validate()  # 构造期先校验配置参数完整性与范围合法性
        if config.rtc_enabled and not resolved_api.is_real_safety:
            raise ValueError("RTC requires robot_safety")
        if config.adaptive_substeps and not resolved_api.is_real_safety:
            raise ValueError("Adaptive substeps require robot_safety")
        self._dynamic_e = getattr(getattr(executor, "config", None), "dynamic_e", False)
        if self._dynamic_e and (not resolved_api.is_real_safety or config.state_format not in CANONICAL_STATE_FORMATS):
            raise ValueError("Dynamic E requires robot_safety and a canonical table state.")
        self._geometry: dict[str, Any] = {}
        if self._dynamic_e:
            table = executor.config.T_base_from_table
            if table is not None and not np.array_equal(table, config.T_base_from_table):
                raise ValueError("Dynamic E requires identical table calibration for state and clearance.")
        _validate_executor_binding(config, executor, camera_rig)  # 构造期核对执行器模式、活动臂及后端/相机安全组合

        self.config = config  # 保存已校验的客户端配置
        self.camera_rig = camera_rig  # 保存相机组句柄
        self.executor = executor  # 保存安全运动执行器句柄
        self.safety_api = resolved_api  # 保存规范命名安全接口
        self.stage5_api = resolved_api  # 保留兼容别名指向同一安全接口
        self._transport = C2HttpTransport(  # 初始化无 pickle 的 C2 HTTP 推理传输层
            server_url=config.server_url,  # 工作站推理服务根地址
            token=config.token,  # 可选 Bearer 鉴权令牌
            connect_timeout_s=config.connect_timeout_s,  # TCP 连接超时（秒）
            read_timeout_s=config.read_timeout_s,  # 推理响应读取超时（秒）
            write_timeout_s=config.write_timeout_s,  # 请求体上传写入超时（秒）
            health_timeout_s=config.health_timeout_s,  # 健康检查端点超时（秒）
            http_client=http_client,  # 透传可选自定义 HTTP 客户端
        )
        self._session_id = config.session_id or uuid.uuid4().hex[:16]
        self._active_frame_seq = 0
        self._stop_event = threading.Event()  # 跨线程共享的停机信号事件
        self._stop_reason: str | None = None  # 锁存的首个停机/急停原因字符串
        self._signal_stop_reason: str | None = None  # OS 信号处理器无锁写入的停机原因
        self._estop_lock = threading.Lock()  # 保护停机原因锁存、急停触发与日志落盘的互斥锁
        self._logger: RolloutLogger | None = None  # 运行期遥测记录器句柄（未配置 log_dir 时为 None）

    def _should_stop(self) -> bool:  # 统一判定控制循环是否应立即停止
        return self._signal_stop_reason is not None or self._stop_event.is_set() or self.executor.is_estopped  # 任一信号、停机事件或执行器急停均触发退出

    def _trigger_fail_closed(self, reason: str, *, frame_seq: int = 0, error_type: str | None = None, detail: str | None = None) -> None:  # 线程安全地锁存停机原因并触发 Fail-Closed 急停
        with self._estop_lock:  # 持锁避免心跳线程与主线程并发交错触发急停日志
            if self._stop_reason is None:  # 仅保留最早出现的根因，避免被后续次生异常覆盖
                self._stop_reason = reason  # 记录首因字符串
            self._stop_event.set()  # 置位停止事件通知主循环与辅助逻辑退出
            try:  # 保护急停下发异常，确保后续日志落盘仍可继续
                self.executor.trigger_estop(reason)  # 命令安全执行器立即进入急停锁定态
            except Exception:  # 记录急停回调自身抛出的异常
                _LOGGER.exception("Exception while invoking executor.trigger_estop(%r)", reason)  # 输出异常堆栈辅助排障
            if self._logger is not None:  # 若启用会话日志则同步写入急停事件记录
                try:  # 避免日志 I/O 失败反向打断急停链路
                    self._logger.log_estop(reason=reason, frame_seq=frame_seq, error_type=error_type, detail=detail)  # 写入结构化 estop 记录
                except Exception:  # 捕获日志写入异常
                    _LOGGER.exception("Failed to write estop event to session.jsonl")  # 记录日志落盘失败告警

    def _fail_on_exception(self, prefix: str, exc: BaseException, *, frame_seq: int = 0) -> None:  # 将捕获的异常格式化后转发至急停处理
        self._trigger_fail_closed(  # 统一执行 Fail-Closed 急停与日志记录
            f"{prefix}:{type(exc).__name__}:{exc}", frame_seq=frame_seq, error_type=type(exc).__name__, detail=str(exc)  # 组装含阶段前缀、异常类名与消息的停机详情
        )

    def _on_signal(self, reason: str) -> None:  # 严格无锁的信号回调（严禁获取 _estop_lock 防死锁）
        if self._signal_stop_reason is None:  # 保留首次 OS 信号停机原因
            self._signal_stop_reason = reason  # 原子引用赋值标记信号来源
        req_fn = getattr(self.executor, "request_estop_from_signal", None)  # 获取执行器提供的信号安全急停请求钩子
        if callable(req_fn):  # 若执行器支持异步信号急停则立即置位
            req_fn(reason)  # 无锁通知执行器尽快刹车停机

    def _install_signals(self) -> dict[int, Any]:  # 根据配置安装客户端信号处理器
        return install_client_signal_handlers(self.config.install_signal_handlers, self._on_signal)  # 委托模块级链式信号安装函数

    # 静态辅助封装：退出时还原原始 OS 信号处理器
    @staticmethod
    def _restore_signals(previous: dict[int, Any]) -> None:  # 恢复此前保存的信号处理器字典
        restore_client_signal_handlers(previous)  # 委托模块级信号还原函数

    def check_health(self) -> HealthResponse:  # 查询远端推理服务健康状态与模型契约
        return self._transport.check_health()  # 委托 C2 HTTP 传输层执行 /health 请求

    def request_inference(self, req: InferRequest) -> tuple[InferResponse, float, int]:  # 向服务端发送单帧推理请求
        return self._transport.request_inference(req)  # 返回 (推理响应, 往返延迟 ms, 请求载荷字节数)

    def run(self) -> SessionSummary:  # 运行完整推理会话主入口
        """完整会话：预检 → 同步滚动推理主循环 → 资源释放与汇总。"""
        prev_signals = self._install_signals()  # 最先接管中断信号并备份原处理器
        watchdog: HeartbeatWatchdog | None = None  # 初始化后台心跳看门狗引用，便于 finally 安全停止
        stats = RolloutStats()  # 初始化本次会话统计聚合对象
        try:
            if self.config.log_dir is not None:
                log_dir = Path(self.config.log_dir)
                if (log_dir / "session.jsonl").exists():
                    log_dir /= self._session_id
                self._logger = RolloutLogger(
                    log_dir, save_frames=self.config.save_frames, stats=stats,
                    on_write_error=lambda seq, exc: self._fail_on_exception("logger_step_failed", exc, frame_seq=seq),
                )
                _LOGGER.info("Session %s recording to %s", self._session_id, self._logger.log_dir)
            health = self._preflight()
            if health is not None and self.config.heartbeat_interval_s > 0.0:  # 配置正心跳周期时启动后台断连监控线程
                watchdog = HeartbeatWatchdog(  # 构造独立心跳看门狗实例
                    server_url=self._transport.base_url,  # 监控的服务端根地址
                    token=self.config.token,  # 携带鉴权令牌访问健康端点
                    interval_s=self.config.heartbeat_interval_s,  # 心跳探活间隔（秒）
                    timeout_s=self.config.health_timeout_s,  # 单次心跳超时上限（秒）
                    max_failures=self.config.max_consecutive_timeouts,  # 连续超时多少次判定失联
                    on_failure=lambda reason: self._trigger_fail_closed(reason, frame_seq=self._active_frame_seq, error_type="HeartbeatLost"),  # 失联立即回调触发急停
                )
                watchdog.start()  # 启动守护心跳线程

            if health is not None and not self._should_stop():
                if self._logger is not None and self.config.video_fps > 0:
                    self._logger.start_video(self.camera_rig, self.config.video_fps)
                self._control_loop(health, stats)
            if self._signal_stop_reason is not None:  # 若主循环因 OS 信号退出则补齐正式急停锁存与日志
                self._trigger_fail_closed(  # 持锁写入信号停机原因并同步触发执行器急停
                    self._signal_stop_reason, frame_seq=self._active_frame_seq, error_type="SignalInterrupt", detail="Control loop stopped by OS signal"  # 标记停机帧号与信号中断详情
                )
        except KeyboardInterrupt:  # 兜底捕获未被内层吞掉的 Ctrl-C 键盘中断
            reason = self._signal_stop_reason or "signal:SIGINT"  # 优先复用信号处理器锁存原因，否则回退 SIGINT
            _LOGGER.warning("Interrupted (%s) — triggering immediate E-Stop", reason)  # 打印中断急停告警
            self._trigger_fail_closed(reason, frame_seq=self._active_frame_seq, error_type="KeyboardInterrupt", detail="Operator interrupted control loop")  # 触发急停并记录人工中断
        finally:
            # 先退出控制与心跳，再等媒体写完，避免收尾期间看门狗误报或在 session_end 后写入。
            self._teardown(watchdog, prev_signals)
            try:
                summary = self._finish(stats)
            finally:
                if self._logger is not None:  # 若创建了遥测记录器则刷盘关闭
                    try: self._logger.close()  # 关闭文件句柄并刷新缓冲区
                    except Exception: _LOGGER.exception("Failed closing RolloutLogger")  # 记录日志关闭异常
                    finally: self._logger = None  # 无论成功与否均清空引用防止重复关闭
        return summary

    def _preflight(self) -> HealthResponse | None:
        health = cam_health = preflight_error = None
        try:
            health = self.check_health()
            try:
                cam_health = self.camera_rig.health_check(
                    max_frame_age_ms=self.config.max_frame_age_ms, max_skew_ms=self.config.max_camera_skew_ms
                )
            except TypeError:
                cam_health = self.camera_rig.health_check()
        except Exception as exc:
            preflight_error = exc

        if self._logger is not None:
            try:
                self._logger.log_session_start(self._session_start_record(health, cam_health))
            except Exception as exc:
                self._fail_on_exception("logger_start_failed", exc)
                return None
        if preflight_error is not None:
            stage = "health_check_failed" if health is None else "camera_health_failed"
            self._fail_on_exception(stage, preflight_error)
            return None
        assert health is not None

        _LOGGER.info(  # 打印连接成功后的服务端模型、契约与本地安全后端摘要
            "Connected to %s | model=%s device=%s dtype=%s chunk=(%d,%d) "  # 第一段日志模板：地址与模型形状信息
            "has_norm_stats=%s semantics=%s | mode=%s state_format=%s safety=%s | "
            "rtc_enabled=%s server_rtc_enabled=%s",
            self._transport.base_url, health.model_id, health.device, health.dtype,  # 填充服务地址、模型名、设备与精度
            health.chunk_size, health.action_dim, health.has_norm_stats, health.action_semantics,  # 填充动作块尺寸、反归一化标志与语义
            self.config.mode, self.config.state_format, self.safety_api.backend_name,  # 填充运行模式、状态格式与安全后端名
            self.config.rtc_enabled, health.rtc_enabled,
        )

        failure = check_health_contract(health, self.config)  # 核验服务端契约（协议/维度/标定/状态格式）是否与客户端匹配
        if failure is not None:  # 契约不匹配时拒绝启动并 Fail-Closed
            self._trigger_fail_closed(failure.reason, frame_seq=0, error_type=failure.error_type, detail=failure.detail)  # 记录具体门禁失败详情并急停
            return None  # 返回中止后的会话汇总

        return health

    def _session_start_record(self, health: HealthResponse | None, cam_health: Any) -> dict[str, Any]:  # 组装写入 session.jsonl 的启动元数据字典
        return {  # 汇总协议版本、远端模型契约与本地执行配置
            "session_id": self._session_id,
            "save_frames": self.config.save_frames,
            "video_fps": self.config.video_fps,
            "gripper_reference": self.config.gripper_reference,
            "safety_config": getattr(self.executor, "config", None),
            "strict_init_state": self.config.strict_init_state,
            "init_state_ood_limit": self.config.init_state_ood_limit,
            **(health.to_dict() if health is not None else {}),
            "protocol_version": PROTOCOL_VERSION,
            "server_url": self._transport.base_url,
            "server_rtc_enabled": health.rtc_enabled if health is not None else None,
            "state_fields": STATE_20D_NAMES if self.config.state_format == CANONICAL_TABLE_STATE_FORMAT else None,
            "action_fields": ACTION_20D_NAMES if health and health.action_semantics == EXPECTED_ACTION_SEMANTICS else None,
            "mode": self.config.mode,  # 客户端运行模式（dry_run/step_confirm/closed_loop_safe）
            "image_encoding": self.config.image_encoding,  # 图像上传编码格式
            "T_base_from_table": (
                self.config.T_base_from_table.tolist() if self.config.T_base_from_table is not None else None
            ),
            "state_format": self.config.state_format,  # 客户端编码发送的状态格式
            "virtual_camera": self.config.virtual_camera,  # 是否启用统一虚拟相机重投影层
            "task": self.config.task,  # 自然语言任务指令文本
            "rtc_enabled": self.config.rtc_enabled,
            "adaptive_substeps": self.config.adaptive_substeps,
            "dynamic_e": self._dynamic_e,
            "k_exec": self.config.k_exec,  # 每个动作块实际执行的步数
            "hz": self.config.hz,  # 动作执行目标控制频率（Hz）
            "active_arms": list(self.config.active_arms),  # 本次允许运动的活动臂列表
            "test_scale_m": self.config.test_scale_m,  # 安全测试阶段平移缩放系数（米）
            "safety_backend": self.safety_api.backend_name,  # 安全执行后端名称
            "camera_health": cam_health,  # 启动前相机健康检查快照
        }

    def _capture(self, seq: int, *, end_wrists: dict | None = None) -> _Frame | None:
        started = time.perf_counter()
        try:
            if self._dynamic_e and not self._geometry:
                tools = self.executor.bind_dynamic_e_transforms()
                self._geometry = dict(
                    gripper_mapper=self.executor.gripper_mapper,
                    T_robot_E_left=tools["left"], T_robot_E_right=tools["right"],
                )
            obs = self.executor.read_observation(timeout_s=self.config.obs_timeout_s)
        except Exception as exc:
            self._fail_on_exception("read_observation_failed", exc, frame_seq=seq)
            return None
        if end_wrists is not None:
            cfg = self.executor.config
            assert cfg.max_anchor_rot_drift_deg is not None
            for side in cfg.active_arms:
                err = se3_error(pose_to_se3(*obs.get_arm_pose(side)), end_wrists[side]["T_B_robot_cmd"])
                if err["pos_err_mm"] >= cfg.feedback_step_m * 1000 or err["rot_err_deg"] >= cfg.max_anchor_rot_drift_deg:
                    return None
        t0 = time.perf_counter()
        bundle = state = capture_ms = None
        frame_paths = {}
        try:
            bundle = self.camera_rig.capture(
                max_frame_age_ms=self.config.max_frame_age_ms, max_skew_ms=self.config.max_camera_skew_ms
            )
            capture_ms = (time.perf_counter() - t0) * 1000
            state = observation_to_state_vector(
                obs, state_format=self.config.state_format, reference=self.config.gripper_reference,
                dynamic_e=self._dynamic_e, **self._geometry,
                T_base_from_table=self.config.T_base_from_table,
                embodiment_config_path=self.config.embodiment_config_path,
            )
        finally:
            if self._logger is not None:
                if bundle is None:
                    self._logger.log_stage("observation", frame_seq=seq, anchor_obs=obs)
                else:
                    frame_paths = self._logger.save_images(seq, bundle.images, bundle.native_bgr)
                    self._logger.log_stage(
                        "capture", frame_seq=seq, anchor_obs=obs, state_f32=state,
                        state=[round(float(v), 6) for v in state] if state is not None else None,
                        client_ts_ns=bundle.capture_ts_ns, camera_timestamps_ns=bundle.timestamps_ns,
                        capture_ms=capture_ms, max_age_ms=bundle.max_age_ms, skew_ms=bundle.skew_ms, **frame_paths,
                    )
        req = InferRequest(
            request_id=request_id_for_frame(self._session_id, seq), frame_seq=seq, client_ts_ns=bundle.capture_ts_ns,
            image_encoding=self.config.image_encoding, task=self.config.task, state=state,
            images=bundle.images, camera_timestamps_ns=bundle.timestamps_ns,
        )
        return _Frame(req, obs, bundle, started, capture_ms, frame_paths)

    def _predict(self, req: InferRequest, health: HealthResponse) -> tuple[InferResponse, float, int]:
        if self._logger is not None:
            self._logger.log_stage(
                "rtc_request" if req.rtc_prefix is not None else "request", req,
                rtc_prefix=req.rtc_prefix, rtc_offset=req.rtc_delay,
            )
        resp, rtt, size = self.request_inference(req)
        if self._logger is not None:
            self._logger.log_prediction(req, resp, rtt, size)
        check_response_contract(resp, health, frame_seq=req.frame_seq)
        if resp.rtc_applied != (req.rtc_prefix is not None):
            raise ProtocolError("rtc_applied does not match the requested prefix")
        return resp, rtt, size

    def _prefetch(self, req: InferRequest, health: HealthResponse) -> tuple[InferResponse, float, int]:
        try:
            return self._predict(req, health)
        except Exception as exc:
            # 阻断尚未发布的旧计划尾部，不能等整个动作块结束才检查后台错误。
            self._fail_on_exception("rtc_prefetch_failed", exc, frame_seq=req.frame_seq)
            raise

    def _control_loop(self, health: HealthResponse, stats: RolloutStats) -> None:
        if self.config.rtc_enabled:
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix="rtc-http") as worker:
                self._run_chunks(health, stats, worker)
        else:
            self._run_chunks(health, stats, None)

    def _run_chunks(
        self, health: HealthResponse, stats: RolloutStats, worker: ThreadPoolExecutor | None
    ) -> None:
        consecutive_timeouts = frame_seq = 0
        pending: tuple[_Frame, Future[tuple[InferResponse, float, int]]] | None = None
        while not self._should_stop():
            if self.config.steps > 0 and stats.steps_completed >= self.config.steps:
                break

            try:
                if pending is None:
                    frame_seq += 1
                    self._active_frame_seq = frame_seq
                    frame = self._capture(frame_seq)
                    if frame is None or self._should_stop():
                        break
                    if stats.steps_completed == 0:
                        check_initial_state(
                            frame.req.state, health, strict=self.config.strict_init_state,
                            ood_limit=self.config.init_state_ood_limit,
                        )
                    infer_resp, rtt_ms, payload_bytes = self._predict(frame.req, health)
                else:
                    frame, future = pending
                    self._active_frame_seq = frame.req.frame_seq
                    pending = None
                    infer_resp, rtt_ms, payload_bytes = future.result()
                consecutive_timeouts = 0
            except CameraCaptureError as exc:
                self._fail_on_exception("camera_capture_failed", exc, frame_seq=frame_seq)
                break
            except HttpTransportError as exc:
                consecutive_timeouts += 1
                _LOGGER.error("Network timeout on frame_seq=%d: %s", frame_seq, exc)
                if worker is not None or consecutive_timeouts >= self.config.max_consecutive_timeouts:
                    self._fail_on_exception("network_timeout_or_disconnect", exc, frame_seq=frame_seq)
                    break
                continue
            except Exception as exc:
                self._fail_on_exception("infer_failed", exc, frame_seq=frame_seq)
                break

            if self._should_stop():
                break

            infer_req = frame.req
            offset = infer_req.rtc_delay
            # 已交给 C1 的重叠点不重放。剩余目标仍然相对于本次拍照时的原始锚点。
            chunk_input = self.safety_api.ActionChunkInput(
                frame_seq=frame_seq, anchor_obs=frame.anchor,
                raw_chunk=infer_resp.chunk[offset:], action_semantics=infer_resp.action_semantics,
                test_scale_m=self.config.test_scale_m,
            )
            count = min(self.config.k_exec, len(chunk_input.raw_chunk))
            another = self.config.steps <= 0 or stats.steps_completed + 1 < self.config.steps
            t_exec0 = time.perf_counter()
            try:
                options = {}
                source_ticks = tuple(range(count + 1))
                execution = chunk_input
                if self.config.adaptive_substeps:
                    execution, source_ticks = self.executor.plan_substeps(
                        chunk_input, k_exec=count, hz=self.config.hz,
                        prefix_end=infer_req.rtc_prefix[offset - 1] if offset else None,
                    )
                if self._logger is not None:
                    self._logger.log_stage(
                        "plan", infer_req, rtc_offset=offset, source_ticks=source_ticks,
                        execution_chunk=execution.raw_chunk[:source_ticks[-1]],
                    )
                    if self.safety_api.is_real_safety:
                        options["after_step"] = lambda result, data, req=infer_req: self._logger.log_stage(
                            "control", req, step_index=result.step_index, result=result, **data,
                        )
                if worker is not None and another:
                    # 往返时延按控制拍数计，RTC 前缀与已消费的偏移只按原动作计。
                    lead = min(max(1, source_ticks[-1] - 1), max(1, math.ceil(rtt_ms * self.config.hz / 1000)))
                    boundaries = {tick: i for i, tick in enumerate(source_ticks)}
                    anchor_openings = None
                    if self._dynamic_e:
                        mapper = self.executor.gripper_mapper
                        anchor_openings = (
                            mapper.gripper_01_to_opening_m(frame.anchor.left_gripper_01),
                            mapper.gripper_01_to_opening_m(frame.anchor.right_gripper_01),
                        )
                    end_wrists = apply_action_20d_to_autolife_wrists(
                        pose_to_se3(*frame.anchor.get_arm_pose("left")),
                        pose_to_se3(*frame.anchor.get_arm_pose("right")),
                        chunk_input.raw_chunk[count - 1], reference=self.config.gripper_reference,
                        anchor_openings_m=anchor_openings, **self._geometry,
                    )

                    # 指令步长大于起点漂移容差时，最后一拍也可能使预取的锚点失效。
                    cfg = self.executor.config
                    assert cfg.max_anchor_rot_drift_deg is not None
                    check_last = cfg.max_step_m > cfg.feedback_step_m or cfg.max_rot_deg > cfg.max_anchor_rot_drift_deg

                    def prefetch(tick: int) -> None:
                        nonlocal pending
                        remaining_ticks = source_ticks[-1] - tick
                        if pending is not None or tick not in boundaries or remaining_ticks > lead or self._should_stop():
                            return
                        completed = boundaries[tick]
                        upcoming = self._capture(frame_seq + 1, end_wrists=end_wrists if remaining_ticks > 1 or check_last else None)
                        if upcoming is None or self._should_stop():
                            return
                        tail = chunk_input.raw_chunk[completed:completed + self.config.k_exec]
                        prefix = reanchor_action_chunk_20d(
                            tail, infer_req.state, upcoming.req.state
                        ).astype(np.float32)
                        # 只投影设备指令范围。若执行中进一步限幅，整次预取将作废。
                        for arm in ARM_OFFSETS:
                            gap = prefix[:, arm + 9]
                            np.clip(gap, *self.executor.gripper_command_bounds_m, out=gap)
                        upcoming.req.rtc_prefix = prefix
                        upcoming.req.rtc_delay = count - completed
                        pending = upcoming, worker.submit(self._prefetch, upcoming.req, health)

                    options["before_step"] = prefetch
                report = self.executor.execute_chunk(
                    execution, k_exec=source_ticks[-1], hz=self.config.hz, **options
                )
            except Exception as exc:
                self._fail_on_exception("safety_execute_chunk_failed", exc, frame_seq=frame_seq)
                break
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            loop_total_ms = (time.perf_counter() - frame.started) * 1000.0

            executed_steps = int(getattr(report, "executed_steps", 0))  # 提取实际执行步数
            chunk_rejected, chunk_aborted = bool(getattr(report, "chunk_rejected", False)), bool(getattr(report, "aborted", False))  # 提取整块拒绝与中途终止标志
            stats.record(rtt_ms, infer_resp.infer_ms, executed_steps, chunk_rejected)
            stats.last_chunk_shape = (int(infer_resp.chunk.shape[0]), int(infer_resp.chunk.shape[1]))  # 更新最新动作块形状 (H, D)
            stats.last_has_norm_stats = infer_resp.has_norm_stats  # 更新最新反归一化统计标志
            stats.last_semantics = infer_resp.action_semantics  # 更新最新动作语义标签

            _LOGGER.info(  # 输出单步时延拆解、动作值域与安全执行结果摘要日志
                "step=%d/%s | rtt=%.1fms infer=%.1fms decode=%.2fms net=%.1fms bytes=%d | chunk=%s range=[%.3f, %.3f] | "
                "exec=%s/%s clipped=%s rejected=%s aborted=%s | rtc_applied=%s rtc_offset=%d",
                frame_seq, self.config.steps if self.config.steps > 0 else "inf", rtt_ms, infer_resp.infer_ms,  # 帧号/目标步数、RTT 与推理耗时
                infer_resp.decode_ms, max(0.0, rtt_ms - infer_resp.server_total_ms), payload_bytes, stats.last_chunk_shape,  # 解码耗时、估算纯网络耗时（钳制非负）、载荷字节与块形状
                float(np.min(infer_resp.chunk)), float(np.max(infer_resp.chunk)), executed_steps, source_ticks[-1],
                getattr(report, "clipped_steps", "?"), getattr(report, "rejected_steps", "?"), chunk_aborted,  # 安全限幅裁剪步数、拒绝步数与中止标志
                infer_resp.rtc_applied, offset,
            )

            if self._logger is not None:  # 启用遥测日志时记录本轮全量指标与可选图像
                try:  # 防护单步日志写入异常
                    self._logger.log_step(  # 写入 session.jsonl 的 step 记录
                        frame_seq=frame_seq, request_id=infer_req.request_id, client_ts_ns=infer_req.client_ts_ns,  # 帧标识与客户端采集时间戳（ns）
                        server_ts_ns=infer_resp.server_ts_ns, image_encoding=self.config.image_encoding,  # 服务端时间戳（ns）与图像编码
                        payload_bytes=payload_bytes, capture_ms=frame.capture_ms, rtt_ms=rtt_ms, infer_ms=infer_resp.infer_ms,  # 载荷字节与采图/RTT/推理耗时（ms）
                        decode_ms=infer_resp.decode_ms, preprocess_ms=infer_resp.preprocess_ms,  # 服务端解码与预处理耗时（ms）
                        postprocess_ms=infer_resp.postprocess_ms, server_total_ms=infer_resp.server_total_ms,  # 服务端后处理与总耗时（ms）
                        exec_ms=exec_ms, loop_total_ms=loop_total_ms, camera_timestamps_ns=infer_req.camera_timestamps_ns,  # 本地执行/总循环耗时（ms）与相机时间戳
                        camera_max_age_ms=frame.bundle.max_age_ms, camera_skew_ms=frame.bundle.skew_ms, state=infer_req.state,  # 帧龄、相机偏斜（ms）与状态向量
                        chunk=infer_resp.chunk, has_norm_stats=infer_resp.has_norm_stats,  # 原始动作块与归一化统计标志
                        action_semantics=infer_resp.action_semantics, model_id=infer_resp.model_id,  # 动作语义与模型标识
                        safety_report=report, frame_paths=frame.frame_paths,
                        rtc_applied=infer_resp.rtc_applied, rtc_offset=offset, source_ticks=source_ticks,
                    )
                except Exception as exc:  # 遥测落盘失败立即急停以保证实验记录完整
                    self._fail_on_exception("logger_step_failed", exc, frame_seq=frame_seq)  # 锁存日志写入失败原因并急停
                    break  # 退出主循环

            if self.executor.is_estopped or bool(getattr(report, "estopped", False)):  # 执行器或安全报告标记已急停时停止循环
                if self._stop_reason is None:  # 仅在尚无首因时补写安全急停原因
                    self._stop_reason = getattr(report, "stop_reason", None) or "safety_estopped"  # 优先取报告内原因，否则用默认标识
                break  # 结束控制循环
            if chunk_aborted or chunk_rejected:  # 动作块被中止或整块拒绝时停止继续推理
                if self._stop_reason is None:  # 保留最早停机原因
                    self._stop_reason = getattr(report, "stop_reason", None) or getattr(report, "abort_reason", None) or "safety_chunk_aborted"  # 按优先级提取中止原因
                break  # 结束控制循环
            if pending is not None:
                frame_seq += 1
                upcoming, future = pending
                delay = upcoming.req.rtc_delay
                # 只有实际走完的重叠窗口才可以从新计划中跳过。旧指令被限幅就重新取景。
                if (
                    executed_steps != source_ticks[-1] or report.partial_publish_steps
                    or (self.config.mode == "closed_loop_safe" and report.published_steps != source_ticks[-1])
                ):
                    self._trigger_fail_closed("rtc_incomplete_execution", frame_seq=frame_seq)
                    break
                if any(step.clamped for step in report.step_results[source_ticks[count - delay]:]):
                    try:
                        future.result()
                        if self._logger is not None:
                            self._logger.log_rtc_discard(frame_seq, "clamped_overlap")
                    except Exception as exc:
                        self._fail_on_exception("rtc_prefetch_failed", exc, frame_seq=frame_seq)
                        break
                    pending = None
                    # 放弃已过时的计划。按原控制周期读取下一拍反馈，避免把同拍回读当成跟踪结果。
                    if self.config.mode == "closed_loop_safe":
                        self._settle_after_chunk(delay=1.0 / self.config.hz)
            elif another:
                self._settle_after_chunk(delay=self.config.post_chunk_settle_s if worker is None else 1.0 / self.config.hz)

    def _settle_after_chunk(self, *, delay: float) -> None:  # 闭环块间短时分片等待，同时保持对停机请求的低延迟响应
        if self.config.mode != "closed_loop_safe" or delay <= 0.0:  # 仅闭环模式且配置正等待时长时启用
            return  # 跳过等待
        settle_end = time.perf_counter() + delay  # 计算稳定等待结束的单调时间戳
        while time.perf_counter() < settle_end and not self._should_stop():  # 循环直至超时或收到停机信号
            time.sleep(min(0.02, max(0.0, settle_end - time.perf_counter())))  # 按最多 20 ms 分片休眠以保证及时响应急停

    def _teardown(self, watchdog: HeartbeatWatchdog | None, prev_signals: dict[int, Any]) -> None:  # 尽力释放全部后台线程、句柄与信号处理器
        if watchdog is not None:  # 若启动了心跳看门狗则先行停止
            try: watchdog.stop()  # 请求并等待心跳线程退出
            except Exception: pass  # 忽略清理期次生异常以免阻断后续资源释放
        try: self._transport.close()  # 关闭底层 HTTP 连接池
        except Exception: pass  # 忽略传输层关闭异常
        try: self.camera_rig.close()  # 释放相机采集资源与共享内存句柄
        except Exception: pass  # 忽略相机关闭异常
        try: self._restore_signals(prev_signals)  # 还原进入 run 前的原始信号处理器
        except Exception: pass  # 忽略信号还原异常
        if hasattr(self.executor, "close") and callable(self.executor.close):  # 若执行器实现 close 则最后关闭
            try: self.executor.close()  # 释放执行器底层通信与控制资源
            except Exception: pass  # 忽略执行器关闭异常

    def _finish(self, stats: RolloutStats) -> SessionSummary:  # 写入 session_end 日志并构建不可变会话汇总
        if self._logger is not None:
            self._logger.drain()
        estopped = bool(self.executor.is_estopped)  # 读取执行器最终急停锁定状态
        if estopped and self._stop_reason is None:
            self._stop_reason = getattr(self.executor, "estop_reason", None) or "safety_estopped"
        log_path = self._logger.jsonl_path if self._logger is not None else None  # 获取 session.jsonl 输出路径（未启日志则为 None）
        if self._logger is not None:  # 若日志记录器仍打开则追加结束事件
            try:  # 保护结束记录写入异常
                end = self._logger.log_session_end(estopped=estopped, stop_reason=self._stop_reason)
                if end["log_error"] and self._stop_reason is None:
                    self._stop_reason = f"logger_write_failed:{end['log_error']}"
            except Exception:  # 捕获日志写入异常以免丢失汇总返回
                _LOGGER.exception("Failed writing session_end to RolloutLogger")
                self._stop_reason = self._stop_reason or "logger_finish_failed"
        return SessionSummary(  # 返回本次推理会话的关键指标汇总对象
            steps_completed=stats.steps_completed,  # 已完成的有效动作块步数
            estopped=estopped,  # 结束时是否处于急停态
            stop_reason=self._stop_reason,  # 首个停机/急停原因（正常完成为 None）
            log_path=log_path,  # 会话日志文件路径
            rtt_ms_mean=stats.rtt_ms_mean,  # 平均端到端 RTT（毫秒），无请求时为 None
            infer_ms_mean=stats.infer_ms_mean,  # 平均模型前向推理耗时（毫秒），无请求时为 None
            last_chunk_shape=stats.last_chunk_shape,  # 最后一个动作块的形状 (H, D)
            has_norm_stats=stats.last_has_norm_stats,  # 最后一次响应是否包含归一化统计标志
            action_semantics=stats.last_semantics,  # 最后一次响应的动作语义标签
        )


__all__ = ["SyncInferenceClient", "install_client_signal_handlers", "restore_client_signal_handlers"]  # 声明本模块对外导出的客户端类与信号辅助函数
