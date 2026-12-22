"""同步滚动推理客户端：停-观测-推理-执行 主循环（AutoLife 310 经同一 Wi-Fi 访问工作站）。

严格零 ``torch`` / ``lerobot`` / ``pickle``，仅依赖 ``httpx``、``numpy``、``cv2`` 与 Stage 5 安全契约 C1。

安全保证（Fail-Closed）：
- 默认 ``dry_run`` 影子模式（机器人零运动）；
- 所有 ``GET /health`` 与 ``POST /infer`` 均带 Bearer Token；
- 强制连接/读取超时、可选后台 ``/health`` 心跳看门狗、相机新鲜度检查、
  响应 ``request_id`` / ``frame_seq`` 匹配与 chunk 有限性检查；
- 任何断网、超时、HTTP/协议错误、相机故障或 ``SIGINT`` / ``SIGTERM`` 都立即调用
  ``executor.trigger_estop(reason)`` 并干净退出。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import signal
import threading
import time
from typing import Any, Callable
import uuid

import httpx
import numpy as np

from inference.robot.camera_capture import CameraCaptureError, CameraRig, MockCameraRig
from inference.robot.client_config import ClientConfig, SessionSummary
from inference.robot.gates import check_health_contract, check_initial_state, check_response_contract
from inference.robot.heartbeat import HeartbeatWatchdog
from inference.robot.logger import RolloutLogger
from inference.robot.pre_pose import apply_step_targets, run_pre_pose
from inference.robot.stage5_adapter import Stage5API
from inference.robot.state_encoding import observation_to_state_vector
from inference.shared.protocol import (
    CONTENT_TYPE_INFER,
    PROTOCOL_VERSION,
    HealthResponse,
    InferRequest,
    InferResponse,
    ProtocolError,
    decode_infer_response,
    encode_infer_request,
    make_auth_headers,
)

__all__ = ["SyncInferenceClient"]

_LOGGER = logging.getLogger("inference.client")


@dataclass
class _RolloutStats:
    """会话累计统计，供 ``_finish`` 汇总为 ``SessionSummary``。"""

    steps_completed: int = 0
    rtts_ms: list[float] = field(default_factory=list)
    infers_ms: list[float] = field(default_factory=list)
    last_chunk_shape: tuple[int, int] | None = None
    last_has_norm_stats: bool | None = None
    last_semantics: str | None = None


def _validate_executor_binding(config: ClientConfig, executor: Any, camera_rig: CameraRig) -> None:
    """构造边界上强制执行器模式/活动臂一致、dry_run 后端只读、实机禁用 Mock 相机（P0-09）。"""
    exec_cfg = getattr(executor, "config", None)
    if exec_cfg is not None:
        ex_mode = getattr(exec_cfg, "mode", None)
        ex_mode_str = str(ex_mode.value if hasattr(ex_mode, "value") else ex_mode).strip().lower()
        if ex_mode_str != str(config.mode).strip().lower():
            raise ValueError(
                f"ClientConfig.mode={config.mode!r} does not match executor.config.mode={ex_mode_str!r}"
            )
        ex_arms = getattr(exec_cfg, "active_arms", None)
        if ex_arms is not None and tuple(ex_arms) != tuple(config.active_arms):
            raise ValueError(
                f"ClientConfig.active_arms={config.active_arms!r} does not match executor.config.active_arms={tuple(ex_arms)!r}"
            )
    ex_backend = getattr(executor, "backend", None)
    if ex_backend is not None:
        if config.mode == "dry_run" and not bool(getattr(ex_backend, "is_read_only", True)):
            raise ValueError("Refusing dry_run client with writable robot backend")
        if (
            config.mode != "dry_run"
            and not bool(getattr(ex_backend, "is_mock", True))
            and isinstance(camera_rig, MockCameraRig)
        ):
            raise ValueError("Refusing live real-robot execution with MockCameraRig")


class SyncInferenceClient:
    """AutoLife 310 经 Wi-Fi 的同步 停-观测-推理-执行 客户端。"""

    def __init__(
        self,
        config: ClientConfig,
        *,
        camera_rig: CameraRig,
        executor: Any,
        stage5_api: Stage5API,
        http_client: httpx.Client | None = None,
    ) -> None:
        config.validate()
        _validate_executor_binding(config, executor, camera_rig)

        self.config = config
        self.camera_rig = camera_rig
        self.executor = executor
        self.stage5_api = stage5_api
        self._auth_headers = make_auth_headers(config.token)
        self._owns_http_client = http_client is None
        # trust_env=False 禁用环境代理，保证同一 Wi-Fi 局域网流量绕过 Clash/HTTP_PROXY。
        self._http = http_client or httpx.Client(
            timeout=httpx.Timeout(
                connect=config.connect_timeout_s,
                read=config.read_timeout_s,
                write=config.write_timeout_s,
                pool=config.connect_timeout_s,
            ),
            trust_env=False,
        )
        self._session_id = uuid.uuid4().hex[:8]
        self._stop_event = threading.Event()
        self._stop_reason: str | None = None
        self._signal_stop_reason: str | None = None
        self._estop_lock = threading.Lock()
        self._logger: RolloutLogger | None = None
        self._dry_run_obs: Any | None = None

    # ------------------------------------------------------------------
    # 基础设施：URL / 急停 / 信号
    # ------------------------------------------------------------------

    def _base_url(self) -> str:
        return self.config.server_url.rstrip("/")

    def _should_stop(self) -> bool:
        return (
            self._signal_stop_reason is not None
            or self._stop_event.is_set()
            or self.executor.is_estopped
        )

    def _trigger_fail_closed(
        self,
        reason: str,
        *,
        frame_seq: int = 0,
        error_type: str | None = None,
        detail: str | None = None,
    ) -> None:
        with self._estop_lock:
            if self._stop_reason is None:
                self._stop_reason = reason
            self._stop_event.set()
            try:
                self.executor.trigger_estop(reason)
            except Exception:
                _LOGGER.exception("Exception while invoking executor.trigger_estop(%r)", reason)
            if self._logger is not None:
                try:
                    self._logger.log_estop(
                        reason=reason,
                        frame_seq=frame_seq,
                        error_type=error_type,
                        detail=detail,
                    )
                except Exception:
                    _LOGGER.exception("Failed to write estop event to session.jsonl")

    def _fail_on_exception(self, prefix: str, exc: BaseException, *, frame_seq: int = 0) -> None:
        """以 ``<prefix>:<异常类型>:<异常信息>`` 为原因触发 Fail-Closed。"""
        self._trigger_fail_closed(
            f"{prefix}:{type(exc).__name__}:{exc}",
            frame_seq=frame_seq,
            error_type=type(exc).__name__,
            detail=str(exc),
        )

    def _on_signal(self, reason: str) -> None:
        # 信号上下文：只记录原因并经 Stage 5 无锁入口请求急停（绝不加锁）。
        if self._signal_stop_reason is None:
            self._signal_stop_reason = reason
        req_fn = getattr(self.executor, "request_estop_from_signal", None)
        if callable(req_fn):
            req_fn(reason)

    def _install_signals(self) -> dict[int, Any]:
        """为 SIGINT/SIGTERM 安装严格无锁的链式处理器，返回原处理器以便还原。"""
        if (
            not self.config.install_signal_handlers
            or threading.current_thread() is not threading.main_thread()
        ):
            return {}
        previous: dict[int, Any] = {}

        def _make_handler(prev_handler: Any) -> Callable[[int, Any], None]:
            def _handler(signum: int, frame: Any) -> None:
                # 信号上下文绝不加锁（禁止调用 Event.set / trigger_estop）。
                self._on_signal(f"signal:{signal.Signals(signum).name}")
                if callable(prev_handler):
                    prev_handler(signum, frame)
                elif signum == signal.SIGINT and prev_handler is signal.default_int_handler:
                    raise KeyboardInterrupt

            return _handler

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                prev = signal.getsignal(sig)
                previous[sig] = prev
                signal.signal(sig, _make_handler(prev))
            except (OSError, ValueError):
                pass
        return previous

    @staticmethod
    def _restore_signals(previous: dict[int, Any]) -> None:
        """还原 ``_install_signals`` 返回的原处理器（忽略非主线程等错误）。"""
        for sig, handler in previous.items():
            try:
                signal.signal(sig, handler)
            except (OSError, ValueError):
                pass

    # ------------------------------------------------------------------
    # HTTP：/health 与 /infer
    # ------------------------------------------------------------------

    def check_health(self) -> HealthResponse:
        """带 Bearer 鉴权查询 ``GET /health`` 并校验服务就绪。"""
        url = f"{self._base_url()}/health"
        resp = self._http.get(
            url,
            headers=self._auth_headers,
            timeout=self.config.health_timeout_s,
        )
        if resp.status_code == 401:
            raise ProtocolError("Server rejected Bearer token (HTTP 401)", status_code=401)
        if resp.status_code != 200:
            raise ProtocolError(
                f"Health check failed with HTTP {resp.status_code}: {resp.text[:200]}",
                status_code=resp.status_code,
            )
        health = HealthResponse.from_dict(resp.json())
        if not health.ready or health.status != "ok":
            raise ProtocolError(
                f"Inference server is not ready: status={health.status!r}, ready={health.ready}",
                status_code=503,
            )
        return health

    def request_inference(self, req: InferRequest) -> tuple[InferResponse, float, int]:
        """序列化 ``req`` 并 POST 到 ``/infer``，校验返回 chunk；返回 ``(响应, RTT ms, 负载字节数)``。"""
        payload = encode_infer_request(req)
        url = f"{self._base_url()}/infer"
        headers = {
            **self._auth_headers,
            "Content-Type": CONTENT_TYPE_INFER,
        }
        t0 = time.perf_counter()
        resp = self._http.post(url, content=payload, headers=headers)
        rtt_ms = (time.perf_counter() - t0) * 1000.0

        if resp.status_code != 200:
            raise ProtocolError(
                f"Server /infer returned HTTP {resp.status_code}: {resp.text[:300]}",
                status_code=resp.status_code,
            )
        infer_resp = decode_infer_response(
            resp.content,
            expected_request_id=req.request_id,
            expected_frame_seq=req.frame_seq,
        )
        return infer_resp, rtt_ms, len(payload)

    # ------------------------------------------------------------------
    # 会话主流程
    # ------------------------------------------------------------------

    def _run_pre_pose(self) -> dict[str, Any]:
        """经 Stage 5 C1 平滑移入训练 t=0 分布；dry_run 下记住仿真位姿供主循环接续。"""
        report, dry_run_obs = run_pre_pose(
            self.config,
            self.executor,
            self.stage5_api,
            should_stop=self._should_stop,
            signal_reason=lambda: self._signal_stop_reason,
        )
        if dry_run_obs is not None:
            self._dry_run_obs = dry_run_obs
        return report

    def run(self) -> SessionSummary:
        """完整会话：预检 → 同步滚动推理主循环 → 收尾。"""
        prev_signals = self._install_signals()
        watchdog: HeartbeatWatchdog | None = None
        stats = _RolloutStats()

        if self.config.log_dir is not None:
            self._logger = RolloutLogger(
                self.config.log_dir,
                save_frames=self.config.save_frames,
            )

        try:
            # 1) 预检服务端 /health
            try:
                health = self.check_health()
            except Exception as exc:
                self._fail_on_exception("health_check_failed", exc)
                return self._finish(stats)

            # 2) 预检相机（与主循环使用相同的新鲜度与同步偏差阈值）
            try:
                cam_health = self.camera_rig.health_check(
                    max_frame_age_ms=self.config.max_frame_age_ms,
                    max_skew_ms=self.config.max_camera_skew_ms,
                )
            except TypeError:
                cam_health = self.camera_rig.health_check()
            except Exception as exc:
                self._fail_on_exception("camera_health_failed", exc)
                return self._finish(stats)

            _LOGGER.info(
                "Connected to %s | model=%s device=%s dtype=%s chunk=(%d,%d) "
                "has_norm_stats=%s semantics=%s | mode=%s state_format=%s stage5=%s",
                self._base_url(),
                health.model_id,
                health.device,
                health.dtype,
                health.chunk_size,
                health.action_dim,
                health.has_norm_stats,
                health.action_semantics,
                self.config.mode,
                self.config.state_format,
                self.stage5_api.backend_name,
            )

            # 3) 模型契约门禁（必须早于任何实机预置运动）
            failure = check_health_contract(health, self.config)
            if failure is not None:
                self._trigger_fail_closed(
                    failure.reason,
                    frame_seq=0,
                    error_type=failure.error_type,
                    detail=failure.detail,
                )
                return self._finish(stats)

            # 4) 在任何实机预置运动之前启动后台 Wi-Fi 心跳看门狗（P0-08）
            if self.config.heartbeat_interval_s > 0.0:
                watchdog = HeartbeatWatchdog(
                    server_url=self._base_url(),
                    headers=self._auth_headers,
                    interval_s=self.config.heartbeat_interval_s,
                    timeout_s=self.config.health_timeout_s,
                    max_failures=self.config.max_consecutive_timeouts,
                    on_failure=lambda reason: self._trigger_fail_closed(
                        reason, frame_seq=stats.steps_completed, error_type="HeartbeatLost"
                    ),
                )
                watchdog.start()

            # 5) 可选：经 Stage 5 安全预置到训练 t=0 分布
            pre_pose_report: dict[str, Any] = {"enabled": False}
            if self.config.pre_pose != "none":
                try:
                    pre_pose_report = self._run_pre_pose()
                except Exception as exc:
                    self._fail_on_exception("pre_pose_failed", exc)
                    return self._finish(stats)

            if self._logger is not None:
                try:
                    self._logger.log_session_start(
                        self._session_start_record(health, cam_health, pre_pose_report)
                    )
                except Exception as exc:
                    self._fail_on_exception("logger_start_failed", exc)
                    return self._finish(stats)

            # 6) 同步滚动推理主循环
            self._control_loop(health, stats)

            if self._signal_stop_reason is not None:
                self._trigger_fail_closed(
                    self._signal_stop_reason,
                    frame_seq=stats.steps_completed,
                    error_type="SignalInterrupt",
                    detail="Control loop stopped by OS signal",
                )
            return self._finish(stats)
        except KeyboardInterrupt:
            reason = self._signal_stop_reason or "signal:SIGINT"
            _LOGGER.warning("Interrupted (%s) — triggering immediate E-Stop", reason)
            self._trigger_fail_closed(
                reason,
                frame_seq=stats.steps_completed,
                error_type="KeyboardInterrupt",
                detail="Operator interrupted control loop",
            )
            return self._finish(stats)
        finally:
            self._teardown(watchdog, prev_signals)

    def _session_start_record(
        self, health: HealthResponse, cam_health: Any, pre_pose_report: dict[str, Any]
    ) -> dict[str, Any]:
        return {
            "session_id": self._session_id,
            "protocol_version": PROTOCOL_VERSION,
            "server_url": self._base_url(),
            "model_id": health.model_id,
            "checkpoint": health.checkpoint,
            "device": health.device,
            "dtype": health.dtype,
            "chunk_size": health.chunk_size,
            "action_dim": health.action_dim,
            "has_norm_stats": health.has_norm_stats,
            "action_semantics": health.action_semantics,
            "expected_state_format": health.expected_state_format,
            "calibration_fingerprint": health.calibration_fingerprint,
            "num_inference_steps": health.num_inference_steps,
            "mode": self.config.mode,
            "image_encoding": self.config.image_encoding,
            "state_format": self.config.state_format,
            "pre_pose": pre_pose_report,
            "task": self.config.task,
            "k_exec": self.config.k_exec,
            "hz": self.config.hz,
            "active_arms": list(self.config.active_arms),
            "test_scale_m": self.config.test_scale_m,
            "stage5_backend": self.stage5_api.backend_name,
            "camera_health": cam_health,
        }

    def _read_anchor_obs(self) -> Any:
        """停下并读取当前机器人状态；dry_run + 预置时从仿真位姿接续。"""
        if self.config.mode == "dry_run" and self._dry_run_obs is not None:
            anchor_obs = self._dry_run_obs.copy()
            anchor_obs.ts_ns = time.time_ns()
            anchor_obs.recv_monotonic_ns = time.monotonic_ns()
            return anchor_obs
        return self.executor.read_observation(timeout_s=self.config.obs_timeout_s)

    def _control_loop(self, health: HealthResponse, stats: _RolloutStats) -> None:
        """同步滚动推理：每轮 观测 → 三路采图 → /infer → Stage 5 执行前 k_exec 步。"""
        consecutive_timeouts = 0
        frame_seq = 0
        init_state_checked = False
        while not self._should_stop():
            if self.config.steps > 0 and stats.steps_completed >= self.config.steps:
                break

            frame_seq += 1
            t_loop0 = time.perf_counter()

            # 1) 经 Stage 5 C1 停下并观测
            try:
                anchor_obs = self._read_anchor_obs()
            except Exception as exc:
                self._fail_on_exception("read_observation_failed", exc, frame_seq=frame_seq)
                break

            # 2) 三路相机同步采集 RGB 224x224 + 新鲜度检查
            t_cap0 = time.perf_counter()
            try:
                bundle = self.camera_rig.capture(
                    max_frame_age_ms=self.config.max_frame_age_ms,
                    max_skew_ms=self.config.max_camera_skew_ms,
                )
            except CameraCaptureError as exc:
                self._trigger_fail_closed(
                    f"camera_capture_failed:{exc}",
                    frame_seq=frame_seq,
                    error_type=type(exc).__name__,
                    detail=str(exc),
                )
                break
            capture_ms = (time.perf_counter() - t_cap0) * 1000.0

            # 3) 组装协议 C2 请求并经 Wi-Fi POST /infer
            try:
                state = observation_to_state_vector(
                    anchor_obs,
                    state_format=self.config.state_format,
                    reference=self.config.gripper_reference,
                    neck_deg_fallback=self.config.neck_deg_fallback,
                    leg_waist_deg_fallback=self.config.leg_waist_deg_fallback,
                    require_full_head_pose=self.config.require_full_head_pose,
                )
                if not init_state_checked:
                    check_initial_state(
                        state,
                        health,
                        strict=self.config.strict_init_state,
                        ood_limit=self.config.init_state_ood_limit,
                    )
                infer_req = InferRequest(
                    request_id=f"{self._session_id}-{frame_seq:06d}",
                    frame_seq=frame_seq,
                    client_ts_ns=bundle.capture_ts_ns,
                    image_encoding=self.config.image_encoding,
                    task=self.config.task,
                    state=state,
                    images=bundle.images,
                    camera_timestamps_ns=bundle.timestamps_ns,
                )
                infer_resp, rtt_ms, payload_bytes = self.request_inference(infer_req)
                check_response_contract(infer_resp, health, frame_seq=frame_seq)
                consecutive_timeouts = 0
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                consecutive_timeouts += 1
                _LOGGER.error(
                    "Wi-Fi transport/timeout error (%d/%d) on frame_seq=%d: %s",
                    consecutive_timeouts,
                    self.config.max_consecutive_timeouts,
                    frame_seq,
                    exc,
                )
                if consecutive_timeouts >= self.config.max_consecutive_timeouts:
                    self._fail_on_exception("network_timeout_or_disconnect", exc, frame_seq=frame_seq)
                    break
                continue
            except Exception as exc:
                self._fail_on_exception("infer_failed", exc, frame_seq=frame_seq)
                break

            if self._should_stop():
                break

            # 4) 把校验过的 50xD chunk 交给 Stage 5 SafeMotionExecutor
            t_exec0 = time.perf_counter()
            try:
                chunk_input = self.stage5_api.ActionChunkInput(
                    frame_seq=frame_seq,
                    anchor_obs=anchor_obs,
                    raw_chunk=infer_resp.chunk,
                    action_semantics=infer_resp.action_semantics,
                    test_scale_m=self.config.test_scale_m,
                )
                report = self.executor.execute_chunk(
                    chunk_input,
                    k_exec=self.config.k_exec,
                    hz=self.config.hz,
                )
            except Exception as exc:
                self._fail_on_exception("stage5_execute_chunk_failed", exc, frame_seq=frame_seq)
                break
            exec_ms = (time.perf_counter() - t_exec0) * 1000.0
            loop_total_ms = (time.perf_counter() - t_loop0) * 1000.0

            executed_steps = int(getattr(report, "executed_steps", 0))
            chunk_rejected = bool(getattr(report, "chunk_rejected", False))
            chunk_aborted = bool(getattr(report, "aborted", False))
            if executed_steps > 0 and not chunk_rejected:
                stats.steps_completed += 1
                init_state_checked = True
                self._propagate_dry_run_pose(report)
            stats.rtts_ms.append(rtt_ms)
            stats.infers_ms.append(infer_resp.infer_ms)
            stats.last_chunk_shape = (int(infer_resp.chunk.shape[0]), int(infer_resp.chunk.shape[1]))
            stats.last_has_norm_stats = infer_resp.has_norm_stats
            stats.last_semantics = infer_resp.action_semantics

            net_ms = max(0.0, rtt_ms - infer_resp.server_total_ms)
            _LOGGER.info(
                "step=%d/%s | rtt=%.1fms infer=%.1fms decode=%.2fms net=%.1fms "
                "bytes=%d | chunk=%s range=[%.3f, %.3f] | exec=%s/%s clipped=%s rejected=%s aborted=%s",
                frame_seq,
                self.config.steps if self.config.steps > 0 else "inf",
                rtt_ms,
                infer_resp.infer_ms,
                infer_resp.decode_ms,
                net_ms,
                payload_bytes,
                stats.last_chunk_shape,
                float(np.min(infer_resp.chunk)),
                float(np.max(infer_resp.chunk)),
                executed_steps,
                self.config.k_exec,
                getattr(report, "clipped_steps", "?"),
                getattr(report, "rejected_steps", "?"),
                chunk_aborted,
            )

            if self._logger is not None:
                try:
                    self._logger.log_step(
                        frame_seq=frame_seq,
                        request_id=infer_req.request_id,
                        client_ts_ns=infer_req.client_ts_ns,
                        server_ts_ns=infer_resp.server_ts_ns,
                        image_encoding=self.config.image_encoding,
                        payload_bytes=payload_bytes,
                        capture_ms=capture_ms,
                        rtt_ms=rtt_ms,
                        infer_ms=infer_resp.infer_ms,
                        decode_ms=infer_resp.decode_ms,
                        preprocess_ms=infer_resp.preprocess_ms,
                        postprocess_ms=infer_resp.postprocess_ms,
                        server_total_ms=infer_resp.server_total_ms,
                        exec_ms=exec_ms,
                        loop_total_ms=loop_total_ms,
                        camera_timestamps_ns=bundle.timestamps_ns,
                        camera_max_age_ms=bundle.max_age_ms,
                        camera_skew_ms=bundle.skew_ms,
                        state=state,
                        chunk=infer_resp.chunk,
                        has_norm_stats=infer_resp.has_norm_stats,
                        action_semantics=infer_resp.action_semantics,
                        model_id=infer_resp.model_id,
                        stage5_report=report,
                        images=bundle.images if self.config.save_frames else None,
                    )
                except Exception as exc:
                    self._fail_on_exception("logger_step_failed", exc, frame_seq=frame_seq)
                    break

            if self.executor.is_estopped or bool(getattr(report, "estopped", False)):
                if self._stop_reason is None:
                    self._stop_reason = getattr(report, "stop_reason", None) or "stage5_estopped"
                break
            if chunk_aborted or chunk_rejected:
                if self._stop_reason is None:
                    self._stop_reason = (
                        getattr(report, "stop_reason", None)
                        or getattr(report, "abort_reason", None)
                        or "stage5_chunk_aborted"
                    )
                break

            if self.config.steps <= 0 or stats.steps_completed < self.config.steps:
                self._settle_after_chunk()

    def _propagate_dry_run_pose(self, report: Any) -> None:
        """dry_run + 预置时，把本 chunk 最后一个被接受步的目标前推到仿真位姿，跨 chunk 接续。"""
        if self.config.mode != "dry_run" or self._dry_run_obs is None:
            return
        for sr in reversed(getattr(report, "step_results", ())):
            if getattr(sr, "accepted", False):
                apply_step_targets(self._dry_run_obs, sr)
                break

    def _settle_after_chunk(self) -> None:
        """closed_loop_safe 下等待底层伺服稳定后再拍下一 chunk 的锚点与图像，防止滞后回弹。"""
        if self.config.mode != "closed_loop_safe" or self.config.post_chunk_settle_s <= 0.0:
            return
        settle_end = time.perf_counter() + float(self.config.post_chunk_settle_s)
        while time.perf_counter() < settle_end:
            if self._should_stop():
                break
            time.sleep(min(0.02, max(0.0, settle_end - time.perf_counter())))

    def _teardown(self, watchdog: HeartbeatWatchdog | None, prev_signals: dict[int, Any]) -> None:
        """按固定顺序释放资源；每一步都吞掉异常，保证后续步骤一定执行。"""
        if watchdog is not None:
            try:
                watchdog.stop()
            except Exception:
                pass
        if self._logger is not None:
            try:
                self._logger.close()
            except Exception:
                _LOGGER.exception("Failed closing RolloutLogger")
            finally:
                self._logger = None
        if self._owns_http_client:
            try:
                self._http.close()
            except Exception:
                pass
        try:
            self.camera_rig.close()
        except Exception:
            pass
        # 先还原外层信号处理器，再关闭 Stage 5 执行器，使其干净注销分发器、不留悬挂引用。
        try:
            self._restore_signals(prev_signals)
        except Exception:
            pass
        if hasattr(self.executor, "close") and callable(self.executor.close):
            try:
                self.executor.close()
            except Exception:
                pass

    def _finish(self, stats: _RolloutStats) -> SessionSummary:
        estopped = bool(self.executor.is_estopped)
        log_path = self._logger.jsonl_path if self._logger is not None else None
        if self._logger is not None:
            try:
                self._logger.log_session_end(
                    estopped=estopped,
                    stop_reason=self._stop_reason,
                )
            except Exception:
                _LOGGER.exception("Failed writing session_end to RolloutLogger")
        return SessionSummary(
            steps_completed=stats.steps_completed,
            estopped=estopped,
            stop_reason=self._stop_reason,
            log_path=log_path,
            rtt_ms_mean=float(np.mean(stats.rtts_ms)) if stats.rtts_ms else None,
            infer_ms_mean=float(np.mean(stats.infers_ms)) if stats.infers_ms else None,
            last_chunk_shape=stats.last_chunk_shape,
            has_norm_stats=stats.last_has_norm_stats,
            action_semantics=stats.last_semantics,
        )
