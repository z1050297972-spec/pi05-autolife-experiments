"""AutoLife 310 same-Wi-Fi synchronous receding-horizon inference client.

Strictly zero ``torch`` / ``lerobot`` / ``pickle`` dependencies — uses only
``httpx``, ``numpy``, ``cv2``, and the Stage 5 safety contract (C1).

Safety guarantees (Fail-Closed):
- Defaults to ``--mode dry_run`` (shadow mode; zero robot motion).
- Authenticates every ``GET /health`` and ``POST /infer`` request with Bearer Token.
- Enforces connect/read timeouts, optional background ``/health`` heartbeat watchdog,
  camera freshness checks, response ``request_id``/``frame_seq`` matching, and finite
  chunk checks.
- Any network disconnect, timeout, HTTP/protocol error, camera fault, or ``SIGINT``/
  ``SIGTERM`` immediately invokes ``executor.trigger_estop(reason)`` and exits cleanly.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import logging
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Callable
import uuid

import httpx
import numpy as np

# Allow running both as `python -m inference.robot.client` and `python inference/robot/client.py`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from inference.configs.loader import apply_config_defaults_to_parser  # type: ignore[no-redef]
    from inference.robot.camera_capture import (  # type: ignore[no-redef]
        AutoLifeCameraRig,
        CameraCaptureError,
        CameraRig,
        MockCameraRig,
    )
    from inference.robot.logger import RolloutLogger  # type: ignore[no-redef]
    from inference.shared.protocol import (  # type: ignore[no-redef]
        CONTENT_TYPE_INFER,
        PROTOCOL_VERSION,
        VALID_IMAGE_ENCODINGS,
        HealthResponse,
        ImageEncoding,
        InferRequest,
        InferResponse,
        ProtocolError,
        decode_infer_response,
        encode_infer_request,
        make_auth_headers,
    )
    from inference.robot.stage5_adapter import (  # type: ignore[no-redef]
        CANONICAL_BIMANUAL_WS_MIN_M,
        CANONICAL_STATE_FORMATS,
        DEFAULT_UMI_EGO_READY_STATE_20D,
        VALID_GRIPPER_REFS,
        VALID_PRE_POSES,
        VALID_STATE_FORMATS,
        Stage5API,
        build_stage5_executor,
        canonical_c_state_to_autolife_wrist_targets,
        evaluate_state_distribution,
        get_autolife_T_robot_from_e_star,
        load_stage5_api,
        observation_to_state_vector,
        quat_xyzw_to_rotmat,
        resolve_head_camera_pose_from_obs,
    )
else:
    from ..configs.loader import apply_config_defaults_to_parser
    from .camera_capture import (
        AutoLifeCameraRig,
        CameraCaptureError,
        CameraRig,
        MockCameraRig,
    )
    from .logger import RolloutLogger
    from ..shared.protocol import (
        CONTENT_TYPE_INFER,
        PROTOCOL_VERSION,
        VALID_IMAGE_ENCODINGS,
        HealthResponse,
        ImageEncoding,
        InferRequest,
        InferResponse,
        ProtocolError,
        decode_infer_response,
        encode_infer_request,
        make_auth_headers,
    )
    from .stage5_adapter import (
        CANONICAL_BIMANUAL_WS_MIN_M,
        CANONICAL_STATE_FORMATS,
        DEFAULT_UMI_EGO_READY_STATE_20D,
        VALID_GRIPPER_REFS,
        VALID_PRE_POSES,
        VALID_STATE_FORMATS,
        Stage5API,
        build_stage5_executor,
        canonical_c_state_to_autolife_wrist_targets,
        evaluate_state_distribution,
        get_autolife_T_robot_from_e_star,
        load_stage5_api,
        observation_to_state_vector,
        quat_xyzw_to_rotmat,
        resolve_head_camera_pose_from_obs,
    )

DEFAULT_TOKEN_ENV = "PI05_INFER_TOKEN"
_LOGGER = logging.getLogger("inference.client")


@dataclass
class ClientConfig:
    """Configuration for the synchronous receding-horizon inference client."""

    server_url: str = "http://127.0.0.1:8080"
    token: str = ""
    task: str = "pick up the object"
    mode: str = "dry_run"  # dry_run | step_confirm | closed_loop_safe
    image_encoding: ImageEncoding = "raw_rgb224"
    state_format: str = "eef20d"
    steps: int = 5  # <= 0 means run until interrupted or E-Stopped
    k_exec: int = 10
    hz: float = 10.0
    post_chunk_settle_s: float = 0.0
    active_arms: tuple[str, ...] = ("right",)
    max_step_m: float = 0.015
    max_rot_deg: float = 5.0
    max_gripper_step_01: float = 0.15
    test_scale_m: float = 0.01
    connect_timeout_s: float = 1.5
    read_timeout_s: float = 3.0
    write_timeout_s: float = 2.0
    health_timeout_s: float = 1.0
    obs_timeout_s: float = 1.0
    max_frame_age_ms: float = 250.0
    max_camera_skew_ms: float = 100.0
    max_consecutive_timeouts: int = 1
    heartbeat_interval_s: float = 0.0  # > 0 enables background /health watchdog
    save_frames: bool = False
    log_dir: str | Path | None = None
    install_signal_handlers: bool = True
    gripper_reference: str = "pad_bbox_center"
    neck_deg_fallback: tuple[float, float, float] | None = None
    leg_waist_deg_fallback: tuple[float, float, float, float] | None = None
    allow_state_format_mismatch: bool = False
    pre_pose: str = "none"  # none | umi_ego_ready
    pre_pose_state_20d: tuple[float, ...] | None = None
    pre_pose_max_steps: int = 80
    pre_pose_pos_tol_m: float = 0.015
    pre_pose_rot_tol_deg: float = 3.5
    pre_pose_gripper_tol_01: float = 0.06
    strict_init_state: bool = False
    init_state_ood_limit: float = 1.15


@dataclass
class SessionSummary:
    """Result returned by ``SyncInferenceClient.run()``."""

    steps_completed: int
    estopped: bool
    stop_reason: str | None
    log_path: Path | None
    rtt_ms_mean: float | None
    infer_ms_mean: float | None
    last_chunk_shape: tuple[int, int] | None
    has_norm_stats: bool | None
    action_semantics: str | None


class _HeartbeatWatchdog:
    """Background daemon pinging ``GET /health`` to trigger E-Stop on Wi-Fi drop."""

    def __init__(
        self,
        *,
        server_url: str,
        headers: dict[str, str],
        interval_s: float,
        timeout_s: float,
        max_failures: int,
        on_failure: Callable[[str], None],
    ) -> None:
        self._url = server_url.rstrip("/") + "/health"
        self._headers = dict(headers)
        self._interval_s = max(0.05, float(interval_s))
        self._timeout_s = max(0.1, float(timeout_s))
        self._max_failures = max(1, int(max_failures))
        self._on_failure = on_failure
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(
            target=self._run, name="pi05-heartbeat", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self._timeout_s + 0.5))
            self._thread = None

    def _run(self) -> None:
        failures = 0
        timeout = httpx.Timeout(
            connect=self._timeout_s,
            read=self._timeout_s,
            write=self._timeout_s,
            pool=self._timeout_s,
        )
        # Disable env proxies (trust_env=False) so LAN/localhost Wi-Fi traffic never hits Clash/SOCKS proxies.
        with httpx.Client(timeout=timeout, trust_env=False) as client:
            while not self._stop_event.wait(self._interval_s):
                try:
                    resp = client.get(self._url, headers=self._headers)
                    if resp.status_code != 200:
                        raise RuntimeError(f"HTTP {resp.status_code}")
                    health = HealthResponse.from_dict(resp.json())
                    if not health.ready or health.status != "ok":
                        raise RuntimeError(
                            f"server not ready (status={health.status}, ready={health.ready})"
                        )
                    failures = 0
                except Exception as exc:
                    failures += 1
                    _LOGGER.warning(
                        "Heartbeat failure %d/%d: %s", failures, self._max_failures, exc
                    )
                    if failures >= self._max_failures:
                        self._on_failure(f"wifi_heartbeat_lost:{type(exc).__name__}:{exc}")
                        return


class SyncInferenceClient:
    """Synchronous stop-observe-infer-execute client for AutoLife 310 over Wi-Fi."""

    def __init__(
        self,
        config: ClientConfig,
        *,
        camera_rig: CameraRig,
        executor: Any,
        stage5_api: Stage5API,
        http_client: httpx.Client | None = None,
    ) -> None:
        if config.image_encoding not in VALID_IMAGE_ENCODINGS:
            raise ValueError(f"Invalid image_encoding: {config.image_encoding!r}")
        if config.max_consecutive_timeouts < 1:
            raise ValueError("max_consecutive_timeouts must be >= 1")
        if not config.token or not config.token.strip():
            raise ValueError("Client Bearer token must be non-empty")
        if isinstance(config.k_exec, bool) or not isinstance(config.k_exec, int) or config.k_exec < 1:
            raise ValueError(f"k_exec must be int >= 1, got {config.k_exec!r}")
        if not np.isfinite(config.hz) or not (0.5 <= float(config.hz) <= 100.0):
            raise ValueError(f"hz must be finite in [0.5, 100.0], got {config.hz!r}")
        if not np.isfinite(config.max_step_m) or not (0.0 < float(config.max_step_m) < 0.05):
            raise ValueError(f"max_step_m must be finite in (0, 0.05), got {config.max_step_m!r}")
        if not np.isfinite(config.max_rot_deg) or not (0.0 < float(config.max_rot_deg) <= 30.0):
            raise ValueError(f"max_rot_deg must be finite in (0, 30.0], got {config.max_rot_deg!r}")
        if not np.isfinite(config.max_gripper_step_01) or not (0.0 < float(config.max_gripper_step_01) <= 1.0):
            raise ValueError(f"max_gripper_step_01 must be finite in (0, 1.0], got {config.max_gripper_step_01!r}")
        for tname in ("connect_timeout_s", "read_timeout_s", "write_timeout_s", "health_timeout_s", "obs_timeout_s"):
            tv = getattr(config, tname)
            if not np.isfinite(tv) or float(tv) <= 0.0:
                raise ValueError(f"{tname} must be finite > 0, got {tv!r}")

        # Enforce executor mode, backend read-only, and camera consistency at constructor boundary (P0-09)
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

        self.config = config
        self.camera_rig = camera_rig
        self.executor = executor
        self.stage5_api = stage5_api
        self._auth_headers = make_auth_headers(config.token)
        self._owns_http_client = http_client is None
        # Disable env proxies (trust_env=False) so same-Wi-Fi LAN traffic bypasses Clash/HTTP_PROXY.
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

    def _base_url(self) -> str:
        return self.config.server_url.rstrip("/")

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

    def check_health(self) -> HealthResponse:
        """Query ``GET /health`` with Bearer auth and validate readiness."""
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
        """Serialize ``req``, POST to ``/infer``, and validate the returned chunk."""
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

    def _install_signals(self) -> dict[int, Any]:
        if (
            not self.config.install_signal_handlers
            or threading.current_thread() is not threading.main_thread()
        ):
            return {}
        previous: dict[int, Any] = {}

        def _make_handler(prev_handler: Any) -> Callable[[int, Any], None]:
            def _handler(signum: int, frame: Any) -> None:
                # Strictly lock-free in signal context to avoid deadlock
                # (never call threading.Event.set() or trigger_estop() here).
                sig_name = signal.Signals(signum).name
                reason = f"signal:{sig_name}"
                if self._signal_stop_reason is None:
                    self._signal_stop_reason = reason
                # Notify Stage 5 via its lock-free signal entry before chaining.
                req_fn = getattr(self.executor, "request_estop_from_signal", None)
                if callable(req_fn):
                    req_fn(reason)
                # Chain into previous handler (e.g. Stage 5 dispatcher or default_int_handler).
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
        for sig, handler in previous.items():
            try:
                signal.signal(sig, handler)
            except (OSError, ValueError):
                pass

    @staticmethod
    def _quat_angle_deg(q1: np.ndarray, q2: np.ndarray) -> float:
        a = np.asarray(q1, dtype=np.float64).reshape(4)
        b = np.asarray(q2, dtype=np.float64).reshape(4)
        a = a / max(float(np.linalg.norm(a)), 1e-12)
        b = b / max(float(np.linalg.norm(b)), 1e-12)
        dot = min(1.0, max(0.0, abs(float(np.dot(a, b)))))
        return float(np.degrees(2.0 * np.arccos(dot)))

    def _run_pre_pose(self) -> dict[str, Any]:
        """Smoothly move active arms & grippers to an in-distribution starting pose via Stage 5 C1."""
        if self.config.pre_pose == "none":
            return {"enabled": False}
        if self.config.pre_pose not in VALID_PRE_POSES:
            raise ValueError(
                f"Unsupported pre_pose={self.config.pre_pose!r}; expected one of {VALID_PRE_POSES}"
            )
        if not self.stage5_api.is_real_stage5:
            raise RuntimeError("pre_pose requires real stage_5 SafeMotionExecutor (not fallback stub)")

        target_vec = (
            np.asarray(self.config.pre_pose_state_20d, dtype=np.float64)
            if self.config.pre_pose_state_20d is not None
            else DEFAULT_UMI_EGO_READY_STATE_20D
        )
        cur_obs = self.executor.read_observation(timeout_s=self.config.obs_timeout_s)
        require_full_head = (
            self.config.mode != "dry_run" and self.config.state_format == "canonical_c_e_star_20d"
        )
        T_BC_init = resolve_head_camera_pose_from_obs(
            cur_obs,
            neck_deg_fallback=self.config.neck_deg_fallback,
            leg_waist_deg_fallback=self.config.leg_waist_deg_fallback,
            require_full_head_pose=require_full_head,
        )
        all_poses, all_grippers = canonical_c_state_to_autolife_wrist_targets(
            cur_obs,
            target_state_20d=target_vec,
            reference=self.config.gripper_reference,
            T_B_C_robot=T_BC_init,
        )
        active = tuple(self.config.active_arms)
        tgt_poses = {s: all_poses[s] for s in active if s in all_poses}
        tgt_grippers = {s: all_grippers[s] for s in active if s in all_grippers}
        if not tgt_poses:
            raise ValueError(f"No valid active_arms in {active} for pre_pose")

        # Pre-validate final wrist & fingertip poses against SafetyConfig workspace, table, and bimanual separation
        # BEFORE sending the very first live motion command (P0-04).
        exec_cfg = getattr(self.executor, "config", None)
        if exec_cfg is not None:
            ws_min = np.asarray(exec_cfg.ws_min_m, dtype=np.float64)
            ws_max = np.asarray(exec_cfg.ws_max_m, dtype=np.float64)
            table_h = getattr(exec_cfg, "table_height_m", None)
            min_sep = float(getattr(exec_cfg, "min_bimanual_tip_sep_m", 0.025))
            pre_tips: dict[str, np.ndarray] = {}
            for s in tgt_poses:
                tp, tq = tgt_poses[s]
                if np.any(tp < ws_min - 1e-9) or np.any(tp > ws_max + 1e-9):
                    raise ValueError(
                        f"pre_pose target wrist for {s!r} arm ({tp.round(4).tolist()}) outside workspace "
                        f"[{ws_min.tolist()}, {ws_max.tolist()}]"
                    )
                T_re = get_autolife_T_robot_from_e_star(s, reference=self.config.gripper_reference)
                tip_p = tp + (quat_xyzw_to_rotmat(tq) @ T_re[:3, 3])
                pre_tips[s] = tip_p
                if table_h is not None and float(tip_p[2]) < float(table_h) - 1e-9:
                    raise ValueError(
                        f"pre_pose target fingertip for {s!r} arm Z={tip_p[2]:.4f}m violates table_height_m={float(table_h):.4f}m"
                    )
            if "left" in pre_tips and "right" in pre_tips and min_sep > 0.0:
                if float(np.linalg.norm(pre_tips["left"] - pre_tips["right"])) < min_sep:
                    raise ValueError("pre_pose target fingertips violate bimanual collision separation")

        _LOGGER.info(
            "Starting pre-pose %r for arms=%s (mode=%s, max_steps=%d, hz=%.1f)",
            self.config.pre_pose,
            active,
            self.config.mode,
            self.config.pre_pose_max_steps,
            self.config.hz,
        )
        period_s = 1.0 / max(self.config.hz, 0.5)
        steps_taken = 0
        converged = False
        max_pos_err = float("inf")
        max_rot_err = float("inf")
        max_grip_err = float("inf")

        for step_idx in range(max(1, int(self.config.pre_pose_max_steps))):
            if (
                self._signal_stop_reason is not None
                or self._stop_event.is_set()
                or self.executor.is_estopped
            ):
                raise RuntimeError(self._signal_stop_reason or self.executor.estop_reason or "pre_pose_interrupted")

            if self.config.mode != "dry_run" and step_idx > 0:
                cur_obs = self.executor.read_observation(timeout_s=self.config.obs_timeout_s)
                T_BC_now = resolve_head_camera_pose_from_obs(
                    cur_obs,
                    neck_deg_fallback=self.config.neck_deg_fallback,
                    leg_waist_deg_fallback=self.config.leg_waist_deg_fallback,
                    require_full_head_pose=require_full_head,
                )
                head_dp = float(np.linalg.norm(T_BC_now[:3, 3] - T_BC_init[:3, 3]))
                tr_rel = float(np.trace(T_BC_init[:3, :3].T @ T_BC_now[:3, :3]))
                head_dr = float(np.degrees(np.arccos(max(-1.0, min(1.0, 0.5 * (tr_rel - 1.0))))))
                if head_dp > 0.040 or head_dr > 5.0:
                    raise RuntimeError(
                        f"Head/waist camera frame moved during pre_pose "
                        f"(dp={head_dp*1000:.1f}mm, dr={head_dr:.2f}deg); aborting pre_pose."
                    )

            max_pos_err = max(
                float(np.linalg.norm(cur_obs.get_arm_pose(s)[0] - tgt_poses[s][0]))
                for s in tgt_poses
            )
            max_rot_err = max(
                self._quat_angle_deg(cur_obs.get_arm_pose(s)[1], tgt_poses[s][1])
                for s in tgt_poses
            )
            max_grip_err = max(
                abs(float(cur_obs.get_gripper_01(s)) - tgt_grippers[s])
                for s in tgt_grippers
            )
            if (
                max_pos_err <= self.config.pre_pose_pos_tol_m
                and max_rot_err <= self.config.pre_pose_rot_tol_deg
                and max_grip_err <= self.config.pre_pose_gripper_tol_01
            ):
                converged = True
                break

            t_step0 = time.perf_counter()
            res = self.executor.validate_and_step(
                cur_obs,
                target_poses=tgt_poses,
                target_grippers_01=tgt_grippers,
                step_index=step_idx,
                obs_timeout_s=self.config.obs_timeout_s,
            )
            if not res.accepted:
                raise RuntimeError(
                    f"Stage 5 rejected pre_pose step {step_idx}: {getattr(res, 'rejection_reason', 'rejected')}"
                )
            steps_taken += 1

            if self.config.mode == "dry_run":
                if getattr(res, "left", None) is not None:
                    cur_obs.left_pos = res.left.target_pos.copy()
                    cur_obs.left_quat_xyzw = res.left.target_quat_xyzw.copy()
                    cur_obs.left_gripper_01 = float(res.left.target_gripper_01)
                if getattr(res, "right", None) is not None:
                    cur_obs.right_pos = res.right.target_pos.copy()
                    cur_obs.right_quat_xyzw = res.right.target_quat_xyzw.copy()
                    cur_obs.right_gripper_01 = float(res.right.target_gripper_01)
                cur_obs.ts_ns = time.time_ns()
                cur_obs.recv_monotonic_ns = time.monotonic_ns()
            elif self.config.mode == "closed_loop_safe":
                rem_s = period_s - (time.perf_counter() - t_step0)
                if rem_s > 0.0:
                    time.sleep(rem_s)
            elif self.config.mode == "step_confirm":
                # step_confirm 下发后等待机械臂/夹爪物理到位再读下一步观测，避免误触发 STEP_CONFIRM 漂移拦截
                if period_s > 0.0:
                    time.sleep(period_s)

        if not converged:
            if self.config.mode != "dry_run":
                cur_obs = self.executor.read_observation(timeout_s=self.config.obs_timeout_s)
            max_pos_err = max(
                float(np.linalg.norm(cur_obs.get_arm_pose(s)[0] - tgt_poses[s][0]))
                for s in tgt_poses
            )
            max_rot_err = max(
                self._quat_angle_deg(cur_obs.get_arm_pose(s)[1], tgt_poses[s][1])
                for s in tgt_poses
            )
            max_grip_err = max(
                abs(float(cur_obs.get_gripper_01(s)) - tgt_grippers[s])
                for s in tgt_grippers
            )
            converged = (
                max_pos_err <= self.config.pre_pose_pos_tol_m
                and max_rot_err <= self.config.pre_pose_rot_tol_deg
                and max_grip_err <= self.config.pre_pose_gripper_tol_01
            )
            if not converged:
                raise RuntimeError(
                    f"pre_pose did not converge within {self.config.pre_pose_max_steps} steps "
                    f"(pos_err={max_pos_err*1000:.1f}mm, rot_err={max_rot_err:.2f}deg, grip_err={max_grip_err:.3f})"
                )

        if self.config.mode == "dry_run":
            self._dry_run_obs = cur_obs.copy()

        _LOGGER.info(
            "Pre-pose %r converged in %d step(s) (pos_err=%.2fmm, rot_err=%.2fdeg, grip_err=%.3f)",
            self.config.pre_pose,
            steps_taken,
            max_pos_err * 1000.0,
            max_rot_err,
            max_grip_err,
        )
        return {
            "enabled": True,
            "preset": self.config.pre_pose,
            "steps_taken": steps_taken,
            "converged": converged,
            "pos_err_mm": round(max_pos_err * 1000.0, 3),
            "rot_err_deg": round(max_rot_err, 3),
            "grip_err_01": round(max_grip_err, 4),
        }

    def run(self) -> SessionSummary:
        """Execute the full pre-flight -> synchronous receding-horizon loop -> teardown."""
        prev_signals = self._install_signals()
        watchdog: _HeartbeatWatchdog | None = None
        steps_completed = 0
        rtts_ms: list[float] = []
        infers_ms: list[float] = []
        last_chunk_shape: tuple[int, int] | None = None
        last_has_norm_stats: bool | None = None
        last_semantics: str | None = None

        if self.config.log_dir is not None:
            self._logger = RolloutLogger(
                self.config.log_dir,
                save_frames=self.config.save_frames,
            )

        try:
            # 1) Pre-flight server /health check
            try:
                health = self.check_health()
            except Exception as exc:
                self._trigger_fail_closed(
                    f"health_check_failed:{type(exc).__name__}:{exc}",
                    frame_seq=0,
                    error_type=type(exc).__name__,
                    detail=str(exc),
                )
                return self._finish(
                    steps_completed,
                    rtts_ms,
                    infers_ms,
                    last_chunk_shape,
                    last_has_norm_stats,
                    last_semantics,
                )

            # 2) Pre-flight camera health check (enforcing the same freshness & skew limits!)
            try:
                cam_health = self.camera_rig.health_check(
                    max_frame_age_ms=self.config.max_frame_age_ms,
                    max_skew_ms=self.config.max_camera_skew_ms,
                )
            except TypeError:
                cam_health = self.camera_rig.health_check()
            except Exception as exc:
                self._trigger_fail_closed(
                    f"camera_health_failed:{type(exc).__name__}:{exc}",
                    frame_seq=0,
                    error_type=type(exc).__name__,
                    detail=str(exc),
                )
                return self._finish(
                    steps_completed,
                    rtts_ms,
                    infers_ms,
                    last_chunk_shape,
                    last_has_norm_stats,
                    last_semantics,
                )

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
            if health.action_semantics == "canonical_e_star_20d":
                if not health.has_norm_stats or health.action_dim != 20:
                    self._trigger_fail_closed(
                        f"uncalibrated_canonical_policy: canonical_e_star_20d requires has_norm_stats=True "
                        f"and action_dim=20 (got has_norm_stats={health.has_norm_stats}, action_dim={health.action_dim})",
                        frame_seq=0,
                        error_type="UncalibratedCanonicalPolicy",
                    )
                    return self._finish(
                        steps_completed,
                        rtts_ms,
                        infers_ms,
                        last_chunk_shape,
                        last_has_norm_stats,
                        last_semantics,
                    )
                if not self.config.allow_state_format_mismatch:
                    if (
                        health.expected_state_format is not None
                        and self.config.state_format != health.expected_state_format
                    ):
                        self._trigger_fail_closed(
                            f"state_format_mismatch: checkpoint requires --state-format "
                            f"{health.expected_state_format!r} (got {self.config.state_format!r})",
                            frame_seq=0,
                            error_type="StateFormatMismatch",
                            detail=(
                                f"Checkpoint deploy metadata declares expected_state_format="
                                f"{health.expected_state_format!r}, which does not match client "
                                f"state_format={self.config.state_format!r}."
                            ),
                        )
                        return self._finish(
                            steps_completed,
                            rtts_ms,
                            infers_ms,
                            last_chunk_shape,
                            last_has_norm_stats,
                            last_semantics,
                        )
                    if self.config.state_format not in CANONICAL_STATE_FORMATS:
                        self._trigger_fail_closed(
                            f"state_format_mismatch: calibrated canonical_e_star_20d checkpoint requires "
                            f"--state-format in {CANONICAL_STATE_FORMATS} (got {self.config.state_format!r})",
                            frame_seq=0,
                            error_type="StateFormatMismatch",
                            detail=(
                                "Refusing to send base-frame state to a fine-tuned canonical_e_star_20d "
                                "policy (would cause severe OOD motion). Pass --state-format "
                                "canonical_c_e_star_20d (umi_ego) or canonical_inter_hand_e_star_20d (umi)."
                            ),
                        )
                        return self._finish(
                            steps_completed,
                            rtts_ms,
                            infers_ms,
                            last_chunk_shape,
                            last_has_norm_stats,
                            last_semantics,
                        )

            if (
                health.has_norm_stats
                and health.action_semantics == "canonical_e_star_20d"
                and set(self.config.active_arms) != {"left", "right"}
            ):
                _LOGGER.warning(
                    "Running bimanual 20D canonical_e_star_20d policy with active_arms=%s "
                    "(pass --active-arms left,right for full dual-arm execution).",
                    self.config.active_arms,
                )

            # 2.5) Validate strict-init-state quantile availability BEFORE any live pre-pose motion!
            if self.config.strict_init_state:
                if (
                    health.state_q01 is None
                    or health.state_q99 is None
                    or len(health.state_q01) != health.expected_state_dim
                    or len(health.state_q99) != health.expected_state_dim
                ):
                    self._trigger_fail_closed(
                        f"strict_init_state_missing_quantiles: --strict-init-state requires checkpoint "
                        f"state_q01/state_q99 matching expected_state_dim={health.expected_state_dim} in GET /health.",
                        frame_seq=0,
                        error_type="MissingStateQuantiles",
                    )
                    return self._finish(
                        steps_completed,
                        rtts_ms,
                        infers_ms,
                        last_chunk_shape,
                        last_has_norm_stats,
                        last_semantics,
                    )

            # 2.6) Start background Wi-Fi heartbeat watchdog BEFORE any live pre-pose motion (P0-08)
            if self.config.heartbeat_interval_s > 0.0:
                watchdog = _HeartbeatWatchdog(
                    server_url=self._base_url(),
                    headers=self._auth_headers,
                    interval_s=self.config.heartbeat_interval_s,
                    timeout_s=self.config.health_timeout_s,
                    max_failures=self.config.max_consecutive_timeouts,
                    on_failure=lambda reason: self._trigger_fail_closed(
                        reason, frame_seq=steps_completed, error_type="HeartbeatLost"
                    ),
                )
                watchdog.start()

            # 2.6) Optional Stage 5 safe pre-pose into training t=0 distribution
            pre_pose_report: dict[str, Any] = {"enabled": False}
            if self.config.pre_pose != "none":
                try:
                    pre_pose_report = self._run_pre_pose()
                except Exception as exc:
                    self._trigger_fail_closed(
                        f"pre_pose_failed:{type(exc).__name__}:{exc}",
                        frame_seq=0,
                        error_type=type(exc).__name__,
                        detail=str(exc),
                    )
                    return self._finish(
                        steps_completed,
                        rtts_ms,
                        infers_ms,
                        last_chunk_shape,
                        last_has_norm_stats,
                        last_semantics,
                    )

            if self._logger is not None:
                try:
                    self._logger.log_session_start(
                        {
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
                    )
                except Exception as exc:
                    self._trigger_fail_closed(
                        f"logger_start_failed:{type(exc).__name__}:{exc}",
                        frame_seq=0,
                        error_type=type(exc).__name__,
                        detail=str(exc),
                    )
                    return self._finish(
                        steps_completed,
                        rtts_ms,
                        infers_ms,
                        last_chunk_shape,
                        last_has_norm_stats,
                        last_semantics,
                    )

            # 4) Synchronous receding-horizon control loop
            consecutive_timeouts = 0
            frame_seq = 0
            init_state_checked = False
            while (
                self._signal_stop_reason is None
                and not self._stop_event.is_set()
                and not self.executor.is_estopped
            ):
                if self.config.steps > 0 and steps_completed >= self.config.steps:
                    break

                frame_seq += 1
                t_loop0 = time.perf_counter()

                # Step 4.1: Stop-and-observe current robot state via Stage 5 C1
                # (in dry_run with --pre-pose, continue from the simulated dry-run pose!)
                try:
                    if self.config.mode == "dry_run" and self._dry_run_obs is not None:
                        anchor_obs = self._dry_run_obs.copy()
                        anchor_obs.ts_ns = time.time_ns()
                        anchor_obs.recv_monotonic_ns = time.monotonic_ns()
                    else:
                        anchor_obs = self.executor.read_observation(
                            timeout_s=self.config.obs_timeout_s
                        )
                except Exception as exc:
                    self._trigger_fail_closed(
                        f"read_observation_failed:{type(exc).__name__}:{exc}",
                        frame_seq=frame_seq,
                        error_type=type(exc).__name__,
                        detail=str(exc),
                    )
                    break

                # Step 4.2: Synchronized 3-camera RGB 224x224 capture + freshness check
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

                # Step 4.3: Build protocol C2 request and POST /infer over Wi-Fi
                try:
                    require_full_head = (
                        self.config.mode != "dry_run"
                        and self.config.state_format == "canonical_c_e_star_20d"
                    )
                    state = observation_to_state_vector(
                        anchor_obs,
                        state_format=self.config.state_format,
                        reference=self.config.gripper_reference,
                        neck_deg_fallback=self.config.neck_deg_fallback,
                        leg_waist_deg_fallback=self.config.leg_waist_deg_fallback,
                        require_full_head_pose=require_full_head,
                    )
                    if not init_state_checked:
                        has_valid_q = (
                            health.state_q01 is not None
                            and health.state_q99 is not None
                            and len(health.state_q01) == int(state.shape[0])
                            and len(health.state_q99) == int(state.shape[0])
                        )
                        if self.config.strict_init_state and not has_valid_q:
                            raise RuntimeError(
                                "--strict-init-state requires checkpoint state_q01/state_q99 quantiles "
                                f"matching state_dim={state.shape[0]} in GET /health."
                            )
                        if has_valid_q:
                            assert health.state_q01 is not None and health.state_q99 is not None
                            dist_eval = evaluate_state_distribution(
                                state,
                                health.state_q01,
                                health.state_q99,
                                ood_norm_limit=self.config.init_state_ood_limit,
                            )
                            if not dist_eval["in_distribution"]:
                                ood_summary = ", ".join(
                                    f"{d['name']}={d['value']} (norm={d['norm']:+.2f}, q01..q99=[{d['q01']},{d['q99']}])"
                                    for d in dist_eval["ood_dims"]
                                )
                                if self.config.strict_init_state:
                                    raise RuntimeError(
                                        f"Initial observation.state OOD (|norm|>{self.config.init_state_ood_limit}): "
                                        f"{ood_summary}. Run with --pre-pose umi_ego_ready."
                                    )
                                _LOGGER.warning(
                                    "Initial t=0 observation.state has %d OOD dim(s) (|norm|>%.2f): %s | "
                                    "Recommend passing --pre-pose umi_ego_ready before rollout.",
                                    len(dist_eval["ood_dims"]),
                                    self.config.init_state_ood_limit,
                                    ood_summary,
                                )
                    request_id = f"{self._session_id}-{frame_seq:06d}"
                    infer_req = InferRequest(
                        request_id=request_id,
                        frame_seq=frame_seq,
                        client_ts_ns=bundle.capture_ts_ns,
                        image_encoding=self.config.image_encoding,
                        task=self.config.task,
                        state=state,
                        images=bundle.images,
                        camera_timestamps_ns=bundle.timestamps_ns,
                    )
                    infer_resp, rtt_ms, payload_bytes = self.request_inference(infer_req)
                    # Enforce session model-contract & server-generation binding on EVERY response (P0-05 & P0-08)
                    if (
                        infer_resp.model_id != health.model_id
                        or infer_resp.action_semantics != health.action_semantics
                        or infer_resp.has_norm_stats != health.has_norm_stats
                        or tuple(infer_resp.chunk.shape) != (health.chunk_size, health.action_dim)
                        or (
                            health.server_generation_id is not None
                            and infer_resp.server_generation_id != health.server_generation_id
                        )
                    ):
                        raise ProtocolError(
                            f"model_contract_mismatch on frame_seq={frame_seq}: "
                            f"approved=({health.model_id!r}, {health.action_semantics!r}, "
                            f"norm={health.has_norm_stats}, shape=({health.chunk_size},{health.action_dim}), "
                            f"gen={health.server_generation_id!r}) "
                            f"!= response=({infer_resp.model_id!r}, {infer_resp.action_semantics!r}, "
                            f"norm={infer_resp.has_norm_stats}, shape={tuple(infer_resp.chunk.shape)}, "
                            f"gen={infer_resp.server_generation_id!r})"
                        )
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
                        self._trigger_fail_closed(
                            f"network_timeout_or_disconnect:{type(exc).__name__}:{exc}",
                            frame_seq=frame_seq,
                            error_type=type(exc).__name__,
                            detail=str(exc),
                        )
                        break
                    continue
                except Exception as exc:
                    self._trigger_fail_closed(
                        f"infer_failed:{type(exc).__name__}:{exc}",
                        frame_seq=frame_seq,
                        error_type=type(exc).__name__,
                        detail=str(exc),
                    )
                    break

                if (
                    self._signal_stop_reason is not None
                    or self._stop_event.is_set()
                    or self.executor.is_estopped
                ):
                    break

                # Step 4.4: Hand off validated 50xD chunk to Stage 5 SafeMotionExecutor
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
                    self._trigger_fail_closed(
                        f"stage5_execute_chunk_failed:{type(exc).__name__}:{exc}",
                        frame_seq=frame_seq,
                        error_type=type(exc).__name__,
                        detail=str(exc),
                    )
                    break
                exec_ms = (time.perf_counter() - t_exec0) * 1000.0
                loop_total_ms = (time.perf_counter() - t_loop0) * 1000.0

                executed_steps = int(getattr(report, "executed_steps", 0))
                chunk_rejected = bool(getattr(report, "chunk_rejected", False))
                chunk_aborted = bool(getattr(report, "aborted", False))
                if executed_steps > 0 and not chunk_rejected:
                    steps_completed += 1
                    init_state_checked = True
                    # Propagate simulated dry_run pose across chunks when pre_pose initialized dry_run_obs
                    if self.config.mode == "dry_run" and self._dry_run_obs is not None:
                        s_res_list = getattr(report, "step_results", ())
                        for sr in reversed(s_res_list):
                            if getattr(sr, "accepted", False):
                                if getattr(sr, "left", None) is not None:
                                    self._dry_run_obs.left_pos = sr.left.target_pos.copy()
                                    self._dry_run_obs.left_quat_xyzw = sr.left.target_quat_xyzw.copy()
                                    self._dry_run_obs.left_gripper_01 = float(sr.left.target_gripper_01)
                                if getattr(sr, "right", None) is not None:
                                    self._dry_run_obs.right_pos = sr.right.target_pos.copy()
                                    self._dry_run_obs.right_quat_xyzw = sr.right.target_quat_xyzw.copy()
                                    self._dry_run_obs.right_gripper_01 = float(sr.right.target_gripper_01)
                                break
                rtts_ms.append(rtt_ms)
                infers_ms.append(infer_resp.infer_ms)
                last_chunk_shape = (int(infer_resp.chunk.shape[0]), int(infer_resp.chunk.shape[1]))
                last_has_norm_stats = infer_resp.has_norm_stats
                last_semantics = infer_resp.action_semantics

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
                    last_chunk_shape,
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
                        self._trigger_fail_closed(
                            f"logger_step_failed:{type(exc).__name__}:{exc}",
                            frame_seq=frame_seq,
                            error_type=type(exc).__name__,
                            detail=str(exc),
                        )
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

                # Wait briefly for robot low-level servo to settle before capturing next chunk's
                # anchor_obs + camera images, preventing lag-induced anchor snap-back.
                if (
                    self.config.mode == "closed_loop_safe"
                    and self.config.post_chunk_settle_s > 0.0
                    and (self.config.steps <= 0 or steps_completed < self.config.steps)
                ):
                    settle_end = time.perf_counter() + float(self.config.post_chunk_settle_s)
                    while time.perf_counter() < settle_end:
                        if (
                            self._signal_stop_reason is not None
                            or self._stop_event.is_set()
                            or self.executor.is_estopped
                        ):
                            break
                        time.sleep(min(0.02, max(0.0, settle_end - time.perf_counter())))

            if self._signal_stop_reason is not None:
                self._trigger_fail_closed(
                    self._signal_stop_reason,
                    frame_seq=steps_completed,
                    error_type="SignalInterrupt",
                    detail="Control loop stopped by OS signal",
                )

            return self._finish(
                steps_completed,
                rtts_ms,
                infers_ms,
                last_chunk_shape,
                last_has_norm_stats,
                last_semantics,
            )
        except KeyboardInterrupt:
            reason = self._signal_stop_reason or "signal:SIGINT"
            _LOGGER.warning("Interrupted (%s) — triggering immediate E-Stop", reason)
            self._trigger_fail_closed(
                reason,
                frame_seq=steps_completed,
                error_type="KeyboardInterrupt",
                detail="Operator interrupted control loop",
            )
            return self._finish(
                steps_completed,
                rtts_ms,
                infers_ms,
                last_chunk_shape,
                last_has_norm_stats,
                last_semantics,
            )
        finally:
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
            # Restore outer signal handlers BEFORE closing Stage 5 executor so
            # Stage 5 cleanly unregisters its dispatcher without leaving stale refs.
            try:
                self._restore_signals(prev_signals)
            except Exception:
                pass
            if hasattr(self.executor, "close") and callable(self.executor.close):
                try:
                    self.executor.close()
                except Exception:
                    pass

    def _finish(
        self,
        steps_completed: int,
        rtts_ms: list[float],
        infers_ms: list[float],
        last_chunk_shape: tuple[int, int] | None,
        last_has_norm_stats: bool | None,
        last_semantics: str | None,
    ) -> SessionSummary:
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
            steps_completed=steps_completed,
            estopped=estopped,
            stop_reason=self._stop_reason,
            log_path=log_path,
            rtt_ms_mean=float(np.mean(rtts_ms)) if rtts_ms else None,
            infer_ms_mean=float(np.mean(infers_ms)) if infers_ms else None,
            last_chunk_shape=last_chunk_shape,
            has_norm_stats=last_has_norm_stats,
            action_semantics=last_semantics,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="AutoLife 310 same-Wi-Fi synchronous pi0.5 inference client (zero torch/lerobot)."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to robot rollout hyperparameter YAML/JSON (e.g. inference/configs/robot_autolife_umi_ego.yaml); CLI flags override config values",
    )
    parser.add_argument(
        "--server-url",
        default="http://127.0.0.1:8080",
        help="Workstation server URL, e.g. http://<workstation-wifi-ip>:8080 or http://127.0.0.1:8080",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get(DEFAULT_TOKEN_ENV, ""),
        help=f"Bearer token matching server (or set env {DEFAULT_TOKEN_ENV})",
    )
    parser.add_argument(
        "--task",
        default="pick up the object on the table",
        help="Natural language task prompt for pi0.5",
    )
    parser.add_argument(
        "--mode",
        choices=("dry_run", "step_confirm", "closed_loop_safe"),
        default="dry_run",
        help="Stage 5 execution mode (default: dry_run shadow mode)",
    )
    parser.add_argument(
        "--image-encoding",
        choices=VALID_IMAGE_ENCODINGS,
        default="raw_rgb224",
        help="Image wire format: raw_rgb224 (451KB lossless, default) or jpeg_q90 (<60KB)",
    )
    parser.add_argument(
        "--state-format",
        choices=VALID_STATE_FORMATS,
        default="eef20d",
        help=(
            "RobotObservation -> state vector encoding. Use eef20d for pi05_base test, "
            "canonical_c_e_star_20d for fine-tuned umi_ego, or canonical_inter_hand_e_star_20d for pure umi."
        ),
    )
    parser.add_argument(
        "--gripper-reference",
        choices=VALID_GRIPPER_REFS,
        default="pad_bbox_center",
        help="Stage 2.2/2.3 canonical fingertip reference point (default: pad_bbox_center)",
    )
    parser.add_argument(
        "--neck-deg-fallback",
        default=None,
        help="Optional fallback neck angles 'roll,pitch,yaw' in deg when obs lacks head_pose & neck_deg",
    )
    parser.add_argument(
        "--leg-waist-deg-fallback",
        default=None,
        help="Optional fallback leg/waist angles 'ankle,knee,waist_pitch,waist_yaw' in deg when obs lacks head_pose & leg_waist_deg",
    )
    parser.add_argument(
        "--allow-state-format-mismatch",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Disable fail-closed guard blocking mismatched --state-format against calibrated checkpoints",
    )
    parser.add_argument(
        "--pre-pose",
        choices=VALID_PRE_POSES,
        default="none",
        help="Optional Stage 5 safe pre-pose into training t=0 distribution before policy rollout (e.g. umi_ego_ready)",
    )
    parser.add_argument(
        "--pre-pose-state",
        default=None,
        help="Optional custom 20D canonical_c_e_star_20d target state (20 comma-separated floats or JSON file path)",
    )
    parser.add_argument(
        "--pre-pose-max-steps",
        type=int,
        default=80,
        help="Maximum Stage 5 clamped steps allowed for --pre-pose convergence (default: 80)",
    )
    parser.add_argument("--pre-pose-pos-tol-m", type=float, default=0.015)
    parser.add_argument("--pre-pose-rot-tol-deg", type=float, default=3.5)
    parser.add_argument("--pre-pose-gripper-tol-01", type=float, default=0.06)
    parser.add_argument(
        "--strict-init-state",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fail-closed before step 1 if t=0 observation.state exceeds checkpoint [q01, q99] OOD limit",
    )
    parser.add_argument(
        "--init-state-ood-limit",
        type=float,
        default=1.15,
        help="Normalized [-1, 1] threshold used to flag OOD t=0 state dimensions (default: 1.15)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=5,
        help="Number of receding-horizon chunks to run (<=0 for continuous until Ctrl-C)",
    )
    parser.add_argument("--k-exec", type=int, default=10, help="Steps executed per chunk (default: 10)")
    parser.add_argument("--hz", type=float, default=10.0, help="Execution rate in Hz (default: 10.0)")
    parser.add_argument(
        "--post-chunk-settle-s",
        type=float,
        default=0.0,
        help="Seconds to let robot low-level servo settle after each closed_loop_safe chunk before next anchor/capture",
    )
    parser.add_argument(
        "--active-arms",
        default="auto",
        help="Comma-separated active arms ('left,right', 'right', 'left', or 'auto': bimanual for canonical 20D, right otherwise)",
    )
    parser.add_argument("--max-step-m", type=float, default=0.015)
    parser.add_argument("--max-rot-deg", type=float, default=5.0)
    parser.add_argument("--max-gripper-step-01", type=float, default=0.15)
    parser.add_argument("--test-scale-m", type=float, default=0.01)
    parser.add_argument(
        "--ws-min-m",
        default=None,
        help="Optional wrist-flange workspace lower bound 'x,y,z' in m (defaults to 0.06,-0.60,0.45 for canonical 20D)",
    )
    parser.add_argument(
        "--ws-max-m",
        default=None,
        help="Optional wrist-flange workspace upper bound 'x,y,z' in m (default: Stage 5 0.70,0.60,1.30)",
    )
    parser.add_argument(
        "--table-height-m",
        type=float,
        default=None,
        help="Optional measured table height in meters passed to Stage 5 SafetyConfig",
    )
    parser.add_argument(
        "--node-id",
        default=None,
        help="Optional AutoLife 310 ROS 2 node id (default: Stage 5 auto-resolve '0_310')",
    )

    parser.add_argument(
        "--mock-camera",
        action="store_true",
        help="Use deterministic MockCameraRig instead of AutoLife 310 SHM cameras",
    )
    parser.add_argument(
        "--mock-camera-dir",
        default=None,
        help="Optional local directory of images for MockCameraRig playback",
    )
    robot_group = parser.add_mutually_exclusive_group()
    robot_group.add_argument(
        "--mock-robot",
        action="store_true",
        help="Force mock robot backend in Stage 5 (no ROS 2 hardware needed)",
    )
    robot_group.add_argument(
        "--real-robot",
        action="store_true",
        help="Force real AutoLife 310 ROS 2 backend in Stage 5",
    )
    parser.add_argument("--void-cog-root", default=None, help="Optional path to void-cog autolife_s2 dir")

    parser.add_argument("--connect-timeout-s", type=float, default=1.5)
    parser.add_argument("--read-timeout-s", type=float, default=3.0)
    parser.add_argument("--health-timeout-s", type=float, default=1.0)
    parser.add_argument("--obs-timeout-s", type=float, default=1.0)
    parser.add_argument(
        "--command-timeout-s",
        type=float,
        default=None,
        help="Stage 5 watchdog timeout in seconds (default: max(obs_timeout_s, read_timeout_s + 1.0))",
    )
    parser.add_argument(
        "--anchor-max-age-s",
        type=float,
        default=None,
        help="Stage 5 maximum age of chunk anchor_obs in seconds (default: Stage 5 >= 3.0s)",
    )
    parser.add_argument(
        "--tracking-stall-pos-err-m",
        type=float,
        default=None,
        help="Stage 5 closed-loop tracking stall position error threshold in meters (default: Stage 5 default)",
    )
    parser.add_argument(
        "--tracking-stall-rot-err-deg",
        type=float,
        default=None,
        help="Stage 5 closed-loop tracking stall rotation error threshold in degrees (default: Stage 5 default)",
    )
    parser.add_argument(
        "--max-consecutive-tracking-stall",
        type=int,
        default=None,
        help="Stage 5 consecutive non-converging steps before Tracking Stall E-Stop (default: Stage 5 default)",
    )
    parser.add_argument("--max-frame-age-ms", type=float, default=250.0)
    parser.add_argument("--max-camera-skew-ms", type=float, default=100.0)
    parser.add_argument("--max-consecutive-timeouts", type=int, default=1)
    parser.add_argument(
        "--heartbeat-interval-s",
        type=float,
        default=None,
        help="Background /health heartbeat interval in seconds (default: 0.5 for live modes, 0 for dry_run)",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Directory to write session.jsonl (default: inference/rollouts/<timestamp>_<mode>)",
    )
    parser.add_argument(
        "--save-frames",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save 3x 224x224 RGB frames per step under <log-dir>/frames/",
    )
    parser.add_argument(
        "--require-real-stage5",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fail immediately if real stage_5 package cannot be imported (disable fallback stub)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    return parser


def parse_client_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, Path | None]:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_arg_parser()
    cfg_path = apply_config_defaults_to_parser(
        parser,
        raw_argv,
        section_keys=frozenset({"connection", "rollout", "pre_pose", "safety", "camera", "robot", "logging"}),
        csv_list_keys=frozenset(
            {
                "active_arms",
                "ws_min_m",
                "ws_max_m",
                "neck_deg_fallback",
                "leg_waist_deg_fallback",
                "pre_pose_state",
            }
        ),
    )
    return parser.parse_args(raw_argv), cfg_path


def main(argv: list[str] | None = None) -> int:
    args, cfg_path = parse_client_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if cfg_path is not None:
        _LOGGER.info("Loaded robot inference hyperparameters from %s", cfg_path)

    token = args.token.strip()
    if not token:
        raise SystemExit(
            f"ERROR: Bearer token is required (--token or env {DEFAULT_TOKEN_ENV})."
        )

    use_mock_camera = bool(args.mock_camera or args.mock_camera_dir)
    if args.real_robot:
        use_mock_robot = False
    elif args.mock_robot:
        use_mock_robot = True
    else:
        # Workstation smoke tests (`--mock-camera --mode dry_run`) automatically use mock robot.
        use_mock_robot = use_mock_camera

    heartbeat_interval = args.heartbeat_interval_s
    if heartbeat_interval is None:
        heartbeat_interval = 0.0 if args.mode == "dry_run" else 0.5

    if args.log_dir:
        log_dir = Path(args.log_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = Path(__file__).resolve().parents[1] / "rollouts" / f"{stamp}_{args.mode}"

    raw_arms = args.active_arms.strip().lower()
    if raw_arms == "auto":
        active_arms: tuple[str, ...] = (
            ("left", "right") if args.state_format in CANONICAL_STATE_FORMATS else ("right",)
        )
    else:
        active_arms = tuple(a.strip() for a in args.active_arms.split(",") if a.strip())
    if not active_arms:
        raise SystemExit("ERROR: --active-arms must specify at least one arm (left/right).")

    def _parse_csv_floats(raw: str | None, expected_len: int, flag: str) -> tuple[float, ...] | None:
        if raw is None or not str(raw).strip():
            return None
        parts = [p.strip() for p in str(raw).split(",") if p.strip()]
        if len(parts) != expected_len:
            raise SystemExit(f"ERROR: {flag} expects {expected_len} comma-separated floats, got {raw!r}")
        return tuple(float(p) for p in parts)

    neck_fallback = _parse_csv_floats(args.neck_deg_fallback, 3, "--neck-deg-fallback")
    leg_waist_fallback = _parse_csv_floats(args.leg_waist_deg_fallback, 4, "--leg-waist-deg-fallback")
    ws_min_m = _parse_csv_floats(args.ws_min_m, 3, "--ws-min-m")
    ws_max_m = _parse_csv_floats(args.ws_max_m, 3, "--ws-max-m")
    if ws_min_m is None and args.state_format in CANONICAL_STATE_FORMATS:
        ws_min_m = CANONICAL_BIMANUAL_WS_MIN_M

    pre_pose_state_20d: tuple[float, ...] | None = None
    if args.pre_pose_state:
        cand_path = Path(args.pre_pose_state).expanduser()
        if cand_path.is_file():
            import json as _json
            loaded = _json.loads(cand_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, list) or len(loaded) != 20:
                raise SystemExit(f"ERROR: --pre-pose-state JSON file must contain a 20-float list: {cand_path}")
            pre_pose_state_20d = tuple(float(v) for v in loaded)
        else:
            pre_pose_state_20d = _parse_csv_floats(args.pre_pose_state, 20, "--pre-pose-state")

    if args.real_robot and use_mock_camera and args.mode != "dry_run":
        raise SystemExit(
            "ERROR: Refusing --real-robot with --mock-camera in live motion mode "
            f"(--mode {args.mode}); synthetic/replayed images are only allowed in dry_run."
        )
    if not np.isfinite(args.hz) or not (0.5 <= float(args.hz) <= 100.0):
        raise SystemExit(f"ERROR: --hz must be finite in [0.5, 100.0], got {args.hz!r}")
    if args.k_exec < 1:
        raise SystemExit(f"ERROR: --k-exec must be >= 1, got {args.k_exec!r}")

    command_timeout_s = (
        float(args.command_timeout_s)
        if args.command_timeout_s is not None
        else max(float(args.obs_timeout_s), float(args.read_timeout_s) + 1.0)
    )

    stage5_api = load_stage5_api(
        allow_fallback=(not args.require_real_stage5 and use_mock_robot)
    )
    executor = build_stage5_executor(
        stage5_api,
        mode=args.mode,
        active_arms=active_arms,
        max_step_m=args.max_step_m,
        max_rot_deg=args.max_rot_deg,
        max_gripper_step_01=args.max_gripper_step_01,
        command_timeout_s=command_timeout_s,
        anchor_max_age_s=args.anchor_max_age_s,
        table_height_m=args.table_height_m,
        ws_min_m=ws_min_m,  # type: ignore[arg-type]
        ws_max_m=ws_max_m,  # type: ignore[arg-type]
        tracking_stall_pos_err_m=args.tracking_stall_pos_err_m,
        tracking_stall_rot_err_deg=args.tracking_stall_rot_err_deg,
        max_consecutive_tracking_stall=args.max_consecutive_tracking_stall,
        node_id=args.node_id,
        use_mock_robot=use_mock_robot,
        install_signal_handlers=True,
        gripper_reference=args.gripper_reference,
    )

    if use_mock_camera:
        camera_rig: CameraRig = MockCameraRig(image_dir=args.mock_camera_dir)
    else:
        camera_rig = AutoLifeCameraRig(void_cog_root=args.void_cog_root)

    cfg = ClientConfig(
        server_url=args.server_url,
        token=token,
        task=args.task,
        mode=args.mode,
        image_encoding=args.image_encoding,
        state_format=args.state_format,
        steps=args.steps,
        k_exec=args.k_exec,
        hz=args.hz,
        post_chunk_settle_s=max(0.0, float(args.post_chunk_settle_s)),
        active_arms=active_arms,
        max_step_m=args.max_step_m,
        max_rot_deg=args.max_rot_deg,
        max_gripper_step_01=args.max_gripper_step_01,
        test_scale_m=args.test_scale_m,
        connect_timeout_s=args.connect_timeout_s,
        read_timeout_s=args.read_timeout_s,
        health_timeout_s=args.health_timeout_s,
        obs_timeout_s=args.obs_timeout_s,
        max_frame_age_ms=args.max_frame_age_ms,
        max_camera_skew_ms=args.max_camera_skew_ms,
        max_consecutive_timeouts=args.max_consecutive_timeouts,
        heartbeat_interval_s=heartbeat_interval,
        save_frames=args.save_frames,
        log_dir=log_dir,
        gripper_reference=args.gripper_reference,
        neck_deg_fallback=neck_fallback,  # type: ignore[arg-type]
        leg_waist_deg_fallback=leg_waist_fallback,  # type: ignore[arg-type]
        allow_state_format_mismatch=bool(args.allow_state_format_mismatch),
        pre_pose=args.pre_pose,
        pre_pose_state_20d=pre_pose_state_20d,
        pre_pose_max_steps=args.pre_pose_max_steps,
        pre_pose_pos_tol_m=args.pre_pose_pos_tol_m,
        pre_pose_rot_tol_deg=args.pre_pose_rot_tol_deg,
        pre_pose_gripper_tol_01=args.pre_pose_gripper_tol_01,
        strict_init_state=bool(args.strict_init_state),
        init_state_ood_limit=args.init_state_ood_limit,
    )

    client = SyncInferenceClient(
        cfg,
        camera_rig=camera_rig,
        executor=executor,
        stage5_api=stage5_api,
    )
    summary = client.run()
    _LOGGER.info(
        "Session finished | steps=%d estopped=%s stop_reason=%s "
        "rtt_mean=%s infer_mean=%s chunk=%s log=%s",
        summary.steps_completed,
        summary.estopped,
        summary.stop_reason,
        f"{summary.rtt_ms_mean:.1f}ms" if summary.rtt_ms_mean is not None else "n/a",
        f"{summary.infer_ms_mean:.1f}ms" if summary.infer_ms_mean is not None else "n/a",
        summary.last_chunk_shape,
        summary.log_path,
    )
    failed = bool(
        summary.estopped
        or summary.stop_reason is not None
        or (cfg.steps > 0 and summary.steps_completed < cfg.steps)
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
