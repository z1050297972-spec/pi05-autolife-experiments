"""Stage 5 C1 契约回退桩（stage_5 冻结前并行开发用，仅限 mock / dry_run）。

当真实 ``stage_5`` 包不可导入且调用方显式允许回退时，由
``inference.robot.stage5_adapter.load_stage5_api`` 装配这些符号。回退执行器只在内存里
推演右臂目标、永不下发真实指令；``build_stage5_executor`` 会拒绝其驱动真机传输层，
``--require-real-stage5`` / ``allow_fallback=False`` 可彻底禁用回退。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import logging
import threading
import time
from typing import Any, Callable, Literal

import numpy as np

_LOGGER = logging.getLogger("inference.stage5_adapter")


class FallbackExecutionMode(str, Enum):
    DRY_RUN = "dry_run"
    STEP_CONFIRM = "step_confirm"
    CLOSED_LOOP_SAFE = "closed_loop_safe"


@dataclass
class FallbackRobotObservation:
    ts_ns: int
    left_pos: np.ndarray
    left_quat_xyzw: np.ndarray
    right_pos: np.ndarray
    right_quat_xyzw: np.ndarray
    left_gripper_01: float
    right_gripper_01: float
    neck_deg: np.ndarray | None = None


@dataclass
class FallbackSafetyConfig:
    mode: FallbackExecutionMode = FallbackExecutionMode.DRY_RUN
    active_arms: tuple[str, ...] = ("right",)
    max_step_m: float = 0.015
    max_rot_deg: float = 5.0
    max_gripper_step_01: float = 0.15
    ws_min_m: tuple[float, float, float] = (0.15, -0.60, 0.45)
    ws_max_m: tuple[float, float, float] = (0.70, 0.60, 1.30)
    command_timeout_s: float = 1.0


@dataclass
class FallbackActionChunkInput:
    frame_seq: int
    anchor_obs: FallbackRobotObservation
    raw_chunk: np.ndarray
    action_semantics: Literal["base_uncalibrated_test", "delta_eef_7d", "canonical_e_star_20d"]
    test_scale_m: float = 0.01


@dataclass
class FallbackSafeStepResult:
    step_index: int
    accepted: bool
    clipped: bool
    sent: bool
    reason: str = "ok"
    target_right_pos: list[float] | None = None
    delta_norm_m: float = 0.0


@dataclass
class FallbackChunkExecutionReport:
    frame_seq: int
    mode: str
    executed_steps: int
    clipped_steps: int
    rejected_steps: int
    estopped: bool
    stop_reason: str | None = None
    step_results: list[FallbackSafeStepResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_seq": self.frame_seq,
            "mode": self.mode,
            "executed_steps": self.executed_steps,
            "clipped_steps": self.clipped_steps,
            "rejected_steps": self.rejected_steps,
            "estopped": self.estopped,
            "stop_reason": self.stop_reason,
            "step_results": [
                {
                    "step_index": s.step_index,
                    "accepted": s.accepted,
                    "clipped": s.clipped,
                    "sent": s.sent,
                    "reason": s.reason,
                    "delta_norm_m": round(s.delta_norm_m, 6),
                }
                for s in self.step_results
            ],
        }


class FallbackSafeMotionExecutor:
    """内存版 C1 回退执行器：仅供 stage_5 冻结前 mock / dry_run 自测，永不下发真实指令。"""

    def __init__(
        self,
        config: FallbackSafetyConfig,
        *,
        confirm_fn: Callable[[str], bool] | None = None,
    ) -> None:
        self.config = config
        self._confirm_fn = confirm_fn
        self._lock = threading.Lock()
        self._estopped = False
        self._estop_reason: str | None = None
        self._left_pos = np.array([0.35, 0.25, 0.90], dtype=np.float64)
        self._left_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self._right_pos = np.array([0.35, -0.25, 0.90], dtype=np.float64)
        self._right_quat = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self._left_gripper = 0.5
        self._right_gripper = 0.5
        self.estop_history: list[str] = []

    @property
    def is_estopped(self) -> bool:
        with self._lock:
            return self._estopped

    @property
    def estop_reason(self) -> str | None:
        with self._lock:
            return self._estop_reason

    def trigger_estop(self, reason: str) -> None:
        with self._lock:
            self._estopped = True
            if self._estop_reason is None:
                self._estop_reason = reason
            self.estop_history.append(reason)
        _LOGGER.warning("[Stage5-Fallback] E-STOP triggered: %s", reason)

    def read_observation(self, timeout_s: float = 1.0) -> FallbackRobotObservation:
        del timeout_s
        return FallbackRobotObservation(
            ts_ns=time.time_ns(),
            left_pos=self._left_pos.copy(),
            left_quat_xyzw=self._left_quat.copy(),
            right_pos=self._right_pos.copy(),
            right_quat_xyzw=self._right_quat.copy(),
            left_gripper_01=self._left_gripper,
            right_gripper_01=self._right_gripper,
            neck_deg=np.zeros((3,), dtype=np.float64),
        )

    def validate_and_step(
        self,
        raw_step: np.ndarray,
        anchor_obs: FallbackRobotObservation,
        *,
        step_index: int,
        action_semantics: str,
        test_scale_m: float,
    ) -> FallbackSafeStepResult:
        if self.is_estopped:
            return FallbackSafeStepResult(
                step_index=step_index,
                accepted=False,
                clipped=False,
                sent=False,
                reason=f"estopped:{self._estop_reason}",
            )
        if not np.all(np.isfinite(raw_step)):
            self.trigger_estop("non_finite_action")
            return FallbackSafeStepResult(
                step_index=step_index,
                accepted=False,
                clipped=False,
                sent=False,
                reason="non_finite_action",
            )

        scale = float(test_scale_m) if action_semantics == "base_uncalibrated_test" else 1.0
        delta_xyz = np.asarray(raw_step[:3], dtype=np.float64) * scale
        norm_m = float(np.linalg.norm(delta_xyz))
        clipped = False
        if norm_m > self.config.max_step_m and norm_m > 1e-12:
            delta_xyz = delta_xyz * (self.config.max_step_m / norm_m)
            clipped = True

        target_pos = anchor_obs.right_pos + delta_xyz
        ws_min = np.asarray(self.config.ws_min_m, dtype=np.float64)
        ws_max = np.asarray(self.config.ws_max_m, dtype=np.float64)
        clamped_pos = np.clip(target_pos, ws_min, ws_max)
        if not np.allclose(clamped_pos, target_pos):
            clipped = True

        return FallbackSafeStepResult(
            step_index=step_index,
            accepted=True,
            clipped=clipped,
            sent=False,  # 回退桩永远不下发真实机器人指令
            reason="dry_run_stub",
            target_right_pos=clamped_pos.tolist(),
            delta_norm_m=float(np.linalg.norm(clamped_pos - anchor_obs.right_pos)),
        )

    def execute_chunk(
        self,
        chunk_input: FallbackActionChunkInput,
        k_exec: int = 10,
        hz: float = 10.0,
    ) -> FallbackChunkExecutionReport:
        steps_to_run = min(max(0, int(k_exec)), int(chunk_input.raw_chunk.shape[0]))
        results: list[FallbackSafeStepResult] = []
        executed = 0
        clipped = 0
        rejected = 0
        stop_reason: str | None = None

        for i in range(steps_to_run):
            if self.is_estopped:
                stop_reason = self._estop_reason or "estopped"
                break
            if self.config.mode == FallbackExecutionMode.STEP_CONFIRM:
                prompt = f"[STEP_CONFIRM] frame_seq={chunk_input.frame_seq} step={i}? [y/N]: "
                approved = (
                    bool(self._confirm_fn(prompt))
                    if self._confirm_fn is not None
                    else input(prompt).strip().lower() in ("y", "yes")
                )
                if not approved:
                    rejected += 1
                    stop_reason = "operator_declined"
                    break

            res = self.validate_and_step(
                chunk_input.raw_chunk[i],
                chunk_input.anchor_obs,
                step_index=i,
                action_semantics=chunk_input.action_semantics,
                test_scale_m=chunk_input.test_scale_m,
            )
            results.append(res)
            if res.accepted:
                executed += 1
                if res.clipped:
                    clipped += 1
            else:
                rejected += 1
                stop_reason = res.reason
                break
            if hz > 0 and self.config.mode != FallbackExecutionMode.DRY_RUN:
                time.sleep(1.0 / hz)

        return FallbackChunkExecutionReport(
            frame_seq=chunk_input.frame_seq,
            mode=self.config.mode.value,
            executed_steps=executed,
            clipped_steps=clipped,
            rejected_steps=rejected,
            estopped=self.is_estopped,
            stop_reason=stop_reason,
            step_results=results,
        )

    def close(self) -> None:
        return
