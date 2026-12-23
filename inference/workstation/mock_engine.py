"""工作站端引擎协议 ``InferenceEngine``、输出载体 ``EngineOutput`` 与纯 CPU ``MockPI05Engine``。

零 ``torch`` / ``lerobot`` 导入，专供协议测试与无 GPU 联调。
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Protocol

import numpy as np

from inference.shared.frame_header import ActionSemantics, ProtocolError
from inference.shared.request_codec import InferRequest


@dataclass(slots=True)
class EngineOutput:
    """推理引擎单次调用返回的动作块与各阶段耗时（ms）。"""

    chunk: np.ndarray  # (chunk_size, action_dim) float32
    preprocess_ms: float
    infer_ms: float
    postprocess_ms: float


class InferenceEngine(Protocol):
    """``PI05InferenceEngine`` 与 ``MockPI05Engine`` 共同实现的引擎接口。"""

    model_id: str
    checkpoint: str
    device: str
    dtype: str
    chunk_size: int
    action_dim: int
    expected_state_dim: int
    has_norm_stats: bool
    action_semantics: ActionSemantics
    warmup_done: bool
    expected_state_format: str | None
    calibration_fingerprint: str | None
    state_q01: tuple[float, ...] | None
    state_q99: tuple[float, ...] | None
    num_inference_steps: int | None

    def warmup(self) -> float: ...
    def infer(self, req: InferRequest) -> EngineOutput: ...
    def close(self) -> None: ...


class MockPI05Engine:
    """轻量级纯 CPU 确定性模拟引擎（零 ``torch`` / ``lerobot`` 导入）。"""

    def __init__(
        self,
        *,
        model_id: str = "mock/pi05_base",
        checkpoint: str = "mock://pi05_base",
        device: str = "cpu",
        dtype: str = "float32",
        chunk_size: int = 50,
        action_dim: int = 32,
        expected_state_dim: int = 32,
        has_norm_stats: bool = False,
        action_semantics: ActionSemantics = "base_uncalibrated_test",
        latency_ms: float = 2.0,
        expected_state_format: str | None = None,
        calibration_fingerprint: str | None = None,
        state_q01: tuple[float, ...] | None = None,
        state_q99: tuple[float, ...] | None = None,
        num_inference_steps: int = 10,
    ) -> None:
        self.model_id = model_id
        self.checkpoint = checkpoint
        self.device = device
        self.dtype = dtype
        self.chunk_size = int(chunk_size)
        self.action_dim = int(action_dim)
        self.expected_state_dim = int(expected_state_dim)
        self.has_norm_stats = bool(has_norm_stats)
        self.action_semantics: ActionSemantics = action_semantics
        self.latency_ms = max(0.0, float(latency_ms))
        self.warmup_done = False
        self.expected_state_format = expected_state_format
        self.calibration_fingerprint = calibration_fingerprint
        self.state_q01 = None if state_q01 is None else tuple(float(v) for v in state_q01)
        self.state_q99 = None if state_q99 is None else tuple(float(v) for v in state_q99)
        self.num_inference_steps = int(num_inference_steps)

    def warmup(self) -> float:
        t0 = time.perf_counter()
        self.warmup_done = True
        return (time.perf_counter() - t0) * 1000.0

    def infer(self, req: InferRequest) -> EngineOutput:
        t0 = time.perf_counter()
        if self.has_norm_stats and req.state.shape[0] != self.expected_state_dim:
            raise ProtocolError(
                f"Calibrated model expects state dim {self.expected_state_dim}, got {req.state.shape[0]}"
            )
        if not self.has_norm_stats and req.state.shape[0] > self.expected_state_dim:
            raise ProtocolError(
                f"State dim {req.state.shape[0]} exceeds max_state_dim {self.expected_state_dim}"
            )
        t_pre = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        if self.latency_ms > 0.0:
            time.sleep(self.latency_ms / 1000.0)

        head_mean = float(req.images["head"].mean()) / 255.0
        phase = float(req.frame_seq % 100) * 0.05 + head_mean
        if self.action_semantics == "canonical_e_star_20d" and self.action_dim == 20:
            chunk = np.zeros((self.chunk_size, 20), dtype=np.float32)
            t_steps = np.linspace(0.0, 1.0, self.chunk_size, dtype=np.float32)
            chunk[:, 0] = 0.002 * np.sin(phase + t_steps * np.pi * 0.5)
            chunk[:, 3] = 1.0
            chunk[:, 7] = 1.0
            chunk[:, 9] = 0.5
            chunk[:, 10] = 0.002 * np.sin(phase + t_steps * np.pi * 0.5)
            chunk[:, 13] = 1.0
            chunk[:, 17] = 1.0
            chunk[:, 19] = 0.5
        else:
            steps = np.linspace(0.0, 1.0, self.chunk_size, dtype=np.float32)[:, None]
            dims = np.arange(self.action_dim, dtype=np.float32)[None, :]
            chunk = (0.25 * np.sin(phase + steps * np.pi * 0.5 + dims * 0.1)).astype(np.float32)
        t_inf = (time.perf_counter() - t1) * 1000.0

        return EngineOutput(chunk=chunk, preprocess_ms=t_pre, infer_ms=t_inf, postprocess_ms=0.05)

    def close(self) -> None:
        return


__all__ = ["EngineOutput", "InferenceEngine", "MockPI05Engine"]
