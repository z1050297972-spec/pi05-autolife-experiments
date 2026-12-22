"""纯图像预处理与相机时间戳新鲜度校验工具（纯 numpy + cv2，零硬件/ML 依赖）。

职责：
- 保持宽高比的居中黑边 letterbox 缩放（``resize_with_pad_rgb`` / ``bgr_to_rgb224``），
  像素级对齐 OpenPI / LeRobot ``PI05Policy`` 的 ``resize_with_pad_torch``；
- 相机单帧时间戳新鲜度（拒绝超限未来时间）与多相机同步偏差计算。
"""

from __future__ import annotations

from typing import Mapping, Sequence

import cv2
import numpy as np

from inference.shared.protocol import IMAGE_HEIGHT, IMAGE_WIDTH

__all__ = [
    "CameraCaptureError",
    "MAX_FUTURE_TIMESTAMP_MS",
    "bgr_to_rgb224",
    "compute_camera_skew_ms",
    "compute_frame_age_ms",
    "resize_with_pad_rgb",
]

_ONE_HOUR_NS = 3_600_000_000_000
MAX_FUTURE_TIMESTAMP_MS = 50.0


class CameraCaptureError(RuntimeError):
    """相机初始化、采集、图像校验或新鲜度检查失败时抛出。"""


def resize_with_pad_rgb(
    rgb: np.ndarray,
    target_h: int = IMAGE_HEIGHT,
    target_w: int = IMAGE_WIDTH,
) -> np.ndarray:
    """将 RGB uint8 图像等比缩放并居中补黑边至 ``(target_h, target_w, 3)``。

    对齐 OpenPI / LeRobot ``PI05Policy`` 的 ``resize_with_pad_torch(..., mode="bilinear")``：
    - 保持宽高比（如 ``640x480`` → ``224x168``，上下各补 28 px 黑边）；
    - 使用 ``cv2.INTER_LINEAR``（与 ``F.interpolate(..., align_corners=False)`` 误差 < 1 灰阶）。
    """
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise CameraCaptureError(
            f"Expected 3-channel RGB image array, got shape={getattr(rgb, 'shape', None)}"
        )
    if rgb.dtype != np.uint8:
        raise CameraCaptureError(f"Expected uint8 RGB image, got dtype={rgb.dtype}")
    h, w, _ = rgb.shape
    if h <= 0 or w <= 0 or target_h <= 0 or target_w <= 0:
        raise CameraCaptureError(
            f"Invalid image/target dimensions: {(h, w)} -> {(target_h, target_w)}"
        )
    if (h, w) == (target_h, target_w):
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    ratio = max(w / float(target_w), h / float(target_h))
    resized_h = max(1, min(target_h, int(h / ratio)))
    resized_w = max(1, min(target_w, int(w / ratio)))
    resized = cv2.resize(rgb, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

    if (resized_h, resized_w) == (target_h, target_w):
        return np.ascontiguousarray(resized, dtype=np.uint8)

    pad_h0, _ = divmod(target_h - resized_h, 2)
    pad_w0, _ = divmod(target_w - resized_w, 2)
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    canvas[pad_h0 : pad_h0 + resized_h, pad_w0 : pad_w0 + resized_w] = resized
    return canvas


def bgr_to_rgb224(frame_bgr: np.ndarray, *, pad: bool = True) -> np.ndarray:
    """将输入 BGR(A) uint8 帧转换为连续内存 RGB ``(224, 224, 3) uint8``。

    ``pad=True``（默认）时做居中黑边 letterbox，避免 ``4:3`` / ``16:9`` 画面拉伸失真。
    """
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3:
        raise CameraCaptureError(
            f"Expected 3D BGR image array, got {type(frame_bgr).__name__} "
            f"shape={getattr(frame_bgr, 'shape', None)}"
        )
    if frame_bgr.dtype != np.uint8:
        raise CameraCaptureError(f"Expected uint8 image, got dtype={frame_bgr.dtype}")
    h, w, c = frame_bgr.shape
    if h <= 0 or w <= 0:
        raise CameraCaptureError(f"Invalid empty image shape: {frame_bgr.shape}")

    if c == 3:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    elif c == 4:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2RGB)
    else:
        raise CameraCaptureError(f"Expected 3 or 4 channels, got {c}")

    if pad:
        return resize_with_pad_rgb(rgb, IMAGE_HEIGHT, IMAGE_WIDTH)
    if (h, w) != (IMAGE_HEIGHT, IMAGE_WIDTH):
        rgb = cv2.resize(rgb, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(rgb, dtype=np.uint8)


def compute_frame_age_ms(ts_ns: int, now_wall_ns: int, now_mono_ns: int) -> float | None:
    """根据挂钟或单调时钟计算帧龄（ms）；无法匹配任一时钟域（偏差 > 1h）时返回 ``None``。

    超出 ``MAX_FUTURE_TIMESTAMP_MS`` 的未来时间戳直接拒绝，绝不静默截断为 ``0.0 ms``。
    """
    future_tol_ns = int(MAX_FUTURE_TIMESTAMP_MS * 1e6)
    if abs(now_wall_ns - ts_ns) < _ONE_HOUR_NS:
        delta_ns = now_wall_ns - ts_ns
        if delta_ns < -future_tol_ns:
            raise CameraCaptureError(
                f"Camera timestamp is {-delta_ns / 1e6:.1f} ms in the future "
                f"(limit {MAX_FUTURE_TIMESTAMP_MS:.1f} ms)"
            )
        return max(0.0, delta_ns / 1e6)
    if abs(now_mono_ns - ts_ns) < _ONE_HOUR_NS:
        delta_ns = now_mono_ns - ts_ns
        if delta_ns < -future_tol_ns:
            raise CameraCaptureError(
                f"Camera monotonic timestamp is {-delta_ns / 1e6:.1f} ms in the future "
                f"(limit {MAX_FUTURE_TIMESTAMP_MS:.1f} ms)"
            )
        return max(0.0, delta_ns / 1e6)
    return None


def compute_camera_skew_ms(
    timestamps_ns: Mapping[str, int],
    *,
    ages_ms: Sequence[float] | None = None,
) -> float:
    """计算多路相机间的最大时间偏差（ms）；混用单调钟与挂钟时按同域帧龄差计算。"""
    vals = list(timestamps_ns.values())
    if len(vals) < 2:
        return 0.0
    span_ns = max(vals) - min(vals)
    if span_ns > _ONE_HOUR_NS:
        if ages_ms is not None and len(ages_ms) >= 2:
            return max(0.0, float(max(ages_ms) - min(ages_ms)))
        raise CameraCaptureError(
            "Inter-camera timestamps span mixed clock epochs without comparable age estimates"
        )
    return float(span_ns) / 1e6
