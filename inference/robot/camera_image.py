"""纯图像预处理与相机时间戳新鲜度校验工具（纯 numpy + cv2，零硬件/ML 依赖）。

职责：
- 保持宽高比的居中黑边 letterbox 缩放（``resize_with_pad_rgb`` / ``bgr_to_rgb224``），
  像素级对齐 OpenPI / LeRobot ``PI05Policy`` 的 ``resize_with_pad_torch``；
- 相机单帧时间戳新鲜度（拒绝超限未来时间）与多相机同步偏差计算。
"""

from __future__ import annotations  # 延迟求值类型注解

from typing import Mapping, Sequence

import numpy as np

from inference.shared.protocol import IMAGE_HEIGHT, IMAGE_WIDTH

# 显式导出图像预处理与时间戳检查工具。
__all__ = [
    "CameraCaptureError",  # 导出相机采集/校验异常类
    "MAX_FUTURE_TIMESTAMP_MS",  # 导出未来时间戳容忍上限（ms）
    "bgr_to_rgb224",  # 导出 BGR(A) 转 224x224 RGB 函数
    "compute_camera_skew_ms",  # 导出多相机同步偏差计算函数
    "compute_frame_age_ms",  # 导出单帧帧龄计算函数
    "resize_with_pad_rgb",  # 导出等比居中黑边缩放函数
]

_ONE_HOUR_NS = 3_600_000_000_000  # 1 小时对应的纳秒数，用于区分挂钟与单调时钟域
MAX_FUTURE_TIMESTAMP_MS = 50.0  # 允许的相机时间戳超前容差上限（ms），防时钟异常静默归零


class CameraCaptureError(RuntimeError):  # 相机采集、图像格式或时间戳校验异常
    """相机初始化、采集、图像校验或新鲜度检查失败时抛出。"""


# 等比缩放 RGB 图像并居中填充黑边至目标尺寸。
def resize_with_pad_rgb(
    rgb: np.ndarray,  # 输入 H×W×3 uint8 RGB 图像
    target_h: int = IMAGE_HEIGHT,  # 目标高度（像素）
    target_w: int = IMAGE_WIDTH,  # 目标宽度（像素）
) -> np.ndarray:  # 返回连续内存的 (target_h, target_w, 3) uint8 图像
    """将 RGB uint8 图像等比缩放并居中补黑边至 ``(target_h, target_w, 3)``。

    对齐 OpenPI / LeRobot ``PI05Policy`` 的 ``resize_with_pad_torch(..., mode="bilinear")``：
    - 保持宽高比（如 ``640x480`` → ``224x168``，上下各补 28 px 黑边）；
    - 使用 ``cv2.INTER_LINEAR``（与 ``F.interpolate(..., align_corners=False)`` 误差 < 1 灰阶）。
    """
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:  # 校验输入为 3 通道 ndarray
        raise CameraCaptureError(  # 非法维度或通道数时抛异常
            f"Expected 3-channel RGB image array, got shape={getattr(rgb, 'shape', None)}"  # 报告实际形状
        )  # 结束异常构造
    if rgb.dtype != np.uint8:  # 校验像素 dtype 严格为 uint8
        raise CameraCaptureError(f"Expected uint8 RGB image, got dtype={rgb.dtype}")  # 报告实际数据类型
    h, w, _ = rgb.shape  # 解包原图高与宽
    if h <= 0 or w <= 0 or target_h <= 0 or target_w <= 0:  # 拒绝零尺寸或负尺寸输入/目标
        raise CameraCaptureError(  # 抛出无效尺寸异常
            f"Invalid image/target dimensions: {(h, w)} -> {(target_h, target_w)}"  # 打印原图与目标尺寸
        )  # 结束异常构造
    if (h, w) == (target_h, target_w):  # 尺寸已精确匹配时跳过缩放与补边
        return np.ascontiguousarray(rgb, dtype=np.uint8)  # 确保返回 C 连续 uint8 数组

    import cv2

    ratio = max(w / float(target_w), h / float(target_h))
    resized_h = max(1, min(target_h, int(h / ratio)))  # 计算缩放后高度并钳制在 [1, target_h]
    resized_w = max(1, min(target_w, int(w / ratio)))  # 计算缩放后宽度并钳制在 [1, target_w]
    resized = cv2.resize(rgb, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)  # 双线性缩放对齐 OpenPI

    if (resized_h, resized_w) == (target_h, target_w):  # 宽高比与目标完全一致时无需补边
        return np.ascontiguousarray(resized, dtype=np.uint8)  # 返回连续内存数组

    pad_h0, _ = divmod(target_h - resized_h, 2)  # 计算顶部黑边高度（奇数余数留给底部）
    pad_w0, _ = divmod(target_w - resized_w, 2)  # 计算左侧黑边宽度（奇数余数留给右侧）
    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)  # 创建全黑 RGB 画布
    canvas[pad_h0 : pad_h0 + resized_h, pad_w0 : pad_w0 + resized_w] = resized  # 将缩放图居中贴入画布
    return canvas  # 返回居中补黑边后的目标图像


# 将 BGR(A) 帧转为连续内存的 224×224 RGB uint8 图像。
def bgr_to_rgb224(frame_bgr: np.ndarray, *, pad: bool = True) -> np.ndarray:
    """将输入 BGR(A) uint8 帧转换为连续内存 RGB ``(224, 224, 3) uint8``。

    ``pad=True``（默认）时做居中黑边 letterbox，避免 ``4:3`` / ``16:9`` 画面拉伸失真。
    """
    if not isinstance(frame_bgr, np.ndarray) or frame_bgr.ndim != 3:  # 校验输入为三维 ndarray
        raise CameraCaptureError(  # 抛出输入类型或维度错误
            f"Expected 3D BGR image array, got {type(frame_bgr).__name__} "  # 打印实际类型名
            f"shape={getattr(frame_bgr, 'shape', None)}"  # 打印实际形状
        )  # 结束异常构造
    if frame_bgr.dtype != np.uint8:  # 拒绝非 uint8 像素格式
        raise CameraCaptureError(f"Expected uint8 image, got dtype={frame_bgr.dtype}")  # 报告实际 dtype
    h, w, c = frame_bgr.shape  # 解包高、宽和通道数
    if h <= 0 or w <= 0:  # 拒绝空图像
        raise CameraCaptureError(f"Invalid empty image shape: {frame_bgr.shape}")  # 报告空形状

    import cv2

    if c == 3:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)  # 反转 B/R 通道顺序
    elif c == 4:  # 四通道 BGRA 去 alpha 后转 RGB
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2RGB)  # 丢弃透明通道并转换色彩序
    else:  # 拒绝灰度或其它非 3/4 通道格式
        raise CameraCaptureError(f"Expected 3 or 4 channels, got {c}")  # 报告非法通道数

    if pad:  # 默认采用保持宽高比的 letterbox 缩放
        return resize_with_pad_rgb(rgb, IMAGE_HEIGHT, IMAGE_WIDTH)  # 缩放补黑边至协议尺寸
    if (h, w) != (IMAGE_HEIGHT, IMAGE_WIDTH):  # 关闭补边且尺寸不符时直接拉伸
        rgb = cv2.resize(rgb, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_LINEAR)  # 双线性缩放至 224x224
    return np.ascontiguousarray(rgb, dtype=np.uint8)  # 确保输出为 C 连续 uint8 数组


# 自动匹配挂钟或单调时钟域计算单帧帧龄（ms），并拒绝超限未来时间戳。
def compute_frame_age_ms(ts_ns: int, now_wall_ns: int, now_mono_ns: int) -> float | None:
    """根据挂钟或单调时钟计算帧龄（ms）；无法匹配任一时钟域（偏差 > 1h）时返回 ``None``。

    超出 ``MAX_FUTURE_TIMESTAMP_MS`` 的未来时间戳直接拒绝，绝不静默截断为 ``0.0 ms``。
    """
    future_tol_ns = int(MAX_FUTURE_TIMESTAMP_MS * 1e6)  # 未来时间容差从 ms 换算为 ns
    if abs(now_wall_ns - ts_ns) < _ONE_HOUR_NS:  # 与系统挂钟差在 1h 内则判定为挂钟域
        delta_ns = now_wall_ns - ts_ns  # 正值为过去帧龄，负值表示时间戳超前当前时刻
        if delta_ns < -future_tol_ns:  # 超出未来容差上限直接 fail-closed
            raise CameraCaptureError(  # 抛出挂钟未来时间戳异常
                f"Camera timestamp is {-delta_ns / 1e6:.1f} ms in the future "  # 报告超前毫秒数
                f"(limit {MAX_FUTURE_TIMESTAMP_MS:.1f} ms)"  # 附带允许上限
            )  # 结束异常构造
        return max(0.0, delta_ns / 1e6)  # 容差内轻微超前钳制为 0.0 ms，其余换算为 ms
    if abs(now_mono_ns - ts_ns) < _ONE_HOUR_NS:  # 与单调钟差在 1h 内则判定为单调钟域
        delta_ns = now_mono_ns - ts_ns  # 计算单调钟域时间差（ns）
        if delta_ns < -future_tol_ns:  # 同样拒绝超限未来单调时间戳
            raise CameraCaptureError(  # 抛出单调钟未来时间戳异常
                f"Camera monotonic timestamp is {-delta_ns / 1e6:.1f} ms in the future "  # 报告超前毫秒数
                f"(limit {MAX_FUTURE_TIMESTAMP_MS:.1f} ms)"  # 附带允许上限
            )  # 结束异常构造
        return max(0.0, delta_ns / 1e6)  # 换算为非负帧龄（ms）
    return None  # 两个时钟域均相差超过 1h，交由上层决策


# 计算多路相机间的最大时间同步偏差（ms）。
def compute_camera_skew_ms(
    timestamps_ns: Mapping[str, int],  # 各相机名称到帧时间戳（ns）的映射
    *,  # 强制后续参数按关键字传递
    ages_ms: Sequence[float] | None = None,  # 混用时钟域时的同域帧龄回退估计（ms）
) -> float:  # 返回最大跨相机时间差（ms）
    """计算多路相机间的最大时间偏差（ms）；混用单调钟与挂钟时按同域帧龄差计算。"""
    vals = list(timestamps_ns.values())  # 提取全部相机时间戳列表
    if len(vals) < 2:  # 少于两路相机不存在同步偏差
        return 0.0  # 直接返回 0 ms
    span_ns = max(vals) - min(vals)  # 计算原始时间戳跨度（ns）
    if span_ns > _ONE_HOUR_NS:  # 跨度超 1h 说明混用了挂钟与单调时钟域
        if ages_ms is not None and len(ages_ms) >= 2:  # 若已算出各路帧龄则改用帧龄极差
            return max(0.0, float(max(ages_ms) - min(ages_ms)))  # 返回非负帧龄跨度（ms）
        raise CameraCaptureError(  # 既混域又缺少帧龄估计时禁止盲目相减
            "Inter-camera timestamps span mixed clock epochs without comparable age estimates"  # 报告时钟域冲突
        )  # 结束异常构造
    return float(span_ns) / 1e6  # 同域时间戳直接将 ns 跨度换算为 ms
