"""结构化 JSONL 轨迹与耗时遥测日志器（支持可选三路 RGB 帧留存，严格 ``allow_nan=False``）。"""

from __future__ import annotations  # 延迟解析类型注解，减少运行时开销

from dataclasses import asdict, dataclass, field, is_dataclass  # 用于将 dataclass 报告对象递归展开为字典
import json  # 严格模式 JSONL 序列化（禁用 NaN/Infinity）
from pathlib import Path
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from inference.shared.frame_header import CAMERA_NAMES, JPEG_QUALITY
from inference.shared.log_writer import LogWriter, request_id_for_frame
from inference.shared.request_codec import InferRequest
from inference.shared.response_codec import InferResponse


def _to_jsonable(obj: Any) -> Any:  # 递归把任意常见报告对象转为严格 JSON 基础类型
    """递归将 dataclass、枚举和 numpy 数组转为严格 JSON 基础类型。"""
    if obj is None or isinstance(obj, (bool, int, float, str)):  # JSON 原生标量直接透传
        return obj  # 无需额外转换
    if hasattr(obj, "to_dict") and callable(obj.to_dict):  # 优先调用对象自定义的 to_dict 序列化协议
        return _to_jsonable(obj.to_dict())  # 递归处理返回值以防内嵌 ndarray/Path
    if is_dataclass(obj) and not isinstance(obj, type):  # 仅转换 dataclass 实例而非类对象本身
        return _to_jsonable(asdict(obj))  # 展开字段字典后继续递归归一化
    if isinstance(obj, np.ndarray):  # NumPy 数组转为嵌套 Python list
        return obj.tolist()  # 保留原始数值维度与元素类型
    if isinstance(obj, (np.floating, np.integer)):  # NumPy 标量（如 float32/int64）转为原生 Python 标量
        return obj.item()  # 避免 json.dumps 报不可序列化错误
    if isinstance(obj, Path):  # pathlib 路径转为字符串
        return str(obj)  # 保持路径可读文本形式
    if isinstance(obj, Mapping):  # 字典及其他映射类型递归规范化键值
        return {str(k): _to_jsonable(v) for k, v in obj.items()}  # 强制键转为 str 以符合 JSON 规范
    if isinstance(obj, (list, tuple)):  # 列表或元组统一转为 JSON 数组（list）
        return [_to_jsonable(v) for v in obj]  # 递归转换每个元素
    return str(obj)  # 兜底将未知类型（如枚举/自定义对象）转为字符串表示


@dataclass
class RolloutStats:
    steps_completed: int = 0
    rtts_ms: list[float] = field(default_factory=list)
    infers_ms: list[float] = field(default_factory=list)
    last_chunk_shape: tuple[int, int] | None = None
    last_has_norm_stats: bool | None = None
    last_semantics: str | None = None

    def record(self, rtt_ms: float, infer_ms: float, executed_steps: int, chunk_rejected: bool) -> None:
        # 被拒绝的请求也有延迟样本，但不能算作已执行的动作块。
        self.rtts_ms.append(float(rtt_ms))
        self.infers_ms.append(float(infer_ms))
        if executed_steps > 0 and not chunk_rejected:
            self.steps_completed += 1

    @property
    def rtt_ms_mean(self) -> float | None:
        return float(np.mean(self.rtts_ms)) if self.rtts_ms else None

    @property
    def infer_ms_mean(self) -> float | None:
        return float(np.mean(self.infers_ms)) if self.infers_ms else None


class RolloutLogger:  # 在线推理回放的结构化 JSONL 遥测与可选图像帧记录器
    """追加写 ``session.jsonl`` 遥测记录器，并支持按步保存三路 RGB 帧。"""

    def __init__(
        self, log_dir: str | Path, *, save_frames: bool = False, frame_ext: str = "jpg", stats: RolloutStats | None = None,
        on_write_error: Callable[[int, Exception], None] | None = None,
    ) -> None:
        self._standalone = stats is None
        self._on_write_error = on_write_error
        self._stats = stats if stats is not None else RolloutStats()
        self.log_dir = Path(log_dir)  # 规范化日志根目录为 Path 对象
        self.log_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.jsonl_path = self.log_dir / "session.jsonl"  # 会话遥测主日志文件路径
        self.save_frames = bool(save_frames)  # 标准化是否落盘三路相机图像的布尔开关
        self.frame_ext = frame_ext.lstrip(".").lower()  # 去除前导点并转小写以统一扩展名格式
        if self.frame_ext not in ("jpg", "jpeg", "png"):  # 仅允许白名单内的无损/常见图像扩展名
            raise ValueError(f"Unsupported frame_ext: {frame_ext!r}")  # 非法扩展名立即报错
        self.frames_dir = self.log_dir / "frames"  # 三路 RGB 帧落盘子目录路径
        if self.save_frames:  # 仅在启用存帧时创建 frames 子目录
            self.frames_dir.mkdir(parents=True, exist_ok=True)  # 确保帧目录存在
            (self.log_dir / "native").mkdir(exist_ok=True)

        self._fh = self.jsonl_path.open("a" if self._standalone else "x", encoding="utf-8")
        self._write_lock = threading.Lock()
        self._records = LogWriter("rollout-json", 128)
        self._frames = LogWriter("rollout-frames", 4)
        self._video = None
        self._session_id = None
        self._total_clipped = 0  # 累计安全限幅裁剪的动作步数
        self._total_rejected = 0  # 累计安全检查拒绝的动作步数

    def _write_record(self, record: dict[str, Any]) -> None:
        record.setdefault("ts_ns", time.time_ns())
        record.setdefault("monotonic_ns", time.monotonic_ns())
        if self._session_id and record.get("frame_seq") and "request_id" not in record:
            record["request_id"] = request_id_for_frame(self._session_id, record["frame_seq"])
        if self._records.error:
            raise OSError(self._records.error)
        if not self._records.submit(self._write_event, record):
            raise OSError("Rollout JSONL queue full")

    def _write_event(self, record: dict[str, Any]) -> None:
        try:
            self._write_line(record)
        except Exception as exc:
            if self._on_write_error and record["event"] != "estop":
                self._on_write_error(record.get("frame_seq", 0), exc)
            raise

    def _write_line(self, record: dict[str, Any]) -> None:
        line = json.dumps(_to_jsonable(record), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        with self._write_lock:
            self._fh.write(line + "\n")
            self._fh.flush()

    def log_stage(self, event: str, req: InferRequest | None = None, **fields: Any) -> None:
        if req is not None:
            fields.update(frame_seq=req.frame_seq, request_id=req.request_id)
        self._write_record({"event": event, **fields})

    def log_prediction(self, req: InferRequest, resp: InferResponse, rtt_ms: float, payload_bytes: int) -> None:
        self.log_stage(
            "prediction", req, chunk=resp.chunk, rtc_prefix=req.rtc_prefix, rtc_offset=req.rtc_delay,
            rtc_applied=resp.rtc_applied, server_ts_ns=resp.server_ts_ns, server_generation_id=resp.server_generation_id,
            action_semantics=resp.action_semantics, model_id=resp.model_id, payload_bytes=payload_bytes,
            rtt_ms=rtt_ms, infer_ms=resp.infer_ms, server_total_ms=resp.server_total_ms,
        )

    def log_session_start(self, metadata: Mapping[str, Any]) -> None:  # 写入会话启动事件及运行配置元数据
        self._session_id = metadata.get("session_id")
        self._write_line({"event": "session_start", "ts_ns": time.time_ns(), **dict(metadata)})  # 合并事件名、纳秒时间戳与元数据

    def start_video(self, camera: Any, fps: float) -> None:
        from inference.robot.video_recorder import VideoRecorder

        self._video = VideoRecorder(self.log_dir, fps)
        self._video.start(camera)

    def save_images(
        self, frame_seq: int, images: Mapping[str, np.ndarray], native: Mapping[str, np.ndarray] | None,
    ) -> dict[str, dict[str, str]]:
        if not self.save_frames:
            return {}
        paths = {"saved_frames": {cam: f"frames/step_{frame_seq:06d}_{cam}.{self.frame_ext}" for cam in CAMERA_NAMES}}
        # SDK 可能复用共享内存。交接前只复制这次推理实际读取的帧，不再向相机取样。
        snapshots = {cam: images[cam].copy() for cam in CAMERA_NAMES}
        originals = {}
        if native is not None:
            paths["native_frames"] = {cam: f"native/step_{frame_seq:06d}_{cam}.png" for cam in CAMERA_NAMES}
            originals = {cam: native[cam].copy() for cam in CAMERA_NAMES}
        if self._frames.submit(self._save_images, frame_seq, paths, snapshots, originals):
            return paths
        self._write_record({"event": "frame_error", "frame_seq": frame_seq, "reason": "queue_full"})
        return {}

    def _save_images(self, seq: int, paths: dict, images: dict, native: dict) -> None:
        try:
            import cv2

            for cam in CAMERA_NAMES:
                bgr = cv2.cvtColor(images[cam], cv2.COLOR_RGB2BGR)
                if not cv2.imwrite(str(self.log_dir / paths["saved_frames"][cam]), bgr,
                                   [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                    raise OSError(f"Cannot save {cam} input")
                if native and not cv2.imwrite(str(self.log_dir / paths["native_frames"][cam]), native[cam],
                                              [cv2.IMWRITE_PNG_COMPRESSION, 0]):
                    raise OSError(f"Cannot save {cam} native frame")
        except Exception as exc:
            if self._on_write_error:
                self._on_write_error(seq, exc)
            self._write_record({"event": "frame_error", "frame_seq": seq, "reason": str(exc)})
            raise

    def log_step(  # 记录单个控制步的时延分解、相机同步指标、状态/动作统计与安全报告
        self,  # 当前记录器实例
        *,  # 以下全部采用关键字传参避免十余个指标错位
        frame_seq: int,  # 单调递增帧序号
        request_id: str,  # 跨端追踪用的请求唯一标识
        client_ts_ns: int,  # 客户端发包时刻时间戳（纳秒）
        server_ts_ns: int,  # 服务端响应时刻时间戳（纳秒）
        image_encoding: str,  # 图像传输编码（raw_rgb224 / jpeg_q90）
        payload_bytes: int,  # 请求二进制载荷总字节数
        capture_ms: float,  # 客户端采集与编码观测耗时（毫秒）
        rtt_ms: float,  # 客户端往返推理请求总耗时（毫秒）
        infer_ms: float,  # 服务端模型前向推理耗时（毫秒）
        decode_ms: float,  # 服务端解包与图像解码耗时（毫秒）
        preprocess_ms: float,  # 服务端预处理与归一化耗时（毫秒）
        postprocess_ms: float,  # 服务端反归一化与打包耗时（毫秒）
        server_total_ms: float,  # 服务端报告的请求总耗时（毫秒）
        exec_ms: float,  # 客户端安全过滤与动作下发执行耗时（毫秒）
        loop_total_ms: float,  # 完整单步控制环周期耗时（毫秒）
        camera_timestamps_ns: Mapping[str, int],  # 各路相机采集时间戳映射（纳秒）
        camera_max_age_ms: float,  # 最老相机帧相对当前时刻的龄期（毫秒）
        camera_skew_ms: float,  # 三路相机之间的最大时间偏移（毫秒）
        state: np.ndarray,  # 发送给策略的一维状态向量
        chunk: np.ndarray,  # 策略返回的二维动作块 (H, D)
        has_norm_stats: bool,  # 服务端是否加载了有效归一化统计量
        action_semantics: str,  # 返回动作的坐标系与语义标识
        model_id: str,  # 服务端模型 checkpoint 标识
        safety_report: Any = None,  # 安全过滤报告（当前主字段）
        stage5_report: Any = None,  # 兼容旧调用方的 stage5 报告别名
        images: Mapping[str, np.ndarray] | None = None,
        frame_paths: dict[str, dict[str, str]] | None = None,
        rtc_applied: bool = False,
        rtc_offset: int = 0,
        source_ticks: tuple[int, ...] | None = None,
    ) -> dict[str, Any]:  # 返回实际写入 JSONL 的结构化步记录字典
        raw_report = safety_report if safety_report is not None else stage5_report  # 优先使用 safety_report，缺失时兼容旧字段
        network_overhead_ms = max(0.0, float(rtt_ms) - float(server_total_ms))  # 估算网络往返与排队开销（下界截断为 0）
        if images is not None:
            frame_paths = self.save_images(frame_seq, images, None)

        report_dict = _to_jsonable(raw_report) if self._standalone else raw_report
        if isinstance(report_dict, Mapping):
            clipped, rejected = int(report_dict.get("clipped_steps", 0)), int(report_dict.get("rejected_steps", 0))
        else:
            clipped, rejected = int(getattr(raw_report, "clipped_steps", 0)), int(getattr(raw_report, "rejected_steps", 0))

        if self._standalone:
            fields = report_dict if isinstance(report_dict, dict) else {}
            self._stats.record(rtt_ms, infer_ms, int(fields.get("executed_steps", 1)), bool(fields.get("chunk_rejected")))

        self._total_clipped += clipped  # 累加全局裁剪步数
        self._total_rejected += rejected  # 累加全局拒绝步数

        record: dict[str, Any] = {  # 组装本步完整 JSONL 遥测记录
            "event": "step",  # 事件类型标识：单步遥测
            "frame_seq": int(frame_seq),  # 强制帧序号为原生 int
            "request_id": request_id,  # 关联服务端日志的请求 ID
            "client_ts_ns": int(client_ts_ns),  # 客户端纳秒时间戳
            "server_ts_ns": int(server_ts_ns),  # 服务端纳秒时间戳
            "image_encoding": image_encoding,  # 记录本步图像编码格式
            "payload_bytes": int(payload_bytes),  # 记录本步载荷大小（字节）
            "timing_ms": {  # 端到端时延细分字典（均以毫秒计、保留 3 位小数）
                "capture_ms": round(float(capture_ms), 3),  # 观测采集与编码耗时
                "rtt_ms": round(float(rtt_ms), 3),  # 网络请求往返总耗时
                "infer_ms": round(float(infer_ms), 3),  # 策略推理前向耗时
                "decode_ms": round(float(decode_ms), 3),  # 服务端解包与图像解码耗时
                "preprocess_ms": round(float(preprocess_ms), 3),  # 服务端预处理耗时
                "postprocess_ms": round(float(postprocess_ms), 3),  # 服务端后处理耗时
                "server_total_ms": round(float(server_total_ms), 3),  # 服务端总处理耗时
                "network_overhead_ms": round(float(network_overhead_ms), 3),  # 估算网络传输开销
                "exec_ms": round(float(exec_ms), 3),  # 安全适配与执行耗时
                "loop_total_ms": round(float(loop_total_ms), 3),  # 控制环单步总周期耗时
            },
            "cameras": {  # 多相机时间同步质量指标
                "timestamps_ns": dict(camera_timestamps_ns),  # 复制各相机采集时间戳（纳秒）
                "max_age_ms": round(float(camera_max_age_ms), 3),  # 最大帧龄期（毫秒）
                "skew_ms": round(float(camera_skew_ms), 3),  # 相机间最大时间偏斜（毫秒）
            },
            "state": [round(float(v), 6) for v in state.tolist()],  # 完整策略状态向量（保留 6 位小数）
            "state_stats": {  # 状态向量概要统计
                "dim": int(state.shape[0]),  # 状态向量维度
                "l2": round(float(np.linalg.norm(state)), 6),  # 状态向量 L2 范数
                "min": round(float(np.min(state)), 6),  # 状态元素最小值
                "max": round(float(np.max(state)), 6),  # 状态元素最大值
            },
            "chunk_stats": {  # 动作块分布概要统计
                "shape": [int(chunk.shape[0]), int(chunk.shape[1])],  # 动作块形状 [horizon, action_dim]
                "min": round(float(np.min(chunk)), 6),  # 动作块全局最小值
                "max": round(float(np.max(chunk)), 6),  # 动作块全局最大值
                "mean": round(float(np.mean(chunk)), 6),  # 动作块全局均值
                "std": round(float(np.std(chunk)), 6),  # 动作块全局标准差
                "step0_l2": round(float(np.linalg.norm(chunk[0])), 6),  # 首步执行动作 L2 范数
            },
            "has_norm_stats": bool(has_norm_stats),  # 服务端是否具备归一化统计量标记
            "action_semantics": action_semantics,  # 动作语义标识
            "model_id": model_id,  # 推理模型标识
            "safety_report": report_dict,
            "rtc_applied": rtc_applied,
            "rtc_offset": rtc_offset,
            "source_ticks": source_ticks,
        }
        if frame_paths:
            record.update(frame_paths)
        self._write_record(record)  # 追加写入 session.jsonl 并立即刷盘
        return record  # 返回记录供调用方测试或打印

    def log_rtc_discard(self, frame_seq: int, reason: str) -> None:
        self._write_record({"event": "rtc_discard", "ts_ns": time.time_ns(), "frame_seq": frame_seq, "reason": reason})

    def log_estop(  # 记录急停（E-Stop）触发事件与错误上下文
        self, *, reason: str, frame_seq: int, error_type: str | None = None, detail: str | None = None  # 急停原因、帧号与异常详情
    ) -> None:  # 无返回值
        self._write_record({  # 写入单条 estop 事件记录
            "event": "estop",  # 事件类型标识：急停
            "ts_ns": time.time_ns(),  # 急停触发纳秒时间戳
            "frame_seq": int(frame_seq),  # 触发时的帧序号
            "reason": reason,  # 急停原因摘要
            "error_type": error_type,  # 可选异常类名
            "detail": detail,  # 可选异常详细信息
        })

    def drain(self) -> None:
        if self._video:
            self._video.stop()
        self._frames.close()
        self._records.close()

    def log_session_end(self, *, estopped: bool, stop_reason: str | None = None) -> dict[str, Any]:
        self.drain()
        summary: dict[str, Any] = {
            "video": self._video.summary if self._video else None,
            "frame_sets_written": self._frames.written,
            "frame_sets_failed": self._frames.failed,
            "frame_sets_dropped": self._frames.dropped,
            "log_error": self._records.error,
            "event": "session_end",  # 事件类型标识：会话结束
            "ts_ns": time.time_ns(),  # 结束时刻纳秒时间戳
            "steps_completed": self._stats.steps_completed,
            "estopped": bool(estopped),  # 是否以急停状态结束
            "stop_reason": stop_reason,  # 可选停止原因说明
            "total_clipped_steps": self._total_clipped,  # 全会话累计限幅步数
            "total_rejected_steps": self._total_rejected,  # 全会话累计拒绝步数
            "rtt_ms_mean": round(self._stats.rtt_ms_mean, 3) if self._stats.rtts_ms else None,
            "rtt_ms_p95": round(float(np.percentile(self._stats.rtts_ms, 95)), 3) if self._stats.rtts_ms else None,
            "infer_ms_mean": round(self._stats.infer_ms_mean, 3) if self._stats.infers_ms else None,
            "infer_ms_p95": round(float(np.percentile(self._stats.infers_ms, 95)), 3) if self._stats.infers_ms else None,
        }
        self._write_line(summary)  # 追加写入结束汇总记录并刷盘
        return summary  # 返回汇总字典供上层展示

    def close(self) -> None:  # 幂等刷盘并关闭 JSONL 文件句柄
        self.drain()
        if not self._fh.closed:  # 防止重复关闭已关闭的文件流
            self._fh.flush()  # 关闭前确保缓冲区全部落盘
            self._fh.close()  # 释放底层文件描述符


__all__ = ["RolloutLogger", "RolloutStats"]
