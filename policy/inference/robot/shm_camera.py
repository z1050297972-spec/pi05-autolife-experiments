"""AutoLife 310 三路硬件 SHM 相机采集封装（SDK / void-cog / legacy SHM，零 ML 依赖）。

协议相机名与 AutoLife 310 硬件标签映射：
- ``head``        → ``rgbd_head``
- ``left_wrist``  → ``hand_left``
- ``right_wrist`` → ``hand_right``
"""

from __future__ import annotations  # 延迟解析类型注解，支持前向引用与联合语法

from dataclasses import dataclass  # 数据类装饰器
import logging  # 标准日志模块
import os  # 读取环境变量 VOID_COG_ROOT
from pathlib import Path  # 路径拼接与文件存在性检查
import struct  # 解析传统 SHM 二进制元数据头
import sys  # 动态向 sys.path 注入 void-cog 路径
import time
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from inference.robot.camera_image import (  # 导入图像预处理与时钟域计算工具
    CameraCaptureError,  # 相机采集/校验异常类型
    bgr_to_rgb224,  # BGR 转 (224,224,3) uint8 RGB
    compute_camera_skew_ms,  # 计算多路相机间最大时间偏移（毫秒）
    compute_frame_age_ms,  # 计算单帧相对当前时钟的帧龄（毫秒）
)
from inference.shared.frame_header import CAMERA_NAMES  # 协议规定的必选相机名顺序

_LOGGER = logging.getLogger("inference.camera")  # 相机采集日志记录器

# 传统 hand_camera_producer SHM 元数据布局：timestamp_ns(i64) + width/height/channels/pixel_format/nbytes (i32 x 5)
_LEGACY_META_FMT = "<qiiiii"  # 小端序结构体格式：1 个 int64 + 5 个 int32
_LEGACY_META_SIZE = struct.calcsize(_LEGACY_META_FMT)  # 元数据固定字节长度（28 字节）

AUTOLIFE_CAMERA_LABELS: dict[str, str] = {  # 协议相机名到 AutoLife 硬件标签映射
    "head": "rgbd_head",  # 头部主 RGB-D 相机
    "left_wrist": "hand_left",  # 左腕相机
    "right_wrist": "hand_right",  # 右腕相机
}


@dataclass(slots=True)  # 启用 slots 减少快照对象内存开销
class CameraFrameBundle:  # 三路相机同步采集结果容器
    """三路必选相机的同步快照。"""

    images: dict[str, np.ndarray]  # head, left_wrist, right_wrist -> (224,224,3) uint8 RGB（三路 RGB 图像字典）
    timestamps_ns: dict[str, int]  # 各相机生产者时间戳，单位：纳秒
    capture_ts_ns: int  # 采集完成时刻的墙钟时间戳，单位：纳秒
    max_age_ms: float  # 三路中的最大帧龄，单位：毫秒
    skew_ms: float  # 三路间最大时间差，单位：毫秒
    native_bgr: dict[str, np.ndarray] | None = None


@dataclass(slots=True)
class NativeCameraFrameBundle:
    """原生分辨率（如 640x480）BGR 相机同步快照，供真机视觉重投影与虚拟相机层使用。"""

    bgr_images: dict[str, np.ndarray]
    timestamps_ns: dict[str, int]
    capture_ts_ns: int
    max_age_ms: float
    skew_ms: float
    source_bgr: dict[str, np.ndarray] | None = None

    def to_rgb224(self) -> CameraFrameBundle:
        return CameraFrameBundle(
            images={cam: bgr_to_rgb224(bgr) for cam, bgr in self.bgr_images.items()},
            timestamps_ns=self.timestamps_ns,
            capture_ts_ns=self.capture_ts_ns,
            max_age_ms=self.max_age_ms,
            skew_ms=self.skew_ms,
            native_bgr=self.source_bgr if self.source_bgr is not None else self.bgr_images,
        )


CameraBundle = CameraFrameBundle  # 旧名称兼容别名


class CameraRig(Protocol):  # 相机组结构化接口协议（供真实与 Mock 共用）
    """``AutoLifeCameraRig`` 与 ``MockCameraRig`` 共同实现的采集接口。"""

    def health_check(  # 健康检查方法签名
        self, *, max_frame_age_ms: float | None = None, max_skew_ms: float | None = None  # 可选帧龄与偏差上限（毫秒）
    ) -> dict[str, Any]: ...  # 返回包含各相机状态摘要的字典
    def capture(  # 同步采帧方法签名
        self, *, max_frame_age_ms: float | None = None, max_skew_ms: float | None = None  # 可选帧龄与偏差上限（毫秒）
    ) -> CameraFrameBundle: ...  # 返回三路同步图像快照
    def close(self) -> None: ...  # 释放底层 SHM 句柄


class _LegacyShmReader:  # 传统文件形式共享内存相机读取器
    """直读 ``/dev/shm/camera_{metadata_struct,image_buffer}_<name>`` 的兼容读取器。"""

    def __init__(self, camera_label: str, shm_dir: str = "/dev/shm") -> None:  # 校验并绑定 SHM 文件路径
        self.camera_label = camera_label  # 保存硬件相机标签
        self._meta_path = Path(shm_dir) / f"camera_metadata_struct_{camera_label}"  # 元数据共享文件路径
        self._buf_path = Path(shm_dir) / f"camera_image_buffer_{camera_label}"  # 图像缓冲共享文件路径
        if not self._meta_path.exists() or not self._buf_path.exists():  # 任一文件缺失则立即报错
            raise CameraCaptureError(  # 报告缺失路径便于排障
                f"Legacy SHM camera '{camera_label}' not found: {self._meta_path} / {self._buf_path}"
            )

    def read_bgr_with_ts(self) -> tuple[np.ndarray, int] | None:  # 乐观锁读取 BGR 图像与时间戳
        try:  # 捕获瞬时文件系统错误并视为本轮无帧
            raw_meta = self._meta_path.read_bytes()  # 读取元数据头字节
            if len(raw_meta) < _LEGACY_META_SIZE:  # 长度不足视为尚未写完
                return None  # 返回空表示需重试
            # 解包时间戳、分辨率、通道数、像素格式占位与总字节数
            ts_ns, width, height, channels, _pf, nbytes = struct.unpack_from(_LEGACY_META_FMT, raw_meta, 0)
            # 校验元数据合法性及字节数与分辨率乘积严格一致
            if ts_ns <= 0 or width <= 0 or height <= 0 or channels <= 0 or nbytes != width * height * channels:
                return None  # 忽略损坏或未初始化元数据
            raw_img = self._buf_path.read_bytes()  # 读取原始图像缓冲字节
            if len(raw_img) < nbytes or self._meta_path.read_bytes() != raw_meta:  # 二次比对元数据防读写撕裂
                return None  # 数据不足或期间发生写覆盖则丢弃重试
            # 切片后按 (H, W, C) 重排并拷贝为独立数组
            frame = np.frombuffer(raw_img[:nbytes], dtype=np.uint8).reshape(height, width, channels).copy()
            return frame, int(ts_ns)  # 返回 BGR 帧与纳秒时间戳
        except OSError:  # 处理文件并发替换或短暂不可读
            return None  # 返回空交由上层重试

    def close(self) -> None:  # 无常驻句柄，占位实现关闭接口
        return  # 直接返回


def _unpack_consumer_result(res: Any) -> tuple[Any, Any]:  # 兼容不同 SDK 消费者返回元组格式
    if not isinstance(res, tuple):  # 非元组时仅含帧数据无元数据
        return res, None  # 返回 (帧, None)
    if len(res) >= 3:  # 3 元组及以上约定第 0 项为帧、第 2 项为元数据
        return res[0], res[2]  # 提取帧与 meta
    if len(res) == 2:  # 2 元组约定 (帧, meta)
        return res[0], res[1]  # 提取帧与 meta
    return (res[0], None) if len(res) == 1 else (None, None)  # 1 元组仅取帧，空元组返回 (None, None)


def _extract_meta_ts_ns(meta: Any) -> int | None:  # 从元数据映射中提取并统一时间戳为纳秒
    if isinstance(meta, Mapping):  # 仅处理字典/映射类型元数据
        for key in ("publish_epoch_ns", "timestamp_ns", "ts_ns", "pts_ns", "timestamp"):  # 按优先级尝试常见字段名
            val = meta.get(key)  # 读取候选时间戳字段
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:  # 排除布尔值与非正数
                iv = int(val)  # 转为整型用于量级判断
                # 小于 1e10 视为秒级 epoch，换算为纳秒；否则按纳秒返回
                return int(round(float(val) * 1e9)) if iv < 10_000_000_000 else iv
    return None  # 未找到合法时间戳


def _read_shm_consumers(  # 统一从彩色或 JPEG 共享内存消费者取帧
    *, color_consumer: Any, jpeg_consumer: Any, camera_label: str, backend_tag: str, is_rgb: bool = False  # 消费者与格式标记
) -> tuple[np.ndarray, int] | None:  # 返回 (BGR图像, 纳秒时间戳) 或 None
    """依次尝试原始彩色与 JPEG SHM 消费者，返回带生产者时间戳的 BGR 帧。"""
    if color_consumer is not None:  # 优先尝试未压缩彩色流消费者
        res = color_consumer.get_latest(nonblock=True, with_meta=True)  # 非阻塞读取最新帧及元数据
        if res is not None:  # 若存在新帧
            frame, meta = _unpack_consumer_result(res)  # 拆解帧与元数据
            if frame is not None:  # 确认帧对象非空
                ts_ns = _extract_meta_ts_ns(meta)  # 提取生产者时间戳（纳秒）
                if ts_ns is None:  # 严禁接收无时间戳帧以免绕过同步检查
                    raise CameraCaptureError(  # 抛出采集异常
                        f"{backend_tag} color camera '{camera_label}' returned frame without producer timestamp"
                    )
                arr = np.asarray(frame)  # 统一转为 ndarray 视图
                if is_rgb and arr.ndim == 3 and arr.shape[2] == 3:
                    import cv2

                    arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                return arr, ts_ns  # 返回 BGR 帧与时间戳
    sample = _read_shm_jpeg(jpeg_consumer, camera_label, backend_tag)
    if sample is not None:
        import cv2

        packet, ts_ns = sample
        frame = cv2.imdecode(np.frombuffer(packet, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            return frame, ts_ns
    return None


def _read_shm_jpeg(consumer: Any, label: str, backend: str) -> tuple[bytes, int] | None:
    if consumer is None:
        return None
    result = consumer.get_latest(nonblock=True, with_meta=True)
    packet, meta = _unpack_consumer_result(result)
    if packet is None:
        return None
    ts = _extract_meta_ts_ns(meta)
    if ts is None:
        raise CameraCaptureError(f"{backend} JPEG camera '{label}' returned frame without producer timestamp")
    return bytes(packet), ts


class _AutolifeSdkCameraWrapper:  # 直连 AutoLife 机器人 SDK 的 SHM 读取封装
    """直连 ``autolife_robot_sdk.utils`` SHM 消费者（零 ``void-cog`` 依赖）。"""

    _LABEL_TO_MOD: dict[str, str] = {  # 硬件相机标签到 SDK 模块名映射表
        "rgbd_head": "mod_camera_rgbd_head",  # 头部 RGB-D 模块
        "hand_left": "mod_camera_hand_left",  # 左腕相机模块
        "hand_right": "mod_camera_hand_right",  # 右腕相机模块
        "head_left": "mod_camera_head_left",  # 头部左侧相机模块
        "head_right": "mod_camera_head_right",  # 头部右侧相机模块
        "head_rear": "mod_camera_head_rear",  # 头部后向相机模块
        "head_binocular": "mod_camera_head_binocular",  # 头部双目模块
    }

    # 查找并打开目标相机在 SDK 中的彩色/JPEG SHM 消费者
    def __init__(self, camera_label: str, *, robot_model: str = "autolife_s1", robot_version: str = "robot_v2_2") -> None:
        # 预导入 ssl 标准库模块（保留 noqa: F401 防止静态检查误删）
        import ssl  # noqa: F401
        # 动态导入外部 AutoLife SDK SHM 工具函数
        from autolife_robot_sdk.utils import list_camera_shm_outputs, open_camera_shm_consumer  # type: ignore[import-not-found]

        self.camera_label = camera_label  # 保存硬件相机标签
        target_mod = self._LABEL_TO_MOD.get(camera_label, camera_label)  # 映射到 SDK 模块名，未知标签按原名匹配
        color_out = jpeg_out = None  # 初始化彩色与 JPEG 输出描述符
        for o in list_camera_shm_outputs(robot_model, robot_version):  # 枚举当前机型发布的全部 SHM 输出
            if getattr(o, "module_name", None) != target_mod:  # 跳过非目标模块的输出项
                continue  # 继续检查下一项
            # 读取输出名与像素格式字符串
            out_name, pf = getattr(o, "output_name", ""), getattr(o, "pixel_format", "")
            if out_name in ("decoded", "color") and pf in ("BGR", "RGB"):  # 匹配未压缩彩色输出
                color_out = o  # 记录彩色输出描述符
            elif out_name in ("JPEG", "jpeg", "jpg") and pf in ("JPEG", "jpeg"):  # 匹配 JPEG 压缩输出
                jpeg_out = o  # 记录 JPEG 输出描述符
        if color_out is None and jpeg_out is None:  # 两者皆空说明相机未发布 SHM 输出
            raise CameraCaptureError(f"SDK SHM output not found for {camera_label} ({target_mod})")  # 抛出打开失败异常
        # 按存在情况打开彩色流消费者
        self._color_consumer = open_camera_shm_consumer(color_out, name=camera_label) if color_out is not None else None
        # 记录彩色输出是否为 RGB（后续统一转为 BGR）
        self._is_rgb = bool(color_out is not None and getattr(color_out, "pixel_format", "BGR") == "RGB")
        # 按存在情况打开 JPEG 流消费者
        self._jpeg_consumer = open_camera_shm_consumer(jpeg_out, name=f"{camera_label}_jpeg") if jpeg_out is not None else None

    def read_jpeg_with_ts(self) -> tuple[bytes, int] | None:
        return _read_shm_jpeg(self._jpeg_consumer, self.camera_label, "SDK")

    def read_bgr_with_ts(self) -> tuple[np.ndarray, int] | None:  # 通过统一辅助函数读取带时间戳 BGR 帧
        return _read_shm_consumers(  # 委托读取彩色或 JPEG 消费者
            color_consumer=self._color_consumer,  # 彩色消费者句柄
            jpeg_consumer=self._jpeg_consumer,  # JPEG 消费者句柄
            camera_label=self.camera_label,  # 相机标签（用于报错信息）
            backend_tag="SDK",  # 后端标识
            is_rgb=self._is_rgb,  # 指示是否需 RGB->BGR 转换
        )

    def close(self) -> None:  # 安全关闭并清空已打开的消费者句柄
        for con in (self._color_consumer, self._jpeg_consumer):  # 遍历两个消费者
            if con is not None:  # 仅关闭非空句柄
                try:  # 捕获关闭阶段异常以免阻断其余相机清理
                    con.close()  # 释放 SHM 消费者
                except Exception:  # 吞掉关闭异常保证尽力清理
                    pass  # 忽略单项关闭失败
        self._color_consumer = self._jpeg_consumer = None  # 清空引用防重复关闭


class _VoidCogCameraWrapper:  # 基于 void-cog 仓库 RgbdCamera 的封装
    """``void-cog`` ``RgbdCamera`` 薄封装，强制保留生产者 SHM 时间戳。"""

    def __init__(  # 动态导入 void-cog 相机类并实例化
        self, camera_label: str, *, robot_model: str = "autolife_s1",  # 相机标签与机型名称
        robot_version: str = "robot_v2_2", void_cog_root: str | None = None,  # 机型版本与可选仓库根目录
    ) -> None:
        self.camera_label = camera_label  # 保存硬件相机标签
        rgbd_cls = self._import_rgbd_camera(void_cog_root)  # 解析并导入 RgbdCamera 类
        # 实例化 void-cog 相机对象
        self._cam = rgbd_cls(camera_name=camera_label, robot_model=robot_model, robot_version=robot_version)

    @staticmethod  # 静态辅助方法，按候选目录顺序导入 RgbdCamera
    def _import_rgbd_camera(void_cog_root: str | None) -> Any:  # 返回导入的 RgbdCamera 类
        raw_roots: list[Path] = []  # 收集候选 void-cog 路径
        if void_cog_root:  # 优先加入调用方显式指定的路径
            raw_roots.append(Path(void_cog_root))  # 追加显式根目录
        if env_root := os.environ.get("VOID_COG_ROOT"):  # 其次检查环境变量 VOID_COG_ROOT
            raw_roots.append(Path(env_root))  # 追加环境变量根目录
        # 最后追加常见机载与开发机默认目录
        raw_roots.extend([Path("/home/ubuntu/code/void-cog"), Path("/home/ubuntu/void-cog"), Path("/home/shawn/桌面/void-cog")])
        for r in raw_roots:  # 第一轮优先按完整包路径 robots.autolife_s2 导入
            # 若传入的是 robots/autolife_s2 子目录则回退两级至仓库根
            repo_root = r.parent.parent if (r.name == "autolife_s2" and r.parent.name == "robots") else r
            if (repo_root / "robots" / "autolife_s2" / "run" / "camera" / "camera.py").is_file():  # 验证目标文件存在
                if str(repo_root) not in sys.path:  # 避免重复插入 sys.path
                    sys.path.insert(0, str(repo_root))  # 置于搜索路径首位
                # 导入完整包路径下的 RgbdCamera
                from robots.autolife_s2.run.camera.camera import RgbdCamera  # type: ignore[import-not-found]
                return RgbdCamera  # 立即返回导入的类
        for r in raw_roots:  # 第二轮回退到以 autolife_s2 为根的短路径导入
            sub = r if (r / "run" / "camera" / "camera.py").is_file() else (r / "robots" / "autolife_s2")  # 定位 run 目录父级
            if (sub / "run" / "camera" / "camera.py").is_file():  # 确认相机模块文件存在
                if str(sub) not in sys.path:  # 避免重复插入
                    sys.path.insert(0, str(sub))  # 插入短路径根
                break  # 找到首个有效目录即停止
        # 尝试从短路径或当前环境直接导入 RgbdCamera
        from run.camera.camera import RgbdCamera  # type: ignore[import-not-found]
        return RgbdCamera  # 返回导入的类

    def read_jpeg_with_ts(self) -> tuple[bytes, int] | None:
        return _read_shm_jpeg(getattr(self._cam, "_jpeg_consumer", None), self.camera_label, "void-cog")

    def read_bgr_with_ts(self) -> tuple[np.ndarray, int] | None:  # 仅读取带生产者时间戳的 SHM 消费者帧
        sample = _read_shm_consumers(  # 尝试从底层私有 SHM 消费者取帧
            color_consumer=getattr(self._cam, "_color_consumer", None),  # 彩色 SHM 消费者
            jpeg_consumer=getattr(self._cam, "_jpeg_consumer", None),  # JPEG SHM 消费者
            camera_label=self.camera_label,  # 相机标签
            backend_tag="void-cog",  # 后端标识
        )
        if sample is not None:  # 成功获取带时间戳帧则返回
            return sample  # 返回 (BGR图像, 纳秒时间戳)
        if self._cam.read() is not None:  # 若仅普通 read() 有帧则拒绝无时间戳数据
            raise CameraCaptureError(  # 严禁退化到无时间戳采集以保障同步校验
                f"void-cog camera '{self.camera_label}' has no timestamped SHM consumer; refusing untimestamped read()"
            )
        return None  # 当前无可用帧

    def close(self) -> None:  # 调用底层 release 释放相机资源
        self._cam.release()  # 释放 void-cog 相机对象


class AutoLifeCameraRig:  # 三路同步 SHM 相机组管理类
    """AutoLife 310 三路同步 SHM 相机组（``rgbd_head``、``hand_left``、``hand_right``）。"""

    def __init__(  # 初始化并逐路打开三路必选相机
        self, *, camera_labels: Mapping[str, str] | None = None, robot_model: str = "autolife_s1",  # 可选标签覆盖与机型
        robot_version: str = "robot_v2_2", void_cog_root: str | None = None,  # 机型版本与 void-cog 路径
        shm_dir: str = "/dev/shm", read_retries: int = 5, retry_sleep_s: float = 0.01,  # SHM 目录与读帧重试策略
    ) -> None:
        self._labels = dict(AUTOLIFE_CAMERA_LABELS)  # 复制默认协议->硬件标签映射
        if camera_labels:  # 允许调用方局部覆盖相机标签
            self._labels.update(camera_labels)  # 合并自定义标签映射
        self._read_retries = max(1, int(read_retries))  # 至少尝试读取 1 次
        self._retry_sleep_s = max(0.0, float(retry_sleep_s))  # 重试间隔钳制为非负（秒）
        self._readers: dict[str, Any] = {}  # 保存各相机打开的读取器对象
        # 录像可能恰逢生产者换槽。只在独立读者中短暂重试，避免牵连控制取帧。
        self.recording_options = {
            "camera_labels": self._labels, "robot_model": robot_model, "robot_version": robot_version,
            "void_cog_root": void_cog_root, "shm_dir": shm_dir, "read_retries": 4, "retry_sleep_s": .004,
        }
        try:
            for cam_name in CAMERA_NAMES:
                self._readers[cam_name] = self._open_single_camera(
                    cam_name=cam_name, label=self._labels[cam_name], robot_model=robot_model,
                    robot_version=robot_version, void_cog_root=void_cog_root, shm_dir=shm_dir,
                )
        except BaseException:
            self.close()
            raise

    def _open_single_camera(  # 按 SDK -> void-cog -> legacy SHM 顺序尝试打开单路相机
        self, *, cam_name: str, label: str, robot_model: str, robot_version: str, void_cog_root: str | None, shm_dir: str  # 打开参数
    ) -> Any:  # 返回可用读取器实例
        sdk_exc = void_cog_exc = None  # 记录前序后端失败异常便于汇总诊断
        try:  # 第一优先级：直连 AutoLife SDK SHM
            reader = _AutolifeSdkCameraWrapper(label, robot_model=robot_model, robot_version=robot_version)  # 打开 SDK 读取器
            _LOGGER.info("Opened direct AutoLife SDK SHM camera: %s -> %s", cam_name, label)  # 记录成功后端
            return reader  # 返回 SDK 读取器
        except Exception as exc:  # 记录 SDK 打开异常并继续回退
            sdk_exc = exc  # 留存异常信息
        try:  # 第二优先级：通过 void-cog RgbdCamera 打开
            # 实例化 void-cog 相机封装
            reader = _VoidCogCameraWrapper(label, robot_model=robot_model, robot_version=robot_version, void_cog_root=void_cog_root)
            _LOGGER.info("Opened AutoLife void-cog camera: %s -> %s", cam_name, label)  # 记录成功后端
            return reader  # 返回 void-cog 读取器
        except Exception as exc:  # 记录 void-cog 异常后回退至传统 SHM
            void_cog_exc = exc  # 留存异常信息
            # 告警前两级均失败，即将尝试传统共享内存文件
            _LOGGER.warning("SDK/void-cog camera open failed for %s (%s): sdk=%s; void_cog=%s; trying legacy SHM", cam_name, label, sdk_exc, void_cog_exc)
        try:  # 第三优先级：直读传统 /dev/shm 文件
            reader = _LegacyShmReader(label, shm_dir=shm_dir)  # 打开传统 SHM 读取器
            _LOGGER.info("Opened direct legacy SHM camera: %s -> %s", cam_name, label)  # 记录成功后端
            return reader  # 返回传统 SHM 读取器
        except Exception as legacy_exc:  # 全部三级后端失败则抛出汇总异常
            raise CameraCaptureError(  # 串联三层错误细节便于现场定位
                f"Failed to open camera '{cam_name}' (label={label}): sdk={sdk_exc}; void_cog={void_cog_exc}; legacy_shm={legacy_exc}"
            ) from legacy_exc  # 保留原始异常链

    # 执行一次带帧龄与时间偏移校验的相机健康检查
    def health_check(self, *, max_frame_age_ms: float | None = 250.0, max_skew_ms: float | None = 100.0) -> dict[str, Any]:
        bundle = self.capture(max_frame_age_ms=max_frame_age_ms, max_skew_ms=max_skew_ms)  # 实采一帧验证可用性与同步性
        return {  # 返回结构化健康检查报告
            "ok": True,  # 能完成采集与阈值检查即健康
            "backend": "autolife_shm",  # 固定后端标识
            # 逐路摘要：硬件标签、图像形状与时间戳（纳秒）
            "cameras": {cam: {"label": self._labels[cam], "shape": list(bundle.images[cam].shape), "ts_ns": bundle.timestamps_ns[cam]} for cam in CAMERA_NAMES},
            "max_age_ms": bundle.max_age_ms,  # 当前最大帧龄（毫秒）
            "skew_ms": bundle.skew_ms,  # 当前跨相机时间偏移（毫秒）
        }

    def read_video_sample(self, camera: str) -> tuple[bytes | np.ndarray, int]:
        """独立录像读者优先透传硬件 JPEG，避免解码再编码。"""
        read_jpeg = getattr(self._readers[camera], "read_jpeg_with_ts", None)
        if read_jpeg is not None:
            sample = read_jpeg()
            if sample is not None:
                return sample
        native = self.capture_native_bgr(cameras=(camera,))
        return native.bgr_images[camera], native.timestamps_ns[camera]

    def capture_native_bgr(
        self,
        *,
        cameras: Sequence[str] | None = None,
        max_frame_age_ms: float | None = None,
        max_skew_ms: float | None = None,
    ) -> NativeCameraFrameBundle:
        slots = CAMERA_NAMES if cameras is None else tuple(cameras)
        if not slots:
            raise CameraCaptureError("cameras list for capture_native_bgr must not be empty")
        for cam_name in slots:
            if cam_name not in self._readers:
                raise CameraCaptureError(f"Unknown camera '{cam_name}'; available={list(self._readers)}")

        bgr_images: dict[str, np.ndarray] = {}
        timestamps_ns: dict[str, int] = {}
        ages_ms: list[float] = []
        for cam_name in slots:
            reader = self._readers[cam_name]
            sample: tuple[np.ndarray, int] | None = None
            for attempt in range(self._read_retries):
                sample = reader.read_bgr_with_ts()
                if sample is not None:
                    break
                if attempt + 1 < self._read_retries and self._retry_sleep_s > 0:
                    time.sleep(self._retry_sleep_s)
            if sample is None:
                raise CameraCaptureError(
                    f"Camera '{cam_name}' ({self._labels[cam_name]}) returned no frame after {self._read_retries} attempts"
                )
            frame_bgr, ts_ns = sample
            if not isinstance(frame_bgr, np.ndarray) or frame_bgr.dtype != np.uint8:
                raise CameraCaptureError(
                    f"Camera '{cam_name}' ({self._labels[cam_name]}) expected uint8 ndarray, "
                    f"got type={type(frame_bgr).__name__} dtype={getattr(frame_bgr, 'dtype', None)}"
                )
            if frame_bgr.ndim != 3 or frame_bgr.shape[0] <= 0 or frame_bgr.shape[1] <= 0:
                raise CameraCaptureError(
                    f"Camera '{cam_name}' ({self._labels[cam_name]}) invalid image shape {frame_bgr.shape}"
                )
            if frame_bgr.shape[2] == 4:
                import cv2

                frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_BGRA2BGR)
            elif frame_bgr.shape[2] != 3:
                raise CameraCaptureError(
                    f"Camera '{cam_name}' ({self._labels[cam_name]}) expected 3 or 4 channels, got {frame_bgr.shape}"
                )
            bgr_images[cam_name] = np.ascontiguousarray(frame_bgr)
            timestamps_ns[cam_name] = int(ts_ns)

        now_wall_ns, now_mono_ns = time.time_ns(), time.monotonic_ns()
        for cam_name in slots:
            ts_ns = timestamps_ns[cam_name]
            age = compute_frame_age_ms(ts_ns, now_wall_ns, now_mono_ns)
            if age is None:
                raise CameraCaptureError(
                    f"Camera '{cam_name}' ({self._labels[cam_name]}) timestamp {ts_ns} is >1h outside recognized wall/monotonic clock domains."
                )
            ages_ms.append(age)

        max_age = max(ages_ms) if ages_ms else 0.0
        skew_ms = compute_camera_skew_ms(timestamps_ns, ages_ms=ages_ms) if len(slots) > 1 else 0.0
        if max_frame_age_ms is not None and max_age > max_frame_age_ms:
            raise CameraCaptureError(f"Stale camera frame detected: max_age_ms={max_age:.1f} > limit={max_frame_age_ms:.1f}")
        if max_skew_ms is not None and skew_ms > max_skew_ms:
            raise CameraCaptureError(f"Excessive inter-camera skew: skew_ms={skew_ms:.1f} > limit={max_skew_ms:.1f}")
        return NativeCameraFrameBundle(
            bgr_images=bgr_images,
            timestamps_ns=timestamps_ns,
            capture_ts_ns=now_wall_ns,
            max_age_ms=max_age,
            skew_ms=skew_ms,
        )

    def capture(self, *, max_frame_age_ms: float | None = None, max_skew_ms: float | None = None) -> CameraFrameBundle:
        native = self.capture_native_bgr(max_frame_age_ms=max_frame_age_ms, max_skew_ms=max_skew_ms)
        return native.to_rgb224()

    def close(self) -> None:  # 尽力关闭全部相机读取器并清空映射
        for reader in self._readers.values():  # 遍历已打开读取器
            try:  # 隔离单项关闭异常
                reader.close()  # 关闭底层 SHM 句柄
            except Exception:  # 忽略关闭异常以确保其余读取器继续释放
                pass  # 跳过失败项
        self._readers.clear()  # 清空内部读取器字典


class VirtualizingCameraRig:
    """将任意支持 ``capture_native_bgr`` 的相机组包装为三路统一虚拟相机重投影输出。"""

    def __init__(self, base_rig: Any, virtual_rig: Any) -> None:
        if not hasattr(base_rig, "capture_native_bgr"):
            raise TypeError(f"base_rig {type(base_rig).__name__} must implement capture_native_bgr()")
        if not hasattr(virtual_rig, "remap_all"):
            raise TypeError(f"virtual_rig {type(virtual_rig).__name__} must implement remap_all()")
        self.base_rig = base_rig
        self.virtual_rig = virtual_rig

    def health_check(self, *, max_frame_age_ms: float | None = 500.0, max_skew_ms: float | None = 150.0) -> dict[str, Any]:
        if hasattr(self.base_rig, "_step"):
            info = dict(self.base_rig.health_check(max_frame_age_ms=max_frame_age_ms, max_skew_ms=max_skew_ms))
            file_lists = getattr(self.base_rig, "_file_lists", None)
            try:
                if isinstance(file_lists, dict) and file_lists:
                    import cv2

                    sample_bgr: dict[str, np.ndarray] = {}
                    for cam in CAMERA_NAMES:
                        img_path = file_lists[cam][0]
                        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                        if bgr is None:
                            raise CameraCaptureError(f"Failed to read mock image in health_check: {img_path}")
                        sample_bgr[cam] = np.ascontiguousarray(bgr, dtype=np.uint8)
                    remapped = self.virtual_rig.remap_all(sample_bgr)
                    shapes = {k: list(bgr_to_rgb224(v).shape) for k, v in remapped.items()}
                else:
                    w = int(getattr(self.base_rig, "_native_width", 640))
                    h = int(getattr(self.base_rig, "_native_height", 480))
                    dummy = {cam: np.zeros((h, w, 3), dtype=np.uint8) for cam in CAMERA_NAMES}
                    remapped = self.virtual_rig.remap_all(dummy)
                    shapes = {k: list(bgr_to_rgb224(v).shape) for k, v in remapped.items()}
            except (ValueError, KeyError) as exc:
                raise CameraCaptureError(str(exc)) from exc
            info["virtual_camera"] = True
            info["virtual_profile"] = getattr(self.virtual_rig, "profile", "autolife_real")
            info["shapes"] = shapes
            return info

        bundle = self.capture(max_frame_age_ms=max_frame_age_ms, max_skew_ms=max_skew_ms)
        return {
            "ok": True,
            "cameras": list(bundle.images.keys()),
            "shapes": {k: list(v.shape) for k, v in bundle.images.items()},
            "timestamps_ns": bundle.timestamps_ns,
            "max_age_ms": bundle.max_age_ms,
            "skew_ms": bundle.skew_ms,
            "virtual_camera": True,
            "virtual_profile": getattr(self.virtual_rig, "profile", "autolife_real"),
        }

    def capture_native_bgr(
        self,
        *,
        cameras: Sequence[str] | None = None,
        max_frame_age_ms: float | None = None,
        max_skew_ms: float | None = None,
    ) -> NativeCameraFrameBundle:
        native = self.base_rig.capture_native_bgr(
            cameras=cameras, max_frame_age_ms=max_frame_age_ms, max_skew_ms=max_skew_ms
        )
        try:
            if cameras is None or tuple(cameras) == tuple(CAMERA_NAMES):
                remapped = self.virtual_rig.remap_all(native.bgr_images)
            else:
                remapped = {slot: self.virtual_rig.views[slot].remap(native.bgr_images[slot]) for slot in cameras}
        except (ValueError, KeyError) as exc:
            raise CameraCaptureError(str(exc)) from exc
        return NativeCameraFrameBundle(
            bgr_images=remapped,
            source_bgr=native.bgr_images,
            timestamps_ns=native.timestamps_ns,
            capture_ts_ns=native.capture_ts_ns,
            max_age_ms=native.max_age_ms,
            skew_ms=native.skew_ms,
        )

    def capture(self, *, max_frame_age_ms: float | None = None, max_skew_ms: float | None = None) -> CameraFrameBundle:
        native = self.capture_native_bgr(max_frame_age_ms=max_frame_age_ms, max_skew_ms=max_skew_ms)
        return native.to_rgb224()

    def close(self) -> None:
        self.base_rig.close()


__all__ = [  # 显式导出公共类、函数与兼容常量
    "AUTOLIFE_CAMERA_LABELS", "AutoLifeCameraRig", "CameraBundle", "CameraCaptureError",  # 标签表、相机组、快照与异常
    "CameraFrameBundle", "CameraRig", "NativeCameraFrameBundle", "VirtualizingCameraRig",
    "_LEGACY_META_FMT", "_LEGACY_META_SIZE", "_LegacyShmReader", "_read_shm_consumers",
]
