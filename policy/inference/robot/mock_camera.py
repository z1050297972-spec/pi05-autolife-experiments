"""确定性三路离线 Mock 相机组（合成渐变图或本地目录回放，零硬件/ML 依赖）。"""

# 启用注解延迟求值，支持现代化类型标注写法
from __future__ import annotations

from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

# 导入相机采集异常、BGR->RGB224 转换与多路时间戳偏斜计算函数
from inference.robot.camera_image import CameraCaptureError, bgr_to_rgb224, compute_camera_skew_ms
# 导入三路相机帧束数据容器
from inference.robot.shm_camera import CameraFrameBundle, NativeCameraFrameBundle
# 导入协议约定的三路相机名及目标 RGB 尺寸常量
from inference.shared.frame_header import CAMERA_NAMES, IMAGE_CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH


# 确定性三路离线模拟相机组，供联调与单元测试复用
class MockCameraRig:
    """确定性三路模拟相机组（合成渐变图或本地目录回放，供联调与单测）。"""

    # 目录回放模式下识别的常见静态图片扩展名
    _IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

    # 初始化模拟相机配置（可选目录回放、人工注入帧龄/偏斜与指定步故障）
    def __init__(
        self,  # 当前模拟相机组实例
        *,  # 强制后续配置项使用关键字参数传递
        image_dir: str | Path | None = None,  # 本地图片回放根目录（None 则生成合成图）
        synthetic_age_ms: float = 0.0,  # 人工注入的相机帧延迟年龄（毫秒）
        synthetic_skew_ms: float = 0.0,  # 人工注入的末路相机时间戳偏斜（毫秒）
        fail_on_step: int | None = None,  # 指定在第几步主动抛出采集失败（故障注入测试）
        native_width: int = 640,
        native_height: int = 480,
    ) -> None:
        self._step = 0  # 已调用 capture 的累计帧序号
        self._synthetic_age_ms = max(0.0, float(synthetic_age_ms))  # 下限钳制帧龄为非负数（毫秒）
        self._synthetic_skew_ms = max(0.0, float(synthetic_skew_ms))  # 下限钳制偏斜为非负数（毫秒）
        self._fail_on_step = fail_on_step  # 保存故障注入目标步号
        self._native_width = int(native_width)
        self._native_height = int(native_height)
        self.recording_options = {
            "image_dir": str(image_dir) if image_dir else None,
            "native_width": native_width, "native_height": native_height,
        }
        self._image_dir = Path(image_dir) if image_dir else None  # 若提供目录则转为 Path 对象
        self._file_lists: dict[str, list[Path]] = {}  # 各相机对应的有序回放图片路径列表
        # 启用目录回放模式时预扫描并校验三路相机图像文件
        if self._image_dir is not None:
            # 发现并绑定 head / left_wrist / right_wrist 图像清单
            self._discover_directory_images(self._image_dir)

    # 在给定根目录中按别名为每路相机检索回放子目录或单张图像
    def _discover_directory_images(self, root: Path) -> None:
        # 根目录不存在或不是文件夹时立即失败
        if not root.is_dir():
            # 抛出相机采集异常指示回放目录无效
            raise CameraCaptureError(f"Mock camera image_dir does not exist: {root}")
        # 定义各标准相机名兼容的历史/数据集子目录与文件别名
        aliases: dict[str, tuple[str, ...]] = {
            "head": ("head", "rgbd_head", "base_0_rgb"),  # 头部主视角相机别名
            "left_wrist": ("left_wrist", "hand_left", "left_wrist_0_rgb"),  # 左腕相机别名
            "right_wrist": ("right_wrist", "hand_right", "right_wrist_0_rgb"),  # 右腕相机别名
        }
        # 逐路遍历协议要求的全部相机名称
        for cam in CAMERA_NAMES:
            # 当前相机匹配到的图像路径列表
            found: list[Path] = []
            # 按优先级依次尝试该相机的别名
            for alias in aliases[cam]:
                # 优先检查是否存在同名序列图像子目录
                subdir = root / alias
                # 若子目录存在则按文件名排序收集支持的图像文件
                if subdir.is_dir():
                    # 过滤出普通文件且扩展名在白名单内的图像并排序，保证回放顺序确定
                    found = sorted(p for p in subdir.iterdir() if p.is_file() and p.suffix.lower() in self._IMG_EXTS)
                    # 子目录非空即终止别名搜索
                    if found:
                        break  # 采用首个命中序列的子目录
                # 若未找到子目录序列，则回退查找根目录下的同名静态单图
                for ext in self._IMG_EXTS:
                    # 拼接候选单图路径
                    single = root / f"{alias}{ext}"
                    # 命中单图文件时仅以该图循环回放
                    if single.is_file():
                        found = [single]  # 保存单元素回放列表
                        break  # 命中扩展名后停止尝试其他扩展名
                # 已找到该相机的图像即跳出别名循环
                if found:
                    break  # 停止检查低优先级别名
            # 任一协议相机缺失图像时直接报错，拒绝静默缺路
            if not found:
                # 抛出包含缺失相机与已排查别名的详细异常
                raise CameraCaptureError(
                    # 格式化缺失相机错误消息
                    f"Mock image_dir {root} has no images for camera '{cam}' (checked subdirs/files {aliases[cam]})"
                )
            # 记录当前相机的回放文件清单
            self._file_lists[cam] = found

    def _make_synthetic_rgb224(self, cam_name: str, step: int) -> np.ndarray:
        import cv2

        # 构造纵向 0..255 线性渐变列向量（shape: Hx1）
        y = np.linspace(0, 255, IMAGE_HEIGHT, dtype=np.int32)[:, None]
        # 构造横向 0..255 线性渐变行向量（shape: 1xW）
        x = np.linspace(0, 255, IMAGE_WIDTH, dtype=np.int32)[None, :]
        # 横向渐变每步右移 17 像素色阶并对 256 取模，确保相邻帧画面有明显确定性变化
        x_shifted = ((x + (step * 17) % 256) % 256).astype(np.uint8)
        # 将纵向渐变转为 uint8 像素值
        y_u8 = y.astype(np.uint8)
        # 分配 (H, W, C) 的 RGB uint8 空白画布
        img = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS), dtype=np.uint8)
        # 按相机视角分配不同的通道排列，便于肉眼区分三路图像是否错位
        if cam_name == "head":
            # 头部视角：R=平移横渐变，G=纵渐变，B=常量 64
            img[:, :, 0], img[:, :, 1], img[:, :, 2] = x_shifted, y_u8, 64
        # 左腕视角使用独立通道配色
        elif cam_name == "left_wrist":
            # 左腕视角：R=常量 48，G=平移横渐变，B=纵渐变
            img[:, :, 0], img[:, :, 1], img[:, :, 2] = 48, x_shifted, y_u8
        # 其余情况（右腕视角）使用第三种通道配色
        else:
            # 右腕视角：R=纵渐变，G=常量 48，B=平移横渐变
            img[:, :, 0], img[:, :, 1], img[:, :, 2] = y_u8, 48, x_shifted

        # 计算随帧号周期性移动的白色标定圆圆心 x 坐标（距左右边缘各留 32px）
        cx = 32 + ((step * 23) % (IMAGE_WIDTH - 64))
        # 计算随帧号周期性移动的白色标定圆圆心 y 坐标（距上下边缘各留 32px）
        cy = 32 + ((step * 13) % (IMAGE_HEIGHT - 64))
        # 在画布上绘制半径 14px 的实心白色圆点作为运动纹理标记
        cv2.circle(img, (cx, cy), 14, (255, 255, 255), -1)
        # 在左上角叠加相机名与当前步号水印文本（抗锯齿）
        cv2.putText(img, f"{cam_name}:{step}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        # 返回内存连续的 uint8 RGB 数组以满足下游序列化要求
        return np.ascontiguousarray(img, dtype=np.uint8)

    # 检查模拟相机的合成帧龄与多路偏斜是否满足阈值约束
    def health_check(
        self, *, max_frame_age_ms: float | None = None, max_skew_ms: float | None = None  # 可选帧龄与偏斜阈值（毫秒）
    ) -> dict[str, Any]:  # 返回模拟相机健康状态字典
        # 若配置了帧龄上限且合成帧龄超标则报错拒绝
        if max_frame_age_ms is not None and self._synthetic_age_ms > max_frame_age_ms:
            # 抛出健康检查过时帧异常
            raise CameraCaptureError(
                # 格式化合成帧龄超限信息
                f"Stale mock camera in health_check: age={self._synthetic_age_ms:.1f}ms > {max_frame_age_ms:.1f}ms"
            )
        # 若配置了偏斜上限且合成偏斜超标则报错拒绝
        if max_skew_ms is not None and self._synthetic_skew_ms > max_skew_ms:
            # 抛出健康检查多路偏斜超限异常
            raise CameraCaptureError(
                # 格式化合成偏斜超限信息
                f"Excessive mock camera skew in health_check: skew={self._synthetic_skew_ms:.1f}ms > {max_skew_ms:.1f}ms"
            )
        # 返回与真实相机后端结构对齐的健康状态字典
        return {
            "ok": True,  # 标记模拟相机健康
            "backend": "mock_dir" if self._image_dir else "mock_synthetic",  # 区分目录回放与纯合成后端
            "image_dir": str(self._image_dir) if self._image_dir else None,  # 回显回放目录字符串（如有）
            "cameras": list(CAMERA_NAMES),  # 列出就绪的三路相机名称
        }

    # 采集一帧同步的三路模拟图像并校验帧龄与跨相机时间戳偏斜
    def capture(
        self, *, max_frame_age_ms: float | None = None, max_skew_ms: float | None = None  # 可选帧龄与偏斜门禁阈值（毫秒）
    ) -> CameraFrameBundle:  # 返回含图像与时间戳的三路帧束
        # 递增采样步号（从 1 开始计数）
        self._step += 1
        # 若命中故障注入步号则主动抛错模拟硬件掉帧
        if self._fail_on_step is not None and self._step == self._fail_on_step:
            # 抛出注入的模拟采集故障异常
            raise CameraCaptureError(f"Injected mock camera failure on step {self._step}")

        # 记录当前统一墙钟时间戳（纳秒）
        now_ns = time.time_ns()
        # 将合成帧龄由毫秒换算为纳秒
        age_ns = int(self._synthetic_age_ms * 1e6)
        # 将合成偏斜由毫秒换算为纳秒
        skew_ns = int(self._synthetic_skew_ms * 1e6)

        # 初始化本帧三路 RGB 图像字典
        images: dict[str, np.ndarray] = {}
        native_bgr = {}
        # 初始化本帧三路纳秒时间戳字典
        timestamps_ns: dict[str, int] = {}
        # 按协议顺序依次生成或读取每路相机画面与时间戳
        for idx, cam in enumerate(CAMERA_NAMES):
            # 目录回放模式下按步号循环读取磁盘图像
            if cam in self._file_lists:
                # 取出该相机的有序文件清单
                files = self._file_lists[cam]
                # 按 (step - 1) mod len 循环选取当前帧图片路径
                img_path = files[(self._step - 1) % len(files)]
                import cv2

                bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                # 图像文件损坏或解码失败时报错
                if bgr is None:
                    # 抛出读取模拟图像失败异常
                    raise CameraCaptureError(f"Failed to read mock image: {img_path}")
                # 转换为标准 224x224 RGB 数组
                images[cam] = bgr_to_rgb224(bgr)
                native_bgr[cam] = bgr
            # 无目录清单时生成确定性合成 RGB 图像
            else:
                # 合成当前相机和步号对应的 224x224 图像
                images[cam] = self._make_synthetic_rgb224(cam, self._step)
                native_bgr[cam] = images[cam][:, :, ::-1]
            # 仅对最后一路相机叠加人工偏斜偏移，以精确产生 synthetic_skew_ms 跨路差值
            cam_offset_ns = skew_ns if idx == len(CAMERA_NAMES) - 1 else 0
            # 计算模拟时间戳并钳制至少为 1 ns，防止非正时间戳
            timestamps_ns[cam] = max(1, now_ns - age_ns - cam_offset_ns)

        # 计算三路相机中最老一帧相对当前时间的年龄（毫秒）
        max_age = max(0.0, (now_ns - min(timestamps_ns.values())) / 1e6)
        # 计算三路相机之间的最大时间戳偏斜（毫秒）
        skew_ms = compute_camera_skew_ms(timestamps_ns)
        # 若超过最大允许帧龄则拒绝返回该帧
        if max_frame_age_ms is not None and max_age > max_frame_age_ms:
            # 抛出过时帧异常（附实际帧龄与阈值）
            raise CameraCaptureError(f"Stale mock camera frame: max_age_ms={max_age:.1f} > limit={max_frame_age_ms:.1f}")
        # 若超过最大允许跨相机偏斜则拒绝返回该帧
        if max_skew_ms is not None and skew_ms > max_skew_ms:
            # 抛出多路偏斜超限异常（附实际偏斜与阈值）
            raise CameraCaptureError(f"Excessive mock camera skew: skew_ms={skew_ms:.1f} > limit={max_skew_ms:.1f}")
        # 封装并返回标准三路相机帧束对象
        return CameraFrameBundle(images, timestamps_ns, now_ns, max_age, skew_ms, native_bgr)

    def _make_synthetic_bgr(self, cam_name: str, step: int, width: int, height: int) -> np.ndarray:
        import cv2

        y = np.linspace(24, 180, height, dtype=np.int32)[:, None]
        x = np.linspace(24, 180, width, dtype=np.int32)[None, :]
        x_shifted = ((x + (step * 17) % 160) % 200).astype(np.uint8)
        y_u8 = y.astype(np.uint8)
        img = np.zeros((height, width, IMAGE_CHANNELS), dtype=np.uint8)
        if cam_name == "head":
            img[:, :, 0], img[:, :, 1], img[:, :, 2] = 52, y_u8 // 2, x_shifted // 2
        elif cam_name == "left_wrist":
            img[:, :, 0], img[:, :, 1], img[:, :, 2] = y_u8 // 2, x_shifted // 2, 48
        else:
            img[:, :, 0], img[:, :, 1], img[:, :, 2] = x_shifted // 2, 48, y_u8 // 2
        cv2.line(img, (width // 2, 0), (width // 2, height - 1), (85, 85, 85), 1, cv2.LINE_AA)
        cv2.line(img, (0, height // 2), (width - 1, height // 2), (85, 85, 85), 1, cv2.LINE_AA)
        cv2.putText(img, f"MOCK {cam_name}:{step}", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (215, 215, 215), 1, cv2.LINE_AA)
        return np.ascontiguousarray(img, dtype=np.uint8)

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
        for cam in slots:
            if cam not in CAMERA_NAMES:
                raise CameraCaptureError(f"Unknown mock camera '{cam}'; expected subset of {CAMERA_NAMES}")
        self._step += 1
        if self._fail_on_step is not None and self._step == self._fail_on_step:
            raise CameraCaptureError(f"Injected mock camera failure on step {self._step}")

        now_ns = time.time_ns()
        age_ns = int(self._synthetic_age_ms * 1e6)
        skew_ns = int(self._synthetic_skew_ms * 1e6)
        bgr_images: dict[str, np.ndarray] = {}
        timestamps_ns: dict[str, int] = {}
        for idx, cam in enumerate(slots):
            if cam in self._file_lists:
                import cv2

                files = self._file_lists[cam]
                img_path = files[(self._step - 1) % len(files)]
                bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise CameraCaptureError(f"Failed to read mock image: {img_path}")
                bgr_images[cam] = np.ascontiguousarray(bgr, dtype=np.uint8)
            else:
                bgr_images[cam] = self._make_synthetic_bgr(cam, self._step, self._native_width, self._native_height)
            cam_offset_ns = skew_ns if (len(slots) > 1 and idx == len(slots) - 1) else 0
            timestamps_ns[cam] = max(1, now_ns - age_ns - cam_offset_ns)

        max_age = max(0.0, (now_ns - min(timestamps_ns.values())) / 1e6)
        skew_ms = compute_camera_skew_ms(timestamps_ns) if len(slots) > 1 else 0.0
        if max_frame_age_ms is not None and max_age > max_frame_age_ms:
            raise CameraCaptureError(f"Stale mock camera frame: max_age_ms={max_age:.1f} > limit={max_frame_age_ms:.1f}")
        if max_skew_ms is not None and skew_ms > max_skew_ms:
            raise CameraCaptureError(f"Excessive mock camera skew: skew_ms={skew_ms:.1f} > limit={max_skew_ms:.1f}")
        return NativeCameraFrameBundle(
            bgr_images=bgr_images,
            timestamps_ns=timestamps_ns,
            capture_ts_ns=now_ns,
            max_age_ms=max_age,
            skew_ms=skew_ms,
        )

    # 关闭模拟相机资源（无硬件句柄需释放，保留统一接口）
    def close(self) -> None:
        return  # 空操作直接返回


# 显式导出模拟相机组类
__all__ = ["MockCameraRig"]
