"""LeRobot v3.0 AV1/MP4 三路相机帧按需解码器（PyAV / OpenCV 延迟导入）。"""

from __future__ import annotations  # 启用延迟求值类型注解以支持现代联合类型语法

from pathlib import Path  # 导入路径对象用于拼接数据集视频路径
from typing import Sequence  # 导入序列协议类型用于标注目标帧号列表

import numpy as np  # 导入 NumPy 用于返回 BGR 图像数组

__all__ = [  # 声明模块公开导出的函数列表
    "decode_lerobot_camera_frames",  # 导出 LeRobot 相机帧按需解码入口
]


def decode_lerobot_camera_frames(  # 定义按全局帧号解码 LeRobot AV1/MP4 视频帧的函数
    dataset_dir: Path,  # LeRobot 数据集根目录路径
    cam_key: str,  # 相机键名（拼接至 observation.images.<cam_key>）
    target_global_indices: Sequence[int],  # 需要提取的全局帧索引序列（从 0 开始）
    *,  # 强制后续参数以关键字形式传入
    resize_wh: tuple[int, int] | None = None,  # 可选目标缩放尺寸 (宽, 高)，为 None 时保留原分辨率
) -> dict[int, np.ndarray]:  # 返回全局帧号到 BGR24 图像数组的映射字典
    """按全局帧号从 LeRobot v3.0 AV1/MP4 视频解码指定相机帧（BGR24）。"""
    import av  # 延迟导入 PyAV，避免未解码视频时强制依赖重型编解码库
    import cv2  # 延迟导入 OpenCV，仅在需要缩放图像时加载

    video_path = Path(dataset_dir) / f"videos/observation.images.{cam_key}/chunk-000/file-000.mp4"  # 构造 LeRobot v3.0 单分片视频文件路径
    if not video_path.is_file():  # 若目标相机视频文件不存在
        return {}  # 直接返回空字典，交由上游决定是否跳过渲染
    wanted = {int(i) for i in target_global_indices}  # 规范化并去重目标全局帧索引集合
    if not wanted:  # 若未请求任何帧
        return {}  # 提前返回空结果，避免无效打开视频容器
    max_idx = max(wanted)  # 计算需要顺序解码到的最大全局帧号上界
    out: dict[int, np.ndarray] = {}  # 初始化解码结果字典（帧号 -> BGR 图像）
    with av.open(str(video_path)) as container:  # 以上下文管理器打开 MP4 容器确保及时释放句柄
        for idx, frame in enumerate(container.decode(video=0)):  # 顺序解码第 0 路视频流并记录全局帧号
            if idx in wanted:  # 当前帧属于调用方请求的目标集合
                img_bgr = frame.to_ndarray(format="bgr24")  # 将视频帧转为 uint8 HxWx3 的 BGR24 数组
                if resize_wh is not None and (img_bgr.shape[1], img_bgr.shape[0]) != resize_wh:  # 若指定目标尺寸且与原图 (宽, 高) 不一致
                    img_bgr = cv2.resize(img_bgr, resize_wh, interpolation=cv2.INTER_AREA)  # 使用区域插值缩放到指定尺寸以减轻混叠
                out[idx] = img_bgr  # 按全局帧号存入结果映射
                if len(out) == len(wanted):  # 已收集全部目标帧
                    break  # 提前终止解码，避免扫描视频尾部无用帧
            if idx >= max_idx:  # 已到达或超过最大目标帧号
                break  # 防御性退出循环，避免继续解码后续帧
    return out  # 返回已解码帧字典
