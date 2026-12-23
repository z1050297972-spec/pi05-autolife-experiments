"""LeRobot v3.0 AV1/MP4 三路相机帧按需解码器（PyAV / OpenCV 延迟导入）。"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

__all__ = [
    "decode_lerobot_camera_frames",
]


def decode_lerobot_camera_frames(
    dataset_dir: Path,
    cam_key: str,
    target_global_indices: Sequence[int],
    *,
    resize_wh: tuple[int, int] | None = None,
) -> dict[int, np.ndarray]:
    """按全局帧号从 LeRobot v3.0 AV1/MP4 视频解码指定相机帧（BGR24）。"""
    import av
    import cv2

    video_path = Path(dataset_dir) / f"videos/observation.images.{cam_key}/chunk-000/file-000.mp4"
    if not video_path.is_file():
        return {}
    wanted = {int(i) for i in target_global_indices}
    if not wanted:
        return {}
    max_idx = max(wanted)
    out: dict[int, np.ndarray] = {}
    with av.open(str(video_path)) as container:
        for idx, frame in enumerate(container.decode(video=0)):
            if idx in wanted:
                img_bgr = frame.to_ndarray(format="bgr24")
                if resize_wh is not None and (img_bgr.shape[1], img_bgr.shape[0]) != resize_wh:
                    img_bgr = cv2.resize(img_bgr, resize_wh, interpolation=cv2.INTER_AREA)
                out[idx] = img_bgr
                if len(out) == len(wanted):
                    break
            if idx >= max_idx:
                break
    return out
