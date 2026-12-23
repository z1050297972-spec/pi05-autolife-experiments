"""确定性三路离线 Mock 相机组（合成渐变图或本地目录回放，零硬件/ML 依赖）。"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from inference.robot.camera_image import CameraCaptureError, bgr_to_rgb224, compute_camera_skew_ms
from inference.robot.shm_camera import CameraFrameBundle
from inference.shared.frame_header import CAMERA_NAMES, IMAGE_CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH


class MockCameraRig:
    """确定性三路模拟相机组（合成渐变图或本地目录回放，供联调与单测）。"""

    _IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

    def __init__(
        self,
        *,
        image_dir: str | Path | None = None,
        synthetic_age_ms: float = 0.0,
        synthetic_skew_ms: float = 0.0,
        fail_on_step: int | None = None,
    ) -> None:
        self._step = 0
        self._synthetic_age_ms = max(0.0, float(synthetic_age_ms))
        self._synthetic_skew_ms = max(0.0, float(synthetic_skew_ms))
        self._fail_on_step = fail_on_step
        self._image_dir = Path(image_dir) if image_dir else None
        self._file_lists: dict[str, list[Path]] = {}
        if self._image_dir is not None:
            self._discover_directory_images(self._image_dir)

    def _discover_directory_images(self, root: Path) -> None:
        if not root.is_dir():
            raise CameraCaptureError(f"Mock camera image_dir does not exist: {root}")
        aliases: dict[str, tuple[str, ...]] = {
            "head": ("head", "rgbd_head", "base_0_rgb"),
            "left_wrist": ("left_wrist", "hand_left", "left_wrist_0_rgb"),
            "right_wrist": ("right_wrist", "hand_right", "right_wrist_0_rgb"),
        }
        for cam in CAMERA_NAMES:
            found: list[Path] = []
            for alias in aliases[cam]:
                subdir = root / alias
                if subdir.is_dir():
                    found = sorted(p for p in subdir.iterdir() if p.is_file() and p.suffix.lower() in self._IMG_EXTS)
                    if found:
                        break
                for ext in self._IMG_EXTS:
                    single = root / f"{alias}{ext}"
                    if single.is_file():
                        found = [single]
                        break
                if found:
                    break
            if not found:
                raise CameraCaptureError(
                    f"Mock image_dir {root} has no images for camera '{cam}' (checked subdirs/files {aliases[cam]})"
                )
            self._file_lists[cam] = found

    def _make_synthetic_rgb224(self, cam_name: str, step: int) -> np.ndarray:
        y = np.linspace(0, 255, IMAGE_HEIGHT, dtype=np.int32)[:, None]
        x = np.linspace(0, 255, IMAGE_WIDTH, dtype=np.int32)[None, :]
        x_shifted = ((x + (step * 17) % 256) % 256).astype(np.uint8)
        y_u8 = y.astype(np.uint8)
        img = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS), dtype=np.uint8)
        if cam_name == "head":
            img[:, :, 0], img[:, :, 1], img[:, :, 2] = x_shifted, y_u8, 64
        elif cam_name == "left_wrist":
            img[:, :, 0], img[:, :, 1], img[:, :, 2] = 48, x_shifted, y_u8
        else:
            img[:, :, 0], img[:, :, 1], img[:, :, 2] = y_u8, 48, x_shifted

        cx = 32 + ((step * 23) % (IMAGE_WIDTH - 64))
        cy = 32 + ((step * 13) % (IMAGE_HEIGHT - 64))
        cv2.circle(img, (cx, cy), 14, (255, 255, 255), -1)
        cv2.putText(img, f"{cam_name}:{step}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return np.ascontiguousarray(img, dtype=np.uint8)

    def health_check(
        self, *, max_frame_age_ms: float | None = None, max_skew_ms: float | None = None
    ) -> dict[str, Any]:
        if max_frame_age_ms is not None and self._synthetic_age_ms > max_frame_age_ms:
            raise CameraCaptureError(
                f"Stale mock camera in health_check: age={self._synthetic_age_ms:.1f}ms > {max_frame_age_ms:.1f}ms"
            )
        if max_skew_ms is not None and self._synthetic_skew_ms > max_skew_ms:
            raise CameraCaptureError(
                f"Excessive mock camera skew in health_check: skew={self._synthetic_skew_ms:.1f}ms > {max_skew_ms:.1f}ms"
            )
        return {
            "ok": True,
            "backend": "mock_dir" if self._image_dir else "mock_synthetic",
            "image_dir": str(self._image_dir) if self._image_dir else None,
            "cameras": list(CAMERA_NAMES),
        }

    def capture(
        self, *, max_frame_age_ms: float | None = None, max_skew_ms: float | None = None
    ) -> CameraFrameBundle:
        self._step += 1
        if self._fail_on_step is not None and self._step == self._fail_on_step:
            raise CameraCaptureError(f"Injected mock camera failure on step {self._step}")

        now_ns = time.time_ns()
        age_ns = int(self._synthetic_age_ms * 1e6)
        skew_ns = int(self._synthetic_skew_ms * 1e6)

        images: dict[str, np.ndarray] = {}
        timestamps_ns: dict[str, int] = {}
        for idx, cam in enumerate(CAMERA_NAMES):
            if cam in self._file_lists:
                files = self._file_lists[cam]
                img_path = files[(self._step - 1) % len(files)]
                bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                if bgr is None:
                    raise CameraCaptureError(f"Failed to read mock image: {img_path}")
                images[cam] = bgr_to_rgb224(bgr)
            else:
                images[cam] = self._make_synthetic_rgb224(cam, self._step)
            cam_offset_ns = skew_ns if idx == len(CAMERA_NAMES) - 1 else 0
            timestamps_ns[cam] = max(1, now_ns - age_ns - cam_offset_ns)

        max_age = max(0.0, (now_ns - min(timestamps_ns.values())) / 1e6)
        skew_ms = compute_camera_skew_ms(timestamps_ns)
        if max_frame_age_ms is not None and max_age > max_frame_age_ms:
            raise CameraCaptureError(f"Stale mock camera frame: max_age_ms={max_age:.1f} > limit={max_frame_age_ms:.1f}")
        if max_skew_ms is not None and skew_ms > max_skew_ms:
            raise CameraCaptureError(f"Excessive mock camera skew: skew_ms={skew_ms:.1f} > limit={max_skew_ms:.1f}")
        return CameraFrameBundle(images=images, timestamps_ns=timestamps_ns, capture_ts_ns=now_ns, max_age_ms=max_age, skew_ms=skew_ms)

    def close(self) -> None:
        return


__all__ = ["MockCameraRig"]
