"""AutoLife 310 3-camera SHM capture wrapper and deterministic MockCameraRig.

Zero ``torch`` / ``lerobot`` dependencies (only ``numpy`` + ``cv2``).

Maps protocol camera names to AutoLife 310 hardware camera labels:
- ``head``        -> ``rgbd_head``
- ``left_wrist``  -> ``hand_left``
- ``right_wrist`` -> ``hand_right``

Each captured frame is converted ``BGR -> RGB`` and resized to ``224x224`` with
aspect-ratio-preserving centered black letterbox padding + bilinear interpolation
(matching ``PI05Policy``'s ``resize_with_pad_torch`` during training), accompanied
by per-camera timestamps and freshness/skew metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any, Mapping, Protocol

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from inference.shared.protocol import (  # type: ignore[no-redef]
        CAMERA_NAMES,
        IMAGE_CHANNELS,
        IMAGE_HEIGHT,
        IMAGE_WIDTH,
    )
else:
    from ..shared.protocol import CAMERA_NAMES, IMAGE_CHANNELS, IMAGE_HEIGHT, IMAGE_WIDTH

_LOGGER = logging.getLogger("inference.camera")

# Legacy hand_camera_producer SHM format (matches void-cog run/camera/camera.py):
# timestamp_ns(i64) + width/height/channels/pixel_format/nbytes (i32 x 5)
_LEGACY_META_FMT = "<qiiiii"
_LEGACY_META_SIZE = struct.calcsize(_LEGACY_META_FMT)

AUTOLIFE_CAMERA_LABELS: dict[str, str] = {
    "head": "rgbd_head",
    "left_wrist": "hand_left",
    "right_wrist": "hand_right",
}

_ONE_HOUR_NS = 3_600_000_000_000
MAX_FUTURE_TIMESTAMP_MS = 50.0


class CameraCaptureError(RuntimeError):
    """Raised when camera initialization, capture, or freshness validation fails."""


@dataclass(slots=True)
class CameraBundle:
    """Synchronized snapshot from all 3 required cameras."""

    images: dict[str, np.ndarray]  # head, left_wrist, right_wrist -> (224,224,3) uint8 RGB
    timestamps_ns: dict[str, int]
    capture_ts_ns: int
    max_age_ms: float
    skew_ms: float


class CameraRig(Protocol):
    """Common interface implemented by ``AutoLifeCameraRig`` and ``MockCameraRig``."""

    def health_check(
        self,
        *,
        max_frame_age_ms: float | None = None,
        max_skew_ms: float | None = None,
    ) -> dict[str, Any]: ...
    def capture(
        self,
        *,
        max_frame_age_ms: float | None = None,
        max_skew_ms: float | None = None,
    ) -> CameraBundle: ...
    def close(self) -> None: ...


def resize_with_pad_rgb(
    rgb: np.ndarray,
    target_h: int = IMAGE_HEIGHT,
    target_w: int = IMAGE_WIDTH,
) -> np.ndarray:
    """Resize an RGB uint8 image to ``(target_h, target_w, 3)`` with centered black padding.

    Matches OpenPI / LeRobot ``PI05Policy`` ``resize_with_pad_torch(..., mode="bilinear")``:
    - Preserves aspect ratio (e.g. ``640x480`` -> ``224x168`` + ``28 px`` black bars top/bottom).
    - Uses ``cv2.INTER_LINEAR`` (half-pixel bilinear matching ``F.interpolate(..., align_corners=False)``
      to < 1 uint8 gray level, avoiding ``INTER_AREA`` edge discrepancies).
    """
    if not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise CameraCaptureError(
            f"Expected 3-channel RGB image array, got shape={getattr(rgb, 'shape', None)}"
        )
    if rgb.dtype != np.uint8:
        raise CameraCaptureError(f"Expected uint8 RGB image, got dtype={rgb.dtype}")
    h, w, _ = rgb.shape
    if h <= 0 or w <= 0 or target_h <= 0 or target_w <= 0:
        raise CameraCaptureError(f"Invalid image/target dimensions: {(h, w)} -> {(target_h, target_w)}")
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
    """Convert an input BGR(A) uint8 frame to contiguous RGB ``(224, 224, 3) uint8``.

    When ``pad=True`` (default), applies centered black letterbox padding matching
    ``PI05Policy._preprocess_images`` so ``4:3`` / ``16:9`` camera frames are never stretched.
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


def _compute_frame_age_ms(ts_ns: int, now_wall_ns: int, now_mono_ns: int) -> float | None:
    """Compute age in milliseconds if ``ts_ns`` matches wall or monotonic clock.

    Rejects unexplained future timestamps beyond ``MAX_FUTURE_TIMESTAMP_MS`` instead of
    silently clamping them to ``0.0 ms``.
    """
    future_tol_ns = int(MAX_FUTURE_TIMESTAMP_MS * 1e6)
    if abs(now_wall_ns - ts_ns) < _ONE_HOUR_NS:
        delta_ns = now_wall_ns - ts_ns
        if delta_ns < -future_tol_ns:
            raise CameraCaptureError(
                f"Camera timestamp is {-delta_ns / 1e6:.1f} ms in the future (limit {MAX_FUTURE_TIMESTAMP_MS:.1f} ms)"
            )
        return max(0.0, delta_ns / 1e6)
    if abs(now_mono_ns - ts_ns) < _ONE_HOUR_NS:
        delta_ns = now_mono_ns - ts_ns
        if delta_ns < -future_tol_ns:
            raise CameraCaptureError(
                f"Camera monotonic timestamp is {-delta_ns / 1e6:.1f} ms in the future (limit {MAX_FUTURE_TIMESTAMP_MS:.1f} ms)"
            )
        return max(0.0, delta_ns / 1e6)
    return None


def _compute_camera_skew_ms(
    timestamps_ns: Mapping[str, int],
    *,
    ages_ms: Sequence[float] | None = None,
) -> float:
    vals = list(timestamps_ns.values())
    if len(vals) < 2:
        return 0.0
    span_ns = max(vals) - min(vals)
    # If cameras mix monotonic and realtime epochs, compute skew from their clock-normalized ages
    # instead of masking genuine inter-camera skew as 0 ms.
    if span_ns > _ONE_HOUR_NS:
        if ages_ms is not None and len(ages_ms) >= 2:
            return max(0.0, float(max(ages_ms) - min(ages_ms)))
        raise CameraCaptureError(
            "Inter-camera timestamps span mixed clock epochs without comparable age estimates"
        )
    return float(span_ns) / 1e6


class _LegacyShmReader:
    """Direct reader for ``/dev/shm/camera_{metadata_struct,image_buffer}_<name>``."""

    def __init__(self, camera_label: str, shm_dir: str = "/dev/shm") -> None:
        self.camera_label = camera_label
        self._meta_path = Path(shm_dir) / f"camera_metadata_struct_{camera_label}"
        self._buf_path = Path(shm_dir) / f"camera_image_buffer_{camera_label}"
        if not self._meta_path.exists() or not self._buf_path.exists():
            raise CameraCaptureError(
                f"Legacy SHM camera '{camera_label}' not found: "
                f"{self._meta_path} / {self._buf_path}"
            )

    def read_bgr_with_ts(self) -> tuple[np.ndarray, int] | None:
        try:
            raw_meta = self._meta_path.read_bytes()
            if len(raw_meta) < _LEGACY_META_SIZE:
                return None
            ts_ns, width, height, channels, _pf, nbytes = struct.unpack_from(
                _LEGACY_META_FMT, raw_meta, 0
            )
            if ts_ns <= 0 or width <= 0 or height <= 0 or channels <= 0 or nbytes <= 0:
                return None
            if nbytes != width * height * channels:
                return None
            raw_img = self._buf_path.read_bytes()
            if len(raw_img) < nbytes:
                return None
            # Double-read metadata to detect torn buffer snapshots mid-write
            raw_meta_after = self._meta_path.read_bytes()
            if raw_meta_after != raw_meta:
                return None
            frame = np.frombuffer(raw_img[:nbytes], dtype=np.uint8).reshape(
                height, width, channels
            ).copy()
            return frame, int(ts_ns)
        except OSError:
            return None

    def close(self) -> None:
        return


def _unpack_consumer_result(res: Any) -> tuple[Any, Any]:
    """Unpack SDK SHM consumer ``get_latest(with_meta=True)`` 2-tuple or 3-tuple."""
    if not isinstance(res, tuple):
        return res, None
    if len(res) >= 3:
        # Real autolife_robot_sdk returns (frame, frame_id: int, meta: dict)
        return res[0], res[2]
    if len(res) == 2:
        return res[0], res[1]
    return (res[0], None) if len(res) == 1 else (None, None)


def _extract_meta_ts_ns(meta: Any) -> int | None:
    """Extract synchronized nanosecond timestamp from SDK SHM metadata dict.

    Returns ``None`` if no valid producer timestamp is present (never fabricates wall time).
    """
    if isinstance(meta, Mapping):
        # Prefer publish_epoch_ns: uniform wall epoch_ns across head + hand cameras on 310.
        for key in ("publish_epoch_ns", "timestamp_ns", "ts_ns", "pts_ns", "timestamp"):
            val = meta.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                iv = int(val)
                if iv < 10_000_000_000:
                    return int(round(float(val) * 1e9))
                return iv
    return None


class _AutolifeSdkCameraWrapper:
    """Direct ``autolife_robot_sdk.utils`` SHM consumer (zero ``void-cog`` dependency)."""

    _LABEL_TO_MOD: dict[str, str] = {
        "rgbd_head": "mod_camera_rgbd_head",
        "hand_left": "mod_camera_hand_left",
        "hand_right": "mod_camera_hand_right",
        "head_left": "mod_camera_head_left",
        "head_right": "mod_camera_head_right",
        "head_rear": "mod_camera_head_rear",
        "head_binocular": "mod_camera_head_binocular",
    }

    def __init__(
        self,
        camera_label: str,
        *,
        robot_model: str = "autolife_s1",
        robot_version: str = "robot_v2_2",
    ) -> None:
        import ssl  # noqa: F401
        from autolife_robot_sdk.utils import (  # type: ignore[import-not-found]
            list_camera_shm_outputs,
            open_camera_shm_consumer,
        )

        self.camera_label = camera_label
        target_mod = self._LABEL_TO_MOD.get(camera_label, camera_label)
        outputs = list_camera_shm_outputs(robot_model, robot_version)
        color_out = None
        jpeg_out = None
        for o in outputs:
            if getattr(o, "module_name", None) != target_mod:
                continue
            out_name = getattr(o, "output_name", "")
            pf = getattr(o, "pixel_format", "")
            if out_name in ("decoded", "color") and pf in ("BGR", "RGB"):
                color_out = o
            elif out_name in ("JPEG", "jpeg", "jpg") and pf in ("JPEG", "jpeg"):
                jpeg_out = o

        if color_out is None and jpeg_out is None:
            raise CameraCaptureError(f"SDK SHM output not found for {camera_label} ({target_mod})")

        self._color_consumer: Any = None
        self._jpeg_consumer: Any = None
        self._is_rgb = False
        if color_out is not None:
            self._color_consumer = open_camera_shm_consumer(color_out, name=camera_label)
            self._is_rgb = getattr(color_out, "pixel_format", "BGR") == "RGB"
        # Open JPEG consumer alongside color consumer: some AutoLife hand cameras advertise
        # decoded BGR but only produce frames on the JPEG output (matching void-cog camera.py).
        if jpeg_out is not None:
            self._jpeg_consumer = open_camera_shm_consumer(jpeg_out, name=f"{camera_label}_jpeg")

    def read_bgr_with_ts(self) -> tuple[np.ndarray, int] | None:
        if self._color_consumer is not None:
            res = self._color_consumer.get_latest(nonblock=True, with_meta=True)
            if res is not None:
                frame, meta = _unpack_consumer_result(res)
                if frame is not None:
                    ts_ns = _extract_meta_ts_ns(meta)
                    if ts_ns is None:
                        raise CameraCaptureError(
                            f"SDK color camera '{self.camera_label}' returned frame without producer timestamp"
                        )
                    arr = np.asarray(frame)
                    if self._is_rgb and arr.ndim == 3 and arr.shape[2] == 3:
                        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
                    return arr, ts_ns
        if self._jpeg_consumer is not None:
            res = self._jpeg_consumer.get_latest(nonblock=True, with_meta=True)
            if res is not None:
                raw_jpeg, meta = _unpack_consumer_result(res)
                if raw_jpeg is not None:
                    ts_ns = _extract_meta_ts_ns(meta)
                    if ts_ns is None:
                        raise CameraCaptureError(
                            f"SDK JPEG camera '{self.camera_label}' returned frame without producer timestamp"
                        )
                    buf = (
                        raw_jpeg
                        if isinstance(raw_jpeg, np.ndarray)
                        else np.frombuffer(bytes(raw_jpeg), dtype=np.uint8)
                    )
                    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                    if frame is not None:
                        return frame, ts_ns
        return None

    def close(self) -> None:
        for con in (self._color_consumer, self._jpeg_consumer):
            if con is not None:
                try:
                    con.close()
                except Exception:
                    pass
        self._color_consumer = None
        self._jpeg_consumer = None


class _VoidCogCameraWrapper:
    """Thin wrapper around ``void-cog`` ``RgbdCamera`` preserving SHM timestamps."""

    def __init__(
        self,
        camera_label: str,
        *,
        robot_model: str = "autolife_s1",
        robot_version: str = "robot_v2_2",
        void_cog_root: str | None = None,
    ) -> None:
        self.camera_label = camera_label
        rgbd_cls = self._import_rgbd_camera(void_cog_root)
        self._cam = rgbd_cls(
            camera_name=camera_label,
            robot_model=robot_model,
            robot_version=robot_version,
        )

    @staticmethod
    def _import_rgbd_camera(void_cog_root: str | None) -> Any:
        raw_roots: list[Path] = []
        if void_cog_root:
            raw_roots.append(Path(void_cog_root))
        env_root = os.environ.get("VOID_COG_ROOT")
        if env_root:
            raw_roots.append(Path(env_root))
        raw_roots.extend(
            [
                Path("/home/ubuntu/code/void-cog"),
                Path("/home/ubuntu/void-cog"),
                Path("/home/shawn/桌面/void-cog"),
            ]
        )
        for r in raw_roots:
            repo_root = r.parent.parent if (r.name == "autolife_s2" and r.parent.name == "robots") else r
            if (repo_root / "robots" / "autolife_s2" / "run" / "camera" / "camera.py").is_file():
                s = str(repo_root)
                if s not in sys.path:
                    sys.path.insert(0, s)
                from robots.autolife_s2.run.camera.camera import RgbdCamera  # type: ignore[import-not-found]

                return RgbdCamera
        for r in raw_roots:
            sub = r if (r / "run" / "camera" / "camera.py").is_file() else (r / "robots" / "autolife_s2")
            if (sub / "run" / "camera" / "camera.py").is_file():
                s = str(sub)
                if s not in sys.path:
                    sys.path.insert(0, s)
                break
        from run.camera.camera import RgbdCamera  # type: ignore[import-not-found]

        return RgbdCamera

    def _extract_ts(self, meta: Any) -> int:
        ts_ns = _extract_meta_ts_ns(meta)
        if ts_ns is None:
            raise CameraCaptureError(
                f"void-cog camera '{self.camera_label}' returned frame without producer timestamp"
            )
        return ts_ns

    def read_bgr_with_ts(self) -> tuple[np.ndarray, int] | None:
        color_consumer = getattr(self._cam, "_color_consumer", None)
        if color_consumer is not None:
            res = color_consumer.get_latest(nonblock=True, with_meta=True)
            if res is not None:
                frame, meta = _unpack_consumer_result(res)
                if frame is not None:
                    return frame, self._extract_ts(meta)

        jpeg_consumer = getattr(self._cam, "_jpeg_consumer", None)
        if jpeg_consumer is not None:
            res = jpeg_consumer.get_latest(nonblock=True, with_meta=True)
            if res is not None:
                raw_jpeg, meta = _unpack_consumer_result(res)
                if raw_jpeg is not None:
                    buf = (
                        raw_jpeg
                        if isinstance(raw_jpeg, np.ndarray)
                        else np.frombuffer(bytes(raw_jpeg), dtype=np.uint8)
                    )
                    frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                    if frame is not None:
                        return frame, self._extract_ts(meta)

        frame = self._cam.read()
        if frame is not None:
            raise CameraCaptureError(
                f"void-cog camera '{self.camera_label}' has no timestamped SHM consumer; refusing untimestamped read()"
            )
        return None

    def close(self) -> None:
        self._cam.release()


class AutoLifeCameraRig:
    """AutoLife 310 synchronized 3-camera SHM rig (``rgbd_head``, ``hand_left``, ``hand_right``)."""

    def __init__(
        self,
        *,
        camera_labels: Mapping[str, str] | None = None,
        robot_model: str = "autolife_s1",
        robot_version: str = "robot_v2_2",
        void_cog_root: str | None = None,
        shm_dir: str = "/dev/shm",
        read_retries: int = 5,
        retry_sleep_s: float = 0.01,
    ) -> None:
        self._labels = dict(AUTOLIFE_CAMERA_LABELS)
        if camera_labels:
            self._labels.update(camera_labels)
        self._read_retries = max(1, int(read_retries))
        self._retry_sleep_s = max(0.0, float(retry_sleep_s))
        self._readers: dict[str, Any] = {}
        self._last_ts_ns: dict[str, int] = {}
        self._last_change_mono_ns: dict[str, int] = {}

        for cam_name in CAMERA_NAMES:
            label = self._labels[cam_name]
            self._readers[cam_name] = self._open_single_camera(
                cam_name=cam_name,
                label=label,
                robot_model=robot_model,
                robot_version=robot_version,
                void_cog_root=void_cog_root,
                shm_dir=shm_dir,
            )

    def _open_single_camera(
        self,
        *,
        cam_name: str,
        label: str,
        robot_model: str,
        robot_version: str,
        void_cog_root: str | None,
        shm_dir: str,
    ) -> Any:
        sdk_exc: Exception | None = None
        try:
            reader = _AutolifeSdkCameraWrapper(
                label,
                robot_model=robot_model,
                robot_version=robot_version,
            )
            _LOGGER.info("Opened direct AutoLife SDK SHM camera: %s -> %s", cam_name, label)
            return reader
        except Exception as exc:
            sdk_exc = exc

        void_cog_exc: Exception | None = None
        try:
            reader = _VoidCogCameraWrapper(
                label,
                robot_model=robot_model,
                robot_version=robot_version,
                void_cog_root=void_cog_root,
            )
            _LOGGER.info("Opened AutoLife void-cog camera: %s -> %s", cam_name, label)
            return reader
        except Exception as exc:
            void_cog_exc = exc
            _LOGGER.warning(
                "SDK/void-cog camera open failed for %s (%s): sdk=%s; void_cog=%s; trying legacy SHM",
                cam_name,
                label,
                sdk_exc,
                void_cog_exc,
            )

        try:
            reader = _LegacyShmReader(label, shm_dir=shm_dir)
            _LOGGER.info("Opened direct legacy SHM camera: %s -> %s", cam_name, label)
            return reader
        except Exception as legacy_exc:
            raise CameraCaptureError(
                f"Failed to open camera '{cam_name}' (label={label}): "
                f"sdk={sdk_exc}; void_cog={void_cog_exc}; legacy_shm={legacy_exc}"
            ) from legacy_exc

    def health_check(
        self,
        *,
        max_frame_age_ms: float | None = 250.0,
        max_skew_ms: float | None = 100.0,
    ) -> dict[str, Any]:
        bundle = self.capture(
            max_frame_age_ms=max_frame_age_ms,
            max_skew_ms=max_skew_ms,
        )
        return {
            "ok": True,
            "backend": "autolife_shm",
            "cameras": {
                cam: {
                    "label": self._labels[cam],
                    "shape": list(bundle.images[cam].shape),
                    "ts_ns": bundle.timestamps_ns[cam],
                }
                for cam in CAMERA_NAMES
            },
            "max_age_ms": bundle.max_age_ms,
            "skew_ms": bundle.skew_ms,
        }

    def capture(
        self,
        *,
        max_frame_age_ms: float | None = None,
        max_skew_ms: float | None = None,
    ) -> CameraBundle:
        images: dict[str, np.ndarray] = {}
        timestamps_ns: dict[str, int] = {}
        ages_ms: list[float] = []

        for cam_name in CAMERA_NAMES:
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
                    f"Camera '{cam_name}' ({self._labels[cam_name]}) returned no frame "
                    f"after {self._read_retries} attempts"
                )
            frame_bgr, ts_ns = sample
            images[cam_name] = bgr_to_rgb224(frame_bgr)
            timestamps_ns[cam_name] = int(ts_ns)

        # Sample reference clocks AFTER all cameras are read so capture & retry latency
        # is honestly accounted for in oldest-frame age.
        now_wall_ns = time.time_ns()
        now_mono_ns = time.monotonic_ns()
        for cam_name in CAMERA_NAMES:
            ts_ns = timestamps_ns[cam_name]
            age = _compute_frame_age_ms(ts_ns, now_wall_ns, now_mono_ns)
            if age is None:
                raise CameraCaptureError(
                    f"Camera '{cam_name}' ({self._labels[cam_name]}) timestamp {ts_ns} is >1h outside "
                    "recognized wall/monotonic clock domains; refusing unverifiable freshness."
                )
            self._last_ts_ns[cam_name] = ts_ns
            self._last_change_mono_ns[cam_name] = now_mono_ns
            ages_ms.append(age)

        max_age = max(ages_ms) if ages_ms else 0.0
        skew_ms = _compute_camera_skew_ms(timestamps_ns, ages_ms=ages_ms)

        if max_frame_age_ms is not None and max_age > max_frame_age_ms:
            raise CameraCaptureError(
                f"Stale camera frame detected: max_age_ms={max_age:.1f} > limit={max_frame_age_ms:.1f}"
            )
        if max_skew_ms is not None and skew_ms > max_skew_ms:
            raise CameraCaptureError(
                f"Excessive inter-camera skew: skew_ms={skew_ms:.1f} > limit={max_skew_ms:.1f}"
            )

        return CameraBundle(
            images=images,
            timestamps_ns=timestamps_ns,
            capture_ts_ns=now_wall_ns,
            max_age_ms=max_age,
            skew_ms=skew_ms,
        )

    def close(self) -> None:
        for reader in self._readers.values():
            try:
                reader.close()
            except Exception:
                pass
        self._readers.clear()


class MockCameraRig:
    """Deterministic 3-camera mock rig (synthetic patterns or local image directory)."""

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
                    found = sorted(
                        p for p in subdir.iterdir() if p.is_file() and p.suffix.lower() in self._IMG_EXTS
                    )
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
                    f"Mock image_dir {root} has no images for camera '{cam}' "
                    f"(checked subdirs/files {aliases[cam]})"
                )
            self._file_lists[cam] = found

    def _make_synthetic_rgb224(self, cam_name: str, step: int) -> np.ndarray:
        y = np.linspace(0, 255, IMAGE_HEIGHT, dtype=np.int32)[:, None]
        x = np.linspace(0, 255, IMAGE_WIDTH, dtype=np.int32)[None, :]
        shift = (step * 17) % 256
        x_shifted = ((x + shift) % 256).astype(np.uint8)
        y_u8 = y.astype(np.uint8)
        img = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS), dtype=np.uint8)
        if cam_name == "head":
            img[:, :, 0] = x_shifted
            img[:, :, 1] = y_u8
            img[:, :, 2] = 64
        elif cam_name == "left_wrist":
            img[:, :, 0] = 48
            img[:, :, 1] = x_shifted
            img[:, :, 2] = y_u8
        else:
            img[:, :, 0] = y_u8
            img[:, :, 1] = 48
            img[:, :, 2] = x_shifted

        # Draw a deterministic moving marker so sequential frames differ visually.
        cx = 32 + ((step * 23) % (IMAGE_WIDTH - 64))
        cy = 32 + ((step * 13) % (IMAGE_HEIGHT - 64))
        cv2.circle(img, (cx, cy), 14, (255, 255, 255), -1)
        cv2.putText(
            img,
            f"{cam_name}:{step}",
            (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return np.ascontiguousarray(img, dtype=np.uint8)

    def health_check(
        self,
        *,
        max_frame_age_ms: float | None = None,
        max_skew_ms: float | None = None,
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
        self,
        *,
        max_frame_age_ms: float | None = None,
        max_skew_ms: float | None = None,
    ) -> CameraBundle:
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
        skew_ms = _compute_camera_skew_ms(timestamps_ns)

        if max_frame_age_ms is not None and max_age > max_frame_age_ms:
            raise CameraCaptureError(
                f"Stale mock camera frame: max_age_ms={max_age:.1f} > limit={max_frame_age_ms:.1f}"
            )
        if max_skew_ms is not None and skew_ms > max_skew_ms:
            raise CameraCaptureError(
                f"Excessive mock camera skew: skew_ms={skew_ms:.1f} > limit={max_skew_ms:.1f}"
            )

        return CameraBundle(
            images=images,
            timestamps_ns=timestamps_ns,
            capture_ts_ns=now_ns,
            max_age_ms=max_age,
            skew_ms=skew_ms,
        )

    def close(self) -> None:
        return
