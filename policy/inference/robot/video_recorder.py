"""独立低优先级相机读者。保存带时间索引的 MJPEG，工作站离线编码 MP4。"""

from __future__ import annotations

import json
import logging
import os
import select
import subprocess
import sys
import time
from contextlib import ExitStack
from pathlib import Path

from inference.robot.mock_camera import MockCameraRig
from inference.robot.shm_camera import AutoLifeCameraRig, VirtualizingCameraRig
from inference.shared.frame_header import CAMERA_NAMES, DEFAULT_TOKEN_ENV, JPEG_QUALITY

_LOGGER = logging.getLogger(__name__)


class VideoRecorder:
    def __init__(self, log_dir: Path, fps: float):
        self.folder = log_dir / "videos"
        self.fps = fps
        self.process: subprocess.Popen | None = None
        self.summary: dict = {"fps": fps}

    def start(self, camera) -> None:
        base = camera.base_rig if isinstance(camera, VirtualizingCameraRig) else camera
        try:
            if not isinstance(base, (MockCameraRig, AutoLifeCameraRig)):
                raise TypeError(f"Unsupported recorder source {type(base).__name__}")
            self.folder.mkdir(mode=0o700)
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path), OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
            env.pop(DEFAULT_TOKEN_ENV, None)
            args = [sys.executable, "-m", __name__, str(self.folder), str(self.fps),
                    "mock" if isinstance(base, MockCameraRig) else "shm", json.dumps(base.recording_options)]
            with (self.folder / "recorder.log").open("w") as output:
                self.process = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=output, stderr=output,
                                                env=env, start_new_session=True)
            # 在首个锚点读取之前预热，短 dry_run 也能采到画面。
            deadline = time.monotonic() + 5
            while not (self.folder / "timeline.jsonl").exists():
                if self.process.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("Video recorder failed to start, see videos/recorder.log")
                time.sleep(.01)
        except (OSError, RuntimeError, TypeError, ValueError, subprocess.SubprocessError) as exc:
            self.summary["error"] = str(exc)
            _LOGGER.warning("Recording unavailable: %s", exc)
            self.stop()

    def stop(self) -> dict:
        proc = self.process
        if proc is None:
            return self.summary
        try:
            # 父进程崩溃时管道同样产生 EOF，避免相机子进程残留。
            proc.stdin.close()
            if proc.wait(timeout=4) != 0:
                raise RuntimeError(f"Video recorder exited {proc.returncode}, see videos/recorder.log")
            self.summary.update(json.loads((self.folder / "summary.json").read_text()))
        except (OSError, RuntimeError, TypeError, ValueError, subprocess.SubprocessError) as exc:
            self.summary["error"] = str(exc)
            _LOGGER.warning("Incomplete video: %s", exc)
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        self.process = None
        return self.summary


def _record(folder: Path, fps: float, source: str, options: dict) -> None:
    os.nice(10)
    import cv2

    cv2.setNumThreads(1)
    camera = (MockCameraRig if source == "mock" else AutoLifeCameraRig)(**options)
    period = 1 / fps
    counts = dict.fromkeys(CAMERA_NAMES, 0)
    previous = {}
    missed = errors = 0
    with ExitStack() as stack:
        stack.callback(camera.close)
        streams = {name: stack.enter_context((folder / f"{name}.mjpg").open("xb")) for name in CAMERA_NAMES}
        log = stack.enter_context((folder / "timeline.jsonl").open("x", buffering=1))
        deadline = time.monotonic()
        while True:
            tick = time.monotonic_ns()
            skipped = max(0, int((time.monotonic() - deadline) / period))
            missed += skipped
            deadline += (skipped + 1) * period
            row = {"ts_ns": time.time_ns(), "monotonic_ns": tick, "missed": skipped, "frames": {}, "errors": {}}
            try:
                bundle = camera.capture_native_bgr() if source == "mock" else None
                for name, stream in streams.items():
                    try:
                        if bundle is None:
                            image, ts = camera.read_video_sample(name)
                        else:
                            image, ts = bundle.bgr_images[name], bundle.timestamps_ns[name]
                        if previous.get(name) == ts:
                            raise ValueError("duplicate producer timestamp")
                        if not isinstance(image, bytes):
                            ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                            if not ok:
                                raise ValueError("JPEG encoding failed")
                            image = data.tobytes()
                        offset = stream.tell()
                        stream.write(image)
                        stream.flush()
                        row["frames"][name] = {"ts_ns": ts, "offset": offset, "size": len(image)}
                        previous[name] = ts
                        counts[name] += 1
                    except (ValueError, RuntimeError, cv2.error) as exc:
                        row["errors"][name] = str(exc)
            except RuntimeError as exc:
                row["errors"]["capture"] = str(exc)
            errors += len(row["errors"])
            log.write(json.dumps(row, allow_nan=False) + "\n")
            if select.select([sys.stdin], [], [], max(0., deadline - time.monotonic()))[0]:
                break
    (folder / "summary.json").write_text(json.dumps({
        "fps": fps, "counts": counts, "missed": missed, "errors": errors, "source": source,
    }))


if __name__ == "__main__":
    _record(Path(sys.argv[1]), float(sys.argv[2]), sys.argv[3], json.loads(sys.argv[4]))
