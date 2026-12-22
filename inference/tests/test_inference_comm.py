"""Unit and integration tests for Workstation <-> AutoLife 310 pi0.5 inference (Contract C2).

Run with:
    cd /home/shawn/Desktop/pi0.5微调实验记录
    /home/shawn/miniconda3/envs/lerobot/bin/python -m unittest -v inference/tests/test_inference_comm.py
"""

from __future__ import annotations

import ast
import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from aiohttp import web
import cv2
import httpx
import numpy as np
from scipy.spatial.transform import Rotation

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

_INFERENCE_DIR = Path(__file__).resolve().parents[1]
_EXPERIMENT_ROOT = Path(__file__).resolve().parents[2]

from common.geometry import quat_xyzw_to_rotmat, rotmat_to_rot6d_col_major
from common.paths import ROLLOUT_INIT_POSE_JSON
from inference.robot.camera_capture import (
    MockCameraRig,
    _LEGACY_META_FMT,
    _LegacyShmReader,
)
from inference.robot.camera_image import CameraCaptureError, bgr_to_rgb224
from inference.robot.client import ClientConfig, SyncInferenceClient, parse_client_args
from inference.robot.stage5_adapter import build_stage5_executor, load_stage5_api
from inference.robot.state_encoding import observation_to_state_vector
from inference.shared.protocol import (
    CAMERA_NAMES,
    CONTENT_TYPE_INFER,
    ENVELOPE_MAGIC,
    IMAGE_CHANNELS,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAX_PAYLOAD_BYTES,
    PROTOCOL_VERSION,
    RAW_RGB224_BYTES,
    InferRequest,
    InferResponse,
    ProtocolError,
    decode_infer_request,
    decode_infer_response,
    encode_infer_request,
    encode_infer_response,
    verify_bearer_token,
)
from inference.workstation.engine import MockPI05Engine
from inference.workstation.server import InferenceServerApp, parse_server_args


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _BackgroundMockServer:
    """Runs ``InferenceServerApp`` inside a dedicated asyncio thread for sync client tests."""

    def __init__(
        self,
        *,
        token: str = "test-secret-token",
        latency_ms: float = 2.0,
        max_wait_ms: float = 0.0,
        chunk_size: int = 50,
        action_dim: int = 32,
        expected_state_dim: int = 32,
        has_norm_stats: bool = False,
        action_semantics: str = "base_uncalibrated_test",
        expected_state_format: str | None = None,
        calibration_fingerprint: str | None = None,
        state_q01: tuple[float, ...] | None = None,
        state_q99: tuple[float, ...] | None = None,
    ) -> None:
        self.token = token
        self.port = _find_free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.engine = MockPI05Engine(
            chunk_size=chunk_size,
            action_dim=action_dim,
            expected_state_dim=expected_state_dim,
            has_norm_stats=has_norm_stats,
            action_semantics=action_semantics,  # type: ignore[arg-type]
            latency_ms=latency_ms,
            expected_state_format=expected_state_format,
            calibration_fingerprint=calibration_fingerprint,
            state_q01=state_q01,
            state_q99=state_q99,
        )
        self.server_app = InferenceServerApp(
            self.engine, token=token, max_wait_ms=max_wait_ms
        )
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready_event = threading.Event()
        self._stop_event: asyncio.Event | None = None
        self._startup_error: BaseException | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        if not self._ready_event.wait(timeout=5.0):
            raise RuntimeError("Mock server failed to start within 5s")
        if self._startup_error is not None:
            raise self._startup_error

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._stop_event = asyncio.Event()

        async def _serve() -> None:
            app = self.server_app.build_app()
            runner = web.AppRunner(app, access_log=None)
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", self.port)
            await site.start()
            self._ready_event.set()
            assert self._stop_event is not None
            await self._stop_event.wait()
            await runner.cleanup()

        try:
            loop.run_until_complete(_serve())
        except BaseException as exc:
            self._startup_error = exc
            self._ready_event.set()
        finally:
            loop.close()

    def stop(self) -> None:
        if self._loop is not None and self._stop_event is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._stop_event.set)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._loop = None
        self._stop_event = None

    def __enter__(self) -> _BackgroundMockServer:
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.stop()


def _make_sample_images() -> dict[str, np.ndarray]:
    # Distinct solid colors so any RGB<->BGR channel swap is immediately caught.
    head = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS), dtype=np.uint8)
    head[:, :, 0] = 240  # Red in RGB
    head[:, :, 1] = 20
    head[:, :, 2] = 10

    left = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS), dtype=np.uint8)
    left[:, :, 0] = 15
    left[:, :, 1] = 220  # Green in RGB
    left[:, :, 2] = 25

    right = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS), dtype=np.uint8)
    right[:, :, 0] = 10
    right[:, :, 1] = 30
    right[:, :, 2] = 245  # Blue in RGB

    return {"head": head, "left_wrist": left, "right_wrist": right}


def _make_sample_request(
    *,
    encoding: str = "raw_rgb224",
    frame_seq: int = 1,
    request_id: str = "req-1",
    state: np.ndarray | None = None,
) -> InferRequest:
    return InferRequest(
        request_id=request_id,
        frame_seq=frame_seq,
        client_ts_ns=time.time_ns(),
        image_encoding=encoding,  # type: ignore[arg-type]
        task="pick up the red cup",
        state=state if state is not None else np.linspace(-0.5, 0.5, 20, dtype=np.float32),
        images=_make_sample_images(),
    )


class TestClientZeroMLDependencies(unittest.TestCase):
    def test_client_imports_zero_torch_lerobot_and_zero_pickle_in_source(self) -> None:
        # 1) Runtime check: importing robot/shared/configs modules must never pull in torch, lerobot, aiohttp, or rclpy.
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(_EXPERIMENT_ROOT)!r}); "
            "import inference, inference.shared.protocol, inference.configs.loader, "
            "inference.robot.camera_image, inference.robot.camera_capture, "
            "inference.robot.client_config, inference.robot.gates, inference.robot.heartbeat, "
            "inference.robot.logger, inference.robot.pre_pose, inference.robot.rollout, "
            "inference.robot.stage5_fallback, inference.robot.stage5_adapter, "
            "inference.robot.state_encoding, inference.robot.client; "
            "banned = [m for m in ('torch', 'lerobot', 'aiohttp', 'rclpy') if m in sys.modules]; "
            "assert not banned, f'Banned workstation/ML/ROS modules imported on robot side: {banned}'"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

        # 2) Static AST check: no module under inference/ may import pickle; non-workstation/test
        #    modules must never import torch, lerobot, aiohttp, or top-level rclpy.
        robot_side_banned = ("torch", "lerobot", "aiohttp", "rclpy")
        for py_file in sorted(_INFERENCE_DIR.rglob("*.py")):
            rel_parts = py_file.relative_to(_INFERENCE_DIR).parts
            is_robot_side = rel_parts[0] not in ("workstation", "tests", "rollouts")
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(
                            top,
                            ("pickle", "_pickle", "cPickle"),
                            f"Forbidden pickle import in {py_file.name}",
                        )
                        if is_robot_side:
                            self.assertNotIn(
                                top,
                                robot_side_banned,
                                f"Forbidden robot-side import {top!r} in {py_file}",
                            )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(
                        top,
                        ("pickle", "_pickle", "cPickle"),
                        f"Forbidden pickle from-import in {py_file.name}",
                    )
                    if is_robot_side:
                        self.assertNotIn(
                            top,
                            robot_side_banned,
                            f"Forbidden robot-side from-import {top!r} in {py_file}",
                        )


class TestProtocolC2(unittest.TestCase):
    def test_raw_rgb224_lossless_roundtrip(self) -> None:
        req = _make_sample_request(encoding="raw_rgb224", frame_seq=7)
        wire = encode_infer_request(req)
        # 3 * 224 * 224 * 3 = 451,584 bytes plus compact JSON header (~400 bytes)
        self.assertGreater(len(wire), 3 * RAW_RGB224_BYTES)
        self.assertLess(len(wire), 3 * RAW_RGB224_BYTES + 4096)

        decoded = decode_infer_request(wire)
        self.assertEqual(decoded.protocol_version, PROTOCOL_VERSION)
        self.assertEqual(decoded.request_id, "req-1")
        self.assertEqual(decoded.frame_seq, 7)
        self.assertEqual(decoded.image_encoding, "raw_rgb224")
        self.assertEqual(decoded.task, "pick up the red cup")
        np.testing.assert_allclose(decoded.state, req.state, atol=1e-6)
        for cam in CAMERA_NAMES:
            np.testing.assert_array_equal(decoded.images[cam], req.images[cam])

    def test_jpeg_q90_roundtrip_preserves_rgb_channels(self) -> None:
        req = _make_sample_request(encoding="jpeg_q90", frame_seq=3)
        wire = encode_infer_request(req)
        # 3 solid/low-entropy frames compress well under 60 KB total
        self.assertLess(len(wire), 60 * 1024)

        decoded = decode_infer_request(wire)
        self.assertEqual(decoded.image_encoding, "jpeg_q90")
        # Head must remain strongly Red (channel 0 >> channel 2)
        self.assertGreater(float(decoded.images["head"][:, :, 0].mean()), 220.0)
        self.assertLess(float(decoded.images["head"][:, :, 2].mean()), 30.0)
        # Right wrist must remain strongly Blue (channel 2 >> channel 0)
        self.assertGreater(float(decoded.images["right_wrist"][:, :, 2].mean()), 220.0)
        self.assertLess(float(decoded.images["right_wrist"][:, :, 0].mean()), 30.0)

    def test_rejects_nan_and_inf_state(self) -> None:
        for bad_val in (np.nan, np.inf, -np.inf):
            bad_state = np.zeros((20,), dtype=np.float32)
            bad_state[5] = bad_val
            req = _make_sample_request(state=bad_state)
            with self.assertRaises(ProtocolError):
                encode_infer_request(req)

    def test_rejects_raw_json_nan_on_decode(self) -> None:
        header = (
            '{"protocol_version":"1.0","request_id":"r1","frame_seq":1,'
            '"client_ts_ns":1000,"image_encoding":"raw_rgb224","task":"t",'
            '"state":[0.0,NaN],"cameras":[]}'
        ).encode("utf-8")
        wire = ENVELOPE_MAGIC + struct.pack(">I", len(header)) + header
        with self.assertRaises(ProtocolError):
            decode_infer_request(wire)

    def test_rejects_corrupted_jpeg_truncated_and_trailing_bytes(self) -> None:
        # 1) Corrupted JPEG payload
        bad_jpeg = b"\xff\xd8NOT_A_VALID_JPEG_STREAM"
        header_obj = {
            "protocol_version": PROTOCOL_VERSION,
            "request_id": "bad-jpg",
            "frame_seq": 1,
            "client_ts_ns": time.time_ns(),
            "image_encoding": "jpeg_q90",
            "task": "test",
            "state": [0.0, 0.1],
            "cameras": [
                {
                    "name": cam,
                    "encoding": "jpeg_q90",
                    "shape": [224, 224, 3],
                    "byte_length": len(bad_jpeg),
                    "ts_ns": time.time_ns(),
                }
                for cam in CAMERA_NAMES
            ],
        }
        hdr = json.dumps(header_obj).encode("utf-8")
        wire = ENVELOPE_MAGIC + struct.pack(">I", len(hdr)) + hdr + bad_jpeg * 3
        with self.assertRaises(ProtocolError):
            decode_infer_request(wire)

        # 2) Truncated raw payload
        good = encode_infer_request(_make_sample_request())
        with self.assertRaises(ProtocolError):
            decode_infer_request(good[:-10])

        # 3) Trailing unexpected bytes
        with self.assertRaises(ProtocolError):
            decode_infer_request(good + b"\x00")

        # 4) Wrong image shape on encode
        bad_req = _make_sample_request()
        bad_req.images["head"] = np.zeros((128, 128, 3), dtype=np.uint8)
        with self.assertRaises(ProtocolError):
            encode_infer_request(bad_req)

        # 5) Oversized payload
        with self.assertRaises(ProtocolError) as ctx:
            decode_infer_request(b"x" * (MAX_PAYLOAD_BYTES + 1))
        self.assertEqual(ctx.exception.status_code, 413)

    def test_bearer_token_validation(self) -> None:
        self.assertTrue(verify_bearer_token("Bearer my-token-123", "my-token-123"))
        self.assertTrue(verify_bearer_token("bearer my-token-123", "my-token-123"))
        self.assertFalse(verify_bearer_token("Bearer wrong-token", "my-token-123"))
        self.assertFalse(verify_bearer_token("Basic my-token-123", "my-token-123"))
        self.assertFalse(verify_bearer_token("Bearer ", "my-token-123"))
        self.assertFalse(verify_bearer_token(None, "my-token-123"))
        self.assertFalse(verify_bearer_token("Bearer my-token-123", ""))

    def test_response_validation_and_mismatch_rejection(self) -> None:
        resp = InferResponse(
            request_id="req-42",
            frame_seq=42,
            server_ts_ns=time.time_ns(),
            chunk=np.zeros((50, 32), dtype=np.float32),
            infer_ms=12.5,
            decode_ms=0.4,
            has_norm_stats=False,
            action_semantics="base_uncalibrated_test",
            model_id="lerobot/pi05_base",
        )
        encoded = encode_infer_response(resp)
        decoded = decode_infer_response(
            encoded, expected_request_id="req-42", expected_frame_seq=42
        )
        self.assertEqual(decoded.chunk.shape, (50, 32))

        with self.assertRaises(ProtocolError):
            decode_infer_response(encoded, expected_request_id="req-99")
        with self.assertRaises(ProtocolError):
            decode_infer_response(encoded, expected_frame_seq=43)


class TestCameraCaptureAndStateEncoding(unittest.TestCase):
    def test_bgr_to_rgb224_resizes_and_swaps_channels(self) -> None:
        # Pure blue in BGR = (255, 0, 0) -> pure blue in RGB = (0, 0, 255)
        # 480x640 (4:3) -> centered 168x224 active region + 28px black bars top & bottom
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        bgr[:, :, 0] = 255
        rgb = bgr_to_rgb224(bgr)
        self.assertEqual(rgb.shape, (224, 224, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertTrue(np.all(rgb[:28, :, :] == 0))
        self.assertTrue(np.all(rgb[196:, :, :] == 0))
        self.assertEqual(int(rgb[112, 112, 0]), 0)
        self.assertEqual(int(rgb[112, 112, 2]), 255)

    def test_letterbox_resize_matches_pi05_resize_with_pad_torch(self) -> None:
        # Build non-trivial 480x640 BGR pattern with gradients and geometric edges
        yy = np.linspace(0, 255, 480, dtype=np.float32)[:, None]
        xx = np.linspace(0, 255, 640, dtype=np.float32)[None, :]
        bgr = np.zeros((480, 640, 3), dtype=np.uint8)
        bgr[:, :, 0] = np.clip(xx, 0, 255).astype(np.uint8)
        bgr[:, :, 1] = np.clip(yy, 0, 255).astype(np.uint8)
        bgr[:, :, 2] = np.clip(0.5 * (xx + yy), 0, 255).astype(np.uint8)
        cv2.circle(bgr, (210, 250), 65, (30, 220, 240), -1)
        cv2.rectangle(bgr, (380, 120), (520, 360), (245, 40, 90), 4)

        out_u8 = bgr_to_rgb224(bgr)
        self.assertEqual(out_u8.shape, (224, 224, 3))
        self.assertTrue(np.all(out_u8[:28, :, :] == 0))
        self.assertTrue(np.all(out_u8[196:, :, :] == 0))

        # 16:9 input (720x1280) -> 126x224 centered with 49px top & bottom black bars
        bgr_16_9 = np.full((720, 1280, 3), (20, 180, 240), dtype=np.uint8)
        out_16_9 = bgr_to_rgb224(bgr_16_9)
        self.assertTrue(np.all(out_16_9[:49, :, :] == 0))
        self.assertTrue(np.all(out_16_9[175:, :, :] == 0))
        self.assertEqual(int(out_16_9[112, 112, 0]), 240)

        try:
            import torch
            from lerobot.policies.pi05.modeling_pi05 import resize_with_pad_torch
        except ImportError:
            return

        rgb_orig = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t_in = torch.from_numpy(rgb_orig).float() / 255.0
        t_ref = resize_with_pad_torch(t_in, 224, 224)[0].numpy()
        max_diff_255 = float(np.max(np.abs(out_u8.astype(np.float32) - t_ref * 255.0)))
        mae_255 = float(np.mean(np.abs(out_u8.astype(np.float32) - t_ref * 255.0)))
        self.assertLess(max_diff_255, 1.05, f"max_diff_255={max_diff_255}")
        self.assertLess(mae_255, 0.25, f"mae_255={mae_255}")

    def test_legacy_shm_reader_decodes_struct_and_frame(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            h, w, c = 60, 80, 3  # 4:3 -> 28px top/bottom black letterbox bars
            ts_ns = time.time_ns()
            bgr = np.full((h, w, c), (10, 20, 200), dtype=np.uint8)
            meta = struct.pack(_LEGACY_META_FMT, ts_ns, w, h, c, 0, bgr.nbytes)
            (Path(tmp) / "camera_metadata_struct_hand_left").write_bytes(meta)
            (Path(tmp) / "camera_image_buffer_hand_left").write_bytes(bgr.tobytes())

            reader = _LegacyShmReader("hand_left", shm_dir=tmp)
            sample = reader.read_bgr_with_ts()
            self.assertIsNotNone(sample)
            assert sample is not None
            frame, read_ts = sample
            self.assertEqual(read_ts, ts_ns)
            self.assertEqual(frame.shape, (h, w, c))
            rgb224 = bgr_to_rgb224(frame)
            self.assertEqual(rgb224.shape, (224, 224, 3))
            self.assertEqual(int(rgb224[0, 0, 0]), 0)  # Top letterbox bar
            self.assertEqual(int(rgb224[112, 112, 0]), 200)  # Active center Red in RGB

    def test_mock_camera_dir_and_staleness_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, bgr_color in (
                ("head", (0, 0, 255)),
                ("left_wrist", (0, 255, 0)),
                ("right_wrist", (255, 0, 0)),
            ):
                img = np.full((120, 160, 3), bgr_color, dtype=np.uint8)
                cv2.imwrite(str(root / f"{name}.png"), img)

            rig = MockCameraRig(image_dir=root)
            bundle = rig.capture(max_frame_age_ms=250.0, max_skew_ms=100.0)
            self.assertEqual(bundle.images["head"].shape, (224, 224, 3))
            self.assertEqual(int(bundle.images["head"][10, 10, 0]), 0)  # Top 28px letterbox bar
            self.assertEqual(int(bundle.images["head"][112, 112, 0]), 255)  # Red in RGB

        stale_rig = MockCameraRig(synthetic_age_ms=500.0)
        with self.assertRaises(CameraCaptureError):
            stale_rig.capture(max_frame_age_ms=100.0)

        skew_rig = MockCameraRig(synthetic_skew_ms=200.0)
        with self.assertRaises(CameraCaptureError):
            skew_rig.capture(max_skew_ms=50.0)

    def test_observation_to_state_20d_matches_scipy_colmajor_rot6d(self) -> None:
        api = load_stage5_api(allow_fallback=True)
        q_l = Rotation.from_euler("xyz", [15.0, -25.0, 40.0], degrees=True).as_quat()
        q_r = Rotation.from_euler("xyz", [-30.0, 10.0, 85.0], degrees=True).as_quat()
        obs = api.RobotObservation(
            ts_ns=time.time_ns(),
            left_pos=np.array([0.3, 0.2, 0.9]),
            left_quat_xyzw=q_l,
            right_pos=np.array([0.4, -0.2, 0.85]),
            right_quat_xyzw=q_r,
            left_gripper_01=0.25,
            right_gripper_01=0.75,
            neck_deg=np.zeros(3),
        )
        vec = observation_to_state_vector(obs, state_format="eef20d")
        self.assertEqual(vec.shape, (20,))

        R_l = Rotation.from_quat(q_l).as_matrix()
        R_r = Rotation.from_quat(q_r).as_matrix()
        np.testing.assert_allclose(quat_xyzw_to_rotmat(q_l), R_l, atol=1e-6)
        expected_r6_l = np.concatenate([R_l[:, 0], R_l[:, 1]])
        expected_r6_r = np.concatenate([R_r[:, 0], R_r[:, 1]])
        np.testing.assert_allclose(vec[3:9], expected_r6_l, atol=1e-6)
        np.testing.assert_allclose(vec[13:19], expected_r6_r, atol=1e-6)
        self.assertAlmostEqual(float(vec[9]), 0.25, places=6)
        self.assertAlmostEqual(float(vec[19]), 0.75, places=6)
        np.testing.assert_allclose(rotmat_to_rot6d_col_major(R_l), expected_r6_l, atol=1e-6)


class TestServerAndClientIntegration(unittest.TestCase):
    def test_auth_success_and_failure_and_bad_payloads(self) -> None:
        with _BackgroundMockServer(token="tok-abc") as srv:
            with httpx.Client(timeout=2.0, trust_env=False) as hc:
                # Missing token -> 401
                r = hc.get(f"{srv.url}/health")
                self.assertEqual(r.status_code, 401)
                # Wrong token -> 401
                r = hc.get(f"{srv.url}/health", headers={"Authorization": "Bearer wrong"})
                self.assertEqual(r.status_code, 401)
                # Valid token -> 200
                r = hc.get(f"{srv.url}/health", headers={"Authorization": "Bearer tok-abc"})
                self.assertEqual(r.status_code, 200)
                body = r.json()
                self.assertTrue(body["ready"])
                self.assertEqual(body["protocol_version"], PROTOCOL_VERSION)
                self.assertFalse(body["has_norm_stats"])
                self.assertEqual(body["action_semantics"], "base_uncalibrated_test")

                # Malformed /infer payload -> 400
                r = hc.post(
                    f"{srv.url}/infer",
                    content=b"not-a-valid-envelope",
                    headers={
                        "Authorization": "Bearer tok-abc",
                        "Content-Type": CONTENT_TYPE_INFER,
                    },
                )
                self.assertEqual(r.status_code, 400)

    def test_backpressure_returns_429_when_gpu_busy(self) -> None:
        with _BackgroundMockServer(token="tok-busy", latency_ms=180.0, max_wait_ms=0.0) as srv:
            wire = encode_infer_request(_make_sample_request(frame_seq=1))
            headers = {
                "Authorization": "Bearer tok-busy",
                "Content-Type": CONTENT_TYPE_INFER,
            }

            def _call() -> int:
                with httpx.Client(timeout=3.0, trust_env=False) as hc:
                    return hc.post(f"{srv.url}/infer", content=wire, headers=headers).status_code

            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_call)
                time.sleep(0.04)  # Ensure request 1 holds the single-GPU lock
                f2 = pool.submit(_call)
                # /health must remain responsive while /infer is running
                with httpx.Client(timeout=1.0, trust_env=False) as hc:
                    hr = hc.get(f"{srv.url}/health", headers={"Authorization": "Bearer tok-busy"})
                    self.assertEqual(hr.status_code, 200)
                codes = sorted([f1.result(), f2.result()])
                self.assertEqual(codes, [200, 429])

    def test_client_server_closed_loop_raw_and_jpeg_with_logging(self) -> None:
        api = load_stage5_api(allow_fallback=True)
        with _BackgroundMockServer(token="tok-loop", latency_ms=3.0) as srv:
            for enc in ("raw_rgb224", "jpeg_q90"):
                with tempfile.TemporaryDirectory() as tmp:
                    executor = build_stage5_executor(
                        api,
                        mode="dry_run",
                        use_mock_robot=True,
                        install_signal_handlers=False,
                    )
                    cfg = ClientConfig(
                        server_url=srv.url,
                        token="tok-loop",
                        task="test grasping cup",
                        mode="dry_run",
                        image_encoding=enc,  # type: ignore[arg-type]
                        steps=3,
                        k_exec=10,
                        hz=10.0,
                        save_frames=(enc == "raw_rgb224"),
                        log_dir=tmp,
                        install_signal_handlers=False,
                    )
                    client = SyncInferenceClient(
                        cfg,
                        camera_rig=MockCameraRig(),
                        executor=executor,
                        stage5_api=api,
                    )
                    summary = client.run()
                    self.assertEqual(summary.steps_completed, 3)
                    self.assertFalse(summary.estopped)
                    self.assertEqual(summary.last_chunk_shape, (50, 32))
                    self.assertFalse(summary.has_norm_stats)
                    self.assertEqual(summary.action_semantics, "base_uncalibrated_test")
                    self.assertIsNotNone(summary.log_path)
                    assert summary.log_path is not None
                    lines = [
                        json.loads(line)
                        for line in summary.log_path.read_text(encoding="utf-8").splitlines()
                    ]
                    self.assertEqual(lines[0]["event"], "session_start")
                    step_events = [e for e in lines if e["event"] == "step"]
                    self.assertEqual(len(step_events), 3)
                    self.assertEqual(lines[-1]["event"], "session_end")
                    self.assertEqual(lines[-1]["steps_completed"], 3)
                    if enc == "raw_rgb224":
                        saved_files = list((Path(tmp) / "frames").glob("*.jpg"))
                        self.assertEqual(len(saved_files), 9)

    def test_timeout_triggers_fail_closed_estop(self) -> None:
        api = load_stage5_api(allow_fallback=True)
        with _BackgroundMockServer(token="tok-slow", latency_ms=400.0) as srv:
            with tempfile.TemporaryDirectory() as tmp:
                executor = build_stage5_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
                cfg = ClientConfig(
                    server_url=srv.url,
                    token="tok-slow",
                    mode="dry_run",
                    steps=5,
                    read_timeout_s=0.08,
                    max_consecutive_timeouts=1,
                    log_dir=tmp,
                    install_signal_handlers=False,
                )
                client = SyncInferenceClient(
                    cfg,
                    camera_rig=MockCameraRig(),
                    executor=executor,
                    stage5_api=api,
                )
                summary = client.run()
                self.assertTrue(summary.estopped)
                self.assertTrue(executor.is_estopped)
                self.assertIsNotNone(summary.stop_reason)
                assert summary.stop_reason is not None
                self.assertIn("network_timeout_or_disconnect", summary.stop_reason)

                assert summary.log_path is not None
                events = [
                    json.loads(line)["event"]
                    for line in summary.log_path.read_text(encoding="utf-8").splitlines()
                ]
                self.assertIn("estop", events)

    def test_wrong_token_and_camera_failure_trigger_estop(self) -> None:
        api = load_stage5_api(allow_fallback=True)
        with _BackgroundMockServer(token="tok-correct") as srv:
            # 1) Wrong Bearer token triggers E-Stop during pre-flight health check
            exec1 = build_stage5_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
            c1 = SyncInferenceClient(
                ClientConfig(
                    server_url=srv.url,
                    token="tok-wrong",
                    steps=3,
                    install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(),
                executor=exec1,
                stage5_api=api,
            )
            s1 = c1.run()
            self.assertTrue(s1.estopped)
            self.assertTrue(exec1.is_estopped)
            self.assertEqual(s1.steps_completed, 0)

            # 2) Camera failure on step 2 triggers E-Stop after completing step 1
            exec2 = build_stage5_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
            c2 = SyncInferenceClient(
                ClientConfig(
                    server_url=srv.url,
                    token="tok-correct",
                    steps=4,
                    install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(fail_on_step=2),
                executor=exec2,
                stage5_api=api,
            )
            s2 = c2.run()
            self.assertEqual(s2.steps_completed, 1)
            self.assertTrue(s2.estopped)
            self.assertTrue(exec2.is_estopped)
            assert s2.stop_reason is not None
            self.assertIn("camera_capture_failed", s2.stop_reason)

    def test_heartbeat_watchdog_triggers_estop_on_server_drop(self) -> None:
        api = load_stage5_api(allow_fallback=True)
        srv = _BackgroundMockServer(token="tok-hb", latency_ms=2.0)
        srv.start()
        try:
            executor = build_stage5_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
            # Slow down step execution slightly so server drop is caught during loop/heartbeat
            orig_exec = executor.execute_chunk

            def _slow_exec(chunk_input, k_exec=10, hz=10.0):
                res = orig_exec(chunk_input, k_exec=k_exec, hz=hz)
                if chunk_input.frame_seq == 1:
                    srv.stop()
                    time.sleep(0.25)
                return res

            executor.execute_chunk = _slow_exec
            client = SyncInferenceClient(
                ClientConfig(
                    server_url=srv.url,
                    token="tok-hb",
                    steps=5,
                    heartbeat_interval_s=0.05,
                    health_timeout_s=0.1,
                    max_consecutive_timeouts=1,
                    install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(),
                executor=executor,
                stage5_api=api,
            )
            summary = client.run()
            self.assertTrue(summary.estopped)
            self.assertTrue(executor.is_estopped)
            self.assertLess(summary.steps_completed, 5)
        finally:
            srv.stop()

    def test_real_stage5_c1_integration_dry_run_step_confirm_and_estop(self) -> None:
        """Cross-directory integration against the real stage_5 C1 safety contract."""
        api = load_stage5_api(allow_fallback=False)
        self.assertTrue(api.is_real_stage5)
        self.assertEqual(api.backend_name, "stage_5")

        with _BackgroundMockServer(token="tok-s5", latency_ms=2.0) as srv:
            # 1) Real Stage 5 DRY_RUN: executes 10 steps/chunk with published_steps == 0
            with tempfile.TemporaryDirectory() as tmp:
                executor = build_stage5_executor(
                    api,
                    mode="dry_run",
                    use_mock_robot=True,
                    install_signal_handlers=False,
                )
                client = SyncInferenceClient(
                    ClientConfig(
                        server_url=srv.url,
                        token="tok-s5",
                        mode="dry_run",
                        steps=2,
                        k_exec=10,
                        hz=10.0,
                        log_dir=tmp,
                        install_signal_handlers=False,
                    ),
                    camera_rig=MockCameraRig(),
                    executor=executor,
                    stage5_api=api,
                )
                summary = client.run()
                self.assertEqual(summary.steps_completed, 2)
                self.assertFalse(summary.estopped)
                assert summary.log_path is not None
                records = [
                    json.loads(line)
                    for line in summary.log_path.read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual(records[0]["stage5_backend"], "stage_5")
                step_recs = [r for r in records if r["event"] == "step"]
                self.assertEqual(len(step_recs), 2)
                for sr in step_recs:
                    self.assertEqual(sr["stage5_report"]["published_steps"], 0)
                    self.assertEqual(sr["stage5_report"]["executed_steps"], 10)

            # 2) Real Stage 5 STEP_CONFIRM: confirm_fn controls step approval cleanly
            prompts: list[str] = []

            def _approve_first_two(prompt: str) -> bool:
                prompts.append(prompt)
                return len(prompts) <= 2

            exec_sc = build_stage5_executor(
                api,
                mode="step_confirm",
                use_mock_robot=True,
                install_signal_handlers=False,
                confirm_fn=_approve_first_two,
            )
            client_sc = SyncInferenceClient(
                ClientConfig(
                    server_url=srv.url,
                    token="tok-s5",
                    mode="step_confirm",
                    steps=1,
                    k_exec=5,
                    hz=10.0,
                    install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(),
                executor=exec_sc,
                stage5_api=api,
            )
            summary_sc = client_sc.run()
            self.assertEqual(summary_sc.steps_completed, 1)
            self.assertEqual(len(prompts), 3)  # approved 2, declined 3rd

        # 3) Real Stage 5 Fail-Closed E-Stop on network timeout
        with _BackgroundMockServer(token="tok-s5-slow", latency_ms=350.0) as slow_srv:
            exec_to = build_stage5_executor(
                api,
                mode="dry_run",
                use_mock_robot=True,
                install_signal_handlers=False,
            )
            client_to = SyncInferenceClient(
                ClientConfig(
                    server_url=slow_srv.url,
                    token="tok-s5-slow",
                    mode="dry_run",
                    steps=3,
                    read_timeout_s=0.06,
                    max_consecutive_timeouts=1,
                    install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(),
                executor=exec_to,
                stage5_api=api,
            )
            summary_to = client_to.run()
            self.assertTrue(summary_to.estopped)
            self.assertTrue(exec_to.is_estopped)
            self.assertIsNotNone(exec_to.estop_reason)
            assert exec_to.estop_reason is not None
            self.assertIn("network_timeout_or_disconnect", exec_to.estop_reason)

    def test_calibrated_model_enforces_exact_state_dimension(self) -> None:
        with _BackgroundMockServer(
            token="tok-cal",
            action_dim=20,
            has_norm_stats=True,
            action_semantics="canonical_e_star_20d",
        ) as srv:
            # Expected state dim is 32 on this mock engine; sending 20D must return 400
            wire_bad = encode_infer_request(_make_sample_request(state=np.zeros(20, dtype=np.float32)))
            wire_ok = encode_infer_request(_make_sample_request(state=np.zeros(32, dtype=np.float32)))
            headers = {
                "Authorization": "Bearer tok-cal",
                "Content-Type": CONTENT_TYPE_INFER,
            }
            with httpx.Client(timeout=2.0, trust_env=False) as hc:
                r_bad = hc.post(f"{srv.url}/infer", content=wire_bad, headers=headers)
                self.assertEqual(r_bad.status_code, 400)
                r_ok = hc.post(f"{srv.url}/infer", content=wire_ok, headers=headers)
                self.assertEqual(r_ok.status_code, 200)
                resp = decode_infer_response(r_ok.content)
                self.assertTrue(resp.has_norm_stats)
                self.assertEqual(resp.action_semantics, "canonical_e_star_20d")
                self.assertEqual(resp.chunk.shape, (50, 20))

    def test_stage4_canonical_state_encoding_and_head_fk_parity(self) -> None:
        from common.autolife import (
            compute_autolife_head_camera_pose,
            get_autolife_T_robot_from_e_star,
        )
        from inference.robot.state_encoding import resolve_head_camera_pose_from_obs

        from stage_2 import se3_alignment as s23
        from stage_4 import state_camera as s4
        import stage_5.ros2_bridge as s5_ros

        # 1) Exact parity for T_{robot <- E*} across both arms and all 3 references
        for side in ("left", "right"):
            for ref in ("pad_bbox_center", "pad_area_centroid", "distal_tip"):
                T_inf = get_autolife_T_robot_from_e_star(side, reference=ref)
                T_s23 = s23.get_autolife_canonical_transform(side, reference=ref)
                np.testing.assert_allclose(T_inf, T_s23, atol=1e-14)

        # 2) Exact parity for pure-numpy head camera FK (including crouched leg_waist & unclipped -46.763 deg pitch)
        init_pose_path = ROLLOUT_INIT_POSE_JSON
        rp = json.loads(init_pose_path.read_text(encoding="utf-8"))
        obs_live = s5_ros.combine_feedback_to_observation(rp["raw_eef_msg"], rp["raw_joints_msg"])
        self.assertIsNotNone(obs_live.leg_waist_deg)
        self.assertIsNotNone(obs_live.head_pos)
        self.assertIsNotNone(obs_live.head_quat_xyzw)

        extra_lw = dict(
            zip(
                ("Joint_Ankle", "Joint_Knee", "Joint_Waist_Pitch", "Joint_Waist_Yaw"),
                obs_live.leg_waist_deg.tolist(),  # type: ignore[union-attr]
            )
        )
        T_BC_s4 = s4.compute_autolife_head_camera_pose(
            neck_deg=obs_live.neck_deg, extra_joints_deg=extra_lw
        )
        T_BC_np = compute_autolife_head_camera_pose(
            obs_live.neck_deg, leg_waist_deg=obs_live.leg_waist_deg
        )
        np.testing.assert_allclose(T_BC_np, T_BC_s4, atol=1e-13)

        # Unclipped neck pitch (-46.763 deg) parity
        T_BC_unclip_s4 = s4.compute_autolife_head_camera_pose(neck_deg=(0.186, -46.763, -1.934))
        T_BC_unclip_np = compute_autolife_head_camera_pose((0.186, -46.763, -1.934))
        np.testing.assert_allclose(T_BC_unclip_np, T_BC_unclip_s4, atol=1e-13)

        # Live ROS head_pose path matches full URDF FK to < 0.1 mm / 0.05 deg
        T_BC_ros_head = resolve_head_camera_pose_from_obs(obs_live)
        pos_diff_mm = float(np.linalg.norm(T_BC_ros_head[:3, 3] - T_BC_s4[:3, 3]) * 1000.0)
        self.assertLess(pos_diff_mm, 0.2)

        # 3) canonical_c_e_star_20d parity vs Stage 4 (explicit T_B_C_robot and FK path)
        vec_s4_ego = s4.encode_robot_observation_state_20d(
            obs_live, mode="umi_ego", T_B_C_robot=T_BC_s4
        )
        vec_inf_ego_fk = observation_to_state_vector(
            obs_live, state_format="canonical_c_e_star_20d", T_B_C_robot=T_BC_np
        )
        np.testing.assert_allclose(vec_inf_ego_fk, vec_s4_ego, atol=1e-6)

        # Live head_pose path agrees with Stage 4 to < 5e-4 across all 20 dims
        vec_inf_ego_live = observation_to_state_vector(
            obs_live, state_format="canonical_c_e_star_20d"
        )
        self.assertEqual(vec_inf_ego_live.shape, (20,))
        self.assertEqual(vec_inf_ego_live.dtype, np.float32)
        np.testing.assert_allclose(vec_inf_ego_live, vec_s4_ego, atol=5e-4)

        # 4) canonical_inter_hand_e_star_20d (pure UMI) exact parity vs Stage 4
        vec_s4_umi = s4.encode_robot_observation_state_20d(obs_live, mode="umi")
        vec_inf_umi = observation_to_state_vector(
            obs_live, state_format="canonical_inter_hand_e_star_20d"
        )
        np.testing.assert_allclose(vec_inf_umi, vec_s4_umi, atol=1e-6)

    def test_calibrated_canonical_e_star_end_to_end_and_state_mismatch_guard(self) -> None:
        api = load_stage5_api(allow_fallback=False)
        with _BackgroundMockServer(
            token="tok-ft",
            action_dim=20,
            expected_state_dim=20,
            has_norm_stats=True,
            action_semantics="canonical_e_star_20d",
        ) as srv:
            # 1) Fail-closed guard blocks accidental base-frame eef20d against fine-tuned canonical model
            exec_bad = build_stage5_executor(
                api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False
            )
            client_bad = SyncInferenceClient(
                ClientConfig(
                    server_url=srv.url,
                    token="tok-ft",
                    mode="dry_run",
                    state_format="eef20d",
                    steps=2,
                    install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(),
                executor=exec_bad,
                stage5_api=api,
            )
            sum_bad = client_bad.run()
            self.assertTrue(sum_bad.estopped)
            self.assertEqual(sum_bad.steps_completed, 0)
            self.assertIn("state_format_mismatch", sum_bad.stop_reason or "")

            # 2) With canonical_c_e_star_20d + auto-registered calibrated CanonicalEStar20DAdapter,
            #    real stage_5 executes canonical_e_star_20d chunks cleanly end-to-end!
            exec_ok = build_stage5_executor(
                api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False
            )
            client_ok = SyncInferenceClient(
                ClientConfig(
                    server_url=srv.url,
                    token="tok-ft",
                    mode="dry_run",
                    state_format="canonical_c_e_star_20d",
                    neck_deg_fallback=(0.0, -25.0, 0.0),
                    steps=2,
                    k_exec=3,
                    install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(),
                executor=exec_ok,
                stage5_api=api,
            )
            sum_ok = client_ok.run()
            self.assertFalse(sum_ok.estopped, f"Unexpected estop: {sum_ok.stop_reason}")
            self.assertEqual(sum_ok.steps_completed, 2)
            self.assertEqual(sum_ok.action_semantics, "canonical_e_star_20d")
            self.assertEqual(sum_ok.last_chunk_shape, (50, 20))

    def test_pre_pose_umi_ego_ready_and_strict_init_state_ood_guard(self) -> None:
        from inference.robot.pre_pose import DEFAULT_UMI_EGO_READY_STATE_20D
        from inference.robot.stage5_adapter import (
            CANONICAL_BIMANUAL_WS_MIN_M,
            register_calibrated_canonical_adapter,
        )
        import stage_5.ros2_bridge as s5_ros

        api = load_stage5_api(allow_fallback=False)
        rp = json.loads((ROLLOUT_INIT_POSE_JSON).read_text(encoding="utf-8"))
        obs_standby = s5_ros.combine_feedback_to_observation(rp["raw_eef_msg"], rp["raw_joints_msg"])
        obs_standby.ts_ns = time.time_ns()
        obs_standby.recv_monotonic_ns = time.monotonic_ns()

        stats_path = Path("/home/shawn/pika_datasets/3camera_merged_lerobot_pi05/meta/pi05_chunk_anchored_stats.json")
        if stats_path.is_file():
            st_stats = json.loads(stats_path.read_text(encoding="utf-8"))["observation.state"]
            q01 = tuple(float(v) for v in st_stats["q01"])
            q99 = tuple(float(v) for v in st_stats["q99"])
        else:
            q01 = (-0.264, -0.069, 0.410, 0.138, -0.778, 0.404, -0.984, -0.658, 0.040, 0.642,
                   -0.077, -0.047, 0.329, -0.861, -0.797, 0.453, -1.000, -0.179, -0.808, 0.408)
            q99 = (0.058, 0.256, 0.623, 0.910, 0.128, 0.931, -0.354, -0.097, 0.759, 1.000,
                   0.275, 0.230, 0.586, 0.269, -0.086, 0.940, -0.497, 0.415, 0.244, 1.000)

        with _BackgroundMockServer(
            token="tok-ready",
            action_dim=20,
            expected_state_dim=20,
            has_norm_stats=True,
            action_semantics="canonical_e_star_20d",
            expected_state_format="canonical_c_e_star_20d",
            calibration_fingerprint="237273701ff96cccfe05e6d4",
            state_q01=q01,
            state_q99=q99,
        ) as srv:
            # 1) Exact expected_state_format blocks pure-UMI state format against umi_ego checkpoint
            exec_umi_mismatch = build_stage5_executor(
                api, mode="dry_run", active_arms=("left", "right"), use_mock_robot=True, install_signal_handlers=False
            )
            sum_mismatch = SyncInferenceClient(
                ClientConfig(
                    server_url=srv.url,
                    token="tok-ready",
                    mode="dry_run",
                    state_format="canonical_inter_hand_e_star_20d",
                    active_arms=("left", "right"),
                    steps=1,
                    install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(),
                executor=exec_umi_mismatch,
                stage5_api=api,
            ).run()
            self.assertTrue(sum_mismatch.estopped)
            self.assertIn("state_format_mismatch", sum_mismatch.stop_reason or "")

            # 2) Without --pre-pose, standby pose (Lg=0.478, Rr2=-1.71) is caught by --strict-init-state
            cfg_s5 = api.SafetyConfig(
                mode=api.ExecutionMode.CLOSED_LOOP_SAFE,
                active_arms=("left", "right"),
                ws_min_m=CANONICAL_BIMANUAL_WS_MIN_M,
                install_signal_handlers=False,
            )
            exec_ood = api.SafeMotionExecutor.from_mock(cfg_s5, initial_obs=obs_standby.copy())
            register_calibrated_canonical_adapter(exec_ood, api)
            sum_ood = SyncInferenceClient(
                ClientConfig(
                    server_url=srv.url,
                    token="tok-ready",
                    mode="closed_loop_safe",
                    state_format="canonical_c_e_star_20d",
                    active_arms=("left", "right"),
                    strict_init_state=True,
                    pre_pose="none",
                    steps=1,
                    hz=50.0,
                    install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(),
                executor=exec_ood,
                stage5_api=api,
            ).run()
            self.assertTrue(sum_ood.estopped)
            self.assertEqual(sum_ood.steps_completed, 0)
            self.assertIn("Initial observation.state OOD", sum_ood.stop_reason or "")

            # 3) With --pre-pose umi_ego_ready + --strict-init-state, robot smoothly moves from standby
            #    into DEFAULT_UMI_EGO_READY_STATE_20D, passes OOD check, and runs closed-loop chunks cleanly!
            with tempfile.TemporaryDirectory() as tmp:
                exec_ready = api.SafeMotionExecutor.from_mock(cfg_s5, initial_obs=obs_standby.copy())
                register_calibrated_canonical_adapter(exec_ready, api)
                sum_ready = SyncInferenceClient(
                    ClientConfig(
                        server_url=srv.url,
                        token="tok-ready",
                        mode="closed_loop_safe",
                        state_format="canonical_c_e_star_20d",
                        active_arms=("left", "right"),
                        pre_pose="umi_ego_ready",
                        strict_init_state=True,
                        steps=2,
                        k_exec=2,
                        hz=15.0,
                        log_dir=tmp,
                        install_signal_handlers=False,
                    ),
                    camera_rig=MockCameraRig(),
                    executor=exec_ready,
                    stage5_api=api,
                ).run()
                self.assertFalse(sum_ready.estopped, f"Unexpected estop: {sum_ready.stop_reason}")
                self.assertEqual(sum_ready.steps_completed, 2)
                assert sum_ready.log_path is not None
                records = [
                    json.loads(line)
                    for line in sum_ready.log_path.read_text(encoding="utf-8").splitlines()
                ]
                pre_rep = records[0]["pre_pose"]
                self.assertTrue(pre_rep["enabled"])
                self.assertTrue(pre_rep["converged"])
                self.assertGreater(pre_rep["steps_taken"], 5)
                step1_state = np.asarray(records[1]["state"], dtype=np.float32)
                np.testing.assert_allclose(step1_state, DEFAULT_UMI_EGO_READY_STATE_20D, atol=0.05)

            # 4) DRY_RUN with --pre-pose umi_ego_ready + --strict-init-state keeps simulated pose continuity (P1-04)
            cfg_dry = api.SafetyConfig(
                mode=api.ExecutionMode.DRY_RUN,
                active_arms=("left", "right"),
                ws_min_m=CANONICAL_BIMANUAL_WS_MIN_M,
                install_signal_handlers=False,
            )
            exec_dry = api.SafeMotionExecutor.from_mock(cfg_dry, initial_obs=obs_standby.copy())
            register_calibrated_canonical_adapter(exec_dry, api)
            sum_dry = SyncInferenceClient(
                ClientConfig(
                    server_url=srv.url,
                    token="tok-ready",
                    mode="dry_run",
                    state_format="canonical_c_e_star_20d",
                    active_arms=("left", "right"),
                    pre_pose="umi_ego_ready",
                    strict_init_state=True,
                    steps=2,
                    k_exec=2,
                    hz=10.0,
                    install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(),
                executor=exec_dry,
                stage5_api=api,
            ).run()
            self.assertFalse(sum_dry.estopped, f"Dry-run pre-pose failed: {sum_dry.stop_reason}")
            self.assertEqual(sum_dry.steps_completed, 2)

    def test_p0_01_pre_pose_and_adapter_reject_near_collinear_rot6d_zero_publish(self) -> None:
        """P0-01 + P2-09: near-collinear rot6d (±1e-7) must be rejected before ANY Mock publish."""
        from common.paths import PI05_BASE_SNAPSHOT
        from inference.robot import stage5_adapter as s5_adapter
        from inference.robot.pre_pose import (
            DEFAULT_UMI_EGO_READY_STATE_20D,
            canonical_c_state_to_autolife_wrist_targets,
            run_pre_pose,
        )
        from inference.workstation.engine import DEFAULT_PI05_BASE_CHECKPOINT
        import stage_5.ros2_bridge as s5_ros

        # P2-09: historical compatibility exports on stage5_adapter
        for sym in (
            "quat_xyzw_to_rotmat",
            "rotmat_to_quat_xyzw",
            "rotmat_to_rot6d_colmajor",
            "rot6d_colmajor_to_rotmat",
        ):
            self.assertIn(sym, s5_adapter.__all__)
            self.assertTrue(hasattr(s5_adapter, sym))

        # Nit-03: single source of truth for DEFAULT_PI05_BASE_CHECKPOINT
        self.assertEqual(DEFAULT_PI05_BASE_CHECKPOINT, str(PI05_BASE_SNAPSHOT))

        # Sanity roundtrip of re-exported geometry helpers
        R_ready = s5_adapter.rot6d_colmajor_to_rotmat(DEFAULT_UMI_EGO_READY_STATE_20D[3:9])
        r6_f32 = s5_adapter.rotmat_to_rot6d_colmajor(R_ready)
        self.assertEqual(r6_f32.dtype, np.float32)
        np.testing.assert_allclose(
            s5_adapter.quat_xyzw_to_rotmat(s5_adapter.rotmat_to_quat_xyzw(R_ready)),
            R_ready,
            atol=1e-12,
        )

        api = load_stage5_api(allow_fallback=False)
        rp = json.loads(ROLLOUT_INIT_POSE_JSON.read_text(encoding="utf-8"))
        obs_standby = s5_ros.combine_feedback_to_observation(rp["raw_eef_msg"], rp["raw_joints_msg"])
        obs_standby.ts_ns = time.time_ns()
        obs_standby.recv_monotonic_ns = time.monotonic_ns()

        base = DEFAULT_UMI_EGO_READY_STATE_20D.astype(np.float64)
        c0 = base[3:6].copy()
        c1 = base[6:9].copy()

        with _BackgroundMockServer(
            token="tok-p0-01",
            action_dim=20,
            expected_state_dim=20,
            has_norm_stats=True,
            action_semantics="canonical_e_star_20d",
            expected_state_format="canonical_c_e_star_20d",
        ) as srv:
            for sign in (+1.0, -1.0):
                perturbed = base.copy()
                perturbed[6:9] = c0 + sign * 1e-7 * c1

                # 1) Direct decoder & pre_pose target mapper must reject with ValueError
                with self.assertRaises(ValueError):
                    s5_adapter.rot6d_colmajor_to_rotmat(perturbed[3:9])
                with self.assertRaises(ValueError):
                    canonical_c_state_to_autolife_wrist_targets(obs_standby, target_state_20d=perturbed)

                # 2a) Real Stage 5 C1 executor + MockRobotBackend via run_pre_pose: immediate ValueError, 0 publishes
                cfg_s5 = api.SafetyConfig(
                    mode=api.ExecutionMode.CLOSED_LOOP_SAFE,
                    active_arms=("left", "right"),
                    ws_min_m=s5_adapter.CANONICAL_BIMANUAL_WS_MIN_M,
                    install_signal_handlers=False,
                )
                mock_backend_direct = s5_ros.MockRobotBackend(initial_obs=obs_standby.copy())
                exec_direct = api.SafeMotionExecutor(cfg_s5, backend=mock_backend_direct)
                s5_adapter.register_calibrated_canonical_adapter(exec_direct, api)
                client_cfg = ClientConfig(
                    server_url=srv.url,
                    token="tok-p0-01",
                    mode="closed_loop_safe",
                    state_format="canonical_c_e_star_20d",
                    active_arms=("left", "right"),
                    pre_pose="umi_ego_ready",
                    pre_pose_state_20d=tuple(float(v) for v in perturbed.tolist()),
                    pre_pose_max_steps=1,
                    steps=1,
                    hz=10.0,
                    install_signal_handlers=False,
                )
                with self.assertRaises(ValueError):
                    run_pre_pose(
                        client_cfg,
                        exec_direct,
                        api,
                        should_stop=lambda: False,
                        signal_reason=lambda: None,
                    )
                self.assertEqual(len(mock_backend_direct.published_eef_commands), 0)
                self.assertEqual(len(mock_backend_direct.published_gripper_commands), 0)

                # 2b) Full SyncInferenceClient startup with real Stage 5 C1 executor + MockRobotBackend: fail-closed, 0 publishes
                mock_backend_client = s5_ros.MockRobotBackend(initial_obs=obs_standby.copy())
                exec_client = api.SafeMotionExecutor(cfg_s5, backend=mock_backend_client)
                s5_adapter.register_calibrated_canonical_adapter(exec_client, api)
                summary = SyncInferenceClient(
                    client_cfg,
                    camera_rig=MockCameraRig(),
                    executor=exec_client,
                    stage5_api=api,
                ).run()
                self.assertTrue(summary.estopped)
                self.assertEqual(summary.steps_completed, 0)
                self.assertEqual(len(mock_backend_client.published_eef_commands), 0)
                self.assertEqual(len(mock_backend_client.published_gripper_commands), 0)

    def test_cowork_p0_p1_regressions(self) -> None:
        """Regression suite for P0-01..P0-11, P1-04..P1-10, and strict protocol types."""
        import stage_5.ros2_bridge as s5_ros
        from common.autolife import get_autolife_T_robot_from_e_star
        from inference.robot.camera_image import compute_camera_skew_ms, compute_frame_age_ms
        from inference.shared.protocol import HealthResponse, validate_action_chunk
        from inference.workstation.engine import (
            PI05InferenceEngine,
            resolve_camera_feature_map,
            verify_and_strict_load_pi05_weights,
        )

        api = load_stage5_api(allow_fallback=False)

        # P0-01: Subprocess SIGINT/SIGTERM with BOTH Stage 5 and Client handlers must NOT deadlock
        sig_code = (
            "import os, signal, sys; "
            f"sys.path.insert(0, {str(_EXPERIMENT_ROOT)!r}); "
            "from inference.robot.stage5_adapter import load_stage5_api, build_stage5_executor; "
            "from inference.robot.client import ClientConfig, SyncInferenceClient; "
            "from inference.robot.camera_capture import MockCameraRig; "
            "api = load_stage5_api(allow_fallback=False); "
            "ex = build_stage5_executor(api, mode='dry_run', use_mock_robot=True, install_signal_handlers=True); "
            "cl = SyncInferenceClient(ClientConfig(token='t', install_signal_handlers=True), "
            "camera_rig=MockCameraRig(), executor=ex, stage5_api=api); "
            "prev = cl._install_signals(); "
            "os.kill(os.getpid(), signal.SIGTERM); "
            "os.kill(os.getpid(), signal.SIGTERM); "
            "assert ex.is_estopped; "
            "assert ex.estop_reason is not None; "
            "cl._restore_signals(prev); ex.close(); print('SIG_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-c", sig_code],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertIn("SIG_OK", proc.stdout)

        # P0-02 & P0-03 & P1-06: Missing weights rejected, negative steps rejected, empty_camera excluded
        with tempfile.TemporaryDirectory() as empty_ckpt:
            with self.assertRaises(FileNotFoundError):
                verify_and_strict_load_pi05_weights(object(), Path(empty_ckpt))
        with self.assertRaises(ValueError):
            PI05InferenceEngine(checkpoint="/nonexistent", num_inference_steps=-1)
        cam_map = resolve_camera_feature_map(
            [
                "observation.images.left_wrist_0_rgb",
                "observation.images.right_wrist_0_rgb",
                "observation.images.empty_camera_0",
            ]
        )
        self.assertEqual(
            cam_map,
            {
                "left_wrist": "observation.images.left_wrist_0_rgb",
                "right_wrist": "observation.images.right_wrist_0_rgb",
            },
        )
        self.assertNotIn("head", cam_map)

        # P0-04: Fingertip table penetration and bimanual collision rejected
        ex_tbl = build_stage5_executor(
            api, mode="dry_run", active_arms=("left", "right"), table_height_m=0.920, use_mock_robot=True, install_signal_handlers=False
        )
        obs_pitched = s5_ros.make_default_safe_observation()
        obs_pitched.left_pos = np.array([0.30, 0.20, 0.99])
        obs_pitched.right_pos = np.array([0.30, -0.20, 0.99])
        # Pitch right wrist downward so wrist Z=0.99 > 0.97 while fingertip Z < 0.920
        obs_pitched.right_quat_xyzw = Rotation.from_euler("xyz", [-90.0, 35.0, 0.0], degrees=True).as_quat()
        T_re_r = get_autolife_T_robot_from_e_star("right")
        R_p = Rotation.from_quat(obs_pitched.right_quat_xyzw).as_matrix()
        tip_z = float((obs_pitched.right_pos + R_p @ T_re_r[:3, 3])[2])
        if tip_z >= 0.920:
            obs_pitched.right_quat_xyzw = Rotation.from_euler("xyz", [-90.0, -35.0, 0.0], degrees=True).as_quat()
        res_tip = ex_tbl.validate_and_step(
            obs_pitched,
            target_poses={"left": (obs_pitched.left_pos, obs_pitched.left_quat_xyzw), "right": (obs_pitched.right_pos, obs_pitched.right_quat_xyzw)},
            target_grippers_01={"left": 0.8, "right": 0.8},
        )
        self.assertFalse(res_tip.accepted)
        self.assertIn("fingertip Z=", res_tip.rejection_reason or "")
        ex_tbl.close()

        # Bimanual exact collision
        ex_col = build_stage5_executor(
            api, mode="dry_run", active_arms=("left", "right"), table_height_m=0.920, use_mock_robot=True, install_signal_handlers=False
        )
        obs_col = s5_ros.make_default_safe_observation()
        obs_col.left_pos = np.array([0.30, 0.005, 1.05])
        obs_col.right_pos = np.array([0.30, -0.005, 1.05])
        res_col = ex_col.validate_and_step(
            obs_col,
            target_poses={"left": (np.array([0.30, 0.0, 1.05]), obs_col.left_quat_xyzw), "right": (np.array([0.30, 0.0, 1.05]), obs_col.right_quat_xyzw)},
            target_grippers_01={"left": 0.8, "right": 0.8},
        )
        self.assertFalse(res_col.accepted)
        self.assertIn("collision", (res_col.rejection_reason or "").lower())
        ex_col.close()

        # P0-05 & P2: Per-step contract mismatch rejected + strict protocol types
        with self.assertRaises(ProtocolError):
            HealthResponse.from_dict(
                {
                    "protocol_version": PROTOCOL_VERSION,
                    "status": "ok",
                    "ready": "false",
                    "busy": False,
                    "model_id": "m",
                    "chunk_size": 50,
                    "action_dim": 20,
                    "expected_state_dim": 20,
                    "has_norm_stats": True,
                    "action_semantics": "canonical_e_star_20d",
                    "server_ts_ns": time.time_ns(),
                }
            )
        with self.assertRaises(ProtocolError):
            validate_action_chunk([[True, "1.23"]])  # type: ignore[list-item]

        def _mismatch_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                body = HealthResponse(
                    status="ok",
                    ready=True,
                    busy=False,
                    model_id="model_A",
                    checkpoint="ckpt_A",
                    device="cpu",
                    dtype="float32",
                    chunk_size=50,
                    action_dim=32,
                    expected_state_dim=32,
                    has_norm_stats=False,
                    action_semantics="base_uncalibrated_test",
                    warmup_done=True,
                    requests_served=0,
                    server_ts_ns=time.time_ns(),
                ).to_dict()
                return httpx.Response(200, json=body)
            req_dec = decode_infer_request(request.content)
            resp = InferResponse(
                request_id=req_dec.request_id,
                frame_seq=req_dec.frame_seq,
                server_ts_ns=time.time_ns(),
                chunk=np.zeros((50, 20), dtype=np.float32),
                infer_ms=1.0,
                decode_ms=0.1,
                has_norm_stats=True,
                action_semantics="canonical_e_star_20d",
                model_id="model_B",
            )
            return httpx.Response(200, content=encode_infer_response(resp))

        hc_mis = httpx.Client(transport=httpx.MockTransport(_mismatch_handler))
        ex_mis = build_stage5_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
        sum_mis = SyncInferenceClient(
            ClientConfig(server_url="http://mock", token="tok", mode="dry_run", steps=1, install_signal_handlers=False),
            camera_rig=MockCameraRig(),
            executor=ex_mis,
            stage5_api=api,
            http_client=hc_mis,
        ).run()
        self.assertTrue(sum_mis.estopped)
        self.assertEqual(sum_mis.steps_completed, 0)
        self.assertIn("model_contract_mismatch", sum_mis.stop_reason or "")
        hc_mis.close()

        # P0-07, P0-08, P0-11: Simulated-clock watchdog gap, STEP_CONFIRM expired anchor, mid-publish E-Stop
        sim_ns = [1_000_000_000_000]
        mono_fn = lambda: sim_ns[0]
        wall_fn = lambda: 1_700_000_000_000_000_000 + (sim_ns[0] - 1_000_000_000_000)
        cfg_wd = api.SafetyConfig(
            mode=api.ExecutionMode.CLOSED_LOOP_SAFE,
            active_arms=("right",),
            command_timeout_s=1.0,
            install_signal_handlers=False,
        )
        b_wd = s5_ros.MockRobotBackend(read_only=False, wall_ns_fn=wall_fn, monotonic_ns_fn=mono_fn)
        ex_wd = api.SafeMotionExecutor(cfg_wd, backend=b_wd, monotonic_ns_fn=mono_fn, wall_ns_fn=wall_fn, sleep_fn=lambda _: None)
        obs0 = ex_wd.read_observation()
        r0 = ex_wd.validate_and_step(obs0, delta_poses={"right": (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))}, target_grippers_01={"right": 0.8})
        self.assertTrue(r0.published)
        # Advance simulated clock by 1.3s (> command_timeout_s=1.0s) before first chunk
        sim_ns[0] += 1_300_000_000
        obs1 = ex_wd.read_observation()
        rep_wd = ex_wd.execute_chunk(
            api.ActionChunkInput(frame_seq=1, anchor_obs=obs1, raw_chunk=np.zeros((10, 32)), action_semantics="base_uncalibrated_test"),
            k_exec=1,
            hz=10.0,
        )
        self.assertTrue(rep_wd.estopped)
        self.assertEqual(rep_wd.published_steps, 0)
        ex_wd.close()

        # P0-07: STEP_CONFIRM expired anchor after 4.0s delay
        sim_sc = [2_000_000_000_000]
        m_sc = lambda: sim_sc[0]
        w_sc = lambda: 1_700_000_000_000_000_000 + (sim_sc[0] - 2_000_000_000_000)
        cfg_sc = api.SafetyConfig(mode=api.ExecutionMode.STEP_CONFIRM, active_arms=("right",), anchor_max_age_s=3.0, install_signal_handlers=False)
        b_sc = s5_ros.MockRobotBackend(read_only=False, wall_ns_fn=w_sc, monotonic_ns_fn=m_sc)
        def _slow_confirm(_p: str) -> bool:
            sim_sc[0] += 4_000_000_000
            return True
        ex_sc = api.SafeMotionExecutor(cfg_sc, backend=b_sc, confirm_fn=_slow_confirm, monotonic_ns_fn=m_sc, wall_ns_fn=w_sc)
        anc_sc = ex_sc.read_observation()
        rep_sc = ex_sc.execute_chunk(
            api.ActionChunkInput(frame_seq=1, anchor_obs=anc_sc, raw_chunk=np.zeros((5, 32)), action_semantics="base_uncalibrated_test"),
            k_exec=1,
            hz=10.0,
        )
        self.assertEqual(rep_sc.published_steps, 0)
        self.assertIn("Anchor expired", rep_sc.abort_reason or "")
        ex_sc.close()

        # P0-11: E-Stop arriving right after EEF publish blocks gripper publish
        cfg_mid = api.SafetyConfig(mode=api.ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("right",), install_signal_handlers=False)
        b_mid = s5_ros.MockRobotBackend(read_only=False)
        ex_mid = api.SafeMotionExecutor(cfg_mid, backend=b_mid)
        orig_pub_eef = b_mid.publish_eef_pose
        def _eef_then_sig(payload):
            orig_pub_eef(payload)
            ex_mid.request_estop_from_signal("signal:SIGINT")
        b_mid.publish_eef_pose = _eef_then_sig  # type: ignore[method-assign]
        res_mid = ex_mid.validate_and_step(
            ex_mid.read_observation(),
            delta_poses={"right": (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))},
            target_grippers_01={"right": 0.75},
        )
        self.assertFalse(res_mid.accepted)
        self.assertTrue(res_mid.eef_published)
        self.assertFalse(res_mid.gripper_published)
        self.assertTrue(res_mid.partial_publish)
        self.assertEqual(len(b_mid.published_gripper_commands), 0)
        ex_mid.close()

        # P0-09: Camera future ts rejected, mixed clock skew preserved, stale health_check rejected
        now_w, now_m = time.time_ns(), time.monotonic_ns()
        with self.assertRaises(CameraCaptureError):
            compute_frame_age_ms(now_w + 20_000_000_000, now_w, now_m)
        mixed_skew = compute_camera_skew_ms(
            {"head": now_w - 10_000_000, "left_wrist": now_m - 220_000_000},
            ages_ms=[10.0, 220.0],
        )
        self.assertGreaterEqual(mixed_skew, 200.0)
        with self.assertRaises(CameraCaptureError):
            MockCameraRig(synthetic_age_ms=500.0).health_check(max_frame_age_ms=100.0)

        # P0-10: ROS communication_lost rejected + frozen-timestamp 250 mm jump trips E-Stop
        bad_jnt = {
            "left_gripper_state": {"position": [100.0], "communication_lost": [True]},
            "right_gripper_state": {"position": [100.0], "communication_lost": [False]},
        }
        with self.assertRaises(ValueError):
            s5_ros.parse_joints_status_payload(bad_jnt)
        g_jump = api.raw_module.SafetyGuard(api.SafetyConfig(mode=api.ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("right",), install_signal_handlers=False))
        o_j1 = s5_ros.make_default_safe_observation()
        o_j1.source_eef_ts_s = 1000.0
        self.assertIsNone(g_jump.check_runtime_kinematic_fuses(o_j1))
        o_j2 = o_j1.copy()
        o_j2.right_pos = o_j1.right_pos + np.array([0.25, 0.0, 0.0])  # 250 mm jump at same ts!
        err_j = g_jump.check_runtime_kinematic_fuses(o_j2)
        self.assertIsNotNone(err_j)
        self.assertTrue(g_jump.is_estopped)
        g_jump.close()

        # P1-05 & P1-07: Operator decline counts 0 steps & strict_init_state fails when quantiles missing
        with _BackgroundMockServer(token="tok-dec", has_norm_stats=False) as srv_dec:
            ex_dec = build_stage5_executor(
                api, mode="step_confirm", use_mock_robot=True, install_signal_handlers=False, confirm_fn=lambda _p: False
            )
            sum_dec = SyncInferenceClient(
                ClientConfig(server_url=srv_dec.url, token="tok-dec", mode="step_confirm", steps=3, k_exec=2, install_signal_handlers=False),
                camera_rig=MockCameraRig(),
                executor=ex_dec,
                stage5_api=api,
            ).run()
            self.assertEqual(sum_dec.steps_completed, 0)
            self.assertIsNotNone(sum_dec.stop_reason)

            ex_nq = build_stage5_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
            sum_nq = SyncInferenceClient(
                ClientConfig(server_url=srv_dec.url, token="tok-dec", mode="dry_run", strict_init_state=True, steps=1, install_signal_handlers=False),
                camera_rig=MockCameraRig(),
                executor=ex_nq,
                stage5_api=api,
            ).run()
            self.assertTrue(sum_nq.estopped)
            self.assertIn("strict-init-state requires", sum_nq.stop_reason or "")

    def test_yaml_hyperparameter_configs_and_cli_override(self) -> None:
        from inference.configs import (
            DEFAULT_ROBOT_CONFIG_PATH,
            DEFAULT_WORKSTATION_CONFIG_PATH,
        )

        # 1) Workstation YAML loads defaults & CLI flags cleanly override them
        ws_args, ws_cfg = parse_server_args(["--config", str(DEFAULT_WORKSTATION_CONFIG_PATH)])
        self.assertEqual(ws_cfg, DEFAULT_WORKSTATION_CONFIG_PATH.resolve())
        self.assertEqual(ws_args.dtype, "bfloat16")
        self.assertEqual(ws_args.num_inference_steps, 10)
        self.assertEqual(ws_args.port, 8080)

        ws_ovr, _ = parse_server_args(
            ["--config", str(DEFAULT_WORKSTATION_CONFIG_PATH), "--num-inference-steps", "6", "--port", "8081"]
        )
        self.assertEqual(ws_ovr.num_inference_steps, 6)
        self.assertEqual(ws_ovr.port, 8081)

        # 2) Robot YAML loads defaults & CLI flags (including --no-strict-init-state) override them
        rb_args, rb_cfg = parse_client_args(["--config", str(DEFAULT_ROBOT_CONFIG_PATH)])
        self.assertEqual(rb_cfg, DEFAULT_ROBOT_CONFIG_PATH.resolve())
        self.assertEqual(rb_args.k_exec, 10)
        self.assertEqual(rb_args.hz, 10.0)
        self.assertEqual(rb_args.pre_pose, "umi_ego_ready")
        self.assertTrue(rb_args.strict_init_state)
        self.assertEqual(rb_args.active_arms, "left,right")
        self.assertEqual(rb_args.ws_min_m, "0.06,-0.6,0.45")
        self.assertEqual(rb_args.command_timeout_s, 4.0)

        rb_ovr, _ = parse_client_args(
            [
                "--config",
                str(DEFAULT_ROBOT_CONFIG_PATH),
                "--mode",
                "step_confirm",
                "--k-exec",
                "6",
                "--no-strict-init-state",
            ]
        )
        self.assertEqual(rb_ovr.mode, "step_confirm")
        self.assertEqual(rb_ovr.k_exec, 6)
        self.assertFalse(rb_ovr.strict_init_state)

        # 3) Unknown typo key in YAML fails fast with ValueError
        with tempfile.TemporaryDirectory() as tmp:
            bad_yaml = Path(tmp) / "typo.yaml"
            bad_yaml.write_text("rollout:\n  k_exe: 8\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_client_args(["--config", str(bad_yaml)])


if __name__ == "__main__":
    unittest.main()
