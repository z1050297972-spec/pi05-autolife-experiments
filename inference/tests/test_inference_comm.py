"""Unit and integration tests for Workstation <-> AutoLife 310 pi0.5 inference (Contract C2).

Run with:
    cd /home/shawn/Desktop/pi0.5微调实验记录
    /home/shawn/miniconda3/envs/lerobot/bin/python -m pytest -W ignore inference/tests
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

from inference.robot.camera_image import CameraCaptureError, bgr_to_rgb224
from inference.robot.client import ClientConfig, SyncInferenceClient, parse_client_args
from inference.robot.mock_camera import MockCameraRig
from inference.robot.safety_adapter import build_safety_executor, load_safety_api
from inference.robot.shm_camera import _LEGACY_META_FMT, _LegacyShmReader
from inference.robot.state_encoder import observation_to_state_vector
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
from inference.workstation.http_app import InferenceServerApp
from inference.workstation.mock_engine import MockPI05Engine
from inference.workstation.server import parse_server_args
from se3_math.quaternion import quat_xyzw_to_rotmat
from se3_math.rot6d import rotmat_to_rot6d_col_major

PI05_BASE_SNAPSHOT = Path(
    "/home/shawn/.cache/huggingface/hub/models--lerobot--pi05_base/"
    "snapshots/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
)
ROLLOUT_INIT_POSE_JSON = _EXPERIMENT_ROOT / "assets" / "autolife_310" / "rollout_init_pose.json"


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
        self.server_app = InferenceServerApp(self.engine, token=token, max_wait_ms=max_wait_ms)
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
    head = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS), dtype=np.uint8)
    head[:, :, 0], head[:, :, 1], head[:, :, 2] = 240, 20, 10
    left = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS), dtype=np.uint8)
    left[:, :, 0], left[:, :, 1], left[:, :, 2] = 15, 220, 25
    right = np.zeros((IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS), dtype=np.uint8)
    right[:, :, 0], right[:, :, 1], right[:, :, 2] = 10, 30, 245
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
        # 1) Runtime check: importing onboard modules must never pull in torch, lerobot, aiohttp, rclpy, common, stage_1..5, or verification.
        code = (
            "import sys; "
            f"sys.path.insert(0, {str(_EXPERIMENT_ROOT)!r}); "
            "import inference, inference.shared.frame_header, inference.shared.request_codec, "
            "inference.shared.response_codec, inference.shared.protocol, inference.configs.loader, "
            "inference.robot.camera_image, inference.robot.shm_camera, inference.robot.mock_camera, "
            "inference.robot.client_config, inference.robot.ood_gates, inference.robot.heartbeat, "
            "inference.robot.http_transport, inference.robot.telemetry_logger, inference.robot.pre_pose, "
            "inference.robot.rollout_loop, inference.robot.safety_fallback, inference.robot.safety_adapter, "
            "inference.robot.state_encoder, inference.robot.client; "
            "banned = [m for m in ('torch', 'lerobot', 'aiohttp', 'rclpy', 'common', 'stage_1', 'stage_2', 'stage_3', 'stage_4', 'stage_5', 'verification') if m in sys.modules]; "
            "assert not banned, f'Banned workstation/ML/ROS/legacy modules imported on robot side: {banned}'"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

        # 2) Static AST check: no module under inference/ may import pickle; onboard modules
        #    must never import torch, lerobot, aiohttp, rclpy, common, stage_1..5, or verification.
        robot_side_banned = {
            "torch", "lerobot", "aiohttp", "rclpy", "common",
            "stage_1", "stage_2", "stage_3", "stage_4", "stage_5", "verification",
        }
        for py_file in sorted(_INFERENCE_DIR.rglob("*.py")):
            rel_parts = py_file.relative_to(_INFERENCE_DIR).parts
            is_robot_side = rel_parts[0] not in ("workstation", "tests", "rollouts")
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, ("pickle", "_pickle", "cPickle"), f"Forbidden pickle import in {py_file.name}")
                        if is_robot_side:
                            self.assertNotIn(top, robot_side_banned, f"Forbidden robot-side import {top!r} in {py_file}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, ("pickle", "_pickle", "cPickle"), f"Forbidden pickle from-import in {py_file.name}")
                    if is_robot_side:
                        self.assertNotIn(top, robot_side_banned, f"Forbidden robot-side from-import {top!r} in {py_file}")


class TestProtocolC2(unittest.TestCase):
    def test_raw_rgb224_lossless_roundtrip(self) -> None:
        req = _make_sample_request(encoding="raw_rgb224", frame_seq=7)
        wire = encode_infer_request(req)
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
        self.assertLess(len(wire), 60 * 1024)

        decoded = decode_infer_request(wire)
        self.assertEqual(decoded.image_encoding, "jpeg_q90")
        self.assertGreater(float(decoded.images["head"][:, :, 0].mean()), 220.0)
        self.assertLess(float(decoded.images["head"][:, :, 2].mean()), 30.0)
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
                {"name": cam, "encoding": "jpeg_q90", "shape": [224, 224, 3], "byte_length": len(bad_jpeg), "ts_ns": time.time_ns()}
                for cam in CAMERA_NAMES
            ],
        }
        hdr = json.dumps(header_obj).encode("utf-8")
        wire = ENVELOPE_MAGIC + struct.pack(">I", len(hdr)) + hdr + bad_jpeg * 3
        with self.assertRaises(ProtocolError):
            decode_infer_request(wire)

        good = encode_infer_request(_make_sample_request())
        with self.assertRaises(ProtocolError):
            decode_infer_request(good[:-10])
        with self.assertRaises(ProtocolError):
            decode_infer_request(good + b"\x00")

        bad_req = _make_sample_request()
        bad_req.images["head"] = np.zeros((128, 128, 3), dtype=np.uint8)
        with self.assertRaises(ProtocolError):
            encode_infer_request(bad_req)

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
        decoded = decode_infer_response(encoded, expected_request_id="req-42", expected_frame_seq=42)
        self.assertEqual(decoded.chunk.shape, (50, 32))
        with self.assertRaises(ProtocolError):
            decode_infer_response(encoded, expected_request_id="req-99")
        with self.assertRaises(ProtocolError):
            decode_infer_response(encoded, expected_frame_seq=43)


class TestCameraCaptureAndStateEncoding(unittest.TestCase):
    def test_bgr_to_rgb224_resizes_and_swaps_channels(self) -> None:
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
            h, w, c = 60, 80, 3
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
            self.assertEqual(int(rgb224[0, 0, 0]), 0)
            self.assertEqual(int(rgb224[112, 112, 0]), 200)

    def test_mock_camera_dir_and_staleness_checks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, bgr_color in (("head", (0, 0, 255)), ("left_wrist", (0, 255, 0)), ("right_wrist", (255, 0, 0))):
                cv2.imwrite(str(root / f"{name}.png"), np.full((120, 160, 3), bgr_color, dtype=np.uint8))

            rig = MockCameraRig(image_dir=root)
            bundle = rig.capture(max_frame_age_ms=250.0, max_skew_ms=100.0)
            self.assertEqual(bundle.images["head"].shape, (224, 224, 3))
            self.assertEqual(int(bundle.images["head"][10, 10, 0]), 0)
            self.assertEqual(int(bundle.images["head"][112, 112, 0]), 255)

        with self.assertRaises(CameraCaptureError):
            MockCameraRig(synthetic_age_ms=500.0).capture(max_frame_age_ms=100.0)
        with self.assertRaises(CameraCaptureError):
            MockCameraRig(synthetic_skew_ms=200.0).capture(max_skew_ms=50.0)

    def test_observation_to_state_20d_matches_scipy_colmajor_rot6d(self) -> None:
        api = load_safety_api(allow_fallback=True)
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
                self.assertEqual(hc.get(f"{srv.url}/health").status_code, 401)
                self.assertEqual(hc.get(f"{srv.url}/health", headers={"Authorization": "Bearer wrong"}).status_code, 401)
                r = hc.get(f"{srv.url}/health", headers={"Authorization": "Bearer tok-abc"})
                self.assertEqual(r.status_code, 200)
                body = r.json()
                self.assertTrue(body["ready"])
                self.assertEqual(body["protocol_version"], PROTOCOL_VERSION)
                self.assertFalse(body["has_norm_stats"])
                self.assertEqual(body["action_semantics"], "base_uncalibrated_test")

                r_bad = hc.post(
                    f"{srv.url}/infer",
                    content=b"not-a-valid-envelope",
                    headers={"Authorization": "Bearer tok-abc", "Content-Type": CONTENT_TYPE_INFER},
                )
                self.assertEqual(r_bad.status_code, 400)

    def test_backpressure_returns_429_when_gpu_busy(self) -> None:
        with _BackgroundMockServer(token="tok-busy", latency_ms=180.0, max_wait_ms=0.0) as srv:
            wire = encode_infer_request(_make_sample_request(frame_seq=1))
            headers = {"Authorization": "Bearer tok-busy", "Content-Type": CONTENT_TYPE_INFER}

            def _call() -> int:
                with httpx.Client(timeout=3.0, trust_env=False) as hc:
                    return hc.post(f"{srv.url}/infer", content=wire, headers=headers).status_code

            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(_call)
                time.sleep(0.04)
                f2 = pool.submit(_call)
                with httpx.Client(timeout=1.0, trust_env=False) as hc:
                    hr = hc.get(f"{srv.url}/health", headers={"Authorization": "Bearer tok-busy"})
                    self.assertEqual(hr.status_code, 200)
                self.assertEqual(sorted([f1.result(), f2.result()]), [200, 429])

    def test_client_server_closed_loop_raw_and_jpeg_with_logging(self) -> None:
        api = load_safety_api(allow_fallback=True)
        with _BackgroundMockServer(token="tok-loop", latency_ms=3.0) as srv:
            for enc in ("raw_rgb224", "jpeg_q90"):
                with tempfile.TemporaryDirectory() as tmp:
                    executor = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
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
                    summary = SyncInferenceClient(cfg, camera_rig=MockCameraRig(), executor=executor, safety_api=api).run()
                    self.assertEqual(summary.steps_completed, 3)
                    self.assertFalse(summary.estopped)
                    self.assertEqual(summary.last_chunk_shape, (50, 32))
                    self.assertFalse(summary.has_norm_stats)
                    self.assertEqual(summary.action_semantics, "base_uncalibrated_test")
                    assert summary.log_path is not None
                    lines = [json.loads(line) for line in summary.log_path.read_text(encoding="utf-8").splitlines()]
                    self.assertEqual(lines[0]["event"], "session_start")
                    self.assertEqual(len([e for e in lines if e["event"] == "step"]), 3)
                    self.assertEqual(lines[-1]["event"], "session_end")
                    self.assertEqual(lines[-1]["steps_completed"], 3)
                    if enc == "raw_rgb224":
                        self.assertEqual(len(list((Path(tmp) / "frames").glob("*.jpg"))), 9)

    def test_timeout_triggers_fail_closed_estop(self) -> None:
        api = load_safety_api(allow_fallback=True)
        with _BackgroundMockServer(token="tok-slow", latency_ms=400.0) as srv:
            with tempfile.TemporaryDirectory() as tmp:
                executor = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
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
                summary = SyncInferenceClient(cfg, camera_rig=MockCameraRig(), executor=executor, safety_api=api).run()
                self.assertTrue(summary.estopped)
                self.assertTrue(executor.is_estopped)
                assert summary.stop_reason is not None
                self.assertIn("network_timeout_or_disconnect", summary.stop_reason)
                assert summary.log_path is not None
                events = [json.loads(line)["event"] for line in summary.log_path.read_text(encoding="utf-8").splitlines()]
                self.assertIn("estop", events)

    def test_wrong_token_and_camera_failure_trigger_estop(self) -> None:
        api = load_safety_api(allow_fallback=True)
        with _BackgroundMockServer(token="tok-correct") as srv:
            exec1 = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
            s1 = SyncInferenceClient(
                ClientConfig(server_url=srv.url, token="tok-wrong", steps=3, install_signal_handlers=False),
                camera_rig=MockCameraRig(),
                executor=exec1,
                safety_api=api,
            ).run()
            self.assertTrue(s1.estopped)
            self.assertTrue(exec1.is_estopped)
            self.assertEqual(s1.steps_completed, 0)

            exec2 = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
            s2 = SyncInferenceClient(
                ClientConfig(server_url=srv.url, token="tok-correct", steps=4, install_signal_handlers=False),
                camera_rig=MockCameraRig(fail_on_step=2),
                executor=exec2,
                safety_api=api,
            ).run()
            self.assertEqual(s2.steps_completed, 1)
            self.assertTrue(s2.estopped)
            self.assertTrue(exec2.is_estopped)
            assert s2.stop_reason is not None
            self.assertIn("camera_capture_failed", s2.stop_reason)

    def test_heartbeat_watchdog_triggers_estop_on_server_drop(self) -> None:
        api = load_safety_api(allow_fallback=True)
        srv = _BackgroundMockServer(token="tok-hb", latency_ms=2.0)
        srv.start()
        try:
            executor = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
            orig_exec = executor.execute_chunk

            def _slow_exec(chunk_input, k_exec=10, hz=10.0):
                res = orig_exec(chunk_input, k_exec=k_exec, hz=hz)
                if chunk_input.frame_seq == 1:
                    srv.stop()
                    time.sleep(0.25)
                return res

            executor.execute_chunk = _slow_exec
            summary = SyncInferenceClient(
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
                safety_api=api,
            ).run()
            self.assertTrue(summary.estopped)
            self.assertTrue(executor.is_estopped)
            self.assertLess(summary.steps_completed, 5)
        finally:
            srv.stop()

    def test_real_robot_safety_c1_integration_dry_run_step_confirm_and_estop(self) -> None:
        """Cross-directory integration against the real ``robot_safety`` C1 safety contract."""
        api = load_safety_api(allow_fallback=False)
        self.assertTrue(api.is_real_safety)
        self.assertEqual(api.backend_name, "robot_safety")

        with _BackgroundMockServer(token="tok-rs", latency_ms=2.0) as srv:
            with tempfile.TemporaryDirectory() as tmp:
                executor = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
                summary = SyncInferenceClient(
                    ClientConfig(
                        server_url=srv.url, token="tok-rs", mode="dry_run", steps=2, k_exec=10, hz=10.0,
                        log_dir=tmp, install_signal_handlers=False,
                    ),
                    camera_rig=MockCameraRig(),
                    executor=executor,
                    safety_api=api,
                ).run()
                self.assertEqual(summary.steps_completed, 2)
                self.assertFalse(summary.estopped)
                assert summary.log_path is not None
                records = [json.loads(line) for line in summary.log_path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(records[0]["safety_backend"], "robot_safety")
                step_recs = [r for r in records if r["event"] == "step"]
                self.assertEqual(len(step_recs), 2)
                for sr in step_recs:
                    self.assertEqual(sr["safety_report"]["published_steps"], 0)
                    self.assertEqual(sr["safety_report"]["executed_steps"], 10)

            prompts: list[str] = []

            def _approve_first_two(prompt: str) -> bool:
                prompts.append(prompt)
                return len(prompts) <= 2

            exec_sc = build_safety_executor(
                api, mode="step_confirm", use_mock_robot=True, install_signal_handlers=False, confirm_fn=_approve_first_two
            )
            summary_sc = SyncInferenceClient(
                ClientConfig(server_url=srv.url, token="tok-rs", mode="step_confirm", steps=1, k_exec=5, hz=10.0, install_signal_handlers=False),
                camera_rig=MockCameraRig(),
                executor=exec_sc,
                safety_api=api,
            ).run()
            self.assertEqual(summary_sc.steps_completed, 1)
            self.assertEqual(len(prompts), 3)

        with _BackgroundMockServer(token="tok-rs-slow", latency_ms=350.0) as slow_srv:
            exec_to = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
            summary_to = SyncInferenceClient(
                ClientConfig(
                    server_url=slow_srv.url, token="tok-rs-slow", mode="dry_run", steps=3,
                    read_timeout_s=0.06, max_consecutive_timeouts=1, install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(),
                executor=exec_to,
                safety_api=api,
            ).run()
            self.assertTrue(summary_to.estopped)
            self.assertTrue(exec_to.is_estopped)
            assert exec_to.estop_reason is not None
            self.assertIn("network_timeout_or_disconnect", exec_to.estop_reason)

    def test_calibrated_model_enforces_exact_state_dimension(self) -> None:
        with _BackgroundMockServer(
            token="tok-cal", action_dim=20, has_norm_stats=True, action_semantics="canonical_e_star_20d"
        ) as srv:
            wire_bad = encode_infer_request(_make_sample_request(state=np.zeros(20, dtype=np.float32)))
            wire_ok = encode_infer_request(_make_sample_request(state=np.zeros(32, dtype=np.float32)))
            headers = {"Authorization": "Bearer tok-cal", "Content-Type": CONTENT_TYPE_INFER}
            with httpx.Client(timeout=2.0, trust_env=False) as hc:
                self.assertEqual(hc.post(f"{srv.url}/infer", content=wire_bad, headers=headers).status_code, 400)
                r_ok = hc.post(f"{srv.url}/infer", content=wire_ok, headers=headers)
                self.assertEqual(r_ok.status_code, 200)
                resp = decode_infer_response(r_ok.content)
                self.assertTrue(resp.has_norm_stats)
                self.assertEqual(resp.action_semantics, "canonical_e_star_20d")
                self.assertEqual(resp.chunk.shape, (50, 20))

    def test_relative_pose_canonical_state_encoding_and_head_fk_parity(self) -> None:
        from inference.robot.state_encoder import resolve_head_camera_pose_from_obs
        from relative_pose.camera_relative_state import encode_robot_observation_state_20d
        from relative_pose.canonical_frame import get_autolife_canonical_transform
        from rigid_body.autolife_extrinsics import compute_autolife_head_camera_pose, get_autolife_T_robot_from_e_star
        import robot_safety.ros2_bridge as rs_ros

        for side in ("left", "right"):
            for ref in ("pad_bbox_center", "pad_area_centroid", "distal_tip"):
                np.testing.assert_allclose(
                    get_autolife_T_robot_from_e_star(side, reference=ref),
                    get_autolife_canonical_transform(side, reference=ref),
                    atol=1e-14,
                )

        rp = json.loads(ROLLOUT_INIT_POSE_JSON.read_text(encoding="utf-8"))
        obs_live = rs_ros.combine_feedback_to_observation(rp["raw_eef_msg"], rp["raw_joints_msg"])
        self.assertIsNotNone(obs_live.leg_waist_deg)
        self.assertIsNotNone(obs_live.head_pos)
        self.assertIsNotNone(obs_live.head_quat_xyzw)

        T_BC_fk = compute_autolife_head_camera_pose(obs_live.neck_deg, leg_waist_deg=obs_live.leg_waist_deg)
        T_BC_ros_head = resolve_head_camera_pose_from_obs(obs_live)
        pos_diff_mm = float(np.linalg.norm(T_BC_ros_head[:3, 3] - T_BC_fk[:3, 3]) * 1000.0)
        self.assertLess(pos_diff_mm, 0.2)

        vec_rp_ego = encode_robot_observation_state_20d(obs_live, mode="umi_ego", T_B_C_robot=T_BC_fk)
        vec_inf_ego_fk = observation_to_state_vector(obs_live, state_format="canonical_c_e_star_20d", T_B_C_robot=T_BC_fk)
        np.testing.assert_allclose(vec_inf_ego_fk, vec_rp_ego, atol=1e-6)

        vec_inf_ego_live = observation_to_state_vector(obs_live, state_format="canonical_c_e_star_20d")
        self.assertEqual(vec_inf_ego_live.shape, (20,))
        self.assertEqual(vec_inf_ego_live.dtype, np.float32)
        np.testing.assert_allclose(vec_inf_ego_live, vec_rp_ego, atol=5e-4)

        vec_rp_umi = encode_robot_observation_state_20d(obs_live, mode="umi")
        vec_inf_umi = observation_to_state_vector(obs_live, state_format="canonical_inter_hand_e_star_20d")
        np.testing.assert_allclose(vec_inf_umi, vec_rp_umi, atol=1e-6)

    def test_calibrated_canonical_e_star_end_to_end_and_state_mismatch_guard(self) -> None:
        api = load_safety_api(allow_fallback=False)
        with _BackgroundMockServer(
            token="tok-ft", action_dim=20, expected_state_dim=20, has_norm_stats=True, action_semantics="canonical_e_star_20d"
        ) as srv:
            exec_bad = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
            sum_bad = SyncInferenceClient(
                ClientConfig(server_url=srv.url, token="tok-ft", mode="dry_run", state_format="eef20d", steps=2, install_signal_handlers=False),
                camera_rig=MockCameraRig(),
                executor=exec_bad,
                safety_api=api,
            ).run()
            self.assertTrue(sum_bad.estopped)
            self.assertEqual(sum_bad.steps_completed, 0)
            self.assertIn("state_format_mismatch", sum_bad.stop_reason or "")

            exec_ok = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
            sum_ok = SyncInferenceClient(
                ClientConfig(
                    server_url=srv.url, token="tok-ft", mode="dry_run", state_format="canonical_c_e_star_20d",
                    neck_deg_fallback=(0.0, -25.0, 0.0), steps=2, k_exec=3, install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(),
                executor=exec_ok,
                safety_api=api,
            ).run()
            self.assertFalse(sum_ok.estopped, f"Unexpected estop: {sum_ok.stop_reason}")
            self.assertEqual(sum_ok.steps_completed, 2)
            self.assertEqual(sum_ok.action_semantics, "canonical_e_star_20d")
            self.assertEqual(sum_ok.last_chunk_shape, (50, 20))

    def test_pre_pose_umi_ego_ready_and_strict_init_state_ood_guard(self) -> None:
        from inference.robot.pre_pose import DEFAULT_UMI_EGO_READY_STATE_20D
        from inference.robot.safety_adapter import CANONICAL_BIMANUAL_WS_MIN_M, register_calibrated_canonical_adapter
        import robot_safety.ros2_bridge as rs_ros

        api = load_safety_api(allow_fallback=False)
        rp = json.loads(ROLLOUT_INIT_POSE_JSON.read_text(encoding="utf-8"))
        obs_standby = rs_ros.combine_feedback_to_observation(rp["raw_eef_msg"], rp["raw_joints_msg"])
        obs_standby.ts_ns, obs_standby.recv_monotonic_ns = time.time_ns(), time.monotonic_ns()

        stats_path = Path("/home/shawn/pika_datasets/3camera_merged_lerobot_pi05/meta/pi05_chunk_anchored_stats.json")
        if stats_path.is_file():
            st_stats = json.loads(stats_path.read_text(encoding="utf-8"))["observation.state"]
            q01, q99 = tuple(float(v) for v in st_stats["q01"]), tuple(float(v) for v in st_stats["q99"])
        else:
            q01 = (-0.264, -0.069, 0.410, 0.138, -0.778, 0.404, -0.984, -0.658, 0.040, 0.642,
                   -0.077, -0.047, 0.329, -0.861, -0.797, 0.453, -1.000, -0.179, -0.808, 0.408)
            q99 = (0.058, 0.256, 0.623, 0.910, 0.128, 0.931, -0.354, -0.097, 0.759, 1.000,
                   0.275, 0.230, 0.586, 0.269, -0.086, 0.940, -0.497, 0.415, 0.244, 1.000)

        with _BackgroundMockServer(
            token="tok-ready", action_dim=20, expected_state_dim=20, has_norm_stats=True,
            action_semantics="canonical_e_star_20d", expected_state_format="canonical_c_e_star_20d",
            calibration_fingerprint="237273701ff96cccfe05e6d4", state_q01=q01, state_q99=q99,
        ) as srv:
            exec_umi_mismatch = build_safety_executor(
                api, mode="dry_run", active_arms=("left", "right"), use_mock_robot=True, install_signal_handlers=False
            )
            sum_mismatch = SyncInferenceClient(
                ClientConfig(
                    server_url=srv.url, token="tok-ready", mode="dry_run",
                    state_format="canonical_inter_hand_e_star_20d", active_arms=("left", "right"),
                    steps=1, install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(),
                executor=exec_umi_mismatch,
                safety_api=api,
            ).run()
            self.assertTrue(sum_mismatch.estopped)
            self.assertIn("state_format_mismatch", sum_mismatch.stop_reason or "")

            cfg_rs = api.SafetyConfig(
                mode=api.ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"),
                ws_min_m=CANONICAL_BIMANUAL_WS_MIN_M, install_signal_handlers=False,
            )
            exec_ood = api.SafeMotionExecutor.from_mock(cfg_rs, initial_obs=obs_standby.copy())
            register_calibrated_canonical_adapter(exec_ood, api)
            sum_ood = SyncInferenceClient(
                ClientConfig(
                    server_url=srv.url, token="tok-ready", mode="closed_loop_safe",
                    state_format="canonical_c_e_star_20d", active_arms=("left", "right"),
                    strict_init_state=True, pre_pose="none", steps=1, hz=50.0, install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(),
                executor=exec_ood,
                safety_api=api,
            ).run()
            self.assertTrue(sum_ood.estopped)
            self.assertEqual(sum_ood.steps_completed, 0)
            self.assertIn("Initial observation.state OOD", sum_ood.stop_reason or "")

            with tempfile.TemporaryDirectory() as tmp:
                exec_ready = api.SafeMotionExecutor.from_mock(cfg_rs, initial_obs=obs_standby.copy())
                register_calibrated_canonical_adapter(exec_ready, api)
                sum_ready = SyncInferenceClient(
                    ClientConfig(
                        server_url=srv.url, token="tok-ready", mode="closed_loop_safe",
                        state_format="canonical_c_e_star_20d", active_arms=("left", "right"),
                        pre_pose="umi_ego_ready", strict_init_state=True, steps=2, k_exec=2, hz=15.0,
                        log_dir=tmp, install_signal_handlers=False,
                    ),
                    camera_rig=MockCameraRig(),
                    executor=exec_ready,
                    safety_api=api,
                ).run()
                self.assertFalse(sum_ready.estopped, f"Unexpected estop: {sum_ready.stop_reason}")
                self.assertEqual(sum_ready.steps_completed, 2)
                assert sum_ready.log_path is not None
                records = [json.loads(line) for line in sum_ready.log_path.read_text(encoding="utf-8").splitlines()]
                self.assertTrue(records[0]["pre_pose"]["enabled"])
                self.assertTrue(records[0]["pre_pose"]["converged"])
                self.assertGreater(records[0]["pre_pose"]["steps_taken"], 5)
                np.testing.assert_allclose(np.asarray(records[1]["state"], dtype=np.float32), DEFAULT_UMI_EGO_READY_STATE_20D, atol=0.05)

            cfg_dry = api.SafetyConfig(
                mode=api.ExecutionMode.DRY_RUN, active_arms=("left", "right"),
                ws_min_m=CANONICAL_BIMANUAL_WS_MIN_M, install_signal_handlers=False,
            )
            exec_dry = api.SafeMotionExecutor.from_mock(cfg_dry, initial_obs=obs_standby.copy())
            register_calibrated_canonical_adapter(exec_dry, api)
            sum_dry = SyncInferenceClient(
                ClientConfig(
                    server_url=srv.url, token="tok-ready", mode="dry_run",
                    state_format="canonical_c_e_star_20d", active_arms=("left", "right"),
                    pre_pose="umi_ego_ready", strict_init_state=True, steps=2, k_exec=2, hz=10.0,
                    install_signal_handlers=False,
                ),
                camera_rig=MockCameraRig(),
                executor=exec_dry,
                safety_api=api,
            ).run()
            self.assertFalse(sum_dry.estopped, f"Dry-run pre-pose failed: {sum_dry.stop_reason}")
            self.assertEqual(sum_dry.steps_completed, 2)

    def test_p0_01_pre_pose_and_adapter_reject_near_collinear_rot6d_zero_publish(self) -> None:
        """P0-01 + P2-09: near-collinear rot6d (±1e-7) must be rejected before ANY Mock publish."""
        from inference.robot import safety_adapter as rs_adapter
        from inference.robot.pre_pose import (
            DEFAULT_UMI_EGO_READY_STATE_20D,
            canonical_c_state_to_autolife_wrist_targets,
            run_pre_pose,
        )
        from inference.workstation.checkpoint_validator import DEFAULT_PI05_BASE_CHECKPOINT
        import robot_safety.ros2_bridge as rs_ros

        for sym in ("quat_xyzw_to_rotmat", "rotmat_to_quat_xyzw", "rotmat_to_rot6d_colmajor", "rot6d_colmajor_to_rotmat"):
            self.assertIn(sym, rs_adapter.__all__)
            self.assertTrue(hasattr(rs_adapter, sym))

        self.assertEqual(DEFAULT_PI05_BASE_CHECKPOINT, str(PI05_BASE_SNAPSHOT))

        R_ready = rs_adapter.rot6d_colmajor_to_rotmat(DEFAULT_UMI_EGO_READY_STATE_20D[3:9])
        r6_f32 = rs_adapter.rotmat_to_rot6d_colmajor(R_ready)
        self.assertEqual(r6_f32.dtype, np.float32)
        np.testing.assert_allclose(rs_adapter.quat_xyzw_to_rotmat(rs_adapter.rotmat_to_quat_xyzw(R_ready)), R_ready, atol=1e-12)

        api = load_safety_api(allow_fallback=False)
        rp = json.loads(ROLLOUT_INIT_POSE_JSON.read_text(encoding="utf-8"))
        obs_standby = rs_ros.combine_feedback_to_observation(rp["raw_eef_msg"], rp["raw_joints_msg"])
        obs_standby.ts_ns, obs_standby.recv_monotonic_ns = time.time_ns(), time.monotonic_ns()

        base = DEFAULT_UMI_EGO_READY_STATE_20D.astype(np.float64)
        c0, c1 = base[3:6].copy(), base[6:9].copy()

        with _BackgroundMockServer(
            token="tok-p0-01", action_dim=20, expected_state_dim=20, has_norm_stats=True,
            action_semantics="canonical_e_star_20d", expected_state_format="canonical_c_e_star_20d",
        ) as srv:
            for sign in (+1.0, -1.0):
                perturbed = base.copy()
                perturbed[6:9] = c0 + sign * 1e-7 * c1

                with self.assertRaises(ValueError):
                    rs_adapter.rot6d_colmajor_to_rotmat(perturbed[3:9])
                with self.assertRaises(ValueError):
                    canonical_c_state_to_autolife_wrist_targets(obs_standby, target_state_20d=perturbed)

                cfg_rs = api.SafetyConfig(
                    mode=api.ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"),
                    ws_min_m=rs_adapter.CANONICAL_BIMANUAL_WS_MIN_M, install_signal_handlers=False,
                )
                mock_backend_direct = rs_ros.MockRobotBackend(initial_obs=obs_standby.copy())
                exec_direct = api.SafeMotionExecutor(cfg_rs, backend=mock_backend_direct)
                rs_adapter.register_calibrated_canonical_adapter(exec_direct, api)
                client_cfg = ClientConfig(
                    server_url=srv.url, token="tok-p0-01", mode="closed_loop_safe",
                    state_format="canonical_c_e_star_20d", active_arms=("left", "right"),
                    pre_pose="umi_ego_ready", pre_pose_state_20d=tuple(float(v) for v in perturbed.tolist()),
                    pre_pose_max_steps=1, steps=1, hz=10.0, install_signal_handlers=False,
                )
                with self.assertRaises(ValueError):
                    run_pre_pose(client_cfg, exec_direct, api, should_stop=lambda: False, signal_reason=lambda: None)
                self.assertEqual(len(mock_backend_direct.published_eef_commands), 0)
                self.assertEqual(len(mock_backend_direct.published_gripper_commands), 0)

                mock_backend_client = rs_ros.MockRobotBackend(initial_obs=obs_standby.copy())
                exec_client = api.SafeMotionExecutor(cfg_rs, backend=mock_backend_client)
                rs_adapter.register_calibrated_canonical_adapter(exec_client, api)
                summary = SyncInferenceClient(client_cfg, camera_rig=MockCameraRig(), executor=exec_client, safety_api=api).run()
                self.assertTrue(summary.estopped)
                self.assertEqual(summary.steps_completed, 0)
                self.assertEqual(len(mock_backend_client.published_eef_commands), 0)
                self.assertEqual(len(mock_backend_client.published_gripper_commands), 0)

    def test_cowork_p0_p1_regressions(self) -> None:
        """Regression suite for P0-01..P0-11, P1-04..P1-10, and strict protocol types."""
        import robot_safety.ros2_bridge as rs_ros
        from inference.robot.camera_image import compute_camera_skew_ms, compute_frame_age_ms
        from inference.shared.protocol import HealthResponse, validate_action_chunk
        from inference.workstation.checkpoint_validator import (
            resolve_camera_feature_map,
            verify_and_strict_load_pi05_weights,
        )
        from inference.workstation.pi05_engine import PI05InferenceEngine
        from rigid_body.autolife_extrinsics import get_autolife_T_robot_from_e_star

        api = load_safety_api(allow_fallback=False)

        # P0-01: Subprocess SIGINT/SIGTERM with BOTH robot_safety and Client handlers must NOT deadlock
        sig_code = (
            "import os, signal, sys; "
            f"sys.path.insert(0, {str(_EXPERIMENT_ROOT)!r}); "
            "from inference.robot.safety_adapter import load_safety_api, build_safety_executor; "
            "from inference.robot.client import ClientConfig, SyncInferenceClient; "
            "from inference.robot.mock_camera import MockCameraRig; "
            "api = load_safety_api(allow_fallback=False); "
            "ex = build_safety_executor(api, mode='dry_run', use_mock_robot=True, install_signal_handlers=True); "
            "cl = SyncInferenceClient(ClientConfig(token='t', install_signal_handlers=True), "
            "camera_rig=MockCameraRig(), executor=ex, safety_api=api); "
            "prev = cl._install_signals(); "
            "os.kill(os.getpid(), signal.SIGTERM); "
            "os.kill(os.getpid(), signal.SIGTERM); "
            "assert ex.is_estopped; "
            "assert ex.estop_reason is not None; "
            "cl._restore_signals(prev); ex.close(); print('SIG_OK')"
        )
        proc = subprocess.run([sys.executable, "-c", sig_code], capture_output=True, text=True, timeout=5.0, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)
        self.assertIn("SIG_OK", proc.stdout)

        # P0-02 & P0-03 & P1-06
        with tempfile.TemporaryDirectory() as empty_ckpt:
            with self.assertRaises(FileNotFoundError):
                verify_and_strict_load_pi05_weights(object(), Path(empty_ckpt))
        with self.assertRaises(ValueError):
            PI05InferenceEngine(checkpoint="/nonexistent", num_inference_steps=-1)
        cam_map = resolve_camera_feature_map([
            "observation.images.left_wrist_0_rgb",
            "observation.images.right_wrist_0_rgb",
            "observation.images.empty_camera_0",
        ])
        self.assertEqual(
            cam_map,
            {"left_wrist": "observation.images.left_wrist_0_rgb", "right_wrist": "observation.images.right_wrist_0_rgb"},
        )
        self.assertNotIn("head", cam_map)

        # P0-04: Fingertip table penetration and bimanual collision rejected
        ex_tbl = build_safety_executor(
            api, mode="dry_run", active_arms=("left", "right"), table_height_m=0.920, use_mock_robot=True, install_signal_handlers=False
        )
        obs_pitched = rs_ros.make_default_safe_observation()
        obs_pitched.left_pos, obs_pitched.right_pos = np.array([0.30, 0.20, 0.99]), np.array([0.30, -0.20, 0.99])
        obs_pitched.right_quat_xyzw = Rotation.from_euler("xyz", [-90.0, 35.0, 0.0], degrees=True).as_quat()
        T_re_r = get_autolife_T_robot_from_e_star("right")
        if float((obs_pitched.right_pos + Rotation.from_quat(obs_pitched.right_quat_xyzw).as_matrix() @ T_re_r[:3, 3])[2]) >= 0.920:
            obs_pitched.right_quat_xyzw = Rotation.from_euler("xyz", [-90.0, -35.0, 0.0], degrees=True).as_quat()
        res_tip = ex_tbl.validate_and_step(
            obs_pitched,
            target_poses={"left": (obs_pitched.left_pos, obs_pitched.left_quat_xyzw), "right": (obs_pitched.right_pos, obs_pitched.right_quat_xyzw)},
            target_grippers_01={"left": 0.8, "right": 0.8},
        )
        self.assertFalse(res_tip.accepted)
        self.assertIn("fingertip Z=", res_tip.rejection_reason or "")
        ex_tbl.close()

        ex_col = build_safety_executor(
            api, mode="dry_run", active_arms=("left", "right"), table_height_m=0.920, use_mock_robot=True, install_signal_handlers=False
        )
        obs_col = rs_ros.make_default_safe_observation()
        obs_col.left_pos, obs_col.right_pos = np.array([0.30, 0.005, 1.05]), np.array([0.30, -0.005, 1.05])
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
            HealthResponse.from_dict({
                "protocol_version": PROTOCOL_VERSION, "status": "ok", "ready": "false", "busy": False,
                "model_id": "m", "chunk_size": 50, "action_dim": 20, "expected_state_dim": 20,
                "has_norm_stats": True, "action_semantics": "canonical_e_star_20d", "server_ts_ns": time.time_ns(),
            })
        with self.assertRaises(ProtocolError):
            validate_action_chunk([[True, "1.23"]])  # type: ignore[list-item]

        def _mismatch_handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/health":
                return httpx.Response(
                    200,
                    json=HealthResponse(
                        status="ok", ready=True, busy=False, model_id="model_A", checkpoint="ckpt_A",
                        device="cpu", dtype="float32", chunk_size=50, action_dim=32, expected_state_dim=32,
                        has_norm_stats=False, action_semantics="base_uncalibrated_test", warmup_done=True,
                        requests_served=0, server_ts_ns=time.time_ns(),
                    ).to_dict(),
                )
            req_dec = decode_infer_request(request.content)
            resp = InferResponse(
                request_id=req_dec.request_id, frame_seq=req_dec.frame_seq, server_ts_ns=time.time_ns(),
                chunk=np.zeros((50, 20), dtype=np.float32), infer_ms=1.0, decode_ms=0.1,
                has_norm_stats=True, action_semantics="canonical_e_star_20d", model_id="model_B",
            )
            return httpx.Response(200, content=encode_infer_response(resp))

        hc_mis = httpx.Client(transport=httpx.MockTransport(_mismatch_handler))
        ex_mis = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
        sum_mis = SyncInferenceClient(
            ClientConfig(server_url="http://mock", token="tok", mode="dry_run", steps=1, install_signal_handlers=False),
            camera_rig=MockCameraRig(), executor=ex_mis, safety_api=api, http_client=hc_mis,
        ).run()
        self.assertTrue(sum_mis.estopped)
        self.assertEqual(sum_mis.steps_completed, 0)
        self.assertIn("model_contract_mismatch", sum_mis.stop_reason or "")
        hc_mis.close()

        # P0-07, P0-08, P0-11: Simulated-clock watchdog gap, STEP_CONFIRM expired anchor, mid-publish E-Stop
        sim_ns = [1_000_000_000_000]
        mono_fn = lambda: sim_ns[0]
        wall_fn = lambda: 1_700_000_000_000_000_000 + (sim_ns[0] - 1_000_000_000_000)
        cfg_wd = api.SafetyConfig(mode=api.ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("right",), command_timeout_s=1.0, install_signal_handlers=False)
        b_wd = rs_ros.MockRobotBackend(read_only=False, wall_ns_fn=wall_fn, monotonic_ns_fn=mono_fn)
        ex_wd = api.SafeMotionExecutor(cfg_wd, backend=b_wd, monotonic_ns_fn=mono_fn, wall_ns_fn=wall_fn, sleep_fn=lambda _: None)
        obs0 = ex_wd.read_observation()
        self.assertTrue(ex_wd.validate_and_step(obs0, delta_poses={"right": (np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]))}, target_grippers_01={"right": 0.8}).published)
        sim_ns[0] += 1_300_000_000
        rep_wd = ex_wd.execute_chunk(
            api.ActionChunkInput(frame_seq=1, anchor_obs=ex_wd.read_observation(), raw_chunk=np.zeros((10, 32)), action_semantics="base_uncalibrated_test"),
            k_exec=1, hz=10.0,
        )
        self.assertTrue(rep_wd.estopped)
        self.assertEqual(rep_wd.published_steps, 0)
        ex_wd.close()

        sim_sc = [2_000_000_000_000]
        m_sc = lambda: sim_sc[0]
        w_sc = lambda: 1_700_000_000_000_000_000 + (sim_sc[0] - 2_000_000_000_000)
        cfg_sc = api.SafetyConfig(mode=api.ExecutionMode.STEP_CONFIRM, active_arms=("right",), anchor_max_age_s=3.0, install_signal_handlers=False)
        b_sc = rs_ros.MockRobotBackend(read_only=False, wall_ns_fn=w_sc, monotonic_ns_fn=m_sc)

        def _slow_confirm(_p: str) -> bool:
            sim_sc[0] += 4_000_000_000
            return True

        ex_sc = api.SafeMotionExecutor(cfg_sc, backend=b_sc, confirm_fn=_slow_confirm, monotonic_ns_fn=m_sc, wall_ns_fn=w_sc)
        rep_sc = ex_sc.execute_chunk(
            api.ActionChunkInput(frame_seq=1, anchor_obs=ex_sc.read_observation(), raw_chunk=np.zeros((5, 32)), action_semantics="base_uncalibrated_test"),
            k_exec=1, hz=10.0,
        )
        self.assertEqual(rep_sc.published_steps, 0)
        self.assertIn("Anchor expired", rep_sc.abort_reason or "")
        ex_sc.close()

        cfg_mid = api.SafetyConfig(mode=api.ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("right",), install_signal_handlers=False)
        b_mid = rs_ros.MockRobotBackend(read_only=False)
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
        mixed_skew = compute_camera_skew_ms({"head": now_w - 10_000_000, "left_wrist": now_m - 220_000_000}, ages_ms=[10.0, 220.0])
        self.assertGreaterEqual(mixed_skew, 200.0)
        with self.assertRaises(CameraCaptureError):
            MockCameraRig(synthetic_age_ms=500.0).health_check(max_frame_age_ms=100.0)

        # P0-10: ROS communication_lost rejected + frozen-timestamp 250 mm jump trips E-Stop
        bad_jnt = {"left_gripper_state": {"position": [100.0], "communication_lost": [True]}, "right_gripper_state": {"position": [100.0], "communication_lost": [False]}}
        with self.assertRaises(ValueError):
            rs_ros.parse_joints_status_payload(bad_jnt)
        g_jump = api.raw_module.SafetyGuard(api.SafetyConfig(mode=api.ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("right",), install_signal_handlers=False))
        o_j1 = rs_ros.make_default_safe_observation()
        o_j1.source_eef_ts_s = 1000.0
        self.assertIsNone(g_jump.check_runtime_kinematic_fuses(o_j1))
        o_j2 = o_j1.copy()
        o_j2.right_pos = o_j1.right_pos + np.array([0.25, 0.0, 0.0])
        self.assertIsNotNone(g_jump.check_runtime_kinematic_fuses(o_j2))
        self.assertTrue(g_jump.is_estopped)
        g_jump.close()

        # P1-05 & P1-07: Operator decline counts 0 steps & strict_init_state fails when quantiles missing
        with _BackgroundMockServer(token="tok-dec", has_norm_stats=False) as srv_dec:
            ex_dec = build_safety_executor(
                api, mode="step_confirm", use_mock_robot=True, install_signal_handlers=False, confirm_fn=lambda _p: False
            )
            sum_dec = SyncInferenceClient(
                ClientConfig(server_url=srv_dec.url, token="tok-dec", mode="step_confirm", steps=3, k_exec=2, install_signal_handlers=False),
                camera_rig=MockCameraRig(), executor=ex_dec, safety_api=api,
            ).run()
            self.assertEqual(sum_dec.steps_completed, 0)
            self.assertIsNotNone(sum_dec.stop_reason)

            ex_nq = build_safety_executor(api, mode="dry_run", use_mock_robot=True, install_signal_handlers=False)
            sum_nq = SyncInferenceClient(
                ClientConfig(server_url=srv_dec.url, token="tok-dec", mode="dry_run", strict_init_state=True, steps=1, install_signal_handlers=False),
                camera_rig=MockCameraRig(), executor=ex_nq, safety_api=api,
            ).run()
            self.assertTrue(sum_nq.estopped)
            self.assertIn("strict-init-state requires", sum_nq.stop_reason or "")

    def test_yaml_hyperparameter_configs_and_cli_override(self) -> None:
        from inference.configs import DEFAULT_ROBOT_CONFIG_PATH, DEFAULT_WORKSTATION_CONFIG_PATH

        ws_args, ws_cfg = parse_server_args(["--config", str(DEFAULT_WORKSTATION_CONFIG_PATH)])
        self.assertEqual(ws_cfg, DEFAULT_WORKSTATION_CONFIG_PATH.resolve())
        self.assertEqual(ws_args.dtype, "bfloat16")
        self.assertEqual(ws_args.num_inference_steps, 10)
        self.assertEqual(ws_args.port, 8080)

        ws_ovr, _ = parse_server_args(["--config", str(DEFAULT_WORKSTATION_CONFIG_PATH), "--num-inference-steps", "6", "--port", "8081"])
        self.assertEqual(ws_ovr.num_inference_steps, 6)
        self.assertEqual(ws_ovr.port, 8081)

        rb_args, rb_cfg = parse_client_args(["--config", str(DEFAULT_ROBOT_CONFIG_PATH)])
        self.assertEqual(rb_cfg, DEFAULT_ROBOT_CONFIG_PATH.resolve())
        self.assertEqual(rb_args.k_exec, 10)
        self.assertEqual(rb_args.hz, 10.0)
        self.assertEqual(rb_args.pre_pose, "umi_ego_ready")
        self.assertTrue(rb_args.strict_init_state)
        self.assertEqual(rb_args.active_arms, "left,right")
        self.assertEqual(rb_args.ws_min_m, "0.06,-0.6,0.45")
        self.assertEqual(rb_args.command_timeout_s, 4.0)

        rb_ovr, _ = parse_client_args(["--config", str(DEFAULT_ROBOT_CONFIG_PATH), "--mode", "step_confirm", "--k-exec", "6", "--no-strict-init-state"])
        self.assertEqual(rb_ovr.mode, "step_confirm")
        self.assertEqual(rb_ovr.k_exec, 6)
        self.assertFalse(rb_ovr.strict_init_state)

        with tempfile.TemporaryDirectory() as tmp:
            bad_yaml = Path(tmp) / "typo.yaml"
            bad_yaml.write_text("rollout:\n  k_exe: 8\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                parse_client_args(["--config", str(bad_yaml)])

    def test_p1_1_post_infer_disconnect_no_transparent_retry_immediate_estop(self) -> None:
        """P1-1: POST /infer must never transparently retry on disconnect; first drop triggers immediate E-Stop with 0 publishes."""
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        import robot_safety.ros2_bridge as rs_ros
        from inference.robot.http_transport import C2HttpTransport, HttpTransportError
        from inference.shared.response_codec import HealthResponse

        state = {"health_hits": 0, "infer_hits": 0}
        state_lock = threading.Lock()
        token = "tok-p1-1"

        class _DropFirstInferHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                return

            def do_GET(self) -> None:
                if self.path != "/health":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                with state_lock:
                    state["health_hits"] += 1
                health = HealthResponse(
                    protocol_version=PROTOCOL_VERSION,
                    status="ok",
                    ready=True,
                    busy=False,
                    model_id="mock-pi05",
                    checkpoint="mock",
                    device="cpu",
                    dtype="float32",
                    chunk_size=10,
                    action_dim=7,
                    expected_state_dim=20,
                    has_norm_stats=False,
                    action_semantics="base_uncalibrated_test",
                    warmup_done=True,
                    requests_served=0,
                    server_ts_ns=time.time_ns(),
                )
                body = json.dumps(health.to_dict()).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(length) if length > 0 else b""
                with state_lock:
                    state["infer_hits"] += 1
                    hit = state["infer_hits"]
                if hit == 1:
                    # Drop connection after reading full POST /infer body without sending any response
                    self.close_connection = True
                    return
                req = decode_infer_request(raw_body)
                chunk = np.zeros((10, 7), dtype=np.float32)
                chunk[:, 6] = 0.5
                resp = InferResponse(
                    request_id=req.request_id,
                    frame_seq=req.frame_seq,
                    server_ts_ns=time.time_ns(),
                    chunk=chunk,
                    infer_ms=1.0,
                    decode_ms=0.1,
                    has_norm_stats=False,
                    action_semantics="base_uncalibrated_test",
                    model_id="mock-pi05",
                )
                body = encode_infer_response(resp)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()

        port = _find_free_port()
        httpd = ThreadingHTTPServer(("127.0.0.1", port), _DropFirstInferHandler)
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}"
            api = load_safety_api(allow_fallback=False)
            cfg_rs = api.SafetyConfig(
                mode=api.ExecutionMode.STEP_CONFIRM,
                active_arms=("right",),
                install_signal_handlers=False,
            )
            mock_backend = rs_ros.MockRobotBackend()
            executor = api.SafeMotionExecutor(cfg_rs, backend=mock_backend, confirm_fn=lambda _p: True)

            client_cfg = ClientConfig(
                server_url=url,
                token=token,
                mode="step_confirm",
                state_format="eef20d",
                active_arms=("right",),
                steps=2,
                k_exec=1,
                hz=10.0,
                max_consecutive_timeouts=1,
                install_signal_handlers=False,
            )
            summary = SyncInferenceClient(
                client_cfg,
                camera_rig=MockCameraRig(),
                executor=executor,
                safety_api=api,
            ).run()

            self.assertEqual(state["health_hits"], 1)
            self.assertEqual(state["infer_hits"], 1)
            self.assertTrue(summary.estopped)
            self.assertTrue(executor.is_estopped)
            self.assertIn("network_timeout_or_disconnect", summary.stop_reason or "")
            self.assertEqual(summary.steps_completed, 0)
            self.assertEqual(len(mock_backend.published_eef_commands), 0)
            self.assertEqual(len(mock_backend.published_gripper_commands), 0)

            # Direct _send_stdlib guard: even if caller forces retry_stale_keepalive=True on POST, attempts == 1
            with state_lock:
                state["infer_hits"] = 0
            transport = C2HttpTransport(server_url=url, token=token)
            try:
                transport.check_health()  # establishes reusable keep-alive connection
                with self.assertRaises(HttpTransportError):
                    transport._send_stdlib(
                        "POST",
                        "/infer",
                        headers={**transport.auth_headers, "Content-Type": CONTENT_TYPE_INFER},
                        body=b"ping",
                        read_timeout_s=1.0,
                        retry_stale_keepalive=True,
                    )
                self.assertEqual(state["infer_hits"], 1)
            finally:
                transport.close()
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=2.0)

    def test_p1_3_sync_to_310_rejects_root_symlink_and_bare_system_dirs(self) -> None:
        """P1-3: sync_to_310.sh must reject symlinks resolving to '/' or bare system top-level dirs with exit code 2."""
        import os

        sync_script = _EXPERIMENT_ROOT / "scripts" / "sync_to_310.sh"
        with tempfile.TemporaryDirectory() as tmp:
            link_root = Path(tmp) / "symlink_to_root"
            os.symlink("/", link_root)
            link_tmp = Path(tmp) / "symlink_to_tmp"
            os.symlink("/tmp", link_tmp)

            for extra_args in (
                ["--local-dest", str(link_root), "--dry-run"],
                ["--local-dest", str(link_root)],
                ["--local-dest", str(link_tmp), "--dry-run"],
                ["--local-dest", "/bin", "--dry-run"],
                ["--local-dest", "/sbin", "--dry-run"],
                ["--local-dest", "/lib", "--dry-run"],
                ["--local-dest", "/lib64", "--dry-run"],
                ["--local-dest", "/usr/bin", "--dry-run"],
                ["--dir", "/tmp/..", "--dry-run"],
                ["--dir", "/etc", "--dry-run"],
                ["--dir", "/bin", "--dry-run"],
            ):
                proc = subprocess.run(
                    ["bash", str(sync_script), *extra_args],
                    cwd=str(_EXPERIMENT_ROOT),
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(
                    proc.returncode,
                    2,
                    f"Expected exit code 2 for args={extra_args}, got {proc.returncode}: {proc.stderr}",
                )

            # Symlinked managed subdir escaping target root must fail closed with exit code 2 and zero writes/deletes
            neighbor = Path(tmp) / "neighbor_precious"
            (neighbor / "tests").mkdir(parents=True)
            keep_file = neighbor / "tests" / "keep"
            keep_file.write_text("DO_NOT_DELETE", encoding="utf-8")
            for bad_sub in ("robot_safety", "inference"):
                staging = Path(tmp) / f"staging_link_{bad_sub}"
                staging.mkdir(parents=True)
                os.symlink(neighbor, staging / bad_sub)
                for dry_flag in (["--dry-run"], []):
                    proc = subprocess.run(
                        ["bash", str(sync_script), "--local-dest", str(staging), *dry_flag],
                        cwd=str(_EXPERIMENT_ROOT),
                        capture_output=True,
                        text=True,
                    )
                    self.assertEqual(
                        proc.returncode,
                        2,
                        f"Expected exit 2 for symlinked {bad_sub} ({dry_flag}), got {proc.returncode}: {proc.stderr}",
                    )
                self.assertTrue(keep_file.is_file(), f"{bad_sub} symlink allowed deleting neighbor/tests/keep")
                self.assertFalse((neighbor / "safe_executor.py").exists(), f"{bad_sub} symlink wrote into neighbor")

    def test_p1_4_pre_pose_strict_type_validation_and_adapter_rot6d_object_dtype(self) -> None:
        """P1-4: reject JSON boolean / invalid gripper in pre-pose 20D state (0 publishes) and object-dtype rot6d."""
        import robot_safety
        import robot_safety.ros2_bridge as rs_ros
        from inference.robot import safety_adapter as rs_adapter
        from inference.robot.client import _load_pre_pose_state
        from inference.robot.pre_pose import (
            DEFAULT_UMI_EGO_READY_STATE_20D,
            canonical_c_state_to_autolife_wrist_targets,
            run_pre_pose,
        )

        # 1) Boolean at index 8 in JSON file & in-memory tuple/list
        bad_bool_list: list[object] = [float(v) for v in DEFAULT_UMI_EGO_READY_STATE_20D.tolist()]
        bad_bool_list[8] = False

        bad_grip_list: list[object] = [float(v) for v in DEFAULT_UMI_EGO_READY_STATE_20D.tolist()]
        bad_grip_list[9] = 1.5

        with tempfile.TemporaryDirectory() as tmp:
            bad_bool_json = Path(tmp) / "bad_bool.json"
            bad_bool_json.write_text(json.dumps(bad_bool_list), encoding="utf-8")
            with self.assertRaises(SystemExit):
                _load_pre_pose_state(str(bad_bool_json))

            bad_grip_json = Path(tmp) / "bad_grip.json"
            bad_grip_json.write_text(json.dumps(bad_grip_list), encoding="utf-8")
            with self.assertRaises(SystemExit):
                _load_pre_pose_state(str(bad_grip_json))

            # 1b) Config-file invalid pre_pose_state entries (false, [], "", string-typed element) must fail closed
            from inference.robot.client import parse_client_args

            bad_str_list: list[object] = [float(v) for v in DEFAULT_UMI_EGO_READY_STATE_20D.tolist()]
            bad_str_list[8] = "0.0"
            for idx, bad_val in enumerate((False, [], "", bad_str_list)):
                cfg_file = Path(tmp) / f"bad_cfg_{idx}.json"
                cfg_file.write_text(
                    json.dumps({"pre_pose": {"pre_pose": "umi_ego_ready", "pre_pose_state": bad_val}}),
                    encoding="utf-8",
                )
                ns, _ = parse_client_args(["--config", str(cfg_file), "--token", "tok-p1-4"])
                with self.assertRaises(SystemExit, msg=f"Config pre_pose_state={bad_val!r} should be rejected"):
                    _load_pre_pose_state(ns.pre_pose_state)

            # Valid null in config must remain None; valid 20-float list in config must succeed
            ok_null_cfg = Path(tmp) / "ok_null.json"
            ok_null_cfg.write_text(json.dumps({"pre_pose": {"pre_pose_state": None}}), encoding="utf-8")
            ns_null, _ = parse_client_args(["--config", str(ok_null_cfg)])
            self.assertIsNone(_load_pre_pose_state(ns_null.pre_pose_state))

            ok_list_cfg = Path(tmp) / "ok_list.json"
            ok_list_cfg.write_text(
                json.dumps({"pre_pose": {"pre_pose_state": [float(v) for v in DEFAULT_UMI_EGO_READY_STATE_20D.tolist()]}}),
                encoding="utf-8",
            )
            ns_ok, _ = parse_client_args(["--config", str(ok_list_cfg)])
            parsed_ok = _load_pre_pose_state(ns_ok.pre_pose_state)
            self.assertIsNotNone(parsed_ok)
            self.assertEqual(len(parsed_ok), 20)

        api = load_safety_api(allow_fallback=False)
        rp = json.loads(ROLLOUT_INIT_POSE_JSON.read_text(encoding="utf-8"))
        obs_standby = rs_ros.combine_feedback_to_observation(rp["raw_eef_msg"], rp["raw_joints_msg"])
        obs_standby.ts_ns, obs_standby.recv_monotonic_ns = time.time_ns(), time.monotonic_ns()

        for bad_vec in (bad_bool_list, bad_grip_list):
            bad_cfg = ClientConfig(
                token="tok-p1-4",
                mode="closed_loop_safe",
                state_format="canonical_c_e_star_20d",
                active_arms=("left", "right"),
                pre_pose="umi_ego_ready",
                pre_pose_state_20d=tuple(bad_vec),  # type: ignore[arg-type]
                pre_pose_max_steps=1,
                steps=1,
                hz=10.0,
                install_signal_handlers=False,
            )
            with self.assertRaises(ValueError):
                bad_cfg.validate()
            with self.assertRaises(ValueError):
                canonical_c_state_to_autolife_wrist_targets(obs_standby, target_state_20d=bad_vec)

            cfg_rs = api.SafetyConfig(
                mode=api.ExecutionMode.CLOSED_LOOP_SAFE,
                active_arms=("left", "right"),
                ws_min_m=rs_adapter.CANONICAL_BIMANUAL_WS_MIN_M,
                install_signal_handlers=False,
            )
            mock_backend = rs_ros.MockRobotBackend(initial_obs=obs_standby.copy())
            executor = api.SafeMotionExecutor(cfg_rs, backend=mock_backend)
            rs_adapter.register_calibrated_canonical_adapter(executor, api)
            with self.assertRaises(ValueError):
                run_pre_pose(bad_cfg, executor, api, should_stop=lambda: False, signal_reason=lambda: None)
            self.assertEqual(len(mock_backend.published_eef_commands), 0)
            self.assertEqual(len(mock_backend.published_gripper_commands), 0)

            with self.assertRaises(ValueError):
                SyncInferenceClient(bad_cfg, camera_rig=MockCameraRig(), executor=executor, safety_api=api)
            self.assertEqual(len(mock_backend.published_eef_commands), 0)
            self.assertEqual(len(mock_backend.published_gripper_commands), 0)

        # 2) safety_adapter.rot6d_colmajor_to_rotmat must match C1 and reject dtype=object arrays
        obj_rot6d = np.array([1, 0, 0, 0, 1, 0], dtype=object)
        with self.assertRaises(ValueError):
            robot_safety.rot6d_col_major_to_rotmat(obj_rot6d)
        with self.assertRaises(ValueError):
            rs_adapter.rot6d_colmajor_to_rotmat(obj_rot6d)


if __name__ == "__main__":
    unittest.main()
