"""RTC 在双机接口上的离线回归，使用真实 C1 和模拟硬件。"""
from __future__ import annotations

import json
import threading
import time

import httpx
import numpy as np
import pytest

from inference.robot.client import ClientConfig, SyncInferenceClient
from inference.robot.mock_camera import MockCameraRig
from inference.robot.safety_adapter import load_safety_api, register_calibrated_canonical_adapter
from inference.shared.protocol import (
    HealthResponse, InferResponse, decode_infer_request, encode_infer_response,
)
from policy_contract import CANONICAL_TABLE_STATE_FORMAT, EXPECTED_ACTION_SEMANTICS
from robot_posture.rollout_init_pose import DEFAULT_INIT_POSE_JSON, load_rollout_observation
from robot_safety import ExecutionMode, SafeMotionExecutor, SafetyConfig


def _run(tmp_path, *, mode="closed_loop_safe", steps=3, respond=None, k=4):
    api = load_safety_api(allow_fallback=False)
    opts = SafetyConfig(
        mode=ExecutionMode(mode), active_arms=("left", "right"), install_signal_handlers=False,
        command_timeout_s=2., anchor_max_age_s=2.,
    )
    executor = SafeMotionExecutor.from_mock(opts, initial_obs=load_rollout_observation(DEFAULT_INIT_POSE_JSON))
    register_calibrated_canonical_adapter(executor, api)
    start = executor.read_observation()
    requests = []
    health = HealthResponse(
        status="ok", ready=True, busy=False, model_id="test-pi05", checkpoint="local",
        device="cpu", dtype="float32", chunk_size=12, action_dim=20, expected_state_dim=20,
        has_norm_stats=True, action_semantics=EXPECTED_ACTION_SEMANTICS,
        expected_state_format=CANONICAL_TABLE_STATE_FORMAT, server_generation_id="run",
        warmup_done=True, requests_served=0, server_ts_ns=1, rtc_enabled=True,
    )

    def mock_server(request):
        if request.url.path == "/health":
            return httpx.Response(200, json=health.to_dict())
        frame = decode_infer_request(request.content)
        requests.append(frame)
        chunk = np.tile([0., 0., 0., 1., 0., 0., 0., 1., 0., 0.087] * 2, (12, 1)).astype(np.float32)
        chunk[:, 0] = np.arange(1, 13) * 0.001
        reply = InferResponse(
            frame_seq=frame.frame_seq, request_id=frame.request_id, model_id=health.model_id,
            server_ts_ns=1, chunk=chunk, infer_ms=1., decode_ms=0., has_norm_stats=True,
            action_semantics=EXPECTED_ACTION_SEMANTICS, server_generation_id="run",
            rtc_applied=frame.rtc_prefix is not None,
        )
        if respond:
            respond(frame, reply, executor)
        return httpx.Response(200, content=encode_infer_response(reply))

    cfg = ClientConfig(
        mode=mode, active_arms=opts.active_arms, steps=steps, hz=20, k_exec=k,
        server_url="http://test", token="offline", T_base_from_table=np.eye(4),
        rtc_enabled=True, install_signal_handlers=False, log_dir=tmp_path,
    )
    with httpx.Client(transport=httpx.MockTransport(mock_server)) as http:
        result = SyncInferenceClient(
            cfg, camera_rig=MockCameraRig(), executor=executor, safety_api=api, http_client=http
        ).run()
    return result, requests, start, executor.backend


def test_overlap_uses_new_camera_anchor_and_does_not_replay_consumed_targets(tmp_path):
    result, packets, start, backend = _run(tmp_path)
    assert not result.estopped, result.stop_reason
    assert len(packets) == result.steps_completed == 3
    assert packets[0].rtc_prefix is None
    for packet in packets[1:]:
        assert 0 < packet.rtc_delay < 4
        assert packet.rtc_prefix is not None
        # 每一步相对指尖的移动量是 1 mm。旧动作块对应的剩余位移须相对新起点。
        assert packet.rtc_prefix[0, 0] == pytest.approx(0.001, abs=1e-6)
    xyz = [r["pos_left_in_robot"] for r in backend.published_eef_commands]
    assert len(xyz) == len(backend.published_gripper_commands) == 12
    np.testing.assert_allclose(np.linalg.norm(xyz - start.left_pos, axis=1), np.arange(1, 13) / 1000, atol=2e-6)



def test_clipped_overlap_invalidates_the_prediction_and_takes_fresh_observation(tmp_path):
    def jump(frame, reply, executor):
        if frame.frame_seq == 1:
            reply.chunk[3, 0] = 0.030

    result, packets, _, backend = _run(tmp_path, steps=2, respond=jump)
    assert not result.estopped, result.stop_reason
    assert result.steps_completed == 2
    assert len(backend.published_eef_commands) == 8
    assert [p.frame_seq for p in packets] == [1, 2, 3]
    assert packets[1].rtc_prefix is not None
    assert packets[2].rtc_prefix is None
    steps = [json.loads(line) for line in result.log_path.read_text().splitlines()]
    assert [s["frame_seq"] for s in steps if s["event"] == "step"] == [1, 3]
    assert any(s["event"] == "rtc_discard" and s["frame_seq"] == 2 for s in steps)



@pytest.mark.parametrize("failure", ["no_ack", "restart", "timeout"])
def test_prefetch_failure_stops_active_tail_before_end(tmp_path, failure):
    def fail(frame, reply, executor):
        if frame.frame_seq == 1:
            # 预留多个正在执行的动作，故障时至少还有一拍未下发。
            time.sleep(0.18)
        elif failure == "no_ack":
            reply.rtc_applied = False
        elif failure == "restart":
            reply.server_generation_id = "restarted"
        else:
            raise TimeoutError("offline network lost")

    summary, packets, _, backend = _run(tmp_path, steps=2, k=6, respond=fail)
    assert len(packets) == 2 and summary.estopped
    assert len(backend.published_eef_commands) < 6
    assert "rtc_prefetch_failed" in summary.stop_reason

