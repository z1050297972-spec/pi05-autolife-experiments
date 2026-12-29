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


def _run(tmp_path, *, mode="closed_loop_safe", steps=3, respond=None, k=4, settle=0., timeout=2.,
         rtc=True, robot=None, hz=20, adaptive_substeps=False):
    api = load_safety_api(allow_fallback=False)
    opts = SafetyConfig(
        mode=ExecutionMode(mode), active_arms=("left", "right"), install_signal_handlers=False,
        command_timeout_s=timeout, anchor_max_age_s=2.,
    )
    executor = robot or SafeMotionExecutor.from_mock(opts, initial_obs=load_rollout_observation(DEFAULT_INIT_POSE_JSON))
    register_calibrated_canonical_adapter(executor, api)
    start = executor.read_observation() if robot is None else None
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
        mode=mode, active_arms=opts.active_arms, steps=steps, hz=hz, k_exec=k,
        server_url="http://test", token="offline", T_base_from_table=np.eye(4),
        rtc_enabled=rtc, adaptive_substeps=adaptive_substeps,
        post_chunk_settle_s=settle, install_signal_handlers=False, log_dir=tmp_path,
    )
    with httpx.Client(transport=httpx.MockTransport(mock_server)) as http:
        result = SyncInferenceClient(
            cfg, camera_rig=MockCameraRig(), executor=executor, safety_api=api, http_client=http
        ).run()
    return result, requests, start, executor.backend


def test_adaptive_sync_executes_only_selected_targets_and_all_their_substeps(tmp_path):
    from gripper_mapping import DEFAULT_AUTOLIFE_GRIPPER_MAPPER as mapper
    from inference.configs import DEFAULT_ROBOT_CONFIG_PATH
    from inference.robot.client import parse_client_args

    argv = ["--config", str(DEFAULT_ROBOT_CONFIG_PATH)]
    defaults, _ = parse_client_args(argv)
    assert defaults.adaptive_substeps is True
    assert parse_client_args([*argv, "--no-adaptive-substeps"])[0].adaptive_substeps is False

    def grasp(frame, reply, executor):
        reply.chunk[:2, 0] = [.030, .042]
        reply.chunk[:2, 9] = [.060, .075]
        reply.chunk[2:, 0] = 100

    result, packets, start, backend = _run(
        tmp_path, steps=1, respond=grasp, rtc=False, k=2, hz=10, adaptive_substeps=defaults.adaptive_substeps,
    )
    assert not result.stop_reason and result.steps_completed == len(packets) == 1
    commands = backend.published_gripper_commands
    assert len(commands) == len(backend.published_eef_commands) == 8
    gaps = [mapper.motor_deg_to_opening_mm(c["left_gripper_target_joints_position"][0]) for c in commands]
    np.testing.assert_allclose(gaps, [84, 78, 72, 66, 60, 65, 70, 75], atol=1e-4)
    wrist = np.array([c["pos_left_in_robot"] for c in backend.published_eef_commands])
    np.testing.assert_allclose(np.linalg.norm(wrist[[4, 7]] - start.left_pos, axis=1), [.030, .042], atol=1e-6)
    log = [json.loads(line) for line in result.log_path.read_text().splitlines()]
    record = next(row for row in log if row["event"] == "step")
    assert record["source_ticks"] == [0, 5, 8]
    assert record["safety_report"]["clamped_steps"] == 0
    assert record["safety_report"]["executed_steps"] == 8


def test_adaptive_sync_respects_last_gripper_command_with_lagging_feedback(tmp_path):
    from gripper_mapping import DEFAULT_AUTOLIFE_GRIPPER_MAPPER as mapper

    start = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    start.left_gripper_01 = mapper.opening_mm_to_01(70.)
    cfg = SafetyConfig(mode=ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"),
                       install_signal_handlers=False, command_timeout_s=2.)
    robot = SafeMotionExecutor.from_mock(cfg, initial_obs=start, tracking_alpha=.5)

    def reverse(frame, reply, executor):
        reply.chunk[0, 9] = .063 if frame.frame_seq == 1 else .0735

    result, _, _, backend = _run(tmp_path, steps=2, respond=reverse, k=1, hz=10, robot=robot,
                                 rtc=False, adaptive_substeps=True)
    assert result.steps_completed == 2 and not result.stop_reason
    gaps = [mapper.motor_deg_to_opening_mm(c["left_gripper_target_joints_position"][0])
            for c in backend.published_gripper_commands]
    np.testing.assert_allclose(gaps, [63, 68.25, 73.5], atol=1e-4)


def test_closing_gripper_never_reopens_to_replay_lagging_feedback(tmp_path):
    from gripper_mapping import DEFAULT_AUTOLIFE_GRIPPER_MAPPER as mapper

    start = load_rollout_observation(DEFAULT_INIT_POSE_JSON)
    start.left_gripper_01 = mapper.opening_mm_to_01(70.)
    cfg = SafetyConfig(mode=ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"),
                       install_signal_handlers=False, command_timeout_s=2.)
    robot = SafeMotionExecutor.from_mock(cfg, initial_obs=start, tracking_alpha=.05)

    def close(frame, reply, executor):
        reply.chunk[0, 9] = (.063, .0565, .053)[frame.frame_seq-1]

    result, _, _, backend = _run(tmp_path, steps=3, respond=close, k=1, hz=10, robot=robot,
                                 rtc=False, adaptive_substeps=True)
    assert result.steps_completed == 3 and not result.stop_reason
    gaps = [mapper.motor_deg_to_opening_mm(c["left_gripper_target_joints_position"][0])
            for c in backend.published_gripper_commands]
    assert np.all(np.diff([70., *gaps]) <= 1e-7)
    feedback = 70.
    for gap in gaps:
        assert abs(gap - feedback) <= 7.417
        feedback += .05 * (gap - feedback)


def test_substeps_project_float32_grips_into_custom_command_range():
    from gripper_mapping import AutolifeGripperConfig, AutolifeGripperRangeMapper
    from robot_safety import ActionChunkInput

    mapper = AutolifeGripperRangeMapper(AutolifeGripperConfig(10., 360., 5., ((10., .09), (360., .01))))
    cfg = SafetyConfig(active_arms=("left", "right"), install_signal_handlers=False)
    api = load_safety_api(allow_fallback=False)
    with SafeMotionExecutor.from_mock(cfg, gripper_mapper=mapper) as executor:
        register_calibrated_canonical_adapter(executor, api, gripper_mapper=mapper)
        raw = np.array([[0., 0., 0., 1., 0., 0., 0., 1., 0., .01] * 2], dtype=np.float32)
        raw[0, 19] = .006
        chunk = ActionChunkInput(1, executor.read_observation(), raw, EXPECTED_ACTION_SEMANTICS)
        request, ticks = executor.plan_substeps(chunk, hz=10, k_exec=1)
        np.testing.assert_allclose(request.raw_chunk[-1, [9, 19]], [.01, .01])
        report = executor.execute_chunk(request, k_exec=ticks[-1], hz=10)
        assert not report.aborted and not report.clamped_steps and not report.published_steps


def test_adaptive_rtc_counts_original_targets_and_resumes_from_consumed_prefix(tmp_path):
    from gripper_mapping import DEFAULT_AUTOLIFE_GRIPPER_MAPPER as mapper

    def grasp(frame, reply, executor):
        if frame.frame_seq == 1:
            time.sleep(.15)
            reply.chunk[:2, 9] = [.087, .075]
        else:
            # 已经执行的前缀以实际下发值为准，模型重新预测的首行必须跳过。
            reply.chunk[:3, 9] = [.020, .070, .065]

    result, packets, start, backend = _run(
        tmp_path, steps=2, respond=grasp, k=2, hz=10, adaptive_substeps=True,
    )
    assert result.steps_completed == len(packets) == 2 and not result.stop_reason
    assert packets[1].rtc_delay == 1
    assert packets[1].rtc_prefix[0, 9] == pytest.approx(.075)
    gaps = [mapper.motor_deg_to_opening_mm(c["left_gripper_target_joints_position"][0])
            for c in backend.published_gripper_commands]
    np.testing.assert_allclose(gaps, [87, 81, 75, 70, 65], atol=1e-4)
    xyz = np.array([c["pos_left_in_robot"] for c in backend.published_eef_commands])
    np.testing.assert_allclose(np.linalg.norm(xyz - start.left_pos, axis=1), [.001, .0015, .002, .003, .004], atol=2e-6)
    records = [json.loads(line) for line in result.log_path.read_text().splitlines()]
    assert [r["source_ticks"] for r in records if r["event"] == "step"] == [[0, 1, 3], [0, 1, 2]]


@pytest.mark.parametrize("bad", ["oversized", "collinear"])
def test_adaptive_plan_rejects_invalid_window_before_first_command(tmp_path, bad):
    def invalid(frame, reply, executor):
        if bad == "oversized":
            reply.chunk[1, 0] = 1e20
        else:
            reply.chunk[1, 3:9] = [1., 0., 0., 1., 1e-7, 0.]

    result, packets, _, backend = _run(tmp_path, steps=1, respond=invalid, k=2, hz=10, adaptive_substeps=True)
    assert result.estopped and result.steps_completed == 0
    assert len(packets) == 1
    assert not backend.published_eef_commands and not backend.published_gripper_commands


def test_stale_by_last_substep_refuses_the_window_before_any_motion():
    from robot_safety import ActionChunkInput

    cfg = SafetyConfig(mode=ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"),
                       install_signal_handlers=False, command_timeout_s=2., anchor_max_age_s=1.)
    with SafeMotionExecutor.from_mock(cfg, initial_obs=load_rollout_observation(DEFAULT_INIT_POSE_JSON)) as executor:
        register_calibrated_canonical_adapter(executor, load_safety_api(allow_fallback=False))
        anchor = executor.read_observation()
        anchor.ts_ns -= 800_000_000
        hold = np.array([[0., 0., 0., 1., 0., 0., 0., 1., 0., .06] * 2])
        chunk = ActionChunkInput(1, anchor, hold, EXPECTED_ACTION_SEMANTICS)
        request, ticks = executor.plan_substeps(chunk, hz=10, k_exec=1)
        assert ticks == (0, 5)
        report = executor.execute_chunk(request, k_exec=ticks[-1], hz=10)
        assert report.aborted and report.chunk_rejected
        assert report.published_steps == 0 and not executor.backend.published_eef_commands


@pytest.mark.parametrize("rtc", [False, True])
def test_adaptive_shadow_preserves_simulated_grip_without_altering_observations(tmp_path, rtc):
    def hold(frame, reply, executor):
        reply.chunk[:, 0] = 0.
        reply.chunk[:, 9] = .070

    result, packets, _, backend = _run(tmp_path, mode="dry_run", steps=3, k=2, hz=10,
                                       adaptive_substeps=True, rtc=rtc, respond=hold)
    assert not result.stop_reason and result.steps_completed == 3
    assert [p.state[9] for p in packets] == pytest.approx([.09, .09, .09])
    records = [json.loads(line) for line in result.log_path.read_text().splitlines()]
    assert [r["source_ticks"] for r in records if r["event"] == "step"] == [[0, 3, 4], [0, 1, 2], [0, 1, 2]]
    assert not backend.published_eef_commands and not backend.published_gripper_commands


def test_rtc_takes_new_photo_instead_of_sending_a_partial_source_action(tmp_path):
    def grasp(frame, reply, executor):
        reply.chunk[:, 9] = .060
        if frame.frame_seq == 1:
            reply.chunk[0, 9] = .087

    result, packets, _, backend = _run(tmp_path, steps=2, respond=grasp, k=2, hz=10, adaptive_substeps=True)
    assert not result.stop_reason and result.steps_completed == 2
    assert len(packets) == 2 and packets[1].rtc_prefix is None
    assert len(backend.published_eef_commands) == 7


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


def test_rtc_shortens_lookahead_for_real_wrist_travel(tmp_path):
    def move(frame, reply, executor):
        if frame.frame_seq == 1:
            time.sleep(0.18)
        reply.chunk[:, 0] *= 5

    result, packets, start, backend = _run(tmp_path, steps=2, k=6, respond=move)
    assert result.steps_completed == 2 and not result.estopped, result.stop_reason
    assert 1 <= packets[1].rtc_delay <= 3
    xyz = np.array([r["pos_left_in_robot"] for r in backend.published_eef_commands])
    np.testing.assert_allclose(np.linalg.norm(xyz - start.left_pos, axis=1), np.arange(1, 13) * .005, atol=2e-6)


@pytest.mark.parametrize("penultimate_deg, expected_delay", [(3, 1), (0, 0)])
def test_rtc_does_not_use_a_six_degree_old_anchor(tmp_path, penultimate_deg, expected_delay):
    from se3_math import axis_angle_to_rotmat, rotmat_to_rot6d_col_major

    cfg = SafetyConfig(mode=ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"),
                       max_rot_deg=6.5, install_signal_handlers=False, command_timeout_s=2.)
    robot = SafeMotionExecutor.from_mock(cfg, initial_obs=load_rollout_observation(DEFAULT_INIT_POSE_JSON))

    def turn(frame, reply, executor):
        if frame.frame_seq == 1:
            time.sleep(.15)
            for i, degrees in enumerate((penultimate_deg, 6), start=2):
                reply.chunk[i, 3:9] = rotmat_to_rot6d_col_major(axis_angle_to_rotmat([1, 0, 0], np.radians(degrees)))

    result, packets, _, backend = _run(tmp_path, steps=2, respond=turn, robot=robot, hz=10)
    assert result.steps_completed == 2 and not result.stop_reason
    assert len(packets) == 2 and packets[1].rtc_delay == expected_delay
    assert len(backend.published_eef_commands) == 8


def test_rtc_refreshes_after_rotation_moves_wrist_beyond_anchor_distance(tmp_path):
    from se3_math import axis_angle_to_rotmat, rotmat_to_rot6d_col_major

    cfg = SafetyConfig(mode=ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"),
                       max_step_m=.025, max_rot_deg=6.5, install_signal_handlers=False, command_timeout_s=2.)
    robot = SafeMotionExecutor.from_mock(cfg, initial_obs=load_rollout_observation(DEFAULT_INIT_POSE_JSON))

    def turn(frame, reply, executor):
        reply.chunk[:, 0] = 0.
        if frame.frame_seq == 1:
            for i, degrees in enumerate((5.9, 10.4), start=2):
                reply.chunk[i, 3:9] = rotmat_to_rot6d_col_major(axis_angle_to_rotmat([0, 1, 0], np.radians(degrees)))

    result, packets, _, backend = _run(tmp_path, steps=2, respond=turn, robot=robot, hz=10)
    assert result.steps_completed == 2 and not result.stop_reason
    assert len(packets) == 2 and packets[1].rtc_prefix is None
    assert len(backend.published_eef_commands) == 8


def test_prefetch_sends_the_same_achievable_gap_as_the_controller(tmp_path):
    def wide(frame, reply, executor):
        reply.chunk[:, 9] = 0.095

    result, packets, _, backend = _run(tmp_path, steps=2, respond=wide)
    assert not result.estopped, result.stop_reason
    assert len(packets) == 2
    assert backend.published_gripper_commands[3]["left_gripper_target_joints_position"] == [10.0]
    np.testing.assert_allclose(packets[1].rtc_prefix[:, 9], 0.0875, atol=1e-7)
    np.testing.assert_allclose(packets[1].rtc_prefix[:, 19], 0.087, atol=1e-7)


def test_clamp_recovery_uses_one_control_tick_instead_of_sync_settling(tmp_path):
    def jump(frame, reply, executor):
        if frame.frame_seq == 1:
            reply.chunk[3, 0] = 0.030

    result, packets, _, backend = _run(tmp_path, steps=2, respond=jump, settle=.45, timeout=.25)
    assert not result.estopped, result.stop_reason
    assert result.steps_completed == 2 and len(packets) == 3
    assert len(backend.published_eef_commands) == 8


def test_initial_read_failure_retains_sync_diagnostic(tmp_path):
    opts = SafetyConfig(mode=ExecutionMode.DRY_RUN, active_arms=("left", "right"), install_signal_handlers=False)
    from robot_safety.mock_backend import MockRobotBackend

    backend = MockRobotBackend(read_only=True)
    backend.inject_read_error(RuntimeError("ROS observation channel closed"))
    executor = SafeMotionExecutor(opts, backend=backend)
    result, packets, _, _ = _run(tmp_path, mode="dry_run", rtc=False, robot=executor)
    assert result.estopped and result.stop_reason.startswith("read_observation_failed:")
    assert not packets


def test_background_inference_overlaps_execution_without_another_ros_writer(tmp_path):
    overlap = threading.Event()

    def observe(frame, reply, executor):
        if frame.frame_seq == 1:
            time.sleep(0.14)
        else:
            # 第二条响应在第一个窗口最后一条指令下发之前不返回。
            backend = executor.backend
            before = len(backend.published_eef_commands)
            until = time.monotonic() + 1
            while len(backend.published_eef_commands) < 5 and time.monotonic() < until:
                time.sleep(0.002)
            if 0 < before < 5 and len(backend.published_eef_commands) == 5:
                overlap.set()

    summary, _, _, backend = _run(tmp_path, steps=2, k=5, respond=observe)
    assert not summary.estopped, summary.stop_reason
    assert overlap.is_set()
    assert len(backend.published_eef_commands) == len(backend.published_gripper_commands) == 10


def test_shadow_mode_exercises_rtc_without_any_motion(tmp_path):
    result, packets, _, backend = _run(tmp_path, mode="dry_run", steps=2)
    assert result.steps_completed == 2 and not result.estopped
    assert packets[0].rtc_prefix is None and packets[1].rtc_prefix is not None
    assert not backend.published_eef_commands and not backend.published_gripper_commands
    records = [json.loads(line) for line in result.log_path.read_text().splitlines()]
    assert [(r["rtc_applied"], r["rtc_offset"]) for r in records if r["event"] == "step"] == [
        (False, 0), (True, packets[1].rtc_delay)
    ]


def test_unusable_remaining_rotation_never_crosses_the_transport(tmp_path):
    def invalid(frame, reply, executor):
        reply.chunk[4, 3:9] = 0.0

    result, packets, _, backend = _run(tmp_path, steps=2, respond=invalid)
    assert result.estopped and result.stop_reason
    assert len(packets) == 1
    assert 0 < len(backend.published_eef_commands) < 4


@pytest.mark.parametrize("max_step_m", [0.015, ClientConfig.max_step_m])
def test_rtc_uses_measured_wrist_even_when_no_step_was_clipped(tmp_path, max_step_m):
    opts = SafetyConfig(
        max_step_m=max_step_m,
        mode=ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"),
        install_signal_handlers=False, command_timeout_s=2., anchor_max_age_s=2.,
    )
    robot = SafeMotionExecutor.from_mock(
        opts, initial_obs=load_rollout_observation(DEFAULT_INIT_POSE_JSON), tracking_alpha=.7,
    )

    def move(frame, reply, executor):
        if frame.frame_seq == 1:
            time.sleep(.075)
            reply.chunk[:4, 0] = [.008, .018, .026, .0329]

    result, packets, _, backend = _run(tmp_path, steps=2, k=4, respond=move, robot=robot)
    assert result.steps_completed == 2 and not result.estopped, result.stop_reason
    assert packets[1].rtc_delay == 1
    assert len(backend.published_eef_commands) == 8
