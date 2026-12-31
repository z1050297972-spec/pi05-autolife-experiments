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
from inference.robot.shm_camera import VirtualizingCameraRig
from inference.robot.safety_adapter import load_safety_api, register_calibrated_canonical_adapter
from inference.shared.protocol import (
    HealthResponse, InferResponse, decode_infer_request, encode_infer_response,
)
from policy_contract import CANONICAL_TABLE_STATE_FORMAT, EXPECTED_ACTION_SEMANTICS
from robot_posture.rollout_init_pose import DEFAULT_INIT_POSE_JSON, load_rollout_observation
from robot_safety import ExecutionMode, SafeMotionExecutor, SafetyConfig


def _run(tmp_path, *, mode="closed_loop_safe", steps=3, respond=None, k=4, settle=0., timeout=2.,
         rtc=True, robot=None, hz=20, adaptive_substeps=False, camera=None, save_frames=False, video_fps=0,
         embodiment_config_path=None):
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
        save_frames=save_frames, virtual_camera=isinstance(camera, VirtualizingCameraRig), video_fps=video_fps,
        embodiment_config_path=embodiment_config_path,
        post_chunk_settle_s=settle, install_signal_handlers=False, log_dir=tmp_path,
    )
    with httpx.Client(transport=httpx.MockTransport(mock_server)) as http:
        result = SyncInferenceClient(
            cfg, camera_rig=camera or MockCameraRig(), executor=executor, safety_api=api, http_client=http
        ).run()
    return result, requests, start, executor.backend


def test_continuous_video_covers_execution_between_inference_requests(tmp_path):
    import cv2
    from inference.shared.frame_header import CAMERA_NAMES

    result, requests, _, backend = _run(tmp_path, steps=1, rtc=False, k=5, hz=10, video_fps=10)
    assert not result.stop_reason and len(requests) == 1
    assert len(backend.published_eef_commands) == 5
    folder = tmp_path / "videos"
    timeline = [json.loads(line) for line in (folder / "timeline.jsonl").read_text().splitlines()]
    assert len(timeline) >= 3
    assert timeline[-1]["monotonic_ns"] - timeline[0]["monotonic_ns"] >= 180_000_000
    end = json.loads(result.log_path.read_text().splitlines()[-1])
    for name in CAMERA_NAMES:
        with (folder / f"{name}.mjpg").open("rb") as stream:
            for row in timeline:
                frame = row["frames"][name]
                assert stream.tell() == frame["offset"]
                packet = np.frombuffer(stream.read(frame["size"]), dtype=np.uint8)
                assert cv2.imdecode(packet, cv2.IMREAD_COLOR).shape == (480, 640, 3)
                assert frame["ts_ns"] > 0
        assert end["video"]["counts"][name] == len(timeline)
    assert not (tmp_path / "frames").exists()

    import av
    from inference.workstation.rollout_report import build_report
    report = build_report(tmp_path)
    assert report["missing_model_frames"] == [1]
    assert report["session_id"] == requests[0].request_id.removesuffix("-000001")
    assert report["frames"][0]["published"] == 5
    assert 0 <= report["frames"][0]["video_time_s"] < .4
    assert report["session_id"] in (tmp_path / "index.html").read_text()
    for name in CAMERA_NAMES:
        with av.open(str(tmp_path / report["videos"][name])) as container:
            decoded = list(container.decode(video=0))
            assert len(decoded) == len(timeline)
            times = [(r["monotonic_ns"] - timeline[0]["monotonic_ns"]) / 1e9 for r in timeline]
            np.testing.assert_allclose([frame.time for frame in decoded], times, atol=.002)


def test_inference_failure_preserves_native_and_model_views_from_the_same_capture(tmp_path):
    import cv2

    class Remap:
        def remap_all(self, images):
            return {cam: 255 - image for cam, image in images.items()}

    def timeout(frame, reply, executor):
        raise TimeoutError("offline link lost")

    camera = VirtualizingCameraRig(MockCameraRig(), Remap())
    result, packets, _, backend = _run(tmp_path, camera=camera, save_frames=True, respond=timeout)
    assert result.estopped and not backend.published_eef_commands
    log = [json.loads(line) for line in result.log_path.read_text().splitlines()]
    assert not any(row["event"] in ("prediction", "plan", "step") for row in log)
    capture = next(row for row in log if row["event"] == "capture")
    expected = MockCameraRig().capture_native_bgr().bgr_images
    assert capture["camera_timestamps_ns"] == packets[0].camera_timestamps_ns
    for cam, original in expected.items():
        native = cv2.imread(str(tmp_path / capture["native_frames"][cam]))
        np.testing.assert_array_equal(native, original)
        model = cv2.imread(str(tmp_path / capture["saved_frames"][cam]))
        assert model.shape == (224, 224, 3)
        assert cv2.absdiff(model, packets[0].images[cam][:, :, ::-1]).mean() < 3
    assert log[-1]["event"] == "session_end" and log[-1]["frame_sets_written"] == 1
    from inference.workstation.rollout_report import build_report
    report = build_report(tmp_path)
    assert report["frames"][0]["native_frames"] == capture["native_frames"]
    assert report["frames"][0]["saved_frames"] == capture["saved_frames"]
    assert report["missing_model_frames"] == [1]


def test_preflight_failure_keeps_session_identity_without_starting_video(tmp_path):
    result, packets, _, _ = _run(tmp_path, camera=MockCameraRig(synthetic_age_ms=999), video_fps=10)
    assert result.estopped and not packets and not (tmp_path / "videos").exists()
    log = [json.loads(line) for line in result.log_path.read_text().splitlines()]
    assert [row["event"] for row in log] == ["session_start", "estop", "session_end"]
    assert log[0]["session_id"] and log[0]["model_id"] == "test-pi05"
    assert log[1]["reason"].startswith("camera_health_failed")
    assert log[-1]["stop_reason"] == result.stop_reason


def test_capture_is_retained_if_state_encoding_fails(tmp_path):
    result, packets, _, backend = _run(tmp_path, save_frames=True, embodiment_config_path=tmp_path / "missing.yaml")
    assert result.estopped and not packets and not backend.published_eef_commands
    log = [json.loads(line) for line in result.log_path.read_text().splitlines()]
    capture = next(row for row in log if row["event"] == "capture")
    assert capture["state_f32"] is None
    assert capture["anchor_obs"]["ts_ns"] > 0
    assert len(capture["native_frames"]) == 3
    assert all((tmp_path / name).is_file() for name in capture["native_frames"].values())


def test_slow_media_storage_drops_snapshots_without_stalling_inference(tmp_path, monkeypatch):
    import cv2

    release = threading.Event()
    original = cv2.imwrite

    def busy_disk(*args):
        assert release.wait(5), "Inference waited for a blocked disk"
        return original(*args)

    def unblock(frame, reply, executor):
        if frame.frame_seq == 6:
            release.set()

    monkeypatch.setattr(cv2, "imwrite", busy_disk)
    result, packets, _, _ = _run(tmp_path, mode="dry_run", rtc=False, steps=6, save_frames=True, respond=unblock)
    assert result.steps_completed == len(packets) == 6
    records = [json.loads(line) for line in result.log_path.read_text().splitlines()]
    missing = [r["frame_seq"] for r in records if r["event"] == "frame_error" and r["reason"] == "queue_full"]
    assert missing == [5, 6]
    assert records[-1]["frame_sets_dropped"] == 2
    assert records[-1]["frame_sets_written"] == 4
    assert not any("saved_frames" in r for r in records if r.get("frame_seq") in missing)


def test_failed_image_write_preserves_logging_estop_and_correct_frame(tmp_path, monkeypatch):
    import cv2

    monkeypatch.setattr(cv2, "imwrite", lambda *args: False)
    result, _, _, _ = _run(tmp_path, rtc=False, steps=1, k=1, save_frames=True)
    assert result.estopped and result.stop_reason.startswith("logger_step_failed:")
    log = [json.loads(line) for line in result.log_path.read_text().splitlines()]
    assert any(r["event"] == "estop" and r["frame_seq"] == 1 for r in log)
    assert log[-1]["estopped"] and log[-1]["frame_sets_failed"] == 1


def test_reused_log_directory_does_not_mix_sessions_or_overwrite_old_frames(tmp_path):
    first, _, _, _ = _run(tmp_path, mode="dry_run", rtc=False, steps=1, save_frames=True)
    first_log = first.log_path.read_bytes()
    second, _, _, _ = _run(tmp_path, mode="dry_run", rtc=False, steps=1, save_frames=True)
    assert first.log_path.read_bytes() == first_log
    assert first.log_path.parent != second.log_path.parent
    assert (second.log_path.parent / "native/step_000001_head.png").is_file()


def test_report_shows_missing_video_samples_even_when_all_three_mp4s_exist(tmp_path):
    import cv2
    from inference.shared.frame_header import CAMERA_NAMES
    from inference.workstation.rollout_report import build_report

    folder = tmp_path / "videos"
    folder.mkdir()
    ok, packet = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))
    assert ok
    samples = {}
    for name in CAMERA_NAMES:
        (folder / f"{name}.mjpg").write_bytes(packet.tobytes())
        samples[name] = {"offset": 0, "size": len(packet), "ts_ns": 123}
    (folder / "timeline.jsonl").write_text(json.dumps({"monotonic_ns": 123, "frames": samples}) + "\n")
    (tmp_path / "session.jsonl").write_text(
        '{"event":"session_start","session_id":"read_only","video_fps":10}\n'
        '{"event":"session_end","video":{"missed":0,"errors":2}}\n'
    )
    report = build_report(tmp_path)
    assert len(report["videos"]) == 3
    assert any("2" in text and "video" in text for text in report["issues"])

    with (folder / "timeline.jsonl").open("a") as timeline:
        timeline.write('{"monotonic_ns":')
    recovered = build_report(tmp_path)
    assert len(recovered["videos"]) == 3
    assert any("timeline.jsonl" in text for text in recovered["issues"])


def test_report_waits_for_last_model_write_and_isolates_broken_files(tmp_path):
    from inference.workstation.rollout_report import build_report

    result, requests, _, _ = _run(tmp_path, mode="dry_run", rtc=False, steps=3)
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "step_000001.npz").touch()
    np.savez(folder / "step_000002.npz", request_id="other-000002")
    records = [json.loads(line) for line in result.log_path.read_text().splitlines()]
    last = next(
        r for r in records if r["event"] == "prediction" and r["frame_seq"] == 3
    )
    tmp = folder / "step_000003.part"
    with tmp.open("wb") as fh:
        np.savez(fh, request_id=requests[2].request_id, frame_seq=3, client_ts_ns=requests[2].client_ts_ns,
                 chunk=last["chunk"])
    writer = threading.Timer(.1, tmp.replace, args=(tmp.with_suffix(".npz"),))
    writer.start()
    try:
        report = build_report(tmp_path)
    finally:
        writer.join()
    assert report["missing_model_frames"] == [1, 2]
    assert report["frames"][2]["model"] == "model/step_000003.npz"
    assert any("invalid model log" in issue for issue in report["issues"])
    assert any("model log mismatch" in issue for issue in report["issues"])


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

    capture = next(row for row in log if row["event"] == "capture")
    prediction = next(row for row in log if row["event"] == "prediction")
    plan = next(row for row in log if row["event"] == "plan")
    assert all(row["request_id"] == packets[0].request_id for row in (capture, prediction, plan, record))
    np.testing.assert_array_equal(capture["anchor_obs"]["left_pos"], start.left_pos)
    np.testing.assert_array_equal(capture["state_f32"], packets[0].state)
    assert np.shape(prediction["chunk"]) == (12, 20)
    assert prediction["chunk"][-1][0] == 100
    assert plan["source_ticks"] == [0, 5, 8]
    np.testing.assert_allclose(np.array(plan["execution_chunk"])[:, 9] * 1000, gaps, atol=1e-4)
    assert record["safety_report"]["step_results"][-1]["eef_payload"] == backend.published_eef_commands[-1]
    ticks = [row for row in log if row["event"] == "control"]
    assert [row["step_index"] for row in ticks] == list(range(8))
    assert [row["result"]["eef_payload"] for row in ticks] == backend.published_eef_commands
    assert [row["result"]["gripper_payload"] for row in ticks] == backend.published_gripper_commands
    np.testing.assert_array_equal(ticks[0]["observation"]["left_pos"], start.left_pos)
    np.testing.assert_allclose(ticks[1]["observation"]["left_pos"], wrist[0])
    np.testing.assert_allclose(ticks[1]["targets"]["left"]["pos"], wrist[1])
    assert ticks[1]["diagnostics"]["left"]["coupled_clamped"] is False
    assert "offline" not in result.log_path.read_text()


def test_dynamic_e_state_and_reanchored_rtc_use_the_same_contact_points(tmp_path):
    from inference.robot.state_encoder import observation_to_state_vector
    from robot_safety import make_default_safe_observation

    obs = make_default_safe_observation()
    cfg = SafetyConfig(mode=ExecutionMode.CLOSED_LOOP_SAFE, active_arms=("left", "right"),
                       dynamic_e=True, install_signal_handlers=False, command_timeout_s=2.)
    robot = SafeMotionExecutor.from_mock(cfg, initial_obs=obs)

    def close(frame, reply, executor):
        if frame.frame_seq == 1:
            with pytest.raises(RuntimeError, match="bound"):
                register_calibrated_canonical_adapter(
                    executor, load_safety_api(allow_fallback=False), reference="distal_tip",
                )
        reply.chunk[:, 0] = 0.
        reply.chunk[:, 9] = [.066, .060] + [.055] * 10
        reply.chunk[:, 19] = .072

    result, frames, _, backend = _run(tmp_path, steps=2, robot=robot, k=2, hz=10,
                                      respond=close, rtc=True, adaptive_substeps=True)
    assert result.steps_completed == len(frames) == 2 and not result.stop_reason
    np.testing.assert_allclose(frames[0].state, observation_to_state_vector(
        obs, T_base_from_table=np.eye(4), dynamic_e=True,
    ), atol=1e-7)
    assert frames[1].rtc_delay == 1 and frames[1].state[9] == pytest.approx(.066)
    np.testing.assert_allclose(frames[1].state[:9], frames[0].state[:9], atol=1e-7)
    np.testing.assert_allclose(frames[1].rtc_prefix[0, :3], 0., atol=1e-7)
    assert backend.published_eef_commands[-1]["pos_left_in_robot"][0] < obs.left_pos[0]
    assert json.loads(result.log_path.read_text().splitlines()[0])["dynamic_e"] is True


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
    dropped = next(r for r in steps if r["event"] == "prediction" and r["frame_seq"] == 2)
    np.testing.assert_array_equal(dropped["rtc_prefix"], packets[1].rtc_prefix)
    assert not any(r["event"] == "control" and r["frame_seq"] == 2 for r in steps)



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
    rows = [json.loads(line) for line in summary.log_path.read_text().splitlines()]
    failed = next(r for r in rows if r["event"] == "estop" and r["frame_seq"] == 2)
    assert failed["request_id"] == packets[1].request_id
    if failure == "timeout":
        sent = next(r for r in rows if r["event"] == "rtc_request" and r["frame_seq"] == 2)
        np.testing.assert_array_equal(sent["rtc_prefix"], packets[1].rtc_prefix)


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


def test_shadow_mode_exercises_rtc_without_any_motion(tmp_path, caplog):
    caplog.set_level("INFO", logger="inference.client")
    result, packets, _, backend = _run(tmp_path, mode="dry_run", steps=2)
    assert result.steps_completed == 2 and not result.estopped
    assert packets[0].rtc_prefix is None and packets[1].rtc_prefix is not None
    assert not backend.published_eef_commands and not backend.published_gripper_commands
    records = [json.loads(line) for line in result.log_path.read_text().splitlines()]
    assert [(r["rtc_applied"], r["rtc_offset"]) for r in records if r["event"] == "step"] == [
        (False, 0), (True, packets[1].rtc_delay)
    ]
    assert "rtc_enabled=True server_rtc_enabled=True" in caplog.text
    assert "rtc_applied=False rtc_offset=0" in caplog.text
    assert f"rtc_applied=True rtc_offset={packets[1].rtc_delay}" in caplog.text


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
