"""单条录制轨迹与统一起手仿真。"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from embodiment_specs import VALID_ARM_SIDES, autolife_wrist_to_canonical
from relative_pose import compute_local_delta_se3
from robot_posture.rollout_init_pose import (
    DEFAULT_INIT_POSE_JSON,
    load_rollout_init_pose_json,
)


def test_single_episode_replay_uses_fixed_full_open_start_and_local_actions() -> None:
    from verification.trajectory_replay import simulate

    step = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.086]
    first = np.tile(step * 2, (2, 1))
    first[:, 0] = [0.002, 0.004]
    first[:, 11] = [-0.001, -0.002]
    tail = first[:1].copy()
    expected_input = np.vstack([first, tail])
    result = simulate([first, tail], init_pose_json=DEFAULT_INIT_POSE_JSON, hz=10.0)
    np.testing.assert_array_equal(np.vstack([first, tail]), expected_input)
    assert result.stop_reason is None
    assert len(result.frames) == 4
    init = load_rollout_init_pose_json(DEFAULT_INIT_POSE_JSON)
    for hand, delta in zip(VALID_ARM_SIDES, ([0.002, 0, 0], [0, -0.001, 0]), strict=True):
        start = result.frames[0][hand]
        np.testing.assert_allclose(np.degrees(start["q_rad"]), init["arm_rest_deg"][hand], atol=1e-10, rtol=0)
        assert start["motor_deg"] == 0.0 and start["gripper_01"] == 1.0
        tools = [autolife_wrist_to_canonical(f[hand]["T_wrist"], hand) for f in result.frames]
        for a, b in pairwise(tools):
            np.testing.assert_allclose(compute_local_delta_se3(a, b)[:3, 3], delta, atol=1e-5)


def test_recorded_replay_uses_inference_wrist_step() -> None:
    from verification.trajectory_replay import simulate

    move = np.array([[0., 0., 0., 1., 0., 0., 0., 1., 0., 0.086] * 2])
    for requested, distance, clamps in [(0.020, 0.020, 0), (0.030, 0.025, 1)]:
        move[0, 0] = requested
        result = simulate([move], hz=10)
        assert result.stop_reason is None
        assert result.clamped_steps == clamps
        start, end = (frame["left"]["T_wrist"] for frame in result.frames)
        np.testing.assert_allclose(np.linalg.norm(end[:3, 3] - start[:3, 3]), distance, atol=1e-5)


def test_recorded_rotation_uses_rollout_limit_and_angular_speed_budget() -> None:
    from se3_math import axis_angle_to_rotmat, geodesic_angle_deg, rotmat_to_rot6d_col_major
    from verification.trajectory_replay import simulate

    move = np.array([[0., 0., 0., 1., 0., 0., 0., 1., 0., 0.087] * 2])
    for hz, requested, expected, clamps in [(10, 6, 6, 0), (10, 8, 6.5, 1), (20, 6, 4.5, 1)]:
        move[0, 3:9] = rotmat_to_rot6d_col_major(axis_angle_to_rotmat([1, 0, 0], np.radians(requested)))
        result = simulate([move], hz=hz)
        assert result.stop_reason is None
        assert result.clamped_steps == clamps
        start, end = result.actual["left"]
        np.testing.assert_allclose(geodesic_angle_deg(start[:3, :3], end[:3, :3]), expected, atol=1e-4)


def test_recorded_replay_accepts_controller_full_open_and_rejects_partial(tmp_path) -> None:
    import json
    import pytest
    from gripper_mapping import DEFAULT_AUTOLIFE_GRIPPER_MAPPER as gripper
    from verification.trajectory_replay import simulate

    snapshot = json.loads(DEFAULT_INIT_POSE_JSON.read_text())
    path = tmp_path / "pose.json"
    hold = np.array([[0., 0., 0., 1., 0., 0., 0., 1., 0., 0.0875] * 2])
    for side in VALID_ARM_SIDES:
        snapshot["stage5_observation"][side + "_gripper_01"] = gripper.motor_deg_to_01(10.0)
        snapshot["raw_joints_msg"][side + "_gripper_state"]["position"] = [10.0]
    path.write_text(json.dumps(snapshot))
    result = simulate([hold], init_pose_json=path, hz=10)
    assert result.stop_reason is None
    for side in VALID_ARM_SIDES:
        assert result.frames[0][side]["motor_deg"] == pytest.approx(10.0)

    snapshot["stage5_observation"]["right_gripper_01"] = gripper.motor_deg_to_01(180.0)
    snapshot["raw_joints_msg"]["right_gripper_state"]["position"] = [180.0]
    path.write_text(json.dumps(snapshot))
    with pytest.raises(ValueError, match="必须双爪全开"):
        simulate([hold], init_pose_json=path, hz=10)


def test_terminal_and_chunk_boundary_feedback_preserve_safety_stop() -> None:
    from verification.trajectory_replay import simulate

    hold = np.array([[0., 0., 0., 1., 0., 0., 0., 1., 0., 0.086] * 2])
    move = hold.copy()
    move[0, 0] = 0.014
    for sequence in ([move], [move, hold]):
        result = simulate(sequence, hz=100)
        assert result.stop_reason and "Overspeed E-Stop" in result.stop_reason
        assert len(result.frames) == 2
        assert len(result.planned["left"]) == 1 + len(sequence)


def test_replay_uses_only_selected_recorded_actions_from_the_same_fixed_start(tmp_path) -> None:
    import json

    from verification.trajectory_replay.__main__ import main

    from tests.policy.data_pipeline.test_umi_strip import (
        _make_synthetic_umi_ego_dataset,
    )

    data = tmp_path / "dataset"
    left, right = _make_synthetic_umi_ego_dataset(data, ep_lengths=(3, 12))
    for name in ("pi05_chunk_anchored_stats.json", "stats.json"):
        (data / "meta" / name).unlink()

    out = tmp_path / "replay"
    result = main(["--dataset", str(data), "--episode", "1", "--out-dir", str(out), "--no-video"])
    report = json.loads((out / "report.json").read_text())
    assert result == (2 if report["stop_reason"] else 0)
    assert report["episode_count"] == 2 and report["episode_index"] == 1
    assert report["safety_max_step_m"] == 0.025
    assert report["safety_max_rot_deg"] == 6.5
    assert report["safety_max_gripper_step_01"] == 0.15
    assert report["clamped_steps"] <= report["wrist_clamped_steps"] + report["gripper_clamped_steps"]
    assert report["requested_steps"] == report["planned_steps"] == 11
    assert not (out / "replay.mp4").exists()
    initial = load_rollout_init_pose_json(DEFAULT_INIT_POSE_JSON)
    with np.load(out / "trajectory.npz") as paths:
        for side, original in zip(VALID_ARM_SIDES, (left[1], right[1]), strict=True):
            goal = paths[f"goal_{side}"]
            start = autolife_wrist_to_canonical(initial["measured_T_wrist"][side], side)
            np.testing.assert_allclose(goal[0], start, atol=1e-5)
            for (a, b), (u, v) in zip(pairwise(original), pairwise(goal), strict=True):
                np.testing.assert_allclose(compute_local_delta_se3(u, v), compute_local_delta_se3(a, b), atol=1e-7)
