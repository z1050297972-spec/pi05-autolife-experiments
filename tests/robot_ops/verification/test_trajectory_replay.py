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
