"""离线碰撞验收。"""

import numpy as np
import pytest

from policy_contract import pack_state_20d_from_se3
from se3_math import make_se3
from verification.mesh_audit.scene import CollisionScene


@pytest.fixture(scope="module")
def scene():
    return CollisionScene()


def sample(left, right, gap=.05):
    return pack_state_20d_from_se3(make_se3(np.eye(3), left), gap, make_se3(np.eye(3), right), gap)


def test_two_grippers_and_finite_table_use_real_moving_meshes(scene):
    states = np.stack([
        sample([.4, .25, .4], [.4, -.25, .4]),
        sample([.4, 0, .4], [.4, .003, .4]),
        sample([.4, .25, 0], [.4, -.25, .4]),
        sample([-.5, .25, 0], [.4, -.25, .4]),
    ])
    hits = scene.check_recorded(states)
    assert {hit["step"] for hit in hits} == {1, 2}
    assert any(hit["step"] == 1 and hit["group"] == "cross_arm" and hit["kind"] == "crossing"
               and "Finger" in hit["link_a"] and "Finger" in hit["link_b"] for hit in hits)
    assert any(hit["step"] == 2 and hit["link_b"] == "table" and hit["kind"] == "crossing"
               for hit in hits)
    for hit in hits:
        assert np.isfinite(hit["point_world_m"]).all()
        assert hit["triangle_a"] is not None or hit["triangle_b"] is not None


def test_fixed_start_uses_every_substep_and_resets_for_next_episode(scene):
    from gripper_mapping import DEFAULT_AUTOLIFE_MAX_OPEN_M
    from policy_contract import pack_bimanual_action_20d
    from verification.mesh_audit.replay import FixedStartReplay

    replay = FixedStartReplay(scene)
    row = pack_bimanual_action_20d(np.eye(4), .05, np.eye(4), .05)
    actions = np.stack([row, row])
    first = replay.run(actions)
    second = replay.run(actions)
    for trace in (first, second):
        assert trace.complete and not trace.clamped_steps
        assert len(trace.frames) == len(trace.source_frames) > 2
        assert trace.source_frames[0] == 0 and trace.source_frames[-1] == 1
        assert np.all(np.diff(trace.source_frames) > 0)
        for side in ("left", "right"):
            assert trace.frames[0][side]["gap_cm"] == pytest.approx(DEFAULT_AUTOLIFE_MAX_OPEN_M * 100)
            assert trace.frames[-1][side]["gap_cm"] == pytest.approx(5.)
    assert not scene.check_robot(first.frames, replay.init)


def test_recorded_table_origin_is_measured_from_left_corner(scene):
    states = np.stack([sample([.4, 0, .4], [.4, -.8, 0])])
    assert not scene.check_recorded(states)
    assert any(h["link_b"] == "table" for h in scene.check_recorded(states, origin_from_left_mm=100.))
    with pytest.raises(ValueError):
        scene.check_recorded(states, origin_from_left_mm=1500.)


def test_infeasible_ik_cannot_count_as_a_faithful_replay(scene):
    from policy_contract import pack_bimanual_action_20d
    from verification.mesh_audit.replay import FixedStartReplay

    replay = FixedStartReplay(scene)
    tip = replay.wr0["left"] @ replay.tools["left"]
    up = make_se3(np.eye(3), tip[:3, :3].T @ [0, 0, .004])
    actions = np.stack([pack_bimanual_action_20d(up, .09, np.eye(4), .09)] * 92
                       + [pack_bimanual_action_20d(np.eye(4), .09, np.eye(4), .09)])
    trace = replay.run(actions)
    assert not trace.faithful
    assert trace.max_ik_rot_deg > .1 or not trace.complete or trace.clamped_steps


def test_replay_uses_configured_opening_curve_for_adapter_and_backend():
    from dataclasses import replace
    from gripper_mapping import AutolifeGripperRangeMapper
    from policy_contract import pack_bimanual_action_20d
    from verification.e2e_sim import make_autolife_gripper_kinematics
    from verification.mesh_audit.replay import FixedStartReplay

    custom = CollisionScene()
    spec = custom.cfg.autolife_gripper
    first, *rest = spec.calibration_knots_deg_m
    knots = ((first[0], first[1] - .001), *rest)
    custom.mapper = AutolifeGripperRangeMapper(replace(spec, calibration_knots_deg_m=knots))
    custom.gripper = make_autolife_gripper_kinematics(motor_to_gap_curve=custom.mapper.curve)
    hold = pack_bimanual_action_20d(np.eye(4), .085, np.eye(4), .060)
    trace = FixedStartReplay(custom).run(np.stack([hold, hold]))
    assert trace.frames[-1]["left"]["gap_cm"] == pytest.approx(8.5)
    assert trace.frames[-1]["right"]["gap_cm"] == pytest.approx(6.)
    assert trace.faithful
