import time

import numpy as np
import pytest

from robot_posture.umi_teleop import UmiSession
from robot_safety import MockRobotBackend


def hands(*, x=0.0, right_y=0.0, gap=0.072, stamp=None):
    now = time.time_ns() if stamp is None else stamp
    return {
        side: {
            "frame": "base_link",
            "pose_ns": now,
            "grip_ns": now,
            "pos": xyz,
            "quat": [0.0, 0.0, 0.0, 1.0],
            "opening_m": gap,
        }
        for side, xyz in (("left", [x, 0.3, 0.1]), ("right", [0.0, -0.3 + right_y, 0.1]))
    }


def test_preview_clutch_anchors_each_hand_without_publishing_or_accumulating():
    robot = MockRobotBackend(read_only=True)
    with UmiSession(robot) as session:
        assert session.tick(hands(), clutch=0).state == "idle"
        assert session.tick(hands(x=1.0), clutch=1).state == "anchored"
        for _ in range(2):
            step = session.tick(hands(x=1.004, right_y=-0.002), clutch=1).step
            assert step.accepted and not step.published
            np.testing.assert_allclose(step.left.target_pos, [0.324, 0.25, 0.85], atol=1e-7)
            np.testing.assert_allclose(step.right.target_pos, [0.32, -0.252, 0.85], atol=1e-7)
        assert session.tick(hands(x=0.5), clutch=0).step is None
        assert session.tick(hands(x=-0.5), clutch=2).state == "anchored"
        step = session.tick(hands(x=-0.5), clutch=2).step
        np.testing.assert_allclose(step.left.target_pos, [0.32, 0.25, 0.85], atol=1e-7)
    assert not robot.published_eef_commands and not robot.published_gripper_commands


def test_grippers_pick_up_independently_and_use_physical_gap():
    robot = MockRobotBackend(read_only=True)
    with UmiSession(robot) as session:
        session.tick(hands(), clutch=0)
        session.tick(hands(gap=0.01), clutch=1)
        assert session.tick(hands(gap=0.01), clutch=1).step.gripper_payload is None
        pair = hands(gap=0.01)
        pair["left"]["opening_m"] = 0.072
        tick = session.tick(pair, clutch=1)
        assert tick.gripping == ("left",)
        assert set(tick.step.gripper_payload) == {"left_gripper_target_joints_position"}
        both = session.tick(hands(gap=0.072), clutch=1)
        assert both.gripping == ("left", "right")
        step = session.tick(hands(gap=0.069), clutch=1).step
        assert step.gripper_payload["right_gripper_target_joints_position"] == pytest.approx([84.0])
        step = session.tick(hands(gap=0.02), clutch=1).step
        assert step.clamped and step.left.target_gripper_01 >= 0.74 - 1e-9
        session.tick(hands(), clutch=0)
        session.tick(hands(gap=0.01), clutch=2)
        assert session.tick(hands(gap=0.01), clutch=2).step.gripper_payload is None


@pytest.mark.parametrize(
    "fault", ["stale", "skew", "repeat", "future", "frame", "jump", "angle", "nan", "bad_grip"]
)
def test_bad_hand_frame_stops_both_sides_and_latches(fault):
    robot = MockRobotBackend(read_only=True)
    with UmiSession(robot) as session:
        session.tick(hands(), clutch=0)
        first = hands()
        session.tick(first, clutch=1)
        packet = hands()
        right = packet["right"]
        if fault == "stale":
            packet = hands(stamp=time.time_ns() - 300_000_000)
        elif fault == "skew":
            right["pose_ns"] -= 70_000_000
        elif fault == "repeat":
            right["grip_ns"] = first["right"]["grip_ns"]
        elif fault == "future":
            packet = hands(stamp=time.time_ns() + 200_000_000)
        elif fault == "frame":
            right["frame"] = "relocalized"
        elif fault == "jump":
            right["pos"][0] += 0.2
        elif fault == "angle":
            right["quat"] = [0.0, 1.0, 0.0, 0.0]
        elif fault == "nan":
            right["pos"][0] = np.nan
        else:
            right["opening_m"] = -0.1
        with pytest.raises(ValueError):
            session.tick(packet, clutch=1)
        with pytest.raises(RuntimeError, match="stopped"):
            session.tick(hands(), clutch=1)


def test_clutch_needs_neutral_and_never_replays_an_old_press():
    robot = MockRobotBackend(read_only=True)
    with UmiSession(robot) as session, pytest.raises(ValueError, match="release"):
        session.tick(hands(), clutch=1)
    with UmiSession(robot) as session:
        session.tick(hands(), clutch=0)
        session.tick(hands(), clutch=2)
        session.tick(hands(), clutch=0)
        with pytest.raises(ValueError, match="clutch"):
            session.tick(hands(), clutch=2)


def test_live_uses_existing_executor_and_final_release_veto():
    robot = MockRobotBackend()
    with UmiSession(robot, live=True) as session:
        session.tick(hands(), clutch=0)
        session.tick(hands(), clutch=1)
        step = session.tick(hands(x=0.02), clutch=1, permit=lambda: True).step
        assert step.published and step.clamped and step.gripper_published
        assert step.left.target_pos[0] == pytest.approx(0.328)
        released = session.tick(hands(x=0.025), clutch=1, permit=lambda: False)
        assert released.state == "idle"
        assert len(robot.published_eef_commands) == len(robot.published_gripper_commands) == 1
        session.tick(hands(x=0.12), clutch=0)
        session.tick(hands(x=0.2), clutch=2)
        command = session.tick(hands(x=0.2), clutch=2, permit=lambda: True).step
        np.testing.assert_allclose(command.left.target_pos, step.left.target_pos)
        assert len(robot.published_eef_commands) == 2


@pytest.mark.parametrize("motion", ["translation", "rotation"])
def test_live_tolerates_350ms_servo_delay_but_stops_a_blocked_arm(motion):
    from se3_math import rotvec_to_quat_xyzw

    robot = MockRobotBackend()
    with UmiSession(robot, live=True) as session:
        session.tick(hands(), clutch=0)
        anchor = session.tick(hands(), clutch=1).observation
        stamp = time.time_ns()

        def follow():
            nonlocal stamp
            stamp += 50_000_000
            packet = hands(stamp=stamp)
            if motion == "translation":
                packet["left"]["pos"][0] += 0.014
            else:
                packet["left"]["quat"] = rotvec_to_quat_xyzw([np.deg2rad(2), 0, 0])
            return session.tick(packet, sampled_ns=stamp, clutch=1, permit=lambda: True).step

        assert follow().published
        for _ in range(7):
            robot.set_state(anchor)
            assert follow().published

        # 伺服恢复后清零计数，随后在相同的限幅指令下持续卡死。
        assert follow().published
        for _ in range(9):
            robot.set_state(anchor)
            assert follow().published
        robot.set_state(anchor)
        with pytest.raises(RuntimeError, match=r"Tracking Stall E-Stop \(left\)"):
            follow()
        assert len(robot.published_eef_commands) == len(robot.published_gripper_commands) == 18


def test_live_requires_fresh_per_frame_permission_and_latches_backend_faults():
    robot = MockRobotBackend()
    with UmiSession(robot, live=True) as session:
        session.tick(hands(), clutch=0)
        session.tick(hands(), clutch=1)
        with pytest.raises(RuntimeError, match="permit"):
            session.tick(hands(), clutch=1)
    assert not robot.published_eef_commands
    with UmiSession(robot, live=True) as session:
        session.tick(hands(), clutch=0)
        session.tick(hands(), clutch=1)
        robot.inject_publish_error(gripper_exc=RuntimeError("lost gripper"))
        with pytest.raises(RuntimeError, match="lost gripper"):
            session.tick(hands(x=0.001), clutch=1, permit=lambda: True)
        with pytest.raises(RuntimeError, match="stopped"):
            session.tick(hands(), clutch=0)
    assert len(robot.published_eef_commands) == 1 and not robot.published_gripper_commands


def test_off_workspace_anchor_refused_and_bent_tool_rotation_preserves_fingertip():
    from robot_posture import load_posture_config
    from robot_safety import make_default_safe_observation
    from se3_math import pose_to_se3

    obs = make_default_safe_observation()
    obs.left_pos[2] = 0.64
    with UmiSession(MockRobotBackend(initial_obs=obs, read_only=True)) as session:
        session.tick(hands(), clutch=0)
        with pytest.raises(ValueError, match="workspace"):
            session.tick(hands(), clutch=1)

    tool = load_posture_config().T_wrist_from_e_star("left")
    with UmiSession(MockRobotBackend(read_only=True)) as session:
        session.tick(hands(), clutch=0)
        start = session.tick(hands(), clutch=1).observation
        rot = hands()
        rot["left"]["quat"] = [0.0, 0.0, np.sin(np.pi / 360.0), np.cos(np.pi / 360.0)]
        step = session.tick(rot, clutch=1).step
        before = pose_to_se3(*start.get_arm_pose("left")) @ tool
        after = pose_to_se3(step.left.target_pos, step.left.target_quat_xyzw) @ tool
        np.testing.assert_allclose(after[:3, 3], before[:3, 3], atol=1e-7)
        assert np.linalg.norm(step.left.target_pos - start.left_pos) > 0.003
        assert step.left.clamped_rot_deg == pytest.approx(1.0)


def test_session_rejects_unbounded_catch_up_and_follows_firmware_window():
    from robot_safety import make_default_safe_observation

    robot = MockRobotBackend(read_only=True)
    with UmiSession(robot) as session:
        session.tick(hands(), clutch=0)
        session.tick(hands(), clutch=1)
        session.tick(hands(x=0.05), clutch=1)
        with pytest.raises(ValueError, match="lag"):
            session.tick(hands(x=0.10), clutch=1)
    seed = make_default_safe_observation()
    seed.left_gripper_01 = 1.0
    robot = MockRobotBackend(initial_obs=seed, read_only=True)
    with UmiSession(robot, motor_windows={"left": (10.0, 360.0), "right": (10.0, 360.0)}) as session:
        session.tick(hands(gap=0.0967), clutch=0)
        session.tick(hands(gap=0.0967), clutch=1)
        step = session.tick(hands(gap=0.0967), clutch=1).step
        assert step.gripper_payload["left_gripper_target_joints_position"] == pytest.approx([10.0])


@pytest.mark.parametrize("during_permit", [False, True])
def test_firmware_clamp_cannot_hide_a_5mm_gripper_pickup_gap(during_permit):
    robot = MockRobotBackend()
    windows = {"left": (10.0, 360.0), "right": (10.0, 360.0)}
    with UmiSession(robot, live=True, motor_windows=windows) as session:
        obs = robot.read_observation()
        obs.left_gripper_01 = session.mapper.opening_m_to_autolife_c1_01(0.087 if during_permit else 0.084)
        robot.set_state(obs)
        session.tick(hands(), clutch=0)
        session.tick(hands(), clutch=1)

        def permit():
            obs.left_gripper_01 = session.mapper.opening_m_to_autolife_c1_01(0.084)
            robot.set_state(obs)
            return True

        if during_permit:
            with pytest.raises(RuntimeError, match="left gripper moved during pickup"):
                session.tick(hands(gap=0.089), clutch=1, permit=permit)
            assert not robot.published_eef_commands
        else:
            tick = session.tick(hands(gap=0.089), clutch=1, permit=permit)
            assert tick.step.published and not tick.gripping
        assert not robot.published_gripper_commands


def test_ready_only_after_half_second_of_continuously_steady_hands():
    with UmiSession(MockRobotBackend(read_only=True)) as session:
        base = time.time_ns()
        for i in range(11):
            stamp = base + i * 50_000_000
            status = session.tick(hands(stamp=stamp), clutch=0, sampled_ns=stamp)
            assert status.ready is (i >= 10)
        stamp += 50_000_000
        assert not session.tick(hands(x=0.025, stamp=stamp), clutch=0, sampled_ns=stamp).ready
        stamp += 600_000_000
        assert not session.tick(hands(x=0.025, stamp=stamp), clutch=0, sampled_ns=stamp).ready


def test_frozen_tracker_reports_side_and_channel():
    with UmiSession(MockRobotBackend(read_only=True)) as session:
        frame = hands()
        session.tick(frame, clutch=0)
        after = hands()
        after["left"]["pose_ns"] = frame["left"]["pose_ns"]
        with pytest.raises(ValueError, match="left.pose"):
            session.tick(after, clutch=0)


def test_unclamped_target_beyond_workspace_blocks_both_arms_and_grippers():
    from robot_safety import make_default_safe_observation

    obs = make_default_safe_observation()
    obs.left_pos[0] = 0.698
    robot = MockRobotBackend(initial_obs=obs)
    with UmiSession(robot, live=True) as session:
        session.tick(hands(), clutch=0)
        session.tick(hands(), clutch=1)
        with pytest.raises(ValueError, match="workspace"):
            session.tick(hands(x=0.010), clutch=1, permit=lambda: True)
        assert not robot.published_eef_commands and not robot.published_gripper_commands


@pytest.mark.parametrize("change", ["head", "gripper"])
def test_latest_execution_feedback_can_veto_pickup_or_head_motion(change):
    from robot_safety import make_default_safe_observation

    initial = make_default_safe_observation()
    initial.head_pos = np.array([0.0, 0.0, 1.4])
    initial.head_quat_xyzw = np.array([0.0, 0.0, 0.0, 1.0])

    class MovingRobot(MockRobotBackend):
        def read_observation(self, timeout_s=1.0):
            obs = super().read_observation(timeout_s)
            if self.read_count == 4:
                if change == "head":
                    obs.head_pos[0] += 0.041
                else:
                    obs.left_gripper_01 = 0.70
            return obs

    robot = MovingRobot(initial_obs=initial)
    with UmiSession(robot, live=True) as session:
        session.tick(hands(), clutch=0)
        session.tick(hands(), clutch=1)
        with pytest.raises(RuntimeError, match="drifted|pickup"):
            session.tick(hands(), clutch=1, permit=lambda: True)
        assert not robot.published_eef_commands and not robot.published_gripper_commands


def test_expired_hand_sample_after_wrist_publish_cannot_move_gripper():
    class SlowRobot(MockRobotBackend):
        def publish_eef_pose(self, payload):
            super().publish_eef_pose(payload)
            time.sleep(0.09)

    robot = SlowRobot()
    with UmiSession(robot, live=True) as session:
        start = time.time_ns()
        session.tick(hands(stamp=start - 125_000_000), clutch=0, sampled_ns=start)
        session.tick(hands(stamp=start - 110_000_000), clutch=1, sampled_ns=start)
        with pytest.raises(RuntimeError, match="expired"):
            session.tick(hands(stamp=start - 90_000_000), clutch=1, permit=lambda: True, sampled_ns=start)
        assert len(robot.published_eef_commands) == 1
        assert not robot.published_gripper_commands


def test_old_to_new_sensor_time_gap_cannot_reuse_grasp_anchor():
    robot = MockRobotBackend()
    start = time.time_ns()
    with UmiSession(robot, live=True) as session:
        session.tick(hands(stamp=start - 130_000_000), clutch=0, sampled_ns=start)
        session.tick(hands(stamp=start - 120_000_000), clutch=1, sampled_ns=start)
        with pytest.raises(ValueError, match="gap"):
            session.tick(
                hands(stamp=start + 50_000_000, x=0.002),
                clutch=1,
                permit=lambda: True,
                sampled_ns=start + 50_000_000,
            )
        assert not robot.published_eef_commands and not robot.published_gripper_commands


def test_permit_wait_cannot_hide_an_unexpected_gripper_change():
    robot = MockRobotBackend()
    with UmiSession(robot, live=True) as session:
        session.tick(hands(), clutch=0)
        session.tick(hands(), clutch=1)

        def permit():
            actual = robot.read_observation()
            actual.left_gripper_01 = 0.70
            robot.set_state(actual)
            return True

        with pytest.raises(RuntimeError, match="pickup"):
            session.tick(hands(), clutch=1, permit=permit)
        assert not robot.published_eef_commands and not robot.published_gripper_commands
