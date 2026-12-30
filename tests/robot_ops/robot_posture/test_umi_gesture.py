import socket
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from device_connect.umi_stream import read_packet, write_packet
from gripper_mapping import build_gripper_mapper
from robot_posture.umi_teleop import cli, panel
from robot_posture.umi_teleop.agent import feedback
from robot_posture.umi_teleop.session import UmiSession
from robot_safety import MockRobotBackend

from tests.robot_ops.robot_posture.test_umi_teleop import hands


def sample(ms, left=0.0, right=0.0):
    packet = hands(stamp=1_800_000_000_000_000_000 + ms * 1_000_000)
    packet["left"]["opening_m"] = left
    packet["right"]["opening_m"] = right
    return packet


def test_full_closure_toggles_once_after_two_seconds_and_reanchors_after_release():
    gesture = panel.FullCloseGesture(build_gripper_mapper().pika.min_open_m)
    gesture.update(sample(0, 0.072, 0.072), ready=True)
    for ms in range(50, 2050, 50):
        gesture.update(sample(ms), ready=True)
        assert not gesture.start_pending and not gesture.clutch
    gesture.update(sample(2049), ready=True)
    assert not gesture.start_pending
    for ms in range(2050, 4550, 50):
        gesture.update(sample(ms), ready=True)
        assert gesture.start_pending and not gesture.clutch

    for ms in range(4550, 5050, 50):
        gesture.update(sample(ms, 0.072, 0.072), ready=True)
        assert not gesture.clutch
    gesture.update(sample(5050, 0.072, 0.072), ready=True)
    assert gesture.clutch == 1
    for ms in range(5100, 7100, 50):
        gesture.update(sample(ms), ready=False)
        assert gesture.clutch == 1
    for ms in range(7100, 9600, 50):
        gesture.update(sample(ms), ready=True)
        assert not gesture.clutch and not gesture.start_pending


def test_only_fresh_overlap_at_the_exact_endpoint_counts():
    gesture = panel.FullCloseGesture(build_gripper_mapper().pika.min_open_m)
    gesture.update(sample(0, 0.072, 0.072), ready=False)
    for ms in range(50, 3100, 50):
        gesture.update(sample(ms, right=0.000001), ready=True)
        assert not gesture.start_pending
    for ms in range(3100, 5100, 50):
        gesture.update(sample(ms), ready=True)
    gesture.update(sample(5100, left=0.000001), ready=True)
    for ms in range(5150, 6750, 50):
        gesture.update(sample(ms), ready=True)
    gesture.update(sample(7500), ready=True)
    assert not gesture.start_pending
    gesture.update(sample(7550, 0.072, 0.072), ready=True)
    for ms in range(7600, 9650, 50):
        packet = sample(ms)
        packet["right"]["grip_ns"] += 20_000_000
        gesture.update(packet, ready=True)
        assert not gesture.start_pending
    gesture.update(sample(9650), ready=True)
    assert gesture.start_pending


def test_brief_reopen_between_samples_breaks_the_hold():
    gesture = panel.FullCloseGesture(build_gripper_mapper().pika.min_open_m)
    gesture.update(sample(0, 0.072, 0.072), ready=True)
    for ms in range(50, 3550, 50):
        packet = sample(ms)
        if ms >= 1550:
            packet["right"]["grip_changed_ns"] = sample(1540)["right"]["grip_ns"]
        gesture.update(packet, ready=True)
        assert not gesture.start_pending
    gesture.update(sample(3550), ready=True)
    assert gesture.start_pending


def test_second_hold_cancels_a_start_that_is_still_waiting_for_stability():
    gesture = panel.FullCloseGesture(build_gripper_mapper().pika.min_open_m)
    gesture.update(sample(0, 0.072, 0.072), ready=False)
    for ms in range(50, 2100, 50):
        gesture.update(sample(ms), ready=False)
    assert gesture.start_pending
    for ms in range(2100, 3000, 50):
        gesture.update(sample(ms, 0.072, 0.072), ready=False)
    assert gesture.start_pending and not gesture.clutch
    for ms in range(3000, 5050, 50):
        gesture.update(sample(ms), ready=False)
    assert not gesture.start_pending
    for ms in range(5050, 6000, 50):
        gesture.update(sample(ms, 0.072, 0.072), ready=True)
    assert not gesture.clutch


def test_alignment_restarts_after_an_intersample_pinch_and_stop_uses_the_later_encoder_edge():
    gesture = panel.FullCloseGesture(build_gripper_mapper().pika.min_open_m)
    gesture.update(sample(0, 0.072, 0.072), ready=True)
    for ms in range(50, 2100, 50):
        gesture.update(sample(ms), ready=True)
    for ms in range(2100, 2600, 50):
        gesture.update(sample(ms, 0.072, 0.072), ready=True)
    for ms in range(2600, 3090, 50):
        packet = sample(ms, 0.072, 0.072)
        packet["right"]["grip_changed_ns"] = sample(2590)["right"]["grip_ns"]
        gesture.update(packet, ready=True)
        assert not gesture.clutch
    gesture.update(sample(3100, 0.072, 0.072), ready=True)
    assert gesture.clutch == 1
    for ms in [*range(3150, 5150, 50), 5119, 5120]:
        packet = sample(ms)
        packet["left"]["grip_changed_ns"] = sample(3110)["left"]["grip_ns"]
        packet["right"]["grip_changed_ns"] = sample(3120)["right"]["grip_ns"]
        gesture.update(packet, ready=False)
        assert gesture.clutch == int(ms < 5120)


@pytest.fixture
def keys(monkeypatch):
    root = MagicMock()
    bindings = {}
    root.bind.side_effect = bindings.__setitem__
    tk = SimpleNamespace(Tk=lambda: root, Label=MagicMock(), Frame=MagicMock())
    monkeypatch.setitem(sys.modules, "tkinter", tk)
    return bindings


def test_gesture_panel_tracks_bimanual_grasps_and_stops_before_the_next_command(keys):
    gesture = panel.FullCloseGesture(build_gripper_mapper().pika.min_open_m)
    window = panel.OperatorPanel("preview", gesture=gesture)
    robot = MockRobotBackend()
    ms, last, packet = 0, {}, {}
    with UmiSession(robot, live=True) as session:
        link = cli.OperatorLink(window, live=False, sample=lambda _: packet, gesture=gesture)

        def run(count, gap):
            nonlocal ms, last, packet
            for _ in range(count):
                ms += 50
                packet = sample(ms, gap, gap)
                frame, clutch = link.read_input(last)
                tick = session.tick(
                    frame, clutch=clutch, sampled_ns=frame["left"]["grip_ns"],
                    permit=lambda held=clutch: window.poll() == held,
                )
                last = feedback(session, tick)
                last["age_ms"] = 0
            return last

        run(2, 0.072)
        run(50, 0.0)
        assert not robot.published_eef_commands and not robot.published_gripper_commands
        assert run(11, 0.072)["state"] == "anchored"
        assert run(2, 0.072)["left"]["grip"]
        assert run(42, 0.03)["state"] == "tracking"
        assert run(1, 0.03)["right"]["gap_mm"] == 30.0
        assert run(40, 0.0)["published"]
        count = len(robot.published_eef_commands), len(robot.published_gripper_commands)
        assert run(1, 0.0)["state"] == "idle"
        run(50, 0.0)
        run(15, 0.072)
        assert count == (len(robot.published_eef_commands), len(robot.published_gripper_commands))

        run(41, 0.0)
        assert run(11, 0.072)["state"] == "anchored"
        assert window.poll() == 2
        keys["<FocusOut>"]()
        assert window.poll() == 0
        assert run(52, 0.0)["state"] == "idle"
        assert run(12, 0.072)["state"] == "idle"
        keys["<KeyPress-space>"]()
        assert window.poll() == 0


def test_gesture_mode_is_explicit_in_cli_and_menu(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "run_panel", lambda host, mode, *, gesture=False: calls.append((mode, gesture)))
    assert cli.main(["--mode", "preview", "--gesture"]) == 0
    assert cli.main(["--mode", "preview"]) == 0
    answers = iter(["7", "tester@robot"])
    assert cli.run_interactive_session(input_fn=lambda _: next(answers)) == 0
    assert calls == [("preview", True), ("preview", False), ("dry-run", True)]
    assert cli.main(["--mode", "live"]) == 0
    assert cli.main(["--mode", "live", "--gesture"]) == 0
    answers = iter(["8", "tester@robot"])
    assert cli.run_interactive_session(input_fn=lambda _: next(answers)) == 0
    assert calls[3:] == [("live", False), ("live", True), ("live", True)]
    for mode in ("demo", "check"):
        with pytest.raises(SystemExit) as err:
            cli.main(["--mode", mode, "--gesture"])
        assert err.value.code == 2


@pytest.mark.parametrize("cancel", ["<KeyPress-space>", "<FocusOut>"])
def test_gesture_cancellation_between_sample_and_permit_revokes_the_frame(keys, cancel):
    gesture = panel.FullCloseGesture(build_gripper_mapper().pika.min_open_m)
    window = panel.OperatorPanel("live", gesture=gesture)
    report = {
        "state": "idle", "ready": True, "clamped": False, "published": False, "age_ms": 1,
    }
    for side in ("left", "right"):
        report[side] = {"xyz_mm": [0, 0, 0], "step_mm": [0, 0, 0], "turn_deg": 0, "gap_mm": 72, "grip": False}
    packets = iter(sample(i * 50, gap, gap) for i, gap in enumerate([0.072] + [0.0] * 41 + [0.072] * 12))
    link = cli.OperatorLink(window, live=True, sample=lambda _: next(packets), gesture=gesture)
    a, b = socket.socketpair()
    with a, b:
        def exchange(kind, seq):
            write_packet(a.fileno(), {"type": kind, "seq": seq, "live": True, "last": report})
            link.exchange(b.fileno(), b.fileno())
            return read_packet(a.fileno(), 0.2)["clutch"]

        for seq in range(1, 53):
            assert exchange("sample", seq) == 0
        assert exchange("sample", 53) == 1
        assert exchange("sample", 54) == 1
        keys[cancel]()
        assert exchange("permit", 54) == 0
        assert window.poll() == 0
