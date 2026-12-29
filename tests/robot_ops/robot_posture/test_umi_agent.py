import time

import pytest

from robot_posture.umi_teleop.agent import FactoryInterlock


def factory_status():
    return {
        "timestamp": time.time(),
        "state": 0,
        "self_collide": 0,
        "protection": {
            "state": "NORMAL",
            "protected": False,
            "heartbeat_expected_mask": 31,
            "heartbeat_ready_mask": 31,
            "heartbeat_lost_mask": 0,
            "heartbeat_protection_armed": True,
        },
    }


def test_factory_interlock_blocks_vr_and_stale_or_unprotected_robot():
    gate = FactoryInterlock()
    assert gate.reasons()
    gate.update(factory_status())
    assert not gate.reasons()
    gate.update({**factory_status(), "state": 2})
    assert "ASYNC" in " ".join(gate.reasons())
    gate.update({**factory_status(), "timestamp": time.time() - 1.0})
    assert gate.reasons()
    for attr, value in (
        ("protected", True),
        ("state", "FAULT"),
        ("heartbeat_ready_mask", 20),
        ("heartbeat_lost_mask", 1),
        ("heartbeat_protection_armed", False),
    ):
        msg = factory_status()
        msg["protection"][attr] = value
        gate.update(msg)
        assert gate.reasons()
    gate.update({**factory_status(), "self_collide": 1})
    assert gate.reasons()
    gate.update({})
    assert gate.reasons()


def test_external_command_blocks_even_if_same_topic_as_our_last_command():
    gate = FactoryInterlock()
    gate.update(factory_status())
    gate.sending("/grip", "ours")
    gate.received("/grip", "ours")
    assert not gate.reasons()
    gate.received("/grip", "external")
    assert "/grip" in " ".join(gate.reasons())
    gate.update(factory_status())
    assert gate.reasons()


def test_post_permit_interlock_consumes_the_feedback_timeout(monkeypatch):
    from robot_posture.umi_teleop import UmiSession, agent
    from robot_safety import MockRobotBackend

    robot = MockRobotBackend()
    clock = time.monotonic_ns
    delay_ns = 0
    monkeypatch.setattr(time, "monotonic_ns", lambda: clock() + delay_ns)
    hand = dict(frame="test", pos=[0.0, 0.0, 0.1], quat=[0.0, 0.0, 0.0, 1.0], opening_m=0.072)

    def sample():
        stamp = time.time_ns()
        frame = dict(hand, pose_ns=stamp, grip_ns=stamp)
        return {"left": frame, "right": frame}

    requests = []
    monkeypatch.setattr(agent, "write_packet", lambda _, packet: requests.append(packet["type"]))

    def reply(*_):
        if requests == ["sample"]:
            return dict(seq=1, clutch=1, hands=sample(), sampled_ns=time.time_ns())
        if requests == ["sample", "permit"]:
            return dict(seq=1, clutch=1)
        raise EOFError("unexpected next frame")

    def check():
        nonlocal delay_ns
        if requests[-1] == "permit":
            delay_ns += 125_000_000

    monkeypatch.setattr(agent, "read_packet", reply)
    with UmiSession(robot, live=True) as session:
        session.tick(sample(), clutch=0)
        session.tick(sample(), clutch=1)
        with pytest.raises(TimeoutError, match="feedback timeout"):
            agent.serve(session, rx=0, tx=1, check=check)
    assert not robot.published_eef_commands and not robot.published_gripper_commands


def test_protocol_needs_fresh_ack_and_eof_never_replays_a_command():
    import socket
    import threading

    from device_connect.umi_stream import read_packet, write_packet
    from robot_posture.umi_teleop import UmiSession
    from robot_posture.umi_teleop.agent import serve
    from robot_safety import MockRobotBackend

    def packet(prompt, clutch):
        now = time.time_ns()
        hand = {
            "pose_ns": now,
            "grip_ns": now,
            "frame": "base_link",
            "quat": [0.0, 0.0, 0.0, 1.0],
            "pos": [0.0, 0.0, 0.1],
            "opening_m": 0.072,
        }
        return {
            "seq": prompt["seq"],
            "clutch": clutch,
            "sampled_ns": now,
            "hands": {"left": hand, "right": hand},
        }

    robot = MockRobotBackend()
    a, b = socket.socketpair()
    with a, b, UmiSession(robot, live=True) as session:

        def operator():
            fd = b.fileno()
            for number, clutch in enumerate((0, 1, 1, 1, 2, 2), start=1):
                req = read_packet(fd, 2.0)
                assert req["type"] == "sample" and req["seq"] == number
                write_packet(fd, packet(req, clutch))
                if number in (3, 4, 6):
                    permit = read_packet(fd, 2.0)
                    assert permit["type"] == "permit" and permit["seq"] == number
                    if number == 6:
                        b.shutdown(socket.SHUT_WR)
                        return
                    write_packet(fd, {"seq": number, "clutch": 1 if number == 3 else 0})

        peer = threading.Thread(target=operator)
        peer.start()
        try:
            with pytest.raises(EOFError):
                serve(session, rx=a.fileno(), tx=a.fileno(), check=lambda: None)
        finally:
            peer.join(3.0)
        assert not peer.is_alive()
        assert len(robot.published_eef_commands) == 1
        assert len(robot.published_gripper_commands) == 1


def test_staged_agent_imports_without_workstation_or_publishers(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    staged = tmp_path / "onboard"
    subprocess.run(
        ["bash", "scripts/sync_to_310.sh", "--local-dest", str(staged)],
        cwd=root,
        check=True,
        capture_output=True,
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-m", "robot_posture.umi_teleop.agent", "--help"],
        cwd=staged,
        env={**os.environ, "PYTHONPATH": str(staged)},
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "probe" in proc.stdout and "live" in proc.stdout
    assert not (staged / "robot_posture/umi_teleop/cli.py").exists()
    assert not (staged / "device_connect/pika_ros2_capture.py").exists()
