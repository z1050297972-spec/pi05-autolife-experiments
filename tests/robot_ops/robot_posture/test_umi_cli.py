import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_default_is_simulation_with_no_network_or_hardware(tmp_path):
    root = Path(__file__).resolve().parents[3]
    py_path = os.pathsep.join(
        str(root / sub if sub else root)
        for sub in ("", "core", "embodiment", "policy", "robot_ops")
    )
    result = subprocess.run(
        [sys.executable, "-B", "-m", "robot_posture.umi_teleop"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": "", "PYTHONPATH": py_path, "DISPLAY": ""},
        check=False,
        timeout=8.0,
    )
    assert result.returncode == 0, result.stderr
    report = json.loads(result.stdout)
    assert report["mode"] == "demo"
    assert report["mock_eef"] == report["mock_gripper"] > 0
    assert report["after_release"] == 0
    assert report["left_wrist_mm"] == pytest.approx([332.0, 250.0, 850.0])
    assert report["right_wrist_mm"] == pytest.approx([320.0, -244.0, 850.0])


def test_no_headless_live_fallback():
    from robot_posture.umi_teleop.cli import main

    with pytest.raises(SystemExit):
        main(["--mode", "live", "--headless"])


def test_keyboard_hold_auto_repeat_and_focus_loss():
    from robot_posture.umi_teleop.panel import HoldToRun

    button = HoldToRun()
    assert button.clutch == 0
    button.press()
    assert button.clutch == 1
    button.press()
    assert button.clutch == 1
    button.release()
    assert button.clutch == 0
    button.press()
    assert button.clutch == 2
    button.blur()
    assert button.clutch == 0
    button.press()
    assert button.clutch == 0
    button.release()
    button.press()
    assert button.clutch == 3


def test_check_pinpoints_both_missing_stream_and_blocked_robot(capsys, monkeypatch):
    from contextlib import contextmanager

    from device_connect.umi_stream import write_packet
    from robot_posture.umi_teleop import cli

    @contextmanager
    def sensor(**kwargs):
        raise TimeoutError("missing /pika_pose_l")
        yield

    @contextmanager
    def agent(host, *, mode):
        assert mode == "probe"
        rx, tx = os.pipe()
        try:
            write_packet(
                tx,
                {
                    "type": "probe",
                    "issues": ["Motor heartbeat not ready"],
                    "has_publishers": False,
                    "feedback": {},
                },
            )
            yield rx, tx
        finally:
            os.close(rx)
            os.close(tx)

    monkeypatch.setattr(cli, "open_pika_hand_stream", sensor)
    monkeypatch.setattr(cli, "open_umi_agent", agent)
    assert cli.main(["--mode", "check"]) == 2
    result = capsys.readouterr()
    assert "/pika_pose_l" in result.out
    assert "Motor heartbeat" in result.out


def test_local_release_between_sample_and_permit_suppresses_in_flight_motion():
    import socket
    import time

    from device_connect.umi_stream import read_packet, write_packet
    from robot_posture.umi_teleop.cli import OperatorLink

    class Panel:
        clutch = 1

        def poll(self):
            return self.clutch

        def show(self, report, hands):
            pass

    panel = Panel()
    hand = {"pose_ns": time.time_ns(), "grip_ns": time.time_ns()}
    link = OperatorLink(panel, live=True, sample=lambda timeout: {"left": hand, "right": hand})
    a, b = socket.socketpair()
    with a, b:

        def exchange(msg):
            write_packet(a.fileno(), msg)
            link.exchange(b.fileno(), b.fileno())
            return read_packet(a.fileno(), 0.2)

        request = {"type": "sample", "seq": 1, "live": True, "last": {}}
        assert exchange(request)["clutch"] == 0
        panel.clutch = 0
        ready = {"state": "idle", "ready": True, "published": False}
        assert exchange(dict(request, seq=2, last=ready))["clutch"] == 0
        panel.clutch = 2
        assert exchange(dict(request, seq=3, last=ready))["clutch"] == 2
        panel.clutch = 0
        assert exchange({"type": "permit", "seq": 3})["clutch"] == 0
        with pytest.raises(ValueError):
            exchange({"type": "permit", "seq": 3})
        with pytest.raises(ValueError):
            exchange(dict(request, seq=4, last=ready, live=False))
