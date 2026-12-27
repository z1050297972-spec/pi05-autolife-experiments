"""``device_connect`` 单元测试与架构门禁（原厂 ROS 2 协议、机载夹爪代理、SSH 流式协议、Pika 串口/ROS 2 位姿采集）。"""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import types
from typing import Any

import numpy as np
import pytest
import yaml

import device_connect as dc
from device_connect import (
    ALLOWED_GRIPPER_COMMAND_KEYS,
    FACTORY_GRIPPER_MAX_MOTOR_DEG,
    FACTORY_GRIPPER_MIN_MOTOR_DEG,
    REQUIRED_EEF_COMMAND_KEYS,
    ArmSide,
    SshAutolifeGripperClient,
    build_topic_names,
    build_validated_gripper_command,
    capture_live_pika_poses,
    discover_pika_studio_binding,
    drain_fd_lines,
    extract_json_objects_from_buffer,
    open_best_pika_reader,
    parse_and_validate_user_host,
    parse_autolife_gripper_feedback,
    parse_eef_pose_payload,
    parse_joints_status_raw_payload,
    parse_pika_serial_json_frame,
    pika_rad_to_distance_m,
    resolve_node_id,
    run_autolife_preflight,
    validate_eef_command_payload,
    validate_gripper_command_payload,
)
from device_connect import pika_ros2_capture as pika_cap_mod
from embodiment_specs import ArmSide as SpecArmSide, DEFAULT_NODE_ID
import se3_math as sm

REPO_ROOT = Path(__file__).resolve().parents[3]


def test_pika_four_bar_math_and_raw_decode_stream() -> None:
    assert ArmSide is SpecArmSide

    d0, r0, err0 = pika_rad_to_distance_m(0.0)
    assert d0 == pytest.approx(0.0, abs=1e-12) and r0 == 0.0 and err0 is False

    d_max, r_max, err_max = pika_rad_to_distance_m(1.67)
    assert d_max == pytest.approx(0.096708, abs=2e-5) and r_max == 1.67 and err_max is False

    d_over, r_over, err_over = pika_rad_to_distance_m(1.80)
    assert err_over is True and r_over == pytest.approx(1.67) and d_over == pytest.approx(d_max, abs=1e-12)

    with pytest.raises((ValueError, TypeError)):
        pika_rad_to_distance_m(True)  # type: ignore[arg-type]

    raw = 'noise{broken_prefix{"AS5047":{"rad":0.0}}\r\n{"motor":{"Position":1.67}}{"AS5047":{"rad":0.8'
    objs, rem = extract_json_objects_from_buffer(raw)
    assert len(objs) == 2 and rem == '{"AS5047":{"rad":0.8'
    assert parse_pika_serial_json_frame(objs[0])[0] == pytest.approx(0.0, abs=1e-12)  # type: ignore[index]
    assert parse_pika_serial_json_frame(objs[1])[0] == pytest.approx(d_max, abs=1e-12)  # type: ignore[index]

    objs2, rem2 = extract_json_objects_from_buffer(rem + "0}}")
    assert len(objs2) == 1 and rem2 == ""
    p2 = parse_pika_serial_json_frame(objs2[0])
    assert p2 is not None and 0.03 < p2[0] < 0.06

    for partial, rest in (
        ('{"AS5047":{"ra', 'd":0.5}}'),
        ('{"AS5047":{"rad":0.5}', "}"),
        ('{"AS5047":{"rad":0.5,"err":fa', "lse}}"),
        ('{"AS5047":{"rad":0.5,"tag":"a\\u0', '030b"}}'),
    ):
        f_part, r_part = extract_json_objects_from_buffer(partial)
        assert f_part == [] and r_part == partial
        f_full, r_full = extract_json_objects_from_buffer(r_part + rest)
        assert len(f_full) == 1 and r_full == ""

    big_backlog = '{"AS5047":{"rad":0.5000}}\n' * 400
    assert len(big_backlog) > 8192
    f_big, r_big = extract_json_objects_from_buffer(big_backlog)
    assert len(f_big) == 400 and r_big == ""


def test_drain_fd_lines_consumes_coalesced_packets_without_buffering() -> None:
    r_fd, w_fd = os.pipe()
    buf = bytearray()
    try:
        os.write(w_fd, b'{"type":"cmd","left_deg":200}\n{"type":"cmd","left_deg":175}\n{"par')
        lines1, eof1 = drain_fd_lines(r_fd, buf)
        assert eof1 is False
        assert lines1 == ['{"type":"cmd","left_deg":200}', '{"type":"cmd","left_deg":175}']
        assert buf == bytearray(b'{"par')

        os.write(w_fd, b'tial":1}\n')
        os.close(w_fd)
        w_fd = -1
        lines2, eof2 = drain_fd_lines(r_fd, buf)
        assert lines2 == ['{"partial":1}'] and eof2 is False
        lines3, eof3 = drain_fd_lines(r_fd, buf)
        assert lines3 == [] and eof3 is True
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)


def test_pika_studio_profile_discovery_and_host_holder_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_l, fake_r = tmp_path / "ttyUSB_l", tmp_path / "ttyUSB_r"
    fake_l.write_text("", encoding="utf-8")
    fake_r.write_text("", encoding="utf-8")

    cfg_dir = tmp_path / "pika_studio_cfg"
    (cfg_dir / "profiles").mkdir(parents=True)
    (cfg_dir / "config.yaml").write_text(
        yaml.safe_dump({"active_profile": "ego_tracker", "container_name": "pika_c", "ros_domain_id": 17}),
        encoding="utf-8",
    )
    (cfg_dir / "profiles" / "ego_tracker.yaml").write_text(
        yaml.safe_dump(
            {
                "devices": [
                    {"role": "left", "serial_symlink": str(fake_l)},
                    {"role": "right", "serial_symlink": str(fake_r)},
                ]
            }
        ),
        encoding="utf-8",
    )

    b = discover_pika_studio_binding(cfg_dir)
    assert b.config_found is True and b.profile_name == "ego_tracker"
    assert b.docker_container == "pika_c" and b.ros_domain_id == 17
    assert b.resolved_devices["left"] == fake_l.resolve()
    assert b.resolved_devices["right"] == fake_r.resolve()

    monkeypatch.setattr("device_connect.pika_link.detect_serial_holder", lambda *_, **__: (True, "host_pid=9999"))
    with pytest.raises(RuntimeError, match="宿主机其他进程占用"):
        open_best_pika_reader(("left",), binding=b)


def test_autolife_ros2_protocol_node_topics_eef_joints_and_command_validators() -> None:
    assert FACTORY_GRIPPER_MIN_MOTOR_DEG == 0.0
    assert FACTORY_GRIPPER_MAX_MOTOR_DEG == 360.0
    assert REQUIRED_EEF_COMMAND_KEYS == (
        "pos_left_in_robot",
        "quat_left_in_robot",
        "pos_right_in_robot",
        "quat_right_in_robot",
    )
    assert ALLOWED_GRIPPER_COMMAND_KEYS == (
        "left_gripper_target_joints_position",
        "right_gripper_target_joints_position",
    )

    assert resolve_node_id(" 2_310 ") == "2_310"
    assert resolve_node_id(None, env={}) == DEFAULT_NODE_ID
    assert resolve_node_id(None, env={"AUTOLIFE_NODE_ID": "1_999"}) == "1_999"
    assert resolve_node_id(None, env={"ROBOT_ID": "310", "ROS_DOMAIN_ID": "0"}) == "0_310"
    assert resolve_node_id(None, env={"ROBOT_ID": "310"}) == "0_310"
    for bad_nid in ("", "bad/id", "0-310", "../x"):
        with pytest.raises(ValueError):
            resolve_node_id(bad_nid)
    with pytest.raises(ValueError):
        resolve_node_id(None, env={"AUTOLIFE_NODE_ID": "bad-id"})
    with pytest.raises(ValueError):
        resolve_node_id(None, env={"ROBOT_ID": "310/x"})

    topics = build_topic_names("0_310")
    assert topics == {
        "eef_current": "/topic_arm_current_robot_eef_pose_0_310",
        "joints_status": "/topic_arm_whole_body_and_gripper_current_joints_status_0_310",
        "eef_move": "/topic_arm_move_eef_pose_in_robot_frame_0_310",
        "gripper_target": "/topic_arm_gripper_target_joints_position_0_310",
    }

    init_snap = json.loads((REPO_ROOT / "assets" / "autolife_310" / "rollout_init_pose.json").read_text(encoding="utf-8"))
    eef_raw = init_snap["raw_eef_msg"]
    eef_nested = parse_eef_pose_payload(eef_raw)
    assert eef_nested["head_pos"] is not None and eef_nested["head_quat_xyzw"] is not None
    assert eef_nested["source_eef_ts_s"] == pytest.approx(eef_raw["timestamp"])
    assert float(np.linalg.norm(eef_nested["left_quat_xyzw"])) == pytest.approx(1.0, abs=1e-12)

    eef_flat = parse_eef_pose_payload(
        {
            "pos_left_in_robot": eef_raw["left_eef_pose"]["position"],
            "quat_left_in_robot": [0.0, 0.0, 0.0, 2.0],
            "pos_right_in_robot": eef_raw["right_eef_pose"]["position"],
            "quat_right_in_robot": eef_raw["right_eef_pose"]["rotation"],
        }
    )
    assert np.allclose(eef_flat["left_pos"], eef_nested["left_pos"])
    assert np.allclose(eef_flat["left_quat_xyzw"], [0.0, 0.0, 0.0, 1.0])
    assert eef_flat["head_pos"] is None and eef_flat["head_quat_xyzw"] is None
    assert eef_flat["source_eef_ts_s"] is None

    for bad_eef in (
        [],
        {"left_eef_pose": {"position": [0.0, 0.0, 0.0]}},
        {"pos_left_in_robot": [0.0, 0.0, 0.0], "quat_left_in_robot": [0.0, 0.0, 0.0, 1.0]},
        {
            "pos_left_in_robot": [0.0, 0.0, 0.0],
            "quat_left_in_robot": [0.0, 0.0, 0.0, 0.0],
            "pos_right_in_robot": [0.0, 0.0, 0.0],
            "quat_right_in_robot": [0.0, 0.0, 0.0, 1.0],
        },
        {**eef_raw, "timestamp": 0.0},
    ):
        with pytest.raises(ValueError):
            parse_eef_pose_payload(bad_eef)  # type: ignore[arg-type]

    preset = parse_joints_status_raw_payload(init_snap["raw_joints_msg"])
    assert preset["left_gripper_deg"] == preset["right_gripper_deg"] == 0.0

    live_path = REPO_ROOT / "assets" / "autolife_310" / "live_snapshot_joints.json"
    jnt_raw = json.loads(live_path.read_text(encoding="utf-8"))
    parsed_j = parse_joints_status_raw_payload(jnt_raw)
    assert parsed_j["joint_units"] == "deg"
    assert parsed_j["left_gripper_deg"] == pytest.approx(179.81703595564525)
    assert parsed_j["right_gripper_deg"] == pytest.approx(179.37989717855595)
    assert parsed_j["neck_deg"].shape == (3,)
    assert parsed_j["left_arm_deg"].shape == (7,)
    assert parsed_j["right_arm_deg"].shape == (7,)
    assert parsed_j["leg_waist_deg"].shape == (4,)
    assert parsed_j["source_joints_ts_s"] == pytest.approx(jnt_raw["timestamp"])

    min_j = parse_joints_status_raw_payload(
        {
            "left_gripper_state": {"position": [0.0], "communication_lost": False},
            "right_gripper_state": {"position": [364.5], "communication_lost": np.bool_(False)},
        }
    )
    assert min_j["neck_deg"] is None and min_j["left_arm_deg"] is None and min_j["source_joints_ts_s"] is None

    for bad_comm in (True, np.bool_(True), [True], [False, True, False], [0, 0, 0], [], "false"):
        mut = json.loads(json.dumps(jnt_raw))
        mut["neck_joint_state"]["communication_lost"] = bad_comm
        with pytest.raises(ValueError, match="communication_lost"):
            parse_joints_status_raw_payload(mut)

    with pytest.raises(ValueError, match="Missing required group"):
        parse_joints_status_raw_payload({"left_gripper_state": {"position": [10.0]}})
    with pytest.raises(ValueError, match="motor_deg"):
        parse_joints_status_raw_payload(
            {"left_gripper_state": {"position": [-5.1]}, "right_gripper_state": {"position": [0.0]}}
        )
    with pytest.raises(ValueError):
        parse_joints_status_raw_payload(jnt_raw, min_motor_deg=200.0, max_motor_deg=100.0)
    with pytest.raises(ValueError):
        parse_joints_status_raw_payload(jnt_raw, encoder_overshoot_tol_deg=35.0)

    eef_cmd = validate_eef_command_payload(
        {
            "pos_left_in_robot": [0.3, 0.2, 0.8],
            "quat_left_in_robot": [0.0, 0.0, 0.0, 2.0],
            "pos_right_in_robot": [0.3, -0.2, 0.8],
            "quat_right_in_robot": [0.0, 0.0, 0.0, 1.0],
        }
    )
    assert eef_cmd["quat_left_in_robot"] == [0.0, 0.0, 0.0, 1.0]
    for bad_eef_cmd in (
        {"pos_left_in_robot": [0.3, 0.2, 0.8]},
        {**eef_cmd, "extra": [1.0]},
        {**eef_cmd, "quat_right_in_robot": [0.0, 0.0, 0.0, 0.0]},
    ):
        with pytest.raises(ValueError):
            validate_eef_command_payload(bad_eef_cmd)

    g_cmd = validate_gripper_command_payload(
        {"left_gripper_target_joints_position": [360.0 + 5e-7]},
        min_motor_deg=0.0,
        max_motor_deg=360.0,
    )
    assert g_cmd == {"left_gripper_target_joints_position": [360.0]}
    for bad_g_cmd in (
        {},
        {"unknown_key": [100.0]},
        {"right_gripper_target_joints_position": [361.0]},
        {"right_gripper_target_joints_position": [10.0, 20.0]},
        {"right_gripper_target_joints_position": [True]},
    ):
        with pytest.raises(ValueError):
            validate_gripper_command_payload(bad_g_cmd)


def test_gripper_controller_window_does_not_change_feedback_calibration():
    feedback = parse_autolife_gripper_feedback({
        "left_gripper_state": {"position": [0.0]},
        "right_gripper_state": {"position": [9.595]},
    })
    assert feedback["left"]["deg"] == 0.0
    assert feedback["right"]["deg"] == 9.595
    assert build_validated_gripper_command(10.0, 360.0) == {
        "left_gripper_target_joints_position": [10.0],
        "right_gripper_target_joints_position": [360.0],
    }
    for angle in (0.0, 9.595, 361.0):
        with pytest.raises(ValueError):
            build_validated_gripper_command(175.0, angle, min_motor_deg=0.0, max_motor_deg=720.0)


def test_onboard_gripper_agent_and_ssh_client_end_to_end_protocol_alignment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert build_validated_gripper_command(left_deg=175.0, right_deg=None, min_motor_deg=20.0, max_motor_deg=300.0) == {
        "left_gripper_target_joints_position": [175.0]
    }
    with pytest.raises(ValueError):
        build_validated_gripper_command(left_deg=10.0, right_deg=None, min_motor_deg=20.0, max_motor_deg=300.0)

    snap_path = REPO_ROOT / "assets" / "autolife_310" / "live_snapshot_joints.json"
    raw_j = json.loads(snap_path.read_text(encoding="utf-8"))
    fb = parse_autolife_gripper_feedback(raw_j)
    assert fb["left"]["deg"] == pytest.approx(179.81703595564525)
    assert fb["right"]["deg"] == pytest.approx(179.37989717855595)

    over_j = dict(raw_j)
    over_j["left_gripper_state"] = {**raw_j["left_gripper_state"], "position": [367.0]}
    with pytest.raises(ValueError):
        parse_autolife_gripper_feedback(over_j, encoder_overshoot_tol_deg=5.0)
    fb_wide = parse_autolife_gripper_feedback(over_j, encoder_overshoot_tol_deg=10.0)
    assert fb_wide["left"]["deg"] == pytest.approx(367.0)

    bad_j = dict(raw_j)
    bad_j["left_gripper_state"] = {**raw_j["left_gripper_state"], "communication_lost": [True]}
    with pytest.raises(ValueError, match="communication_lost"):
        parse_autolife_gripper_feedback(bad_j)

    # Real subprocess execution of onboard_gripper_agent.py (--probe-once and --stream) against fake rclpy
    fake_ros_dir = tmp_path / "fake_ros_pkgs"
    (fake_ros_dir / "std_msgs").mkdir(parents=True)
    (fake_ros_dir / "std_msgs" / "__init__.py").write_text("", encoding="utf-8")
    (fake_ros_dir / "std_msgs" / "msg.py").write_text(
        "class String:\n    def __init__(self, data=''):\n        self.data = data\n",
        encoding="utf-8",
    )
    published_log = tmp_path / "published_gripper.jsonl"
    feed_file = tmp_path / "joints_feed.json"
    feed_file.write_text(json.dumps(raw_j), encoding="utf-8")
    (fake_ros_dir / "rclpy.py").write_text(
        "import json, os, time, types\n"
        f"FEED_PATH = {str(feed_file)!r}\n"
        f"PUB_LOG = {str(published_log)!r}\n"
        "class Context:\n"
        "    def init(self): pass\n"
        "    def shutdown(self): pass\n"
        "class _Pub:\n"
        "    def __init__(self, topic):\n"
        "        if 'eef' in topic: raise AssertionError(f'Forbidden EEF publisher: {topic}')\n"
        "        self.topic = topic\n"
        "    def publish(self, msg):\n"
        "        with open(PUB_LOG, 'a', encoding='utf-8') as f:\n"
        "            f.write(json.dumps({'topic': self.topic, 'data': json.loads(msg.data)}) + '\\n')\n"
        "class _Node:\n"
        "    def __init__(self, name):\n"
        "        self.name = name\n"
        "        self.cbs = []\n"
        "    def create_subscription(self, _cls, _topic, cb, _qos):\n"
        "        self.cbs.append(cb)\n"
        "    def create_publisher(self, _cls, topic, _qos):\n"
        "        return _Pub(topic)\n"
        "    def destroy_node(self): pass\n"
        "def create_node(name, context=None): return _Node(name)\n"
        "class _Exec:\n"
        "    def __init__(self, context=None): self._nodes = []\n"
        "    def add_node(self, n): self._nodes.append(n)\n"
        "    def remove_node(self, n): pass\n"
        "    def spin_once(self, timeout_sec=0.01):\n"
        "        if os.path.isfile(FEED_PATH):\n"
        "            txt = open(FEED_PATH, encoding='utf-8').read()\n"
        "            for n in self._nodes:\n"
        "                for cb in n.cbs: cb(types.SimpleNamespace(data=txt))\n"
        "        time.sleep(min(0.01, timeout_sec))\n"
        "executors = types.SimpleNamespace(SingleThreadedExecutor=_Exec)\n",
        encoding="utf-8",
    )

    agent_script = REPO_ROOT / "embodiment" / "device_connect" / "onboard_gripper_agent.py"
    sub_env = dict(os.environ)
    repo_pp = os.pathsep.join(
        str(REPO_ROOT / s) if s else str(REPO_ROOT)
        for s in ("", "core", "embodiment", "policy", "robot_ops")
    )
    sub_env["PYTHONPATH"] = f"{fake_ros_dir}{os.pathsep}{repo_pp}"
    sub_env["PYTHONDONTWRITEBYTECODE"] = "1"

    # 1) --probe-once via run_autolife_preflight
    def _preflight_runner(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "ping":
            return subprocess.CompletedProcess(cmd, 0, "time=0.45 ms\n", "")
        if "MISSING_AGENT" in cmd[-1]:
            return subprocess.CompletedProcess(cmd, 0, "READY\n", "")
        p = subprocess.run(
            [sys.executable, "-u", str(agent_script), "--probe-once", "--timeout-s", "0.5", "--node-id", "0_310"],
            env=sub_env,
            capture_output=True,
            text=True,
            check=False,
        )
        return subprocess.CompletedProcess(cmd, p.returncode, p.stdout, p.stderr)

    ok_pre, steps_pre, probe_out = run_autolife_preflight("ubuntu@10.1.244.50", node_id="0_310", run_cmd_fn=_preflight_runner)
    assert ok_pre is True and [s.status for s in steps_pre] == ["PASS", "PASS", "PASS"]
    assert probe_out is not None and probe_out["ok"] is True

    # 2) --stream via SshAutolifeGripperClient talking to real onboard_gripper_agent.py subprocess
    orig_popen = subprocess.Popen
    monkeypatch.setattr(
        "device_connect.autolife_ssh.subprocess.Popen",
        lambda _cmd, **kw: orig_popen(
            [
                sys.executable,
                "-u",
                str(agent_script),
                "--stream",
                "--rate-hz",
                "50.0",
                "--min-motor-deg",
                "10.0",
                "--max-motor-deg",
                "350.0",
                "--overshoot-tol-deg",
                "5.0",
                "--node-id",
                "0_310",
            ],
            env=sub_env,
            **kw,
        ),
    )

    client = SshAutolifeGripperClient(
        "ubuntu@10.1.244.50",
        node_id="0_310",
        rate_hz=50.0,
        min_motor_deg=10.0,
        max_motor_deg=350.0,
    )
    client.start(timeout_s=2.5)
    try:
        snap1 = client.read_snapshot()
        assert snap1.connected is True
        assert snap1.left.deg == pytest.approx(179.81703595564525)

        with pytest.raises(ValueError):
            client.send_target_deg(left_deg=0.0, right_deg=200.0)
        client.send_target_deg(left_deg=150.0, right_deg=200.0)
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            if published_log.is_file() and published_log.read_bytes().endswith(b"\n"):
                break
            time.sleep(0.005)
        pub_entries = [json.loads(line) for line in published_log.read_text(encoding="utf-8").splitlines() if line.strip()]
        assert len(pub_entries) >= 1
        assert pub_entries[0]["topic"] == "/topic_arm_gripper_target_joints_position_0_310"
        assert pub_entries[0]["data"] == {
            "left_gripper_target_joints_position": [150.0],
            "right_gripper_target_joints_position": [200.0],
        }

        # Inject communication_lost -> client must transition to comm_lost=True and deg=None (Fail-Closed)
        feed_file.write_text(json.dumps(bad_j), encoding="utf-8")
        snap_lost = client.read_snapshot()
        for _ in range(80):
            if snap_lost.left.deg is None and snap_lost.left.comm_lost:
                break
            time.sleep(0.02)
            snap_lost = client.read_snapshot()
        assert snap_lost.left.deg is None and snap_lost.right.deg is None
        assert snap_lost.left.comm_lost is True and snap_lost.right.comm_lost is True
    finally:
        client.close()


def test_preflight_malformed_json_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_and_validate_user_host("") == ("ubuntu@10.1.244.50", "ubuntu", "10.1.244.50")
    for bad in ("10.1.244.50", "-oProxyCommand=id@10.0.0.1", "ubuntu@-bad", "ubuntu@10..1", "u@h;rm"):
        with pytest.raises(ValueError):
            parse_and_validate_user_host(bad)

    def _corrupt_probe(cmd: list[str], **_: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "ping":
            return subprocess.CompletedProcess(cmd, 0, "time=0.80 ms\n", "")
        if "MISSING_AGENT" in cmd[-1]:
            return subprocess.CompletedProcess(cmd, 0, "READY\n", "")
        return subprocess.CompletedProcess(cmd, 0, "{truncated_non_json_log\n", "")

    ok_bad, steps_bad, _ = run_autolife_preflight("ubuntu@10.1.244.50", run_cmd_fn=_corrupt_probe)
    assert ok_bad is False and [s.status for s in steps_bad] == ["PASS", "PASS", "FAIL"]


def test_capture_live_pika_poses_time_domain_lock_and_l2_quat(monkeypatch: pytest.MonkeyPatch) -> None:
    for bad_kwargs in (
        {"duration_sec": 0.0},
        {"duration_sec": -1.0},
        {"duration_sec": float("inf")},
        {"duration_sec": True},
        {"side": "center"},
        {"topic": "   "},
        {"countdown_sec": -1},
        {"countdown_sec": True},
    ):
        with pytest.raises(ValueError):
            capture_live_pika_poses(**bad_kwargs)  # type: ignore[arg-type]

    events: list[str] = []
    subscribed_topics: list[str] = []

    def _make_msg(sec: int, nsec: int, quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)) -> Any:
        return types.SimpleNamespace(
            header=types.SimpleNamespace(stamp=types.SimpleNamespace(sec=sec, nanosec=nsec)),
            pose=types.SimpleNamespace(
                position=types.SimpleNamespace(x=0.1, y=-0.2, z=0.3),
                orientation=types.SimpleNamespace(x=quat[0], y=quat[1], z=quat[2], w=quat[3]),
            ),
        )

    def _run_fake_capture(
        msgs: list[Any],
        *,
        topic: str | None = None,
        side: str = "left",
        countdown_sec: int = 2,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]]]:
        events.clear()
        subscribed_topics.clear()
        idx = {"i": 0}
        cb_holder: dict[str, Any] = {}

        class _Node:
            def __init__(self, *_a: Any, **_k: Any) -> None:
                events.append("node")

            def create_subscription(self, _t: Any, top: str, cb: Any, _qos: Any) -> None:
                events.append("subscribe")
                subscribed_topics.append(top)
                cb_holder["cb"] = cb

            def destroy_node(self) -> None:
                events.append("destroy")

        fake_rclpy = types.ModuleType("rclpy")
        fake_rclpy.init = lambda **_k: events.append("init")  # type: ignore[attr-defined]
        fake_rclpy.shutdown = lambda: events.append("shutdown")  # type: ignore[attr-defined]

        def _spin_once(_node: Any, timeout_sec: float = 0.02) -> None:
            if idx["i"] < len(msgs):
                cb_holder["cb"](msgs[idx["i"]])
                idx["i"] += 1

        fake_rclpy.spin_once = _spin_once  # type: ignore[attr-defined]
        fake_node_mod = types.ModuleType("rclpy.node")
        fake_node_mod.Node = _Node  # type: ignore[attr-defined]
        fake_qos_mod = types.ModuleType("rclpy.qos")
        fake_qos_mod.qos_profile_sensor_data = 10  # type: ignore[attr-defined]
        fake_geom = types.ModuleType("geometry_msgs")
        fake_geom_msg = types.ModuleType("geometry_msgs.msg")
        fake_geom_msg.PoseStamped = object  # type: ignore[attr-defined]

        monkeypatch.setitem(sys.modules, "rclpy", fake_rclpy)
        monkeypatch.setitem(sys.modules, "rclpy.node", fake_node_mod)
        monkeypatch.setitem(sys.modules, "rclpy.qos", fake_qos_mod)
        monkeypatch.setitem(sys.modules, "geometry_msgs", fake_geom)
        monkeypatch.setitem(sys.modules, "geometry_msgs.msg", fake_geom_msg)
        monkeypatch.setattr(pika_cap_mod.time, "sleep", lambda _s: events.append("sleep"))
        t_seq = iter([100.0, 100.01, 100.02, 100.03, 100.04, 100.5])
        monkeypatch.setattr(pika_cap_mod.time, "monotonic", lambda: next(t_seq, 101.0))
        return capture_live_pika_poses(topic, 0.2, side=side, countdown_sec=countdown_sec)

    # Monotonic domain lock + default right topic + L2 quaternion boundary (||q||_2 = 1.2e-12 > 1e-12)
    ts_m, pos_m, rot_m, recs_m = _run_fake_capture(
        [_make_msg(0, 0, (6e-13, 6e-13, 6e-13, 6e-13)), _make_msg(0, 0)],
        side="right",
    )
    assert subscribed_topics == ["/pika_pose_r"]
    assert events.index("sleep") < events.index("subscribe")
    assert events[-2:] == ["destroy", "shutdown"]
    assert len(recs_m) == 2 and pos_m.shape == (2, 3) and rot_m.shape == (2, 3, 3)
    assert np.all(np.diff(ts_m) >= 0.0)
    assert np.allclose(rot_m[0], sm.quat_xyzw_to_rotmat([6e-13, 6e-13, 6e-13, 6e-13], norm_metric="l2"))

    # Header domain lock
    ts_h, _, _, _ = _run_fake_capture([_make_msg(1700000000, 100_000_000), _make_msg(1700000000, 200_000_000)])
    assert subscribed_topics == ["/pika_pose_l"]
    assert np.allclose(ts_h, [1700000000.1, 1700000000.2])

    # Domain mixing, non-monotonic header, L2 near-zero quaternion, and empty stream all fail closed & clean up
    with pytest.raises(ValueError, match="Mixed invalid/zero"):
        _run_fake_capture([_make_msg(1700000000, 0), _make_msg(0, 0)], countdown_sec=0)
    assert events[-2:] == ["destroy", "shutdown"]

    with pytest.raises(ValueError, match="Mixed non-zero"):
        _run_fake_capture([_make_msg(0, 0), _make_msg(1700000000, 0)], countdown_sec=0)

    with pytest.raises(ValueError, match="Non-monotonic"):
        _run_fake_capture([_make_msg(1700000005, 0), _make_msg(1700000004, 0)], countdown_sec=0)

    with pytest.raises(ValueError, match="near-zero norm"):
        _run_fake_capture([_make_msg(0, 0, (1e-12, 0.0, 0.0, 0.0))], countdown_sec=0)

    with pytest.raises(TimeoutError):
        _run_fake_capture([], countdown_sec=0)
    assert events[-2:] == ["destroy", "shutdown"]


def test_device_connect_ast_import_boundary_and_onboard_subset_isolation(tmp_path: Path) -> None:
    pkg_dir = REPO_ROOT / "embodiment" / "device_connect"
    py_files = sorted(pkg_dir.glob("*.py"))
    assert len(py_files) >= 6

    forbidden_packages = {
        "robot_safety",
        "gripper_mapping",
        "virtual_camera",
        "robot_posture",
        "policy_contract",
        "spatial_calibration",
        "robot_kinematics",
        "data_pipeline",
        "train",
        "inference",
        "verification",
        "studio",
        "torch",
        "lerobot",
        "scipy",
        "cv2",
        "rerun",
    }
    lazy_only_packages = {"rclpy", "geometry_msgs", "std_msgs", "serial", "yaml"}
    allowed_non_stdlib = {"numpy", "se3_math", "embodiment_specs", "device_connect"} | lazy_only_packages
    stdlib_names = set(sys.stdlib_module_names) | {"__future__"}
    banned_helpers = {
        "_strict_bool",
        "_as_strict_bool",
        "_as_strict_int",
        "_req_finite_float",
        "_frozen_vec",
        "_bound",
    }

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for top_node in tree.body:
            if isinstance(top_node, ast.Import):
                for alias in top_node.names:
                    top = alias.name.split(".")[0]
                    assert top not in lazy_only_packages, f"Top-level IO import {alias.name} in {py_file.name}"
            elif isinstance(top_node, ast.ImportFrom) and top_node.module:
                top = top_node.module.split(".")[0]
                assert top not in lazy_only_packages, f"Top-level IO import {top_node.module} in {py_file.name}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in forbidden_packages, f"Forbidden dependency {alias.name} in {py_file.name}"
                    assert top in stdlib_names or top in allowed_non_stdlib, (
                        f"Unexpected dependency {alias.name} in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".")[0]
                assert top not in forbidden_packages, f"Forbidden dependency {node.module} in {py_file.name}"
                assert top in stdlib_names or top in allowed_non_stdlib, (
                    f"Unexpected dependency {node.module} in {py_file.name}"
                )
            elif isinstance(node, ast.FunctionDef):
                assert node.name not in banned_helpers, f"Reinvented helper {node.name} in {py_file.name}"

    for sym in dc.__all__:
        assert hasattr(dc, sym), f"Missing exported symbol {sym}"

    # Fresh interpreter check: importing device_connect loads zero heavy/lazy/L2 packages
    probe = (
        "import json, sys, device_connect\n"
        "banned = ('rclpy', 'serial', 'yaml', 'cv2', 'scipy', 'torch', 'lerobot', "
        "'robot_safety', 'gripper_mapping', 'virtual_camera', 'robot_posture', 'policy_contract', "
        "'spatial_calibration', 'robot_kinematics')\n"
        "print(json.dumps([m for m in banned if m in sys.modules]))\n"
    )
    repo_env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            str(REPO_ROOT / s) if s else str(REPO_ROOT)
            for s in ("", "core", "embodiment", "policy", "robot_ops")
        ),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        env=repo_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(proc.stdout) == []

    # Simulate onboard partial sync (only se3_math, rigid_body, embodiment_specs + 3 onboard device_connect files)
    staged = tmp_path / "staged_onboard"
    for src_rel, full_pkg in (
        ("core/se3_math", "se3_math"),
        ("core/rigid_body", "rigid_body"),
        ("embodiment/embodiment_specs", "embodiment_specs"),
    ):
        shutil.copytree(REPO_ROOT / src_rel, staged / full_pkg)
    (staged / "device_connect").mkdir(parents=True)
    for fname in ("__init__.py", "autolife_ros2_protocol.py", "onboard_gripper_agent.py"):
        shutil.copy2(pkg_dir / fname, staged / "device_connect" / fname)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(staged)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    onboard_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from device_connect import *; "
            "assert 'parse_autolife_gripper_feedback' in globals() and 'parse_joints_status_raw_payload' in globals()",
        ],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert onboard_proc.returncode == 0, onboard_proc.stderr
