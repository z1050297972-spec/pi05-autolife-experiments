"""Offline RTC defaults, launch arguments and preflight checks."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

from embodiment_specs import DEFAULT_BASE_LINK
from inference.configs.loader import DEFAULT_ROBOT_CONFIG_PATH
from inference.robot.client import ClientConfig, main, parse_client_args
from inference.robot.ood_gates import check_health_contract
from inference.shared.protocol import HealthResponse
from policy_contract import CANONICAL_TABLE_STATE_FORMAT, EXPECTED_ACTION_SEMANTICS, TABLE_AXES


def test_standard_rollout_enables_rtc_and_explicit_cli_overrides_config(tmp_path):
    assert ClientConfig().rtc_enabled is False
    assert parse_client_args([])[0].rtc_enabled is False
    robot_yaml = ["--config", str(DEFAULT_ROBOT_CONFIG_PATH)]
    assert parse_client_args(robot_yaml)[0].rtc_enabled is True
    assert parse_client_args(robot_yaml + ["--mode", "closed_loop_safe"])[0].rtc_enabled is True
    assert parse_client_args(robot_yaml + ["--no-rtc"])[0].rtc_enabled is False
    assert parse_client_args(robot_yaml + ["--rtc"])[0].rtc_enabled is True

    config = tmp_path / "rollout.json"
    config.write_text(json.dumps({"rollout": {"rtc_enabled": False}}))
    assert parse_client_args(["--config", str(config)])[0].rtc_enabled is False
    assert parse_client_args(["--config", str(config), "--rtc"])[0].rtc_enabled is True
    config.write_text(json.dumps({"rollout": {"rtc_enabled": True}}))
    assert parse_client_args(["--config", str(config)])[0].rtc_enabled is True
    assert parse_client_args(["--config", str(config), "--no-rtc"])[0].rtc_enabled is False


def test_step_confirm_ignores_rtc_default_and_rejects_explicit_enable():
    flags = ["--config", str(DEFAULT_ROBOT_CONFIG_PATH), "--mode", "step_confirm"]
    assert parse_client_args(flags)[0].rtc_enabled is False
    assert parse_client_args([*flags, "--rtc", "--no-rtc"])[0].rtc_enabled is False
    with pytest.raises(SystemExit) as err:
        parse_client_args([*flags, "--no-rtc", "--rtc"])
    assert err.value.code == 2


@pytest.mark.parametrize(("option", "value"), [
    ("mode", "step_confirm"), ("active_arms", "left"), ("active_arms", "left,right,right"),
    ("state_format", "eef20d"), ("k_exec", "1"), ("k_exec", "51"),
])
def test_cli_rejects_incompatible_rtc_options_before_device_setup(option, value, capsys):
    with pytest.raises(SystemExit) as exc_info:
        parse_client_args(["--rtc", "--" + option.replace("_", "-"), value])
    assert exc_info.value.code == 2
    assert "RTC" in capsys.readouterr().err


def _config(**overrides):
    args = dict(token="local", rtc_enabled=True, active_arms=("left", "right"), T_base_from_table=np.eye(4))
    return ClientConfig(**(args | overrides))


@pytest.mark.parametrize("change", [
    {"rtc_enabled": 1}, {"rtc_enabled": "false"}, {"mode": "step_confirm"},
    {"active_arms": ("right",)}, {"state_format": "zeros32"}, {"k_exec": 1}, {"k_exec": 51},
])
def test_programmatic_config_rejects_unsafe_rtc_options(change):
    with pytest.raises(ValueError):
        _config(**change).validate()


def test_rtc_rejects_string_boolean_in_yaml(tmp_path):
    config = tmp_path / "bad.yaml"
    config.write_text('rollout:\n  rtc_enabled: "false"\n')
    with pytest.raises(SystemExit):
        parse_client_args(["--config", str(config)])


def test_sync_keeps_step_confirm_and_single_arm():
    _config(rtc_enabled=False, mode="step_confirm", active_arms=("right",), k_exec=1).validate()
    _config(k_exec=2).validate()
    _config(mode="closed_loop_safe", k_exec=50).validate()


def test_rtc_dry_run_refuses_missing_safety_module(tmp_path, monkeypatch):
    table = tmp_path / "table.json"
    table.write_text(json.dumps({
        "schema": "autolife_table_v1", "base_link": DEFAULT_BASE_LINK, "translation_unit": "m",
        "axes": list(TABLE_AXES), "T_base_from_table": np.eye(4).tolist(),
    }))
    monkeypatch.setitem(sys.modules, "robot_safety", None)
    with pytest.raises(ImportError, match="robot_safety"):
        main([
            "--rtc", "--mock-camera", "--mock-robot", "--no-require-real-stage5",
            "--token", "offline", "--table-calibration", str(table), "--server-url", "offline",
        ])


def _health(**overrides):
    args = dict(
        status="ok", ready=True, busy=False, model_id="local", checkpoint="test", device="cpu",
        dtype="float32", chunk_size=50, action_dim=20, expected_state_dim=20, has_norm_stats=True,
        action_semantics=EXPECTED_ACTION_SEMANTICS, warmup_done=True, requests_served=0, server_ts_ns=1,
        expected_state_format=CANONICAL_TABLE_STATE_FORMAT, rtc_enabled=True, server_generation_id="g1",
    )
    return HealthResponse(**(args | overrides))


@pytest.mark.parametrize("change", [
    {"rtc_enabled": False}, {"rtc_enabled": 1}, {"action_semantics": "base_uncalibrated_test"},
    {"expected_state_format": None}, {"action_dim": 32}, {"expected_state_dim": 32},
    {"has_norm_stats": False}, {"chunk_size": 1}, {"chunk_size": 7},
    {"server_generation_id": None}, {"server_generation_id": "  "},
])
def test_rtc_health_refuses_incompatible_or_unidentified_server(change):
    failure = check_health_contract(_health(**change), _config(k_exec=8))
    assert failure is not None and failure.reason and failure.error_type


def test_rtc_health_preserves_sync_compatibility_and_strict_initial_state():
    old = _health(rtc_enabled=False, server_generation_id=None)
    assert check_health_contract(old, _config(rtc_enabled=False)) is None
    assert check_health_contract(_health(chunk_size=2), _config(k_exec=2)) is None
    assert check_health_contract(_health(chunk_size=50), _config(k_exec=50)) is None
    fail = check_health_contract(_health(), _config(strict_init_state=True))
    assert fail is not None and fail.error_type == "MissingStateQuantiles"


def _launch(tmp_path, *args):
    # Isolate the command search path so neither network tools nor model launchers can run.
    for name in ("dirname", "basename", "cat", "env"):
        (tmp_path / name).symlink_to(shutil.which(name))
    for name in ("curl", "ssh"):
        stub = tmp_path / name
        stub.write_text('#!/bin/sh\nprintf "%s\\n" "$*"\n')
        stub.chmod(0o700)
    root = Path(__file__).resolve().parents[3]
    return subprocess.run(
        [shutil.which("bash"), "scripts/launch_real_rollout.sh", *args], cwd=root,
        capture_output=True, text=True, timeout=5,
        env={
            "PATH": str(tmp_path), "HOME": str(tmp_path), "PI05_INFER_TOKEN": "offline",
            "PI05_CHECKPOINT": str(tmp_path), "LOCAL_PYTHON": shutil.which("echo"),
        },
    )


@pytest.mark.parametrize("command", ["server", "dry", "run"])
def test_launcher_passes_rtc_to_workstation_and_robot_with_offline_stubs(tmp_path, command):
    proc = _launch(tmp_path, command, "--rtc", "--yes")
    assert proc.returncode == 0, proc.stderr
    invocation = proc.stdout.splitlines()[-1]
    assert ("server.py" if command == "server" else "client.py") in invocation
    assert invocation.split().count("--rtc") == 1


@pytest.mark.parametrize("command", ["server", "dry", "step", "run"])
def test_launcher_leaves_rtc_to_managed_config(tmp_path, command):
    proc = _launch(tmp_path, command, "--yes")
    assert proc.returncode == 0, proc.stderr
    invocation = proc.stdout.splitlines()[-1]
    assert "--rtc" not in invocation.split()
    if command == "step":
        assert "--mode step_confirm" in invocation


@pytest.mark.parametrize("options", [("--rtc",), ("--", "--rtc")])
def test_launcher_rejects_step_rtc_before_contacting_server(tmp_path, options):
    proc = _launch(tmp_path, "step", *options)
    assert proc.returncode == 2 and "step_confirm" in proc.stderr
    assert "--rtc" in proc.stderr and "Usage:" not in proc.stderr
    assert not proc.stdout


def test_launcher_help_describes_rtc(tmp_path):
    proc = _launch(tmp_path, "--help")
    assert proc.returncode == 0 and "--rtc" in proc.stdout


def test_launcher_groups_model_and_robot_outputs_and_keeps_operators_video_rate(tmp_path):
    from inference.configs import DEFAULT_WORKSTATION_CONFIG_PATH
    from inference.workstation.server import parse_server_args

    proc = _launch(tmp_path, "dry", "--video-fps", "5", "--no-collect")
    assert proc.returncode == 0, proc.stderr
    command = proc.stdout.splitlines()[-1].split()
    session = command[command.index("--session-id") + 1]
    assert "dry_run" in session
    assert command[command.index("--video-fps") + 1] == "5"
    robot = ["--config", str(DEFAULT_ROBOT_CONFIG_PATH)]
    assert parse_client_args(robot)[0].video_fps == 10
    assert parse_client_args([*robot, "--video-fps", "0"])[0].video_fps == 0
    workstation = ["--config", str(DEFAULT_WORKSTATION_CONFIG_PATH)]
    assert parse_server_args(workstation)[0].save_model_io is True
    assert parse_server_args([*workstation, "--no-save-model-io"])[0].save_model_io is False


@pytest.mark.parametrize("flag,value", [
    ("--video-fps", "-1"), ("--video-fps", "nan"), ("--video-fps", "31"), ("--session-id", "../escape"),
])
def test_log_options_fail_before_device_setup(flag, value):
    with pytest.raises(SystemExit) as error:
        parse_client_args([flag, value])
    assert error.value.code == 2


def test_collect_checks_identity_before_overwriting_robot_logs(tmp_path):
    root = Path(__file__).resolve().parents[3]
    for name in ("dirname", "mkdir", "rsync"):
        (tmp_path / name).symlink_to(shutil.which(name))
    ssh = tmp_path / "ssh"
    ssh.write_text('#!/bin/sh\nwhile [ "$#" -gt 0 ] && [ "$1" != rsync ]; do shift; done\n'
                   '[ "$1" = rsync ] || exit 10\nexec "$@"\n')
    ssh.chmod(0o700)
    local = tmp_path / "local" / "run1"
    remote = tmp_path / "remote"
    for directory in (local, remote):
        (directory / "frames").mkdir(parents=True)
        (directory / "frames" / "test.jpg").write_bytes(str(directory).encode())
    previous = '{"event":"session_start","session_id":"run1"}\n'
    (local / "session.jsonl").write_text(previous)
    (remote / "session.jsonl").write_text('{"event":"session_start","session_id":"different"}\n')
    (remote / ".session_token").write_text("do-not-collect")

    def collect():
        return subprocess.run(
            [shutil.which("bash"), "scripts/launch_real_rollout.sh", "collect", "run1",
             "--log-dir", str(remote), "--robot-host", "stub"], cwd=root, text=True,
            capture_output=True, timeout=10, check=False,
            env={"PATH": str(tmp_path), "HOME": str(tmp_path), "LOCAL_PYTHON": sys.executable,
                 "PI05_LOCAL_ROLLOUT_DIR": str(local.parent), "OPENBLAS_NUM_THREADS": "1"},
        )

    assert collect().returncode != 0
    assert (local / "session.jsonl").read_text() == previous
    assert (local / "frames" / "test.jpg").read_text() == str(local)
    (remote / "session.jsonl").write_text(previous + '{"event":"session_end","steps_completed":0}\n')
    result = collect()
    assert result.returncode == 0, result.stderr
    assert (local / "frames" / "test.jpg").read_text() == str(remote)
    assert (local / "index.html").is_file() and not (local / ".session_token").exists()


@pytest.mark.parametrize(("flags", "steps"), [
    ((), 2), (("--rtc",), 2), (("--no-rtc",), 1), (("--steps", "1"), 1),
    (("--rtc", "--steps", "5"), 5), (("--no-rtc", "--", "--rtc"), 2),
])
def test_dry_launcher_exercises_a_second_inference_for_rtc(tmp_path, flags, steps):
    proc = _launch(tmp_path, "dry", *flags)
    assert proc.returncode == 0
    assert f"--steps {steps} " in proc.stdout.splitlines()[-1] + " "


def test_launcher_matches_client_rtc_override_precedence(tmp_path):
    proc = _launch(tmp_path, "dry", "--rtc", "--", "--no-rtc")
    assert proc.returncode == 0
    assert "--steps 1 " in proc.stdout.splitlines()[-1] + " "
