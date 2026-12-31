"""``scripts/cli.py`` 四分类聚合交互终端路由、延迟导入与一键自检测试。"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
CLI_PATH = REPO_ROOT / "scripts" / "cli.py"


def _load_cli_module():
    spec = importlib.util.spec_from_file_location("repo_unified_cli", CLI_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["repo_unified_cli"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_registry_covers_four_categories_and_eleven_tools() -> None:
    cli = _load_cli_module()
    assert tuple(c.key for c in cli.CATEGORIES) == ("core", "embodiment", "policy", "robot_ops")
    assert len(cli.TOOL_BY_NAME) == 11
    assert set(cli.TOOL_BY_NAME) == {
        "spatial_calibration", "device_connect", "virtual_camera", "gripper_mapping",
        "data_pipeline", "train", "inference", "robot_safety", "verification", "trajectory_replay",
        "umi_teleop",
    }
    umi = cli.TOOL_BY_NAME["umi_teleop"]
    assert umi.category == "robot_ops" and umi.module_path == "robot_posture.umi_teleop.cli"
    assert umi.self_check_argv == ("--mode", "demo")
    for tool in cli.TOOL_BY_NAME.values():
        target_py = REPO_ROOT.joinpath(tool.category, *tool.module_path.split(".")).with_suffix(".py")
        assert target_py.is_file(), f"Missing target CLI file: {target_py}"


def test_cli_import_is_lazy_with_zero_heavy_deps() -> None:
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('hub', {str(CLI_PATH)!r})\n"
        "mod = importlib.util.module_from_spec(spec)\n"
        "sys.modules['hub'] = mod\n"
        "spec.loader.exec_module(mod)\n"
        "heavy = [m for m in ('torch', 'lerobot', 'cv2', 'rerun', 'rclpy') if m in sys.modules]\n"
        "assert not heavy, f'Unexpected heavy top-level imports: {heavy}'\n"
        "import robot_posture.umi_teleop.cli\n"
        "assert not set(sys.modules).intersection(('torch', 'lerobot', 'cv2', 'rerun', 'rclpy', 'yaml', "
        "'scipy', 'robot_kinematics', 'spatial_calibration', 'tkinter'))\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_rollout_previews_table_override_without_aiohttp(monkeypatch) -> None:
    monkeypatch.setenv("ROBOT_TABLE", "/home/ubuntu/table_calib/custom.json")
    code = (
        "import sys\n"
        "sys.modules['aiohttp'] = None\n"
        "from scripts.cli import main\n"
        "raise SystemExit(main(['rollout']))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, input="g\n0\n", text=True, capture_output=True, timeout=10
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.count("--table-calibration /home/ubuntu/table_calib/custom.json") == 3


def test_help_list_and_invalid_arguments() -> None:
    cli = _load_cli_module()

    logs: list[str] = []
    assert cli.main(["--help"], output_fn=logs.append) == 0
    assert "python scripts/cli.py" in "\n".join(logs)

    logs.clear()
    assert cli.main(["--list"], output_fn=logs.append) == 0
    catalog = "\n".join(logs)
    for key in ("core", "embodiment", "policy", "robot_ops", "spatial_calibration", "verification"):
        assert key in catalog

    logs.clear()
    assert cli.main(["embodiment", "--list"], output_fn=logs.append) == 0
    emb_text = "\n".join(logs)
    assert "gripper_mapping" in emb_text and "train" not in emb_text

    logs.clear()
    assert cli.main(["unknown_category"], output_fn=logs.append) == 2

    logs.clear()
    assert cli.main(["core", "train"], output_fn=logs.append) == 2


def test_root_and_category_interactive_menu_roundtrip() -> None:
    cli = _load_cli_module()
    # 总菜单: 输无效项 -> 选 1 (core) -> 选 1 (spatial_calibration) -> 选 5 (离线自检) -> 0 退回 core 菜单 -> b 回总菜单 -> 0 退出
    answers = iter(["invalid", "1", "1", "5", "0", "b", "0"])
    logs: list[str] = []
    rc = cli.main([], input_fn=lambda _prompt: next(answers), output_fn=logs.append)
    assert rc == 0
    joined = "\n".join(logs)
    assert "输入无效" in joined
    assert "空间与手眼标定" in joined
    assert "[PASS]" in joined

    # 直接进 robot_ops 分类菜单 -> 选 1 (robot_safety) -> 0 退出子工具 -> 0 退出分类菜单
    answers2 = iter(["1", "0", "0"])
    logs2: list[str] = []
    rc2 = cli.main(["robot_ops"], input_fn=lambda _prompt: next(answers2), output_fn=logs2.append)
    assert rc2 == 0
    assert "安全保护离线演练沙盒" in "\n".join(logs2)


def test_umi_teleop_menu_and_command_routes(monkeypatch) -> None:
    from robot_posture.umi_teleop import cli as umi

    cli = _load_cli_module()
    logs = []
    assert cli.main(["robot_ops", "umi_teleop", "--mode", "demo"], output_fn=logs.append) == 0
    report = json.loads(logs.pop())
    assert report["mode"] == "demo" and report["mock_eef"] > 0 and report["after_release"] == 0

    calls = []
    monkeypatch.setattr(umi, "run_panel", lambda host, mode: calls.append((host, mode)))
    for answers in (["q"], ["0"], ["live", "q"], ["4", "0"]):
        inputs = iter(answers)
        assert cli.main(["umi_teleop"], input_fn=lambda _: next(inputs), output_fn=logs.append) == 0
    assert not calls
    assert all(mode in "\n".join(logs) for mode in ("demo", "check", "preview", "dry-run", "live"))

    inputs = iter(["4", "4", "invalid", "4", "tester@robot", "b", "0"])
    assert cli.main([], input_fn=lambda _: next(inputs), output_fn=logs.append) == 0
    assert calls == [("tester@robot", "dry-run")]
    assert cli.main(["umi_teleop", "--mode", "live", "--host", "other@robot"]) == 0
    assert calls[-1] == ("other@robot", "live")


def test_trajectory_replay_menu_and_command_routes(tmp_path, monkeypatch, capsys) -> None:
    import json

    from tests.policy.data_pipeline.test_umi_strip import (
        _make_synthetic_umi_ego_dataset,
    )

    cli = _load_cli_module()
    monkeypatch.setenv("HOME", str(tmp_path))
    data = tmp_path / "dataset"
    _make_synthetic_umi_ego_dataset(data, ep_lengths=(3, 12))
    answers = iter(["4", "3", str(data), "q", "b", "0"])
    logs: list[str] = []
    assert cli.main([], input_fn=lambda _: next(answers), output_fn=logs.append) == 0
    assert "共 2 条 episode" in "\n".join(logs)
    assert "出错" not in "\n".join(logs)

    assert cli.main(["trajectory_replay", "--dataset", str(data), "--list"]) == 0
    assert "共 2 条 episode" in capsys.readouterr().out
    local = tmp_path / ".config" / "pi05_rollout" / "trajectory_replay.json"
    local.parent.mkdir(parents=True)
    local.write_text(json.dumps({
        "dataset": str(data), "init_pose_json": "unused.json", "table_calibration": "unused.json",
    }))
    assert cli.main(["robot_ops", "trajectory_replay", "--list"]) == 0
    assert "共 2 条 episode" in capsys.readouterr().out
    local.write_text(json.dumps({
        "dataset": str(tmp_path / "other"), "init_pose_json": "unused.json", "table_calibration": "unused.json",
    }))
    out = tmp_path / "out"
    rc = cli.main(["robot_ops", "trajectory_replay", "--dataset", str(data), "--episode", "0",
                   "--no-video", "--out-dir", str(out)])
    assert rc == 0
    assert (out / "trajectory.npz").is_file()
    assert not (out / "replay.mp4").exists()


def test_replay_from_python_without_parquet_dependencies(tmp_path) -> None:
    import os
    import venv

    from tests.policy.data_pipeline.test_umi_strip import (
        _make_synthetic_umi_ego_dataset,
    )

    data = tmp_path / "dataset"
    _make_synthetic_umi_ego_dataset(data, ep_lengths=(3, 12))
    bare = tmp_path / "bare"
    venv.EnvBuilder(with_pip=False, symlinks=True).create(bare)
    env = dict(os.environ, HOME=str(tmp_path), PYTHON_BIN=sys.executable, PYTHONPATH="")
    for args, answers in (
        ([], f"4\n3\n{data}\nq\nb\n0\n"),
        (["trajectory_replay", "--dataset", str(data), "--list"], ""),
        (["robot_ops", "trajectory_replay", "--dataset", str(data), "--list"], ""),
    ):
        proc = subprocess.run(
            [str(bare / "bin/python"), str(CLI_PATH), *args], cwd=tmp_path, env=env,
            input=answers, capture_output=True, text=True, timeout=20, check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert "共 2 条 episode" in proc.stdout, proc.stdout
        assert "出错" not in proc.stdout


def test_category_self_check_and_direct_tool_passthrough() -> None:
    cli = _load_cli_module()

    logs: list[str] = []
    assert cli.main(["policy", "--self-check"], output_fn=logs.append) == 0
    joined = "\n".join(logs)
    assert "[SKIP]" in joined and "data_pipeline" in joined
    assert "[PASS]" in joined and "train" in joined and "inference" in joined

    # 支持直接通过工具短名透传参数给子模块 main()
    assert cli.main(["core", "spatial_calibration", "--self-check"]) == 0
    assert cli.main(["virtual_camera", "--self-check"]) == 0

    # 支持直接进顶层总菜单一眼看到 r) 真机实时推理启动向导，以及从总菜单 r / policy 菜单 r 一键进入
    root_rollout_answers = iter(["r", "0", "3", "r", "0", "b", "0"])
    root_rollout_logs: list[str] = []
    assert cli.main([], input_fn=lambda _: next(root_rollout_answers), output_fn=root_rollout_logs.append) == 0
    root_joined = "\n".join(root_rollout_logs)
    assert "r) 真机实时推理启动向导 [rollout]" in root_joined
    assert root_joined.count("真机实时推理启动向导（前台直连终端") == 2

    # 支持 python scripts/cli.py rollout 与 inference --rollout 直达真机实时推理向导
    rollout_logs: list[str] = []
    assert cli.main(["rollout"], input_fn=lambda _: "0", output_fn=rollout_logs.append) == 0
    assert "真机实时推理启动向导" in "\n".join(rollout_logs)

    rollout_logs2: list[str] = []
    assert cli.main(["inference", "--rollout"], input_fn=lambda _: "0", output_fn=rollout_logs2.append) == 0
    assert "真机实时推理启动向导" in "\n".join(rollout_logs2)


def test_eof_exits_cleanly() -> None:
    cli = _load_cli_module()

    def _raise_eof(_prompt: str) -> str:
        raise EOFError

    logs: list[str] = []
    assert cli.main([], input_fn=_raise_eof, output_fn=logs.append) == 0
    assert cli.main(["embodiment"], input_fn=_raise_eof, output_fn=logs.append) == 0


def test_server_command_passthrough_and_ctrl_c(tmp_path, monkeypatch) -> None:
    cli = _load_cli_module()
    expected_script = str(REPO_ROOT / "scripts" / "launch_real_rollout.sh")
    calls: list[list[str]] = []
    interrupt_once = [True]

    class _FakeProc:
        def __init__(self, cmd: list[str]) -> None:
            calls.append(list(cmd))

        def wait(self) -> int:
            if interrupt_once[0]:
                interrupt_once[0] = False
                raise KeyboardInterrupt
            return 130

    monkeypatch.setattr(cli.subprocess, "Popen", _FakeProc)

    assert cli.main(["server"]) == 130
    assert calls[-1] == ["bash", expected_script, "server"]

    assert cli.main(["server", "--port", "18080", "--rtc", "--device", "cuda:0"]) == 130
    assert calls[-1] == ["bash", expected_script, "server", "--port", "18080", "--rtc", "--device", "cuda:0"]

    assert cli.main(["policy", "server", "--port", "18081"]) == 130
    assert calls[-1] == ["bash", expected_script, "server", "--port", "18081"]

    logs: list[str] = []
    assert cli.run_rollout_server(["--port", "18080"], script_path=tmp_path / "missing.sh", output_fn=logs.append) == 2
    assert "未找到启动脚本" in "\n".join(logs)

    logs.clear()
    assert cli.main(["--help"], output_fn=logs.append) == 0
    assert "python scripts/cli.py server" in "\n".join(logs)

    logs.clear()
    assert cli.main(["--list"], output_fn=logs.append) == 0
    assert "- server" in "\n".join(logs)
