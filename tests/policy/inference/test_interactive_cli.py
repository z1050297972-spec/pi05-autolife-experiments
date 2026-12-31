"""``inference/interactive_cli.py`` 交互诊断与 C2 协议往返自检回归测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterator

from inference.interactive_cli import (
    DEFAULT_ROLLOUT_SCRIPT_PATH,
    LiveRolloutParams,
    build_rollout_script_command,
    main,
    run_interactive_session,
    run_live_rollout_wizard,
    run_offline_self_checks,
)
from policy_contract import (
    CANONICAL_TABLE_STATE_FORMAT,
    TABLE_AXES,
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_GRIPPER_UNIT,
    EXPECTED_ROTATION_6D_ORDER,
)


def _scripted_io(inputs: list[str]) -> tuple[Callable[[str], str], Callable[[str], None], list[str]]:
    it: Iterator[str] = iter(inputs)
    logs: list[str] = []

    def _in(prompt: str) -> str:
        logs.append(prompt)
        try:
            return next(it)
        except StopIteration as exc:
            raise EOFError from exc

    def _out(msg: str) -> None:
        logs.append(str(msg))

    return _in, _out, logs


def test_inference_cli_non_interactive_flags() -> None:
    ok, items = run_offline_self_checks()
    assert ok is True
    assert len(items) == 4
    assert main(["--self-check", "--inspect-configs"]) == 0


def test_inference_interactive_menu_flow(tmp_path: Path) -> None:
    ckpt = tmp_path / "pretrained_model"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "model.safetensors").write_bytes(b"fake_safetensors_header_bytes")
    (ckpt / "autolife_deploy_meta.json").write_text(
        json.dumps(
            {
                "mode": "umi",
                "expected_state_format": CANONICAL_TABLE_STATE_FORMAT,
                "table_axes": list(TABLE_AXES),
                "table_fingerprint": "f" * 64,
                "action_semantics": EXPECTED_ACTION_SEMANTICS,
                "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,
                "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,
                "gripper_unit": EXPECTED_GRIPPER_UNIT,
            }
        ),
        encoding="utf-8",
    )

    in_fn, out_fn, logs = _scripted_io(
        [
            "1",
            "2",
            str(ckpt),
            "3",
            "1",
            "3",
            "2",
            "5",
            str(ckpt),
            "step_confirm",
            "/home/ubuntu/夹爪标定/桌面.json",
            "5",
            "",
            "invalid_mode",
            "6",
            "0",
        ]
    )
    assert run_interactive_session(input_fn=in_fn, output_fn=out_fn) == 0
    joined = "\n".join(logs)
    assert "20D 部署契约校验       : PASS" in joined
    assert "encoding=raw_rgb224" in joined
    assert "encoding=jpeg_q90" in joined
    assert "step_confirm" in joined
    assert "--table-calibration" in joined and "/home/ubuntu/夹爪标定/桌面.json" in joined
    assert "不支持的客户端安全模式" in joined


def test_build_rollout_script_command_variants() -> None:
    params = LiveRolloutParams(
        checkpoint="/tmp/ckpt/pretrained_model",
        device="cuda:0",
        port=18081,
        workstation_ip="10.1.179.9",
        robot_host="ubuntu@10.1.244.50",
        table_calibration="/home/ubuntu/table.yaml",
        steps="0",
        k_exec="6",
        hz="12.0",
        image_encoding="raw_rgb224",
        use_virtual_camera=False,
        task_override="pick up the cup",
    )
    assert build_rollout_script_command("sync", params) == [
        "bash",
        str(DEFAULT_ROLLOUT_SCRIPT_PATH),
        "sync",
        "--robot-host",
        "ubuntu@10.1.244.50",
    ]
    assert build_rollout_script_command("health", params) == [
        "bash",
        str(DEFAULT_ROLLOUT_SCRIPT_PATH),
        "health",
        "--port",
        "18081",
    ]
    assert build_rollout_script_command("server", params) == [
        "bash",
        str(DEFAULT_ROLLOUT_SCRIPT_PATH),
        "server",
        "--checkpoint",
        "/tmp/ckpt/pretrained_model",
        "--device",
        "cuda:0",
        "--port",
        "18081",
    ]
    run_cmd = build_rollout_script_command("run", params)
    assert run_cmd == [
        "bash",
        str(DEFAULT_ROLLOUT_SCRIPT_PATH),
        "run",
        "--workstation-ip",
        "10.1.179.9",
        "--port",
        "18081",
        "--robot-host",
        "ubuntu@10.1.244.50",
        "--image-encoding",
        "raw_rgb224",
        "--table-calibration",
        "/home/ubuntu/table.yaml",
        "--steps",
        "0",
        "--k-exec",
        "6",
        "--hz",
        "12.0",
        "--",
        "--no-virtual-camera",
        "--task",
        "pick up the cup",
    ]


def test_rollout_uses_310_table_without_prompting(monkeypatch) -> None:
    monkeypatch.delenv("ROBOT_HOST", raising=False)
    monkeypatch.delenv("ROBOT_TABLE", raising=False)
    in_fn, out_fn, logs = _scripted_io(["3", "4", "5", "0"])
    commands = []

    def capture(cmd):
        commands.append(cmd)
        return 0

    assert main(["--rollout"], input_fn=in_fn, output_fn=out_fn, run_cmd_fn=capture) == 0
    assert [cmd[2] for cmd in commands] == ["dry", "step", "run"]
    assert "dry=2" in logs[0] and "RTC" in logs[0]
    assert not any("请输入 310 本机的桌面标定" in line for line in logs)
    for cmd in commands:
        assert cmd.count("--table-calibration") == 1
        assert cmd[cmd.index("--table-calibration") + 1] == "table_calib/autolife_table.json"


def test_rollout_does_not_reuse_table_after_changing_robot(monkeypatch) -> None:
    monkeypatch.delenv("ROBOT_HOST", raising=False)
    monkeypatch.delenv("ROBOT_TABLE", raising=False)
    edit_host = ["c", "", "", "", "", "ubuntu@other-robot", "", "", "", "", "", "", ""]
    in_fn, out_fn, logs = _scripted_io([*edit_host, "3", "/home/ubuntu/other.json", "0"])
    commands = []

    def capture(cmd):
        commands.append(cmd)
        return 0

    assert main(["--rollout"], input_fn=in_fn, output_fn=out_fn, run_cmd_fn=capture) == 0
    assert any("请输入 310 本机的桌面标定" in line for line in logs)
    (cmd,) = commands
    assert cmd[cmd.index("--robot-host") + 1] == "ubuntu@other-robot"
    assert cmd[cmd.index("--table-calibration") + 1] == "/home/ubuntu/other.json"


def test_live_rollout_wizard_end_to_end_and_cli_flag(tmp_path: Path) -> None:
    ckpt = tmp_path / "pretrained_model"
    ckpt.mkdir(parents=True, exist_ok=True)
    (ckpt / "model.safetensors").write_bytes(b"fake_safetensors_header_bytes")
    (ckpt / "autolife_deploy_meta.json").write_text(
        json.dumps(
            {
                "mode": "umi_ego",
                "expected_state_format": CANONICAL_TABLE_STATE_FORMAT,
                "table_axes": list(TABLE_AXES),
                "table_fingerprint": "a" * 64,
                "action_semantics": EXPECTED_ACTION_SEMANTICS,
                "action_chunk_representation": EXPECTED_ACTION_CHUNK_REPRESENTATION,
                "rotation_6d_order": EXPECTED_ROTATION_6D_ORDER,
                "gripper_unit": EXPECTED_GRIPPER_UNIT,
            }
        ),
        encoding="utf-8",
    )

    dispatched: list[list[str]] = []

    def _fake_runner(cmd) -> int:
        dispatched.append(list(cmd))
        return 0

    init = LiveRolloutParams(checkpoint=str(tmp_path / "missing_ckpt"))
    in_fn, out_fn, logs = _scripted_io(
        [
            # 1) 权重目录不存在时尝试启动 server -> 被拦截
            "2",
            # 2) 按 c 修改参数（更新有效 ckpt、cuda:0、18090、2=raw_rgb224、n 关闭虚拟相机、steps=5、k=8、hz=10.0、自定义 task）
            "c",
            str(ckpt),
            "cuda:0",
            "18090",
            "10.1.179.88",
            "ubuntu@10.1.244.50",
            "",
            "2",
            "n",
            "5",
            "8",
            "10.0",
            "pass bottle",
            # 3) 上机前体检 p（不跑真机 SSH）
            "p",
            "n",
            # 4) 执行 1 (sync) 与 2 (server)
            "1",
            "2",
            # 5) 执行 3 (dry，首次未填 table_calibration 会提示补填)，再执行 4 (step) 与 5 (run)
            "3",
            "/home/ubuntu/table_calib/autolife_table.yaml",
            "4",
            "5",
            # 6) 打印命令对 g，退出 0
            "g",
            "0",
        ]
    )
    rc = run_live_rollout_wizard(
        initial_params=init,
        input_fn=in_fn,
        output_fn=out_fn,
        run_cmd_fn=_fake_runner,
    )
    assert rc == 0
    joined = "\n".join(logs)
    assert "[拦截] 模型权重目录不存在" in joined
    assert "20D 部署契约校验       : PASS" in joined
    assert "[当前参数对应的双终端命令]" in joined

    subcmds = [cmd[2] for cmd in dispatched]
    assert subcmds == ["health", "sync", "server", "dry", "step", "run"]
    assert "--no-virtual-camera" in dispatched[-1]
    assert "/home/ubuntu/table_calib/autolife_table.yaml" in dispatched[-1]

    # 验证 --rollout CLI 直达入口及菜单选项 7 入口
    in_rollout, out_rollout, logs_rollout = _scripted_io(["0"])
    assert main(["--rollout"], input_fn=in_rollout, output_fn=out_rollout, run_cmd_fn=_fake_runner) == 0
    assert "真机实时推理启动向导" in "\n".join(logs_rollout)

    in_menu7, out_menu7, logs_menu7 = _scripted_io(["7", "0", "0"])
    assert run_interactive_session(input_fn=in_menu7, output_fn=out_menu7, run_cmd_fn=_fake_runner) == 0
    assert "真机实时推理启动向导" in "\n".join(logs_menu7)
