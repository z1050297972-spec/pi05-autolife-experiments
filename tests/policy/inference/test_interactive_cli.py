"""``inference/interactive_cli.py`` 交互诊断与 C2 协议往返自检回归测试。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterator

from inference.interactive_cli import main, run_interactive_session, run_offline_self_checks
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
