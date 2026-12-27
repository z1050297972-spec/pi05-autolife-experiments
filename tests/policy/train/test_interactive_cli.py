"""``train/interactive_cli.py`` 交互向导与零 GPU 契约自检回归测试。"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterator

from train.interactive_cli import (
    _write_synthetic_chunk_anchored_meta,
    main,
    run_interactive_session,
    run_offline_self_checks,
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


def test_train_cli_non_interactive_flags() -> None:
    ok, items = run_offline_self_checks()
    assert ok is True
    assert len(items) == 3
    assert main(["--self-check", "--show-presets"]) == 0
    assert main(["--allow-online", "--self-check"]) == 0


def test_train_interactive_scan_inspect_and_command_gen(tmp_path: Path) -> None:
    good_ds = tmp_path / "demo_umi_lerobot_pi05"
    bad_ds = tmp_path / "legacy_01_lerobot_pi05"
    _write_synthetic_chunk_anchored_meta(good_ds)
    _write_synthetic_chunk_anchored_meta(bad_ds, gripper_unit="legacy_01")

    in_fn, out_fn, logs = _scripted_io(
        [
            "1",
            "",
            "2",
            str(good_ds),
            "v2_vis_servo",
            "3",
            "5",
            str(good_ds),
            str(tmp_path / "ckpt_out"),
            "20000",
            "8",
            "v3_virtual_cam",
            "6",
            "0",
        ]
    )
    assert run_interactive_session(datasets_root=tmp_path, input_fn=in_fn, output_fn=out_fn) == 0
    joined = "\n".join(logs)
    assert "[VALID  ]" in joined and "[INVALID]" in joined
    assert "20D 块锚定数据集契约核验通过" in joined
    assert "--policy.empty_cameras=1" in joined
    assert "--policy.chunk_size=50" in joined
    assert "--policy.use_relative_actions=false" in joined
    assert "--autolife-da-preset=v3_virtual_cam" in joined
