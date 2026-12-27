"""``virtual_camera/interactive_cli.py`` 交互会话与重投影自检回归测试。"""

from __future__ import annotations

from typing import Callable, Iterator

from virtual_camera import load_virtual_camera_config
from virtual_camera.interactive_cli import main, run_interactive_session, run_offline_self_checks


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


def test_virtual_camera_cli_non_interactive_flags() -> None:
    cfg = load_virtual_camera_config()
    ok, items = run_offline_self_checks(cfg)
    assert ok is True
    assert len(items) == 4
    assert main(["--self-check", "--show-table"]) == 0


def test_virtual_camera_interactive_menu_flow() -> None:
    in_fn, out_fn, logs = _scripted_io(
        [
            "1",
            "2",
            "2",
            "1",
            "",
            "3",
            "2",
            "3",
            "e",
            "0.01 0.0 0.0",
            "3",
            "2",
            "1",
            "0.0 0.0 -0.1",
            "3",
            "2",
            "2",
            "bad_frame",
            "4",
            "18.0 -5.0 6.0",
            "6",
            "0",
        ]
    )
    assert run_interactive_session(input_fn=in_fn, output_fn=out_fn) == 0
    joined = "\n".join(logs)
    assert "in_bounds_ratio" in joined
    assert "传感器画幅内=" in joined
    assert "对应原始畸变像素=" in joined
    assert "Z_C* <= 0" in joined
    assert "不支持的坐标系" in joined
    assert "光学角往返还原" in joined
