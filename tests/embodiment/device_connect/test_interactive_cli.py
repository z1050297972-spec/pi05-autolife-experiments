"""``device_connect/interactive_cli.py`` 交互会话与非交互自检回归测试。"""

from __future__ import annotations

from typing import Callable, Iterator

from device_connect.interactive_cli import main, run_interactive_session, run_offline_self_checks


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


def test_device_connect_cli_non_interactive_flags() -> None:
    ok, items = run_offline_self_checks()
    assert ok is True
    assert len(items) == 5
    assert main(["--self-check", "--inspect-snapshots"]) == 0


def test_device_connect_interactive_menu_flow_and_eof() -> None:
    in_fn, out_fn, logs = _scripted_io(
        [
            "1",
            "n",
            "2",
            "0.85",
            "2",
            '{"AS5047":{"rad":0.85}}',
            "2",
            "not_a_number",
            "3",
            "",
            "",
            "",
            "4",
            "",
            "2",
            "5",
            "2",
            "6",
            "9",
            "0",
        ]
    )
    assert run_interactive_session(input_fn=in_fn, output_fn=out_fn) == 0
    joined = "\n".join(logs)
    assert "换算结果: 物理开度=" in joined
    assert "解析结果: 物理开度=" in joined
    assert "READY (三项预检全绿)" in joined
    assert "MockPikaReader" in joined
    assert "无效选项" in joined

    eof_in, eof_out, _ = _scripted_io([])
    assert run_interactive_session(input_fn=eof_in, output_fn=eof_out) == 0

    sub_eof_in, sub_eof_out, _ = _scripted_io(["1"])
    assert run_interactive_session(input_fn=sub_eof_in, output_fn=sub_eof_out) == 0
