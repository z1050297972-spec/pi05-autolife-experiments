"""``robot_safety/interactive_cli.py`` 交互沙盒与急停锁存复位回归测试。"""

from __future__ import annotations

from typing import Callable, Iterator

from robot_safety import ESTOP_MANUAL_RESET_ACK
from robot_safety.interactive_cli import main, run_interactive_session, run_offline_self_checks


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


def test_robot_safety_cli_non_interactive_self_check() -> None:
    ok, items = run_offline_self_checks()
    assert ok is True
    assert len(items) == 7
    assert main(["--self-check"]) == 0


def test_robot_safety_interactive_sandbox_drill() -> None:
    # Step 3 (20D canonical E* action) tested in isolation first so accepted=True is strictly proven
    in_20d, out_20d, logs_20d = _scripted_io(["3", "", "3", "0.005 0.0 0.0 0 0 1 0.0225", "0"])
    assert run_interactive_session(input_fn=in_20d, output_fn=out_20d) == 0
    joined_20d = "\n".join(logs_20d)
    assert joined_20d.count("accepted=True") == 2
    assert "accepted=False" not in joined_20d
    assert "(175.00°)" in joined_20d and "GRIP_STEP" in joined_20d

    in_fn, out_fn, logs = _scripted_io(
        [
            "1",
            "2",
            "",
            "3",
            "",
            "4",
            "1",
            "4",
            "2",
            "unit_test_drill",
            "4",
            "3",
            ESTOP_MANUAL_RESET_ACK,
            "5",
            "both",
            "2",
            "6",
            "0",
        ]
    )
    assert run_interactive_session(input_fn=in_fn, output_fn=out_fn) == 0
    joined = "\n".join(logs)
    assert "POS_STEP" in joined and "ROT_STEP" in joined
    assert "accepted=False" in joined
    assert "E-Stop 已复位，当前锁存状态: is_estopped=False" in joined
    assert "active_arms=('left', 'right')" in joined
