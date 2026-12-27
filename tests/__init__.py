"""项目回归测试。"""

from pathlib import Path

_TESTS_ROOT = Path(__file__).resolve().parent
_CATEGORY_DIRS = ("core", "embodiment", "policy", "robot_ops")


def _format_target(target: Path) -> str:
    try:
        return target.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return target.as_posix()


def _resolve_test_target(arg: str) -> str | None:
    rel = arg.removesuffix("/")
    if not rel or rel.startswith("-"):
        return None
    rel_path = Path(rel)
    if rel_path.is_absolute():
        return None
    parts = rel_path.parts
    if not parts or parts[0] == "tests" or not all(p.isidentifier() for p in parts):
        return None

    direct = _TESTS_ROOT.joinpath(*parts)
    if direct.is_dir():
        return _format_target(direct)

    if len(parts) == 1:
        for cat in _CATEGORY_DIRS:
            candidate = _TESTS_ROOT / cat / parts[0]
            if candidate.is_dir():
                return _format_target(candidate)
    return None


def pytest_configure(config):
    """在 pytest 解析完选项后，只将分类目录或模块名位置参数映射到 tests/ 下对应目录。"""
    for i, arg in enumerate(config.args):
        resolved = _resolve_test_target(arg)
        if resolved is not None:
            config.args[i] = resolved
