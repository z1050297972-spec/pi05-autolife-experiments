"""外部机载安全包防假绿隔离加载器（P1-02）。

支持两类合法机载安全包入口：
1. 新版 ``robot_safety/*.py``（默认 ``EXP_ROOT / "robot_safety" / "safe_executor.py"``，同目录须含 ``__init__.py`` 与 ``ros2_bridge.py``）；
2. 旧版外部副本 ``stage_5/safety_interface.py``（同目录须含 ``__init__.py`` 与 ``ros2_bridge.py``）。

当目标包位于本仓库外部时，在 ``try/finally`` 中临时隔离 ``sys.modules`` 与 ``sys.path`` 中所有受管包
（``robot_safety`` / ``se3_math`` / ``rigid_body`` / ``relative_pose`` / ``stage_5`` / ``common``），
强制校验全部已加载受管依赖严格位于外部 ``pkg_root`` 下，杜绝借用当前仓库缓存制造假绿。
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.abc
import importlib.machinery
from pathlib import Path
import sys
from typing import Any, Iterator, Sequence

from verification.paths import EXP_ROOT

DEFAULT_ROBOT_SAFETY_PATH = EXP_ROOT / "robot_safety" / "safe_executor.py"

_ISOLATED_PACKAGE_ROOTS: tuple[str, ...] = (
    "robot_safety",
    "se3_math",
    "rigid_body",
    "relative_pose",
    "stage_5",
    "common",
)


def _is_isolated_pkg(mod_name: str) -> bool:
    return any(mod_name == pkg or mod_name.startswith(f"{pkg}.") for pkg in _ISOLATED_PACKAGE_ROOTS)


def _path_resolves_to(entry: str, target: Path) -> bool:
    try:
        return Path(entry or ".").resolve() == target
    except OSError:
        return False


def _entry_contains_isolated_pkg(entry: str) -> bool:
    try:
        base = Path(entry or ".").resolve()
        if not base.is_dir():
            return False
        return any((base / pkg).is_dir() or (base / f"{pkg}.py").is_file() for pkg in _ISOLATED_PACKAGE_ROOTS)
    except OSError:
        return False


class _IsolatedPkgMetaFinder(importlib.abc.MetaPathFinder):
    """在外部安全包验收整个生命周期拦截受管包解析，禁止回退到 sys.path 其他副本。"""

    def __init__(self, pkg_root: Path) -> None:
        self._pkg_root = pkg_root.resolve()

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: Any = None,
    ) -> importlib.machinery.ModuleSpec | None:
        top_pkg = fullname.split(".", 1)[0]
        if top_pkg not in _ISOLATED_PACKAGE_ROOTS:
            return None
        if not (self._pkg_root / top_pkg / "__init__.py").is_file():
            raise ModuleNotFoundError(
                f"Isolated external root {self._pkg_root} lacks package {top_pkg!r} while importing {fullname!r}",
                name=fullname,
            )
        if path is None:
            search_paths = [str(self._pkg_root)]
        else:
            search_paths = []
            for entry in path:
                try:
                    if Path(entry).resolve().is_relative_to(self._pkg_root):
                        search_paths.append(entry)
                except OSError:
                    continue
            if not search_paths:
                raise ModuleNotFoundError(
                    f"Isolated external root {self._pkg_root} has no valid search path for {fullname!r}",
                    name=fullname,
                )
        spec = importlib.machinery.PathFinder.find_spec(fullname, search_paths, target)
        if spec is None:
            raise ModuleNotFoundError(
                f"Isolated external root {self._pkg_root} lacks module {fullname!r}",
                name=fullname,
            )
        if spec.origin and spec.origin not in ("built-in", "frozen", "namespace"):
            if not Path(spec.origin).resolve().is_relative_to(self._pkg_root):
                raise ModuleNotFoundError(
                    f"Isolated external root {self._pkg_root} resolved {fullname!r} outside root: {spec.origin}",
                    name=fullname,
                )
        return spec


def _assert_loaded_deps_under(pkg_root: Path) -> None:
    for dep_name in [k for k in sys.modules if _is_isolated_pkg(k)]:
        dep_mod = sys.modules[dep_name]
        dep_file = getattr(dep_mod, "__file__", None)
        if dep_file:
            resolved_dep = Path(dep_file).resolve()
            if not resolved_dep.is_relative_to(pkg_root):
                raise ImportError(
                    f"External dependency {dep_name!r} resolved to {resolved_dep}, outside {pkg_root}."
                )
        else:
            dep_paths = list(getattr(dep_mod, "__path__", ()) or ())
            if not dep_paths or not all(Path(p).resolve().is_relative_to(pkg_root) for p in dep_paths):
                raise ImportError(
                    f"External dependency {dep_name!r} resolved outside {pkg_root}: {dep_paths!r}."
                )


def validate_safety_package_path(
    safety_path: Path,
    submodule: str | None = None,
) -> tuple[Path, Path, str, Path]:
    """校验安全包入口路径，返回 ``(entry_path, pkg_dir, target_mod_name, expected_file)``。

    - ``submodule=None`` 或 ``"__init__"``：新版返回 ``robot_safety``（``__init__.py``），旧版返回 ``stage_5.safety_interface``；
    - 具名 ``submodule``（如 ``"ros2_bridge"``、``"safe_executor"``）：返回 ``<pkg>.<submodule>`` 与 ``<pkg_dir>/<submodule>.py``。
    """
    s_path = Path(safety_path).resolve()
    if not s_path.is_file():
        raise FileNotFoundError(f"Robot safety module path not found: {s_path}")

    pkg_dir = s_path.parent
    pkg_name = pkg_dir.name
    is_valid_new = (
        pkg_name == "robot_safety"
        and s_path.suffix == ".py"
        and (pkg_dir / "__init__.py").is_file()
        and (pkg_dir / "ros2_bridge.py").is_file()
    )
    is_valid_legacy = (
        pkg_name == "stage_5"
        and s_path.name == "safety_interface.py"
        and (pkg_dir / "__init__.py").is_file()
        and (pkg_dir / "ros2_bridge.py").is_file()
    )
    if not (is_valid_new or is_valid_legacy):
        raise ValueError(
            f"Invalid robot safety path {s_path}: expected a valid 'robot_safety/*.py' or "
            "'stage_5/safety_interface.py' inside a package directory containing '__init__.py' and 'ros2_bridge.py'."
        )

    if submodule is None or submodule == "__init__":
        if pkg_name == "robot_safety":
            target_mod_name = "robot_safety"
            expected_file = (pkg_dir / "__init__.py").resolve()
        else:
            target_mod_name = "stage_5.safety_interface"
            expected_file = (pkg_dir / "safety_interface.py").resolve()
    else:
        target_mod_name = f"{pkg_name}.{submodule}"
        expected_file = (pkg_dir / f"{submodule}.py").resolve()

    if not expected_file.is_file():
        raise ValueError(
            f"Invalid robot safety path {s_path}: requested submodule {submodule!r} missing file {expected_file}."
        )
    return s_path, pkg_dir, target_mod_name, expected_file


@contextlib.contextmanager
def load_safety_submodule(
    safety_path: Path,
    submodule: str | None = None,
) -> Iterator[tuple[Any, Path]]:
    """按目标路径加载机载安全模块；若位于本仓外则执行严格隔离并在 ``finally`` 完整还原。"""
    _s_path, pkg_dir, target_mod_name, expected_file = validate_safety_package_path(safety_path, submodule)
    exp_root_resolved = EXP_ROOT.resolve()
    local_robot_safety_dir = (exp_root_resolved / "robot_safety").resolve()

    if pkg_dir == local_robot_safety_dir:
        mod = importlib.import_module(target_mod_name)
        mod_file = Path(getattr(mod, "__file__", "") or "").resolve()
        if mod_file != expected_file:
            raise ValueError(f"Resolved {target_mod_name} file {mod_file} does not match {expected_file}.")
        yield mod, mod_file
        return

    pkg_root = pkg_dir.parent.resolve()
    saved_modules = {k: v for k, v in sys.modules.items() if _is_isolated_pkg(k)}
    saved_path = list(sys.path)
    finder = _IsolatedPkgMetaFinder(pkg_root)
    try:
        for k in list(saved_modules.keys()):
            sys.modules.pop(k, None)
        sys.path[:] = [str(pkg_root)] + [
            p
            for p in saved_path
            if not _path_resolves_to(p, exp_root_resolved)
            and not _path_resolves_to(p, pkg_root)
            and not _entry_contains_isolated_pkg(p)
        ]
        sys.meta_path.insert(0, finder)
        importlib.invalidate_caches()
        mod = importlib.import_module(target_mod_name)
        mod_file = Path(getattr(mod, "__file__", "") or "").resolve()
        if mod_file.parent != pkg_dir or mod_file != expected_file:
            raise ValueError(f"External {target_mod_name} resolved to {mod_file}, expected {expected_file}.")
        _assert_loaded_deps_under(pkg_root)
        yield mod, mod_file
        _assert_loaded_deps_under(pkg_root)
    finally:
        try:
            sys.meta_path.remove(finder)
        except ValueError:
            pass
        for k in [k for k in sys.modules if _is_isolated_pkg(k)]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        sys.path[:] = saved_path
        importlib.invalidate_caches()


__all__ = [
    "DEFAULT_ROBOT_SAFETY_PATH",
    "load_safety_submodule",
    "validate_safety_package_path",
]
