"""外部机载安全包防假绿隔离加载器（P1-02）。

支持两类合法机载安全包入口：
1. 新版 ``robot_safety/*.py``（默认 ``EXP_ROOT / "robot_safety" / "safe_executor.py"``，同目录须含 ``__init__.py`` 及 ``ros2_parsers.py`` / ``ros2_backend.py`` / ``ros2_bridge.py`` 之一）；
2. 旧版外部副本 ``stage_5/safety_interface.py``（同目录须含 ``__init__.py`` 与 ``ros2_bridge.py``）。

当目标包位于本仓库外部时，在 ``try/finally`` 中临时隔离 ``sys.modules`` 与 ``sys.path`` 中所有受管包，
强制校验全部已加载受管依赖严格位于外部 ``pkg_root`` 下，杜绝借用当前仓库缓存制造假绿。
"""

from __future__ import annotations

import contextlib
import importlib
import importlib.abc
import importlib.util
import importlib.machinery
from pathlib import Path
import sys
from typing import Any, Iterator, Sequence

from verification.paths import EXP_ROOT, PIKA_EXPORTER

DEFAULT_ROBOT_SAFETY_PATH = EXP_ROOT / "robot_ops" / "robot_safety" / "safe_executor.py"

_ISOLATED_PACKAGE_ROOTS: tuple[str, ...] = (
    "robot_safety",
    "se3_math",
    "rigid_body",
    "relative_pose",
    "embodiment_specs",
    "device_connect",
    "gripper_mapping",
    "policy_contract",
    "virtual_camera",
    "robot_kinematics",
    "spatial_calibration",
    "stage_5",
    "common",
)


def load_pika_exporter_module(exporter_path: Path) -> Any:
    """仓内导出器走常规导入，指定的其他副本只在加载时临时注册。"""
    path = Path(exporter_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Pika exporter script not found: {path}")
    if path == PIKA_EXPORTER.resolve():
        from data_pipeline.pi05_export import exporter

        return exporter
    spec = importlib.util.spec_from_file_location(f"_pika_exporter_{id(path)}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load exporter module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.modules.pop(spec.name, None)
    return mod


def _is_isolated_pkg(mod_name: str) -> bool:  # 判断给定模块名是否属于受管隔离包及其子模块
    return any(mod_name == pkg or mod_name.startswith(f"{pkg}.") for pkg in _ISOLATED_PACKAGE_ROOTS)  # 精确匹配顶层包或带点号前缀的子模块


def _path_resolves_to(entry: str, target: Path) -> bool:  # 判断 sys.path 条目规范化后是否等于目标路径
    try:  # 捕获文件系统解析异常（如失效挂载或权限问题）
        return Path(entry or ".").resolve() == target  # 空字符串在 Python 中代表当前工作目录 "."，解析后比对绝对路径
    except OSError:  # 无法解析该路径条目时
        return False  # 视作不匹配目标路径


def _entry_contains_isolated_pkg(entry: str) -> bool:  # 检查某个 sys.path 目录中是否包含任意受管包或同名模块
    try:  # 防护异常路径条目导致遍历报错
        base = Path(entry or ".").resolve()  # 将条目（空串按当前目录处理）解析为规范绝对路径
        if not base.is_dir():  # 非目录条目（如 zip 包或无效路径）
            return False  # 跳过检查并返回不包含
        return any((base / pkg).is_dir() or (base / f"{pkg}.py").is_file() for pkg in _ISOLATED_PACKAGE_ROOTS)  # 检查是否存在受管包目录或单文件模块
    except OSError:  # 路径访问失败时
        return False  # 安全回退为 False（实际受管导入仍会被 MetaPathFinder 拦截）


class _IsolatedPkgMetaFinder(importlib.abc.MetaPathFinder):  # 自定义元路径查找器以锁死外部受管包的解析根目录
    """在外部安全包验收整个生命周期拦截受管包解析，禁止回退到 sys.path 其他副本。"""

    def __init__(self, pkg_root: Path) -> None:  # 初始化隔离查找器并绑定外部包根路径
        self._pkg_root = pkg_root.resolve()  # 规范化外部根目录绝对路径（解析符号链接）

    def find_spec(  # 重写查找器钩子以拦截受管包的模块规范定位
        self,  # 当前查找器实例
        fullname: str,  # 待导入的完整模块限定名
        path: Sequence[str] | None = None,  # 父包传入的子模块搜索路径（顶层导入时为 None）
        target: Any = None,  # 重载时的目标旧模块对象（通常为 None）
    ) -> importlib.machinery.ModuleSpec | None:  # 返回严格位于外部根目录下的 ModuleSpec 或交还默认链
        top_pkg = fullname.split(".", 1)[0]  # 提取模块名的顶层包标识
        if top_pkg not in _ISOLATED_PACKAGE_ROOTS:  # 非受管包（如标准库或第三方库）
            return None  # 交由后续默认元路径查找器处理
        if not (self._pkg_root / top_pkg / "__init__.py").is_file():  # 校验外部根目录必须具备真实常规包入口
            raise ModuleNotFoundError(  # 缺失时立即抛出异常，严禁回退到本仓或命名空间包
                f"Isolated external root {self._pkg_root} lacks package {top_pkg!r} while importing {fullname!r}",  # 异常信息注明外部根目录、缺失包与导入全名
                name=fullname,  # 填充异常的缺失模块名属性
            )
        if path is None:  # 顶层包导入
            search_paths = [str(self._pkg_root)]  # 仅允许在外部包根目录内搜索
        else:  # 子模块导入
            search_paths = []  # 初始化过滤后的合法子模块搜索路径列表
            for entry in path:  # 遍历父包传入的候选搜索目录
                try:  # 捕获单条异常路径解析错误
                    if Path(entry).resolve().is_relative_to(self._pkg_root):  # 仅保留解析后仍位于外部根目录内的路径
                        search_paths.append(entry)  # 加入白名单搜索路径
                except OSError:  # 无效或不可解析路径
                    continue  # 忽略该条目并继续过滤
            if not search_paths:  # 所有子模块搜索路径均越界或无效
                raise ModuleNotFoundError(  # 拒绝回退到 sys.path 其他副本
                    f"Isolated external root {self._pkg_root} has no valid search path for {fullname!r}",  # 报错指出无合法搜索路径
                    name=fullname,  # 填充缺失模块名属性
                )
        spec = importlib.machinery.PathFinder.find_spec(fullname, search_paths, target)  # 仅在白名单路径内调用标准 PathFinder 查找规范
        if spec is None:  # 外部根目录内未找到目标模块
            raise ModuleNotFoundError(  # 立即抛错阻断向后续 finder 泄漏
                f"Isolated external root {self._pkg_root} lacks module {fullname!r}",  # 报错说明外部根目录缺少该模块
                name=fullname,  # 填充缺失模块名属性
            )
        if spec.origin and spec.origin not in ("built-in", "frozen", "namespace"):  # 若规范指向真实文件系统源文件
            if not Path(spec.origin).resolve().is_relative_to(self._pkg_root):  # 二次核验解析符号链接后的源文件仍在外部根目录内
                raise ModuleNotFoundError(  # 防止通过软链逃逸回本仓或其他路径
                    f"Isolated external root {self._pkg_root} resolved {fullname!r} outside root: {spec.origin}",  # 报错记录越界解析路径
                    name=fullname,  # 填充缺失模块名属性
                )
        return spec  # 返回已验证归属的模块规范


def _assert_loaded_deps_under(pkg_root: Path) -> None:  # 断言当前 sys.modules 中所有已加载受管依赖均归属外部根目录
    for dep_name in [k for k in sys.modules if _is_isolated_pkg(k)]:  # 先拷贝受管模块名列表以避免遍历期间字典变化
        dep_mod = sys.modules[dep_name]  # 取出已加载的受管模块对象
        dep_file = getattr(dep_mod, "__file__", None)  # 读取模块源文件路径属性
        if dep_file:  # 普通文件型模块
            resolved_dep = Path(dep_file).resolve()  # 解析规范绝对路径（含软链展开）
            if not resolved_dep.is_relative_to(pkg_root):  # 检查依赖文件是否逃逸到外部根目录之外
                raise ImportError(  # 越界时立即抛出导入隔离违规异常
                    f"External dependency {dep_name!r} resolved to {resolved_dep}, outside {pkg_root}."  # 报告越界模块名与实际解析路径
                )
        else:  # 无 __file__ 属性的包（如命名空间包）
            dep_paths = list(getattr(dep_mod, "__path__", ()) or ())  # 提取模块搜索路径列表
            if not dep_paths or not all(Path(p).resolve().is_relative_to(pkg_root) for p in dep_paths):  # 必须非空且全部路径均落在外部根目录内
                raise ImportError(  # 否则判定存在跨仓依赖污染
                    f"External dependency {dep_name!r} resolved outside {pkg_root}: {dep_paths!r}."  # 报告异常包路径集合
                )


def validate_safety_package_path(  # 校验机载安全包入口文件及目录结构完整性
    safety_path: Path,  # 用户或测试传入的安全包入口文件路径
    submodule: str | None = None,  # 可选子模块名（None 或 "__init__" 表示包默认入口）
) -> tuple[Path, Path, str, Path]:  # 返回 (入口路径, 包目录, 目标模块名, 预期文件路径)
    """校验安全包入口路径，返回 ``(entry_path, pkg_dir, target_mod_name, expected_file)``。

    - ``submodule=None`` 或 ``"__init__"``：新版返回 ``robot_safety``（``__init__.py``），旧版返回 ``stage_5.safety_interface``；
    - 具名 ``submodule``（如 ``"ros2_bridge"``、``"safe_executor"``）：返回 ``<pkg>.<submodule>`` 与 ``<pkg_dir>/<submodule>.py``。
    """
    s_path = Path(safety_path).resolve()  # 规范化入口文件绝对路径
    if not s_path.is_file():  # 核验入口文件确实存在且为普通文件
        raise FileNotFoundError(f"Robot safety module path not found: {s_path}")  # 文件缺失时抛出明确错误

    pkg_dir = s_path.parent  # 获取入口文件所在的包目录
    pkg_name = pkg_dir.name  # 提取包目录名用于区分新版与旧版布局
    is_valid_new = (
        pkg_name == "robot_safety"
        and s_path.suffix == ".py"
        and (pkg_dir / "__init__.py").is_file()
        and any(
            (pkg_dir / fn).is_file()
            for fn in ("ros2_parsers.py", "ros2_backend.py", "ros2_bridge.py")
        )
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
            "'stage_5/safety_interface.py' inside a valid safety package directory."
        )

    if submodule is None or submodule == "__init__":
        if pkg_name == "robot_safety":
            target_mod_name = "robot_safety"
            expected_file = (pkg_dir / "__init__.py").resolve()
        else:
            target_mod_name = "stage_5.safety_interface"
            expected_file = (pkg_dir / "safety_interface.py").resolve()
    else:
        resolved_sub = submodule
        if (
            pkg_name == "robot_safety"
            and submodule in ("ros2_bridge", "ros2_parsers")
            and (pkg_dir / "ros2_parsers.py").is_file()
        ):
            resolved_sub = "ros2_parsers"
        elif (
            pkg_name == "stage_5"
            and submodule == "ros2_parsers"
            and not (pkg_dir / "ros2_parsers.py").is_file()
            and (pkg_dir / "ros2_bridge.py").is_file()
        ):
            resolved_sub = "ros2_bridge"
        target_mod_name = f"{pkg_name}.{resolved_sub}"
        expected_file = (pkg_dir / f"{resolved_sub}.py").resolve()

    if not expected_file.is_file():  # 核验请求的目标子模块文件存在
        raise ValueError(  # 缺失目标文件时立即报错
            f"Invalid robot safety path {s_path}: requested submodule {submodule!r} missing file {expected_file}."  # 指出入口路径、子模块名与缺失文件
        )
    return s_path, pkg_dir, target_mod_name, expected_file  # 返回校验通过的四元组


@contextlib.contextmanager  # 将生成器封装为支持 with 语句的隔离加载上下文管理器
def load_safety_submodule(  # 按路径安全加载机载安全子模块（仓外路径启用全隔离）
    safety_path: Path,  # 机载安全包入口文件路径
    submodule: str | None = None,  # 可选具名子模块，默认为 None（包主入口）
) -> Iterator[tuple[Any, Path]]:  # 产出 (已加载模块对象, 模块真实绝对路径)
    """按目标路径加载机载安全模块；若位于本仓外则执行严格隔离并在 ``finally`` 完整还原。"""
    _s_path, pkg_dir, target_mod_name, expected_file = validate_safety_package_path(safety_path, submodule)  # 先校验入口路径与预期子模块文件
    exp_root_resolved = EXP_ROOT.resolve()  # 规范化当前实验仓库根目录路径
    local_robot_safety_dir = (exp_root_resolved / "robot_ops" / "robot_safety").resolve()  # 计算本仓内置 robot_safety 目录路径

    if pkg_dir == local_robot_safety_dir:  # 目标正是本仓内置安全包时无需隔离切换
        mod = importlib.import_module(target_mod_name)  # 直接按正常机制导入本仓模块
        mod_file = Path(getattr(mod, "__file__", "") or "").resolve()  # 解析实际加载模块的文件路径
        if mod_file != expected_file:  # 核验未被同名副本或外部 sys.path 劫持
            raise ValueError(f"Resolved {target_mod_name} file {mod_file} does not match {expected_file}.")  # 文件不符时拒绝继续
        yield mod, mod_file  # 将本仓模块与路径交还调用方使用
        return  # 退出上下文管理器

    pkg_root = pkg_dir.parent.resolve()  # 外部包导入根目录为其父目录
    saved_modules = {k: v for k, v in sys.modules.items() if _is_isolated_pkg(k)}  # 备份当前已加载的所有受管模块缓存
    saved_path = list(sys.path)  # 备份原始 sys.path 搜索列表
    finder = _IsolatedPkgMetaFinder(pkg_root)  # 构造绑定该外部根目录的隔离元路径查找器
    try:  # 使用 try/finally 确保异常时亦能完整恢复导入环境
        for k in list(saved_modules.keys()):  # 遍历待暂存的受管模块名
            sys.modules.pop(k, None)  # 临时移除本仓已缓存受管模块，迫使重新从外部加载
        sys.path[:] = [str(pkg_root)] + [  # 将外部根目录置顶并原地更新 sys.path
            p  # 保留安全路径条目
            for p in saved_path  # 遍历原始搜索路径
            if not _path_resolves_to(p, exp_root_resolved)  # 剔除本仓根目录
            and not _path_resolves_to(p, pkg_root)  # 剔除重复的外部根目录以便唯一置顶
            and not _entry_contains_isolated_pkg(p)  # 剔除其他含有受管包的目录以防交叉污染
        ]
        sys.meta_path.insert(0, finder)  # 将隔离查找器插入元路径最前端优先拦截受管包
        importlib.invalidate_caches()  # 刷新导入查找缓存避免命中旧目录索引
        mod = importlib.import_module(target_mod_name)  # 在隔离环境下导入外部目标模块
        mod_file = Path(getattr(mod, "__file__", "") or "").resolve()  # 解析外部模块真实加载路径
        if mod_file.parent != pkg_dir or mod_file != expected_file:  # 双重校验模块目录与具体文件完全匹配预期
            raise ValueError(f"External {target_mod_name} resolved to {mod_file}, expected {expected_file}.")  # 不匹配时报错拒绝假绿
        _assert_loaded_deps_under(pkg_root)  # 断言导入期拉起的所有受管依赖均位于外部根目录
        yield mod, mod_file  # 将外部模块与路径交给调用方执行验收（期间仍维持 finder 拦截延迟导入）
        _assert_loaded_deps_under(pkg_root)  # 调用方执行完毕后再次断言延迟导入未越界污染
    finally:  # 无论正常退出或抛出异常均严格还原解释器全局导入状态
        try:  # 防护 finder 已被外部意外移除的情况
            sys.meta_path.remove(finder)  # 从 sys.meta_path 卸载隔离查找器
        except ValueError:  # 若查找器不在列表中
            pass  # 忽略 ValueError 继续执行后续还原
        for k in [k for k in sys.modules if _is_isolated_pkg(k)]:  # 收集隔离期新加载的全部受管模块
            sys.modules.pop(k, None)  # 彻底清除外部模块缓存防泄漏给后续测试
        sys.modules.update(saved_modules)  # 完整恢复隔离前备份的受管模块缓存
        sys.path[:] = saved_path  # 原地恢复原始 sys.path 列表
        importlib.invalidate_caches()  # 刷新缓存使后续导入恢复常态


__all__ = [  # 声明模块公开导出的常量与接口列表
    "DEFAULT_ROBOT_SAFETY_PATH",  # 导出本仓默认机载安全执行模块路径
    "load_pika_exporter_module",
    "load_safety_submodule",  # 导出安全包隔离加载上下文管理器
    "validate_safety_package_path",  # 导出安全包入口路径校验函数
]
