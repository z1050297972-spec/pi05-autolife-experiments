#!/usr/bin/env python3
"""按 core / embodiment / policy / robot_ops 四大分类组织仓库交互工具。"""

from __future__ import annotations

import builtins
import importlib
import importlib.util
import inspect
import os
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

if "--allow-online" not in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REPO_ROOT = Path(__file__).resolve().parent.parent
ROLLOUT_SCRIPT = REPO_ROOT / "scripts" / "launch_real_rollout.sh"


def _ensure_replay_python(argv: Sequence[str]) -> None:
    """在读取菜单输入前切换解释器，保留当前终端、参数和未读输入。"""
    restarted = os.environ.pop("_PI05_REPLAY_RESTARTED", None)
    args = [arg for arg in argv if arg != "--allow-online"]
    if args[:1] == ["robot_ops"]:
        args = args[1:]
    if args and args[0] != "trajectory_replay":
        return
    required = ("pyarrow",) if "--list" in args or "--no-video" in args else ("pyarrow", "av")
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if not missing:
        return
    default = Path.home() / "miniconda3/envs/lerobot/bin/python"
    python = Path(os.environ.get("PYTHON_BIN") or default).expanduser().absolute()
    if not restarted and python != Path(sys.executable) and python.is_file() and os.access(python, os.X_OK):
        os.execve(python, [str(python), str(Path(__file__).resolve()), *argv],
                  {**os.environ, "_PI05_REPLAY_RESTARTED": "1"})
    if args:
        raise SystemExit(
            f"轨迹回放缺少 {', '.join(missing)}。当前解释器为 {sys.executable}，"
            "请用 PYTHON_BIN 指定已安装回放依赖的 Python。"
        )


def _bootstrap_repo_sys_path() -> None:
    for sub in ("robot_ops", "policy", "embodiment", "core", ""):
        cand = REPO_ROOT / sub if sub else REPO_ROOT
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


_bootstrap_repo_sys_path()

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


@dataclass(frozen=True)
class CliToolSpec:
    category: str
    name: str
    title: str
    summary: str
    module_path: str
    self_check_argv: tuple[str, ...] | None = ("--self-check",)


@dataclass(frozen=True)
class CategorySpec:
    key: str
    title: str
    summary: str
    tools: tuple[CliToolSpec, ...]


CATEGORIES: tuple[CategorySpec, ...] = (
    CategorySpec(
        key="core",
        title="空间标定与方向校准",
        summary="测量夹爪指尖位置、核对相机和定位器的朝向",
        tools=(
            CliToolSpec(
                category="core",
                name="spatial_calibration",
                title="空间与手眼标定",
                summary="测量夹爪指尖偏移，核对相机与定位器方向是否一致",
                module_path="spatial_calibration.interactive_cli",
                self_check_argv=("--self-check",),
            ),
        ),
    ),
    CategorySpec(
        key="embodiment",
        title="硬件连接与设备校准",
        summary="检查硬件连没连上、对齐三路相机画面、核对两边夹爪宽度",
        tools=(
            CliToolSpec(
                category="embodiment",
                name="device_connect",
                title="设备连接检查",
                summary="查 Pika 手柄串口与机器人网络连接，测夹爪实时读数",
                module_path="device_connect.interactive_cli",
                self_check_argv=("--self-check",),
            ),
            CliToolSpec(
                category="embodiment",
                name="virtual_camera",
                title="三路相机对齐",
                summary="看三路相机视野覆盖、像素换算和头摄画面水平校正",
                module_path="virtual_camera.interactive_cli",
                self_check_argv=("--self-check",),
            ),
            CliToolSpec(
                category="embodiment",
                name="gripper_mapping",
                title="夹爪宽度核对",
                summary="换算两端夹爪开口宽度、抽检数据或实机联动测试",
                module_path="gripper_mapping.interactive_cli",
                self_check_argv=("--self-check",),
            ),
        ),
    ),
    CategorySpec(
        key="policy",
        title="数据整理、训练与推理",
        summary="整理录制数据、做开训前检查、测试工作站和机器人联调",
        tools=(
            CliToolSpec(
                category="policy",
                name="data_pipeline",
                title="数据整理与转换",
                summary="检查原始录制数据、导出训练集，或去掉头摄保留双腕数据",
                module_path="data_pipeline.interactive_cli",
                self_check_argv=None,
            ),
            CliToolSpec(
                category="policy",
                name="train",
                title="模型训练准备",
                summary="检查训练集格式、对比数据增强方案、零显卡预检并生成训练命令",
                module_path="train.interactive_cli",
                self_check_argv=("--self-check",),
            ),
            CliToolSpec(
                category="policy",
                name="inference",
                title="双端推理与真机实时推理",
                summary="核对两端配置、测通信速度，或打开真机实时推理启动向导（server / dry / step / run）",
                module_path="inference.interactive_cli",
                self_check_argv=("--self-check",),
            ),
        ),
    ),
    CategorySpec(
        key="robot_ops",
        title="真机安全与离线验算",
        summary="离线测试防撞限速、验算动作、回放录制轨迹，或用 Pika UMI 遥操双臂",
        tools=(
            CliToolSpec(
                category="robot_ops",
                name="robot_safety",
                title="安全保护演练（离线）",
                summary="离线测试移动限速、防撞限制和急停复位，不会驱动真机",
                module_path="robot_safety.interactive_cli",
                self_check_argv=("--self-check",),
            ),
            CliToolSpec(
                category="robot_ops",
                name="verification",
                title="全流程离线试算",
                summary="一步步输入姿态和动作，对照核验夹爪、坐标与安全限幅",
                module_path="verification.interactive_probe",
                self_check_argv=("--preset", "default_3step"),
            ),
            CliToolSpec(
                category="robot_ops",
                name="trajectory_replay",
                title="单条轨迹回放（离线）",
                summary="选择数据集和 episode，按录制动作生成 AutoLife 三维视频，不加载权重",
                module_path="verification.trajectory_replay.__main__",
                self_check_argv=None,
            ),
            CliToolSpec(
                category="robot_ops",
                name="umi_teleop",
                title="Pika UMI 双手遥操",
                summary="离线演示、双端预检、模拟练习、只读预演或 310 真机遥操，可选按住空格或双爪全闭手势",
                module_path="robot_posture.umi_teleop.cli",
                self_check_argv=("--mode", "demo"),
            ),
        ),
    ),
)

CATEGORY_BY_KEY: dict[str, CategorySpec] = {cat.key: cat for cat in CATEGORIES}
TOOL_BY_NAME: dict[str, CliToolSpec] = {
    tool.name: tool for cat in CATEGORIES for tool in cat.tools
}


def format_help() -> str:
    lines = [
        "用法:",
        "  python scripts/cli.py                          打开总菜单（按四大分类选择工具）",
        "  python scripts/cli.py <分类>                   直接进入对应分类菜单（core / embodiment / policy / robot_ops）",
        "  python scripts/cli.py <分类> <工具> [参数...]   直接启动指定工具并透传参数",
        "  python scripts/cli.py <工具> [参数...]          按工具短名直接启动并透传参数",
        "  python scripts/cli.py --list                   列出全部分类和工具",
        "  python scripts/cli.py --self-check             一键跑完全部支持离线自检的工具",
        "  python scripts/cli.py <分类> --self-check      一键跑完该分类下所有离线自检",
        "",
        "常用示例:",
        "  python scripts/cli.py rollout                  直接打开真机实时推理启动向导（双终端 server + dry/step/run）",
        "  python scripts/cli.py server [--port 18080]    直接启动工作站 GPU 推理服务（透传参数给 launch_real_rollout.sh server）",
        "  python scripts/cli.py inference --rollout      同上（也可从 policy -> 双端推理与真机启动 -> 7 进入）",
        "  python scripts/cli.py embodiment",
        "  python scripts/cli.py policy --self-check",
        "  python scripts/cli.py gripper_mapping --show-table",
        "  python scripts/cli.py robot_ops verification --preset default_3step",
        "  python scripts/cli.py trajectory_replay",
        "  python scripts/cli.py robot_ops umi_teleop --mode demo",
        "  python scripts/cli.py robot_ops trajectory_replay --dataset <数据集目录> --episode 0",
        "",
        "可选通用参数:",
        "  -h, --help      显示本帮助信息",
        "  --list          列出分类与工具清单",
        "  --self-check    非交互运行对应范围的离线自检并汇总结果",
        "  --allow-online  允许联网访问 HuggingFace（默认开启离线保护）",
    ]
    return "\n".join(lines)


def format_catalog(category_key: str | None = None) -> str:
    cats = (CATEGORY_BY_KEY[category_key],) if category_key is not None else CATEGORIES
    lines = ["=" * 76, "  可用工具清单（按仓库四大分类组织）", "=" * 76]
    for cat in cats:
        lines.append(f"\n[{cat.key}] {cat.title} —— {cat.summary}")
        for tool in cat.tools:
            check_tag = "支持离线自检" if tool.self_check_argv is not None else "无自动自检"
            lines.append(f"  - {tool.name:20s} {tool.title}（{check_tag}）：{tool.summary}")
        if cat.key == "policy":
            lines.append("  - rollout              真机实时推理启动向导（快捷直达）：双终端启动 GPU 服务端与 310 真机 dry/step/run")
            lines.append("  - server               工作站 GPU 推理服务（快捷直达）：透传参数给 scripts/launch_real_rollout.sh server")
    return "\n".join(lines)


def _load_tool_module(tool: CliToolSpec):
    _bootstrap_repo_sys_path()
    return importlib.import_module(tool.module_path)


def run_rollout_server(
    argv: Sequence[str] = (),
    *,
    script_path: Path = ROLLOUT_SCRIPT,
    output_fn: OutputFn = builtins.print,
) -> int:
    """前台直连终端启动工作站推理服务，参数原样透传给 ``launch_real_rollout.sh server``。"""
    if not script_path.is_file():
        output_fn(f"未找到启动脚本: {script_path}")
        return 2
    proc = subprocess.Popen(["bash", str(script_path), "server", *argv])
    while True:
        try:
            return int(proc.wait())
        except KeyboardInterrupt:
            continue


def run_tool_interactive(
    tool: CliToolSpec,
    *,
    input_fn: InputFn = builtins.input,
    output_fn: OutputFn = builtins.print,
) -> int:
    """延迟导入指定模块并启动其交互式会话。"""
    mod = _load_tool_module(tool)
    res = mod.run_interactive_session(input_fn=input_fn, output_fn=output_fn)
    if isinstance(res, dict):
        return 0 if res.get("overall_pass", True) else 1
    return 0 if res is None else int(res)


def run_tool_cli(
    tool: CliToolSpec,
    argv: Sequence[str],
    *,
    input_fn: InputFn = builtins.input,
    output_fn: OutputFn = builtins.print,
) -> int:
    """延迟导入指定模块并以命令行参数模式调用其 ``main(argv)``。"""
    mod = _load_tool_module(tool)
    params = inspect.signature(mod.main).parameters
    kwargs: dict[str, object] = {}
    if "input_fn" in params:
        kwargs["input_fn"] = input_fn
    if "output_fn" in params:
        kwargs["output_fn"] = output_fn
    rc = mod.main(list(argv), **kwargs)
    return 0 if rc is None else int(rc)


def run_self_checks(
    category_key: str | None = None,
    *,
    output_fn: OutputFn = builtins.print,
) -> int:
    """按全仓或指定分类顺序执行离线自检，并打印汇总表（全部通过返回 0，有失败返回 1）。"""
    cats = (CATEGORY_BY_KEY[category_key],) if category_key is not None else CATEGORIES
    scope_label = f"分类 {category_key}" if category_key is not None else "全仓四大分类"
    output_fn("=" * 76)
    output_fn(f"  开始一键离线自检（范围：{scope_label}）")
    output_fn("=" * 76)

    results: list[tuple[CliToolSpec, str, str]] = []
    for cat in cats:
        for tool in cat.tools:
            if tool.self_check_argv is None:
                results.append((tool, "SKIP", "需手动选择数据路径，未提供无参离线自检"))
                continue
            output_fn(f"\n>>> [{cat.key} / {tool.name}] {tool.title} ...")
            try:
                rc = run_tool_cli(tool, tool.self_check_argv)
                if rc == 0:
                    results.append((tool, "PASS", "通过"))
                else:
                    results.append((tool, "FAIL", f"返回退出码 {rc}"))
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 1
                if code == 0:
                    results.append((tool, "PASS", "通过"))
                else:
                    results.append((tool, "FAIL", f"返回退出码 {code}"))
            except Exception as exc:
                results.append((tool, "FAIL", f"{type(exc).__name__}: {exc}"))

    has_fail = any(status == "FAIL" for _, status, _ in results)
    verdict = "FAIL" if has_fail else "PASS"
    output_fn("\n" + "=" * 76)
    output_fn(f"  离线自检汇总 [{verdict}]（范围：{scope_label}）")
    output_fn("=" * 76)
    for tool, status, detail in results:
        full_id = f"{tool.category}/{tool.name}"
        output_fn(f"  [{status:4s}] {full_id:32s} {tool.title} —— {detail}")
    return 1 if has_fail else 0


def run_category_menu(
    category_key: str,
    *,
    allow_back: bool = False,
    input_fn: InputFn = builtins.input,
    output_fn: OutputFn = builtins.print,
) -> int:
    """运行单个分类的聚合交互菜单。"""
    cat = CATEGORY_BY_KEY[category_key]
    while True:
        output_fn("\n" + "=" * 76)
        output_fn(f"  [{cat.key}] {cat.title}")
        output_fn(f"  说明：{cat.summary}")
        output_fn("=" * 76)
        for idx, tool in enumerate(cat.tools, start=1):
            output_fn(f"  {idx}) {tool.title} [{tool.name}] —— {tool.summary}")
        if cat.key == "policy":
            output_fn("  r) 真机实时推理启动向导 [rollout] —— 直接配置权重/桌面标定，启动 server 与 310 真机 dry/step/run")
        output_fn("  s) 一键运行本分类全部离线自检")
        if allow_back:
            output_fn("  b) 返回上一级总菜单")
        output_fn("  0) 退出 (0 / q)")

        try:
            prompt_hint = "请输入编号 [0-3 / r / s]: " if cat.key == "policy" else "请输入编号: "
            choice = input_fn(prompt_hint).strip().lower()
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出。")
            return 0

        if choice in ("0", "q", "quit", "exit"):
            output_fn("已退出。")
            return 0
        if allow_back and choice in ("b", "back"):
            return 0
        if choice == "s":
            run_self_checks(cat.key, output_fn=output_fn)
            continue
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(cat.tools):
                tool = cat.tools[idx - 1]
                try:
                    run_tool_interactive(tool, input_fn=input_fn, output_fn=output_fn)
                except Exception as exc:
                    output_fn(f"  启动 {tool.title} 出错: {type(exc).__name__}: {exc}")
                continue
        if choice in TOOL_BY_NAME and TOOL_BY_NAME[choice].category == cat.key:
            try:
                run_tool_interactive(TOOL_BY_NAME[choice], input_fn=input_fn, output_fn=output_fn)
            except Exception as exc:
                output_fn(f"  启动 {choice} 出错: {type(exc).__name__}: {exc}")
            continue
        if cat.key == "policy" and choice in ("r", "rollout"):
            run_tool_cli(TOOL_BY_NAME["inference"], ["--rollout"], input_fn=input_fn, output_fn=output_fn)
            continue
        output_fn("输入无效，请按菜单中的编号或字母选择。")


def run_root_menu(
    *,
    input_fn: InputFn = builtins.input,
    output_fn: OutputFn = builtins.print,
) -> int:
    """运行顶层四大分类聚合交互菜单。"""
    while True:
        output_fn("\n" + "=" * 76)
        output_fn("  π0.5 × AutoLife 310 工具箱（按四大分类聚合）")
        output_fn("  所有操作按编号选择即可；带“离线”字样的项目都不会驱动真机。")
        output_fn("=" * 76)
        for idx, cat in enumerate(CATEGORIES, start=1):
            tool_names = "、".join(t.title for t in cat.tools)
            output_fn(f"  {idx}) {cat.title} [{cat.key}] —— 包含：{tool_names}")
        output_fn("  r) 真机实时推理启动向导 [rollout] —— 双终端一键配置并启动 GPU 服务端与 310 真机 dry/step/run")
        output_fn("  s) 一键运行全仓离线自检")
        output_fn("  l) 查看全部工具详细说明")
        output_fn("  0) 退出 (0 / q)")

        try:
            choice = input_fn("请选择分类或快捷编号 [0-4 / r / s / l]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出工具箱。")
            return 0

        if choice in ("0", "q", "quit", "exit"):
            output_fn("已退出工具箱。")
            return 0
        if choice == "s":
            run_self_checks(None, output_fn=output_fn)
            continue
        if choice == "l":
            output_fn(format_catalog(None))
            continue
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(CATEGORIES):
                run_category_menu(CATEGORIES[idx - 1].key, allow_back=True, input_fn=input_fn, output_fn=output_fn)
                continue
        if choice in CATEGORY_BY_KEY:
            run_category_menu(choice, allow_back=True, input_fn=input_fn, output_fn=output_fn)
            continue
        if choice in TOOL_BY_NAME:
            try:
                run_tool_interactive(TOOL_BY_NAME[choice], input_fn=input_fn, output_fn=output_fn)
            except Exception as exc:
                output_fn(f"  启动 {choice} 出错: {type(exc).__name__}: {exc}")
            continue
        if choice in ("r", "rollout"):
            run_tool_cli(TOOL_BY_NAME["inference"], ["--rollout"], input_fn=input_fn, output_fn=output_fn)
            continue
        output_fn("输入无效，请输入 1-4、分类名，或输入 0 退出。")


def main(
    argv: Sequence[str] | None = None,
    *,
    input_fn: InputFn = builtins.input,
    output_fn: OutputFn = builtins.print,
) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    args = [a for a in raw if a != "--allow-online"]

    if not args:
        return run_root_menu(input_fn=input_fn, output_fn=output_fn)

    head = args[0]
    rest = args[1:]

    if head in ("-h", "--help", "help"):
        output_fn(format_help())
        return 0
    if head in ("--list", "list"):
        output_fn(format_catalog(None))
        return 0
    if head == "--self-check":
        return run_self_checks(None, output_fn=output_fn)
    if head in ("rollout", "--rollout"):
        return run_tool_cli(
            TOOL_BY_NAME["inference"],
            ["--rollout", *rest],
            input_fn=input_fn,
            output_fn=output_fn,
        )
    if head == "server":
        return run_rollout_server(rest, output_fn=output_fn)

    if head in CATEGORY_BY_KEY:
        if not rest:
            return run_category_menu(head, allow_back=False, input_fn=input_fn, output_fn=output_fn)
        sub = rest[0]
        if sub in ("-h", "--help", "help"):
            output_fn(format_catalog(head))
            output_fn("\n提示：直接运行 `python scripts/cli.py " + head + "` 可打开交互菜单。")
            return 0
        if sub in ("--list", "list"):
            output_fn(format_catalog(head))
            return 0
        if sub == "--self-check":
            return run_self_checks(head, output_fn=output_fn)
        if head == "policy" and sub in ("rollout", "--rollout"):
            return run_tool_cli(
                TOOL_BY_NAME["inference"],
                ["--rollout", *rest[1:]],
                input_fn=input_fn,
                output_fn=output_fn,
            )
        if head == "policy" and sub == "server":
            return run_rollout_server(rest[1:], output_fn=output_fn)
        if sub in TOOL_BY_NAME and TOOL_BY_NAME[sub].category == head:
            tool = TOOL_BY_NAME[sub]
            sub_args = rest[1:]
            if not sub_args:
                return run_tool_interactive(tool, input_fn=input_fn, output_fn=output_fn)
            return run_tool_cli(tool, sub_args, input_fn=input_fn, output_fn=output_fn)
        output_fn(f"分类 {head!r} 下没有工具 {sub!r}。可用工具: {[t.name for t in CATEGORY_BY_KEY[head].tools]}")
        return 2

    if head in TOOL_BY_NAME:
        tool = TOOL_BY_NAME[head]
        if not rest:
            return run_tool_interactive(tool, input_fn=input_fn, output_fn=output_fn)
        return run_tool_cli(tool, rest, input_fn=input_fn, output_fn=output_fn)

    output_fn(f"未识别的分类或工具: {head!r}\n\n{format_help()}")
    return 2


__all__ = [
    "CATEGORIES",
    "CATEGORY_BY_KEY",
    "CategorySpec",
    "CliToolSpec",
    "ROLLOUT_SCRIPT",
    "TOOL_BY_NAME",
    "format_catalog",
    "format_help",
    "main",
    "run_category_menu",
    "run_rollout_server",
    "run_root_menu",
    "run_self_checks",
    "run_tool_cli",
    "run_tool_interactive",
]


if __name__ == "__main__":
    _ensure_replay_python(sys.argv[1:])
    raise SystemExit(main())
