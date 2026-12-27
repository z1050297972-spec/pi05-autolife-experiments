#!/usr/bin/env python3
"""``train`` 可交互终端向导：20D 块锚定数据集契约与分位数扫描、域适应三档预设对比、在线 SE(3) 块锚定连乘验算、零 GPU 预检与微调命令生成。"""

from __future__ import annotations

import argparse
import builtins
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shlex
import sys
import tempfile
from typing import Callable, Literal, Sequence

import numpy as np

if "--allow-online" not in sys.argv:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

if __package__ in (None, ""):
    _root = next(
        (
            p
            for p in Path(__file__).resolve().parents
            if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
        ),
        Path(__file__).resolve().parents[2],
    )
    for _sub in ("robot_ops", "policy", "embodiment", "core", ""):
        _cand = _root / _sub if _sub else _root
        if _cand.is_dir() and str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))

from gripper_mapping import DEFAULT_PIKA_MAX_OPEN_M
from policy_contract import (
    CANONICAL_TABLE_STATE_FORMAT,
    TABLE_AXES,
    EXPECTED_ACTION_CHUNK_REPRESENTATION,
    EXPECTED_ACTION_SEMANTICS,
    EXPECTED_CHUNK_STATS_SCHEMA,
    EXPECTED_GRIPPER_UNIT,
    CANONICAL_20D_ACTION_FIELDS,
    compose_step_deltas_to_chunk_anchored,
    decompose_chunk_anchored_to_step_deltas,
    pack_bimanual_action_20d,
)
from se3_math import as_positive_int, make_validated_se3, rpy_to_rotmat
from train import DEFAULT_PI05_BASE_SNAPSHOT
from train.domain_adapt.config import VALID_DA_PRESETS, make_domain_adapt_config
from train.chunk_anchored.metadata import (
    ChunkAnchoredMetadataBundle,
    load_and_validate_chunk_anchored_metadata,
)

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]

_EXP_ROOT = next(
    (
        p
        for p in Path(__file__).resolve().parents
        if (p / "pyproject.toml").is_file() or (p / "config" / "virtual_camera.yaml").is_file()
    ),
    Path(__file__).resolve().parents[2],
)
_DEFAULT_DATASETS_ROOT = Path(os.environ.get("PI05_DATASETS_ROOT", "/home/shawn/pika_datasets"))


@dataclass(frozen=True)
class SelfCheckItem:
    name: str
    status: Literal["PASS", "FAIL", "SKIP"]
    detail: str


def _clean_path(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1].strip()
    return s


def format_banner() -> str:
    base_tag = "就绪" if DEFAULT_PI05_BASE_SNAPSHOT.is_dir() else "未缓存"
    return "\n".join(
        [
            "=" * 86,
            "  Train π0.5 块锚定微调契约校验、域适应与零 GPU 预检交互终端",
            f"  冻结动作契约   : {EXPECTED_ACTION_SEMANTICS} | {EXPECTED_ACTION_CHUNK_REPRESENTATION} | 单位={EXPECTED_GRIPPER_UNIT}",
            f"  默认数据集目录 : {_DEFAULT_DATASETS_ROOT}",
            f"  本地基座权重   : {DEFAULT_PI05_BASE_SNAPSHOT.name} ({base_tag}) | 域适应预设: {list(VALID_DA_PRESETS)}",
            "=" * 86,
        ]
    )


def discover_chunk_anchored_datasets(scan_root: Path) -> list[tuple[Path, str, str]]:
    if not scan_root.is_dir():
        return []
    candidates = [scan_root] if (scan_root / "meta" / "info.json").is_file() else sorted(p for p in scan_root.iterdir() if p.is_dir())
    found: list[tuple[Path, str, str]] = []
    for ds_dir in candidates:
        if not (ds_dir / "meta" / "info.json").is_file():
            continue
        try:
            bundle = load_and_validate_chunk_anchored_metadata(ds_dir)
            cnt = int(bundle.chunk_stats_numpy["action"]["count"][0])
            found.append(
                (
                    ds_dir,
                    "VALID",
                    f"mode={bundle.mode} | fmt={bundle.expected_state_format} | chunk={bundle.chunk_size} | fps={bundle.fps:.0f} | count={cnt}",
                )
            )
        except Exception as exc:
            found.append((ds_dir, "INVALID", f"{type(exc).__name__}: {exc}"))
    return found


def format_domain_adapt_comparison() -> str:
    lines = [
        "\n[AutoLife 310 跨本体域适应 (domain_adapt) 三档预设对比]",
        f"  {'预设名':16s}  {'头摄 Scale':14s}  {'腕摄 Scale':14s}  {'腕摄旋转':8s}  {'状态微噪(mm)':>12s}",
        "  " + "-" * 85,
    ]
    for preset in VALID_DA_PRESETS:
        c = make_domain_adapt_config(preset)
        hs = f"[{c.head_scale_range[0]:.2f}, {c.head_scale_range[1]:.2f}]"
        ws = f"[{c.wrist_scale_range[0]:.2f}, {c.wrist_scale_range[1]:.2f}]"
        lines.append(
            f"  {preset:16s}  {hs:14s}  {ws:14s}  ±{c.wrist_rot_deg:5.1f}°  {c.state_xyz_noise_std_m * 1000.0:11.1f}"
        )
    return "\n".join(lines)


def format_metadata_bundle_detail(bundle: ChunkAnchoredMetadataBundle) -> str:
    st_q01 = bundle.chunk_stats_numpy["observation.state"]["q01"]
    st_q99 = bundle.chunk_stats_numpy["observation.state"]["q99"]
    ac_q01 = bundle.chunk_stats_numpy["action"]["q01"]
    ac_q99 = bundle.chunk_stats_numpy["action"]["q99"]
    return "\n".join(
        [
            f"\n=== 20D 块锚定数据集契约核验通过: {bundle.dataset_root.name} ===",
            f"  模式 / 状态格式 : mode={bundle.mode} | state_format={bundle.expected_state_format} | empty_cameras={bundle.expected_empty_cameras}",
            f"  块长 / 采样帧率 : chunk_size={bundle.chunk_size} | state_dim={bundle.state_dim} | action_dim={bundle.action_dim} | fps={bundle.fps:.1f}",
            f"  夹爪量程上限    : {bundle.gripper_max_open_m:.4f} m ({bundle.gripper_max_open_m * 1000.0:.1f} mm)",
            f"  状态夹爪 [q01,q99]: L=[{st_q01[9]:.4f}, {st_q99[9]:.4f}] m | R=[{st_q01[19]:.4f}, {st_q99[19]:.4f}] m",
            f"  动作末步平移跨度: L_dx=[{ac_q01[0]:+.4f}, {ac_q99[0]:+.4f}] m | R_dx=[{ac_q01[10]:+.4f}, {ac_q99[10]:+.4f}] m",
        ]
    )


def build_train_command(
    *,
    dataset_root: Path,
    output_dir: Path,
    steps: int = 30000,
    batch_size: int = 16,
    da_preset: str | None = None,
    chunk_size: int | None = None,
    empty_cameras: int | None = None,
) -> str:
    valid_steps = as_positive_int(steps, "steps")
    valid_bs = as_positive_int(batch_size, "batch_size")
    resolved_chunk = 50 if chunk_size is None else as_positive_int(chunk_size, "chunk_size")
    resolved_empty = 0 if empty_cameras is None else int(empty_cameras)
    if (chunk_size is None or empty_cameras is None) and (dataset_root / "meta" / "autolife_deploy_meta.json").is_file():
        bundle = load_and_validate_chunk_anchored_metadata(dataset_root)
        if chunk_size is None:
            resolved_chunk = bundle.chunk_size
        if empty_cameras is None:
            resolved_empty = bundle.expected_empty_cameras

    py_bin = sys.executable
    script = _EXP_ROOT / "policy" / "train" / "train_pi05.py"
    argv = [
        py_bin,
        str(script),
        f"--dataset.repo_id=local/{dataset_root.name}",
        f"--dataset.root={dataset_root}",
        "--policy.type=pi05",
        f"--policy.pretrained_path={DEFAULT_PI05_BASE_SNAPSHOT}",
        "--policy.dtype=bfloat16",
        "--policy.use_relative_actions=false",
        f"--policy.chunk_size={resolved_chunk}",
        f"--policy.n_action_steps={resolved_chunk}",
        f"--policy.empty_cameras={resolved_empty}",
        "--policy.gradient_checkpointing=true",
        "--policy.train_expert_only=true",
        "--policy.push_to_hub=false",
        f"--output_dir={output_dir}",
        f"--steps={valid_steps}",
        f"--batch_size={valid_bs}",
    ]
    if da_preset is not None:
        make_domain_adapt_config(da_preset)
        argv.extend(["--autolife-domain-adapt", f"--autolife-da-preset={da_preset}"])
    return " ".join(shlex.quote(a) for a in argv)


def _write_synthetic_chunk_anchored_meta(root: Path, *, gripper_unit: str = EXPECTED_GRIPPER_UNIT) -> None:
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "fps": 30,
                "features": {
                    "observation.state": {"shape": [20]},
                    "action": {"shape": [20]},
                },
            }
        ),
        encoding="utf-8",
    )
    (meta / "autolife_deploy_meta.json").write_text(
        json.dumps(
            {
                "mode": "umi",
                "expected_state_format": CANONICAL_TABLE_STATE_FORMAT,
                "table_axes": list(TABLE_AXES),
                "table_fingerprint": "a" * 64,
                **CANONICAL_20D_ACTION_FIELDS,
                "gripper_unit": gripper_unit,
                "gripper_max_open_m": DEFAULT_PIKA_MAX_OPEN_M,
                "state_dim": 20,
                "action_dim": 20,
                "chunk_size": 50,
            }
        ),
        encoding="utf-8",
    )
    zeros = [0.0] * 20
    ones = [0.05] * 20
    feat_stats = {
        "min": [-0.1] * 20,
        "max": [0.1] * 20,
        "mean": zeros,
        "std": ones,
        "count": [120],
        "q01": [-0.08] * 20,
        "q10": [-0.04] * 20,
        "q50": zeros,
        "q90": [0.04] * 20,
        "q99": [0.08] * 20,
    }
    (meta / "pi05_chunk_anchored_stats.json").write_text(
        json.dumps(
            {
                "_meta": {
                    "schema": EXPECTED_CHUNK_STATS_SCHEMA,
                    "expected_state_format": CANONICAL_TABLE_STATE_FORMAT,
                    "table_fingerprint": "a" * 64,
                    "chunk_size": 50,
                    "state_dim": 20,
                    "action_dim": 20,
                },
                "observation.state": feat_stats,
                "action": feat_stats,
            }
        ),
        encoding="utf-8",
    )


def run_offline_self_checks() -> tuple[bool, list[SelfCheckItem]]:
    items: list[SelfCheckItem] = []

    # 1. 三档域适应配置构造与参数边界自检
    presets_ok = True
    for p in VALID_DA_PRESETS:
        c = make_domain_adapt_config(p)
        if c.head_scale_range[0] > c.head_scale_range[1] or c.state_gripper_max_open_m <= 0.0:
            presets_ok = False
    items.append(
        SelfCheckItem(
            "AutoLife 跨本体域适应三档预设不变量",
            "PASS" if presets_ok else "FAIL",
            f"已核验预设 {list(VALID_DA_PRESETS)}",
        )
    )

    # 2. 50 步 20D 单步局部增量 <-> 块锚定 SE(3) 连乘/逆分解往返精度
    step_chunk = np.zeros((50, 20), dtype=np.float64)
    for k in range(50):
        dT_l = make_validated_se3(rpy_to_rotmat(0.01, -0.005, 0.015), [0.002, -0.001, 0.0015])
        dT_r = make_validated_se3(rpy_to_rotmat(-0.008, 0.012, -0.01), [0.0015, 0.001, -0.0005])
        g_m = min(DEFAULT_PIKA_MAX_OPEN_M, 0.020 + 0.001 * k)
        step_chunk[k] = pack_bimanual_action_20d(dT_l, g_m, dT_r, g_m)
    anchored = compose_step_deltas_to_chunk_anchored(step_chunk)
    recovered = decompose_chunk_anchored_to_step_deltas(anchored)
    rt_err = float(np.max(np.abs(recovered - step_chunk)))
    items.append(
        SelfCheckItem(
            "50x20 动作块 SE(3) 锚定连乘 <-> 单步逆差分往返",
            "PASS" if rt_err < 1e-6 else "FAIL",
            f"最大往返绝对误差={rt_err:.2e} (< 1e-6)",
        )
    )

    # 3. 20D 块锚定元数据契约加载与非法旧夹爪单位 [0,1] fail-fast 阻断
    with tempfile.TemporaryDirectory() as tmp:
        ok_dir = Path(tmp) / "valid_ds"
        bad_dir = Path(tmp) / "legacy_unit_ds"
        _write_synthetic_chunk_anchored_meta(ok_dir)
        _write_synthetic_chunk_anchored_meta(bad_dir, gripper_unit="normalized_01")
        bundle = load_and_validate_chunk_anchored_metadata(
            ok_dir,
            expected_chunk_size=50,
        )
        blocked_bad = False
        try:
            load_and_validate_chunk_anchored_metadata(bad_dir)
        except ValueError:
            blocked_bad = True
        meta_ok = bundle.chunk_size == 50 and bundle.state_dim == 20 and blocked_bad
    items.append(
        SelfCheckItem(
            "20D 块锚定元数据契约校验 + 非法量纲阻断",
            "PASS" if meta_ok else "FAIL",
            f"chunk={bundle.chunk_size}, 非米制夹爪拦截={blocked_bad}",
        )
    )

    all_ok = all(it.status != "FAIL" for it in items)
    return all_ok, items


def format_self_check_report(all_ok: bool, items: Sequence[SelfCheckItem]) -> str:
    verdict = "PASS" if all_ok else "FAIL"
    lines = [f"\n=== Train 块锚定微调离线自检报告 [{verdict}] ==="]
    for it in items:
        lines.append(f"  [{it.status:4s}] {it.name}: {it.detail}")
    return "\n".join(lines)


def run_interactive_session(
    *,
    datasets_root: Path = _DEFAULT_DATASETS_ROOT,
    input_fn: InputFn = builtins.input,
    output_fn: OutputFn = builtins.print,
) -> int:
    output_fn(format_banner())
    cur_scan_root = datasets_root

    while True:
        output_fn(
            "\n请选择微调准备操作:\n"
            "  1) 扫描目录并核验所有 20D 块锚定 LeRobot v3 数据集元数据契约\n"
            "  2) 查看单个数据集的 20D 状态/块锚定动作分位数统计详情\n"
            "  3) 对比跨本体域适应 (domain_adapt) 三档预设超参\n"
            "  4) 运行零 GPU 端到端预检 (run_dry_run_check: 连乘 + 20D Processor 往返)\n"
            "  5) 交互式生成标准 train_pi05.py 微调启动命令\n"
            "  6) 运行离线确定性自检\n"
            "  0) 退出 (0 / q)"
        )
        try:
            choice = input_fn("请输入选项 [0-6]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出 Train 交互终端。")
            return 0

        if choice in ("0", "q", "quit", "exit"):
            output_fn("已退出 Train 交互终端。")
            return 0
        try:
            if choice == "1":
                raw = _clean_path(input_fn(f"扫描根目录 [回车默认 {cur_scan_root}]: "))
                if raw:
                    cur_scan_root = Path(raw).expanduser()
                rows = discover_chunk_anchored_datasets(cur_scan_root)
                if not rows:
                    output_fn(f"  在 {cur_scan_root} 下未发现包含 meta/info.json 的 LeRobot 数据集。")
                else:
                    output_fn(f"\n=== 扫描 {cur_scan_root} (共 {len(rows)} 个候选数据集) ===")
                    for idx, (p, tag, desc) in enumerate(rows, start=1):
                        output_fn(f"  [{idx:2d}] [{tag:7s}] {p.name:40s} | {desc}")
            elif choice == "2":
                ds_in = _clean_path(input_fn("请输入目标数据集目录路径: "))
                if not ds_in:
                    output_fn("路径为空，已跳过。")
                    continue
                bundle = load_and_validate_chunk_anchored_metadata(Path(ds_in).expanduser())
                output_fn(format_metadata_bundle_detail(bundle))
            elif choice == "3":
                output_fn(format_domain_adapt_comparison())
            elif choice == "4":
                from train.chunk_anchored.dry_run import run_dry_run_check

                ds_in = _clean_path(input_fn("请输入待预检的数据集目录路径: "))
                if not ds_in:
                    output_fn("路径为空，已跳过。")
                    continue
                da_in = input_fn(f"可选启用域适应预设 ({'/'.join(VALID_DA_PRESETS)}) [回车关闭]: ").strip()
                da_cfg = make_domain_adapt_config(da_in) if da_in else None
                report = run_dry_run_check(Path(ds_in).expanduser(), domain_adapt_cfg=da_cfg)
                output_fn(json.dumps(report, ensure_ascii=False, indent=2))
            elif choice == "5":
                ds_in = _clean_path(input_fn("数据集目录路径: "))
                if not ds_in:
                    output_fn("路径为空，已跳过。")
                    continue
                ds_path = Path(ds_in).expanduser().resolve()
                default_out = _EXP_ROOT / "artifacts" / "train" / f"{ds_path.name}_pi05_ft"
                out_in = _clean_path(input_fn(f"Checkpoint 输出目录 [默认 {default_out}]: "))
                out_path = Path(out_in).expanduser().resolve() if out_in else default_out
                steps = as_positive_int(int(input_fn("训练总步数 steps [默认 30000]: ").strip() or "30000"), "steps")
                bs = as_positive_int(int(input_fn("单卡 batch_size [默认 16]: ").strip() or "16"), "batch_size")
                da_in = input_fn(f"域适应预设 ({'/'.join(VALID_DA_PRESETS)}) [回车不启用]: ").strip() or None
                if da_in is not None:
                    make_domain_adapt_config(da_in)
                cmd = build_train_command(
                    dataset_root=ds_path,
                    output_dir=out_path,
                    steps=steps,
                    batch_size=bs,
                    da_preset=da_in,
                )
                output_fn(f"\n[生成的标准微调命令]\n  {cmd}")
            elif choice == "6":
                ok, items = run_offline_self_checks()
                output_fn(format_self_check_report(ok, items))
            else:
                output_fn("无效选项，请输入 0-6。")
        except (EOFError, KeyboardInterrupt):
            output_fn("\n已退出 Train 交互终端。")
            return 0
        except Exception as exc:
            output_fn(f"  执行出错: {type(exc).__name__}: {exc}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive chunk-anchored fine-tuning assistant and preflight verifier for train/."
    )
    parser.add_argument(
        "--datasets-root",
        type=Path,
        default=_DEFAULT_DATASETS_ROOT,
        help="Default root directory to scan for 20D chunk-anchored LeRobot v3 datasets.",
    )
    parser.add_argument(
        "--allow-online",
        action="store_true",
        help="Allow HuggingFace Hub online access (offline mode enforced by default).",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="Run fast zero-GPU 20D contract, SE(3) chunk composition, and domain-adapt self-checks.",
    )
    parser.add_argument(
        "--show-presets",
        action="store_true",
        help="Print the 3 AutoLife cross-embodiment domain adaptation presets comparison table and exit.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        if args.self_check or args.show_presets:
            print(format_banner())
            rc = 0
            if args.show_presets:
                print(format_domain_adapt_comparison())
            if args.self_check:
                ok, items = run_offline_self_checks()
                print(format_self_check_report(ok, items))
                if not ok:
                    rc = 1
            return rc
        return run_interactive_session(datasets_root=args.datasets_root)
    except (KeyboardInterrupt, EOFError):
        print("\n已中断并退出。")
        return 130


__all__ = [
    "SelfCheckItem",
    "build_arg_parser",
    "build_train_command",
    "discover_chunk_anchored_datasets",
    "format_banner",
    "format_domain_adapt_comparison",
    "format_metadata_bundle_detail",
    "format_self_check_report",
    "main",
    "run_interactive_session",
    "run_offline_self_checks",
]


if __name__ == "__main__":
    raise SystemExit(main())
