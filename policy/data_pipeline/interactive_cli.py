#!/usr/bin/env python3
"""``data_pipeline`` 可交互终端启动脚本：原始数据扫描、``raw_sync`` 体检、π0.5 LeRobot v3 转换与 ``umi_strip`` 剥离。"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import time
from typing import Any, Callable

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

from data_pipeline.dataset_inspector import (
    LeRobotDatasetSummary,
    RawDatasetSummary,
    classify_path,
    format_collection_table,
    format_lerobot_summary,
    format_raw_summary,
    inspect_lerobot_v3_dataset,
    inspect_raw_dataset,
    scan_collection_root,
)
from data_pipeline.launcher_state import (
    append_conversion_log,
    get_default_config_path,
    load_launcher_config,
    save_output_root,
)
from data_pipeline.pi05_export.exporter import (
    DEFAULT_VIRTUAL_CAMERA_MODE,
    export_dataset_to_pi05_lerobot,
)
from data_pipeline.raw_sync.channel_loader import discover_episode_dirs
from data_pipeline.raw_sync.filter_cli import filter_episodes, format_plan_summary
from data_pipeline.raw_sync.models import FilterConfig
from data_pipeline.table_poses import TABLE_POSES
from data_pipeline.umi_strip.parquet_io import check_non_overlapping_paths, resolve_dataset_destination
from data_pipeline.umi_strip.strip_runner import strip_umi_ego_dataset_to_umi
from data_pipeline.umi_strip.verify import verify_stripped_umi_dataset
from embodiment_specs import HEAD_POSE_CHANNEL
from policy_contract import CANONICAL_TABLE_STATE_FORMAT

CONVERSION_FORMAT_LABEL = "pika raw -> lerobot V3 for ft of pi0.5"
DEFAULT_TARGET_STATE_FORMAT = CANONICAL_TABLE_STATE_FORMAT

InputFn = Callable[[str], str]
OutputFn = Callable[[str], None]


def _clean_user_path(raw: str) -> str:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        s = s[1:-1].strip()
    return s


def _prompt_yes_no(
    prompt: str,
    *,
    default: bool,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> bool:
    hint = "[Y/n]" if default else "[y/N]"
    while True:
        ans = input_fn(f"{prompt} {hint}: ").strip().lower()
        if not ans:
            return default
        if ans in ("y", "yes"):
            return True
        if ans in ("n", "no"):
            return False
        output_fn("请输入 y 或 n。")


def _prompt_output_root(
    *,
    config_path: Path | None,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> Path | None:
    """获取并持久化输出根目录：首次无默认值须用户手填，之后复用已保存路径并允许随时修改。"""
    cfg = load_launcher_config(config_path)
    saved = cfg.get("output_root")

    while True:
        if saved:
            output_fn(f"\n当前已保存的输出根目录: {saved}")
            raw = _clean_user_path(
                input_fn("直接回车复用该目录，或输入新输出根目录以更改并保存（输入 q 取消）: ")
            )
            if raw.lower() == "q":
                return None
            if not raw:
                target_root = Path(saved).expanduser().resolve()
                target_root.mkdir(parents=True, exist_ok=True)
                return target_root
        else:
            output_fn("\n尚未保存输出根目录（本工具不设默认输出路径，请手动输入）。")
            raw = _clean_user_path(input_fn("请输入输出根目录路径（输入 q 取消）: "))
            if raw.lower() == "q":
                return None
            if not raw:
                output_fn("输出路径不能为空，请输入有效目录路径。")
                continue

        candidate = Path(raw).expanduser().resolve()
        if candidate.exists() and not candidate.is_dir():
            output_fn(f"该路径已存在且不是目录，请重新输入: {candidate}")
            continue
        exists_note = "已存在，将直接存放" if candidate.is_dir() else "不存在，将自动创建"
        if _prompt_yes_no(
            f"确认将输出根目录设为 {candidate}（{exists_note}）并保存？",
            default=True,
            input_fn=input_fn,
            output_fn=output_fn,
        ):
            candidate.mkdir(parents=True, exist_ok=True)
            cfg_file = save_output_root(candidate, config_path)
            output_fn(f"已保存输出根目录至: {cfg_file}")
            return candidate


def _prompt_target_subdir(
    output_root: Path,
    source_dir: Path,
    suggested_name: str,
    *,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> tuple[Path, bool] | None:
    """让用户输入或确认输出子目录名，检查与源目录不重叠并处理覆盖确认。"""
    src_resolved = source_dir.expanduser().resolve()
    while True:
        raw_name = input_fn(
            f"请输入输出数据集目录名（存放于 {output_root} 下，回车使用建议名 '{suggested_name}'，q 取消）: "
        ).strip()
        if raw_name.lower() == "q":
            return None
        name = raw_name or suggested_name
        if "/" in name or "\\" in name or name in (".", ".."):
            output_fn("目录名只能为单层文件夹名称，不能包含路径分隔符或 '.'/'..'。")
            continue
        target_dir = output_root / name
        try:
            target_dir = resolve_dataset_destination(target_dir)
            check_non_overlapping_paths(src_resolved, target_dir)
        except NotADirectoryError:
            output_fn(f"输出目录 ({target_dir}) 不能是软链接，请重新命名。")
            continue
        except ValueError:
            output_fn(f"输出目录 ({target_dir}) 不能与源目录 ({src_resolved}) 相同或嵌套，请重新命名。")
            continue
        if target_dir.exists():
            if _prompt_yes_no(
                f"目标目录已存在: {target_dir}，是否覆盖？",
                default=False,
                input_fn=input_fn,
                output_fn=output_fn,
            ):
                return target_dir, True
            continue
        return target_dir, False


def _run_raw_sync_flow(
    summary: RawDatasetSummary,
    *,
    config_path: Path | None,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> bool:
    """运行 ``data_pipeline.raw_sync`` 同步体检，可选落盘计划 JSON 并记录 ``log.json``。"""
    t0 = time.perf_counter()
    mode = "umi_ego" if summary.inferred_mode == "umi_ego" else "umi"
    require_head_pose: bool | None = None
    if mode == "umi_ego":
        has_pika_h = any(s.channel == HEAD_POSE_CHANNEL for s in summary.sensor_channels)
        if not has_pika_h:
            require_head_pose = False
            output_fn(f"提示：未检测到 {HEAD_POSE_CHANNEL}，将以 --no-head-pose 模式运行 3 路相机体检。")
        else:
            skip_head = _prompt_yes_no(
                "raw_sync 体检是否跳过头盔定位器 pika_h（桌面系 状态无需头部外参，但虚拟相机调平会读取 pika_h）？",
                default=False,
                input_fn=input_fn,
                output_fn=output_fn,
            )
            if skip_head:
                require_head_pose = False

    cfg = FilterConfig(mode=mode, require_head_pose=require_head_pose)
    episodes = discover_episode_dirs(Path(summary.root))
    output_fn(f"\n[raw_sync] 开始体检 {len(episodes)} 条 episode（mode={cfg.mode}, require_head_pose={cfg.effective_require_head_pose}）...")

    batch = filter_episodes(episodes, cfg, output_fn=output_fn, compact=True)
    plans, errors, counts = batch.plans, batch.errors, batch.summary
    n_pass, n_warn, n_reject = counts["pass"], counts["warn"], counts["reject"]
    total_kept = sum(p.kept_frames for p in plans)
    total_ref = sum(p.total_ref_frames for p in plans)
    elapsed = round(time.perf_counter() - t0, 2)

    output_fn(
        f"\n[raw_sync] 体检完成 ({elapsed:.2f}s): "
        f"PASS={n_pass}, WARN={n_warn}, REJECT={n_reject}, ERROR={len(errors)} | "
        f"有效保留帧 {total_kept}/{total_ref} ({(total_kept / total_ref * 100.0) if total_ref else 0.0:.1f}%)"
    )

    if plans and _prompt_yes_no("是否展开查看每条 episode 的详细 raw_sync 报告？", default=False, input_fn=input_fn, output_fn=output_fn):
        for plan in plans:
            output_fn("\n" + format_plan_summary(plan))

    if _prompt_yes_no("是否将 raw_sync 体检计划 JSON 保存至输出根目录并写入 log.json？", default=False, input_fn=input_fn, output_fn=output_fn):
        out_root = _prompt_output_root(config_path=config_path, input_fn=input_fn, output_fn=output_fn)
        if out_root is not None:
            plan_path = out_root / f"{summary.name}_raw_sync_plan.json"
            batch.save(plan_path)
            log_path = append_conversion_log(
                out_root,
                {
                    "operation": "raw_sync",
                    "status": "success" if not errors and n_reject == 0 else "warn",
                    "source_path": summary.root,
                    "target_path": str(plan_path),
                    "format": "raw_sync_filter_plan_v1",
                    "params": asdict(cfg),
                    "summary": {
                        **counts,
                        "total_kept_frames": total_kept,
                        "total_ref_frames": total_ref,
                        "duration_s": elapsed,
                    },
                    "error": None if not errors else f"{len(errors)} episode(s) failed",
                },
            )
            output_fn(f"已保存 raw_sync 报告: {plan_path}\n已追加日志: {log_path}")

    return len(errors) == 0 and n_reject == 0


def _run_umi_strip_flow(
    src_dir: Path,
    *,
    config_path: Path | None,
    output_root: Path | None,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> Path | None:
    """运行 ``data_pipeline.umi_strip`` 将 3 路 ``umi_ego`` 无损剥离为 2 路纯 ``umi``。"""
    resolved_root = output_root or _prompt_output_root(
        config_path=config_path, input_fn=input_fn, output_fn=output_fn
    )
    if resolved_root is None:
        output_fn("已取消 umi_strip 剥离。")
        return None

    base_name = src_dir.name
    if base_name.startswith("3camera_"):
        suggested = "2camera_umi_" + base_name[len("3camera_") :]
    else:
        suggested = f"{base_name}_umi_2cam"

    choice = _prompt_target_subdir(
        resolved_root,
        src_dir,
        suggested,
        input_fn=input_fn,
        output_fn=output_fn,
    )
    if choice is None:
        output_fn("已取消 umi_strip 剥离。")
        return None
    target_dir, overwrite = choice

    video_mode_in = input_fn("腕摄视频无损迁移方式 [1=copy (默认), 2=hardlink]: ").strip().lower()
    video_mode = "hardlink" if video_mode_in in ("2", "hardlink") else "copy"
    do_verify = _prompt_yes_no(
        "剥离完成后是否运行独立验收（数据一致性、像素零差与块锚定零 GPU 预检）？",
        default=True,
        input_fn=input_fn,
        output_fn=output_fn,
    )

    output_fn(
        f"\n[umi_strip] 源 3 路目录: {src_dir}\n"
        f"[umi_strip] 目标 2 路目录: {target_dir}\n"
        f"[umi_strip] 视频模式: {video_mode} | 独立验收: {do_verify}"
    )
    if not _prompt_yes_no("确认开始 3 路 → 2 路纯 UMI 剥离？", default=True, input_fn=input_fn, output_fn=output_fn):
        output_fn("已取消 umi_strip 剥离。")
        return None

    t0 = time.perf_counter()
    try:
        strip_rep = strip_umi_ego_dataset_to_umi(
            src_dir,
            target_dir,
            video_mode=video_mode,  # type: ignore[arg-type]
            overwrite=overwrite,
        )
        ver_rep: dict[str, Any] | None = None
        if do_verify:
            output_fn("[umi_strip] 正在执行独立验收...")
            ver_rep = verify_stripped_umi_dataset(
                src_dir, target_dir, run_chunk_anchored_dry_run=True
            )
        elapsed = round(time.perf_counter() - t0, 2)
        log_path = append_conversion_log(
            resolved_root,
            {
                "operation": "umi_strip",
                "status": "success",
                "source_path": str(src_dir),
                "target_path": str(target_dir),
                "format": "3-cam umi_ego -> 2-cam pure umi (LeRobot v3 for ft of pi0.5)",
                "params": {
                    "video_mode": video_mode,
                    "overwrite": overwrite,
                    "verified": do_verify,
                },
                "summary": {
                    "mode": strip_rep.get("mode"),
                    "state_format": strip_rep.get("expected_state_format"),
                    "total_episodes": strip_rep.get("total_episodes"),
                    "total_frames": strip_rep.get("total_frames"),
                    "fps": strip_rep.get("fps"),
                    "calibration_fingerprint": strip_rep.get("umi_calibration_fingerprint"),
                    "verification_status": ver_rep.get("status") if ver_rep else "skipped",
                    "max_video_pixel_diff": ver_rep.get("max_video_pixel_diff") if ver_rep else None,
                    "duration_s": elapsed,
                },
                "error": None,
            },
        )
        output_fn(
            f"\n[umi_strip] ✓ 剥离完成 ({elapsed:.2f}s)!\n"
            f"  输出目录 : {target_dir}\n"
            f"  集数/帧数: {strip_rep.get('total_episodes')} episodes / {strip_rep.get('total_frames')} frames\n"
            f"  标定指纹 : {strip_rep.get('umi_calibration_fingerprint')}\n"
            f"  独立验收 : {ver_rep.get('status') if ver_rep else '未运行'}\n"
            f"  转换日志 : {log_path}"
        )
        return target_dir
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        log_path = append_conversion_log(
            resolved_root,
            {
                "operation": "umi_strip",
                "status": "failed",
                "source_path": str(src_dir),
                "target_path": str(target_dir),
                "format": "3-cam umi_ego -> 2-cam pure umi (LeRobot v3 for ft of pi0.5)",
                "params": {"video_mode": video_mode, "overwrite": overwrite, "verified": do_verify},
                "summary": {"duration_s": elapsed},
                "error": f"{type(exc).__name__}: {exc}",
            },
        )
        output_fn(f"\n[umi_strip] ✗ 剥离失败: {type(exc).__name__}: {exc}\n已记录错误至: {log_path}")
        return None


def _run_pi05_conversion_flow(
    summary: RawDatasetSummary,
    *,
    table_calibration: Path | None,
    pika_pivot_reports: tuple[Path, Path] | None,
    config_path: Path | None,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> Path | None:
    """运行 ``pika raw -> lerobot V3 for ft of pi0.5``（固定口径：桌面系 + 虚拟相机）。"""
    if table_calibration is None:
        output_fn("请先通过菜单 [6] 设置本批次的 Pika 桌面标定 JSON。")
        return None
    if not summary.conversion_ready:
        output_fn(
            f"\n当前数据缺失必需通道，无法转换: {', '.join(summary.missing_for_conversion)}"
        )
        return None

    output_fn(f"\n=== 数据格式转换: {CONVERSION_FORMAT_LABEL} ===")
    output_fn(
        f"  目标口径 : mode={summary.inferred_mode} | "
        f"state_format={DEFAULT_TARGET_STATE_FORMAT} | "
        f"virtual_camera_mode={DEFAULT_VIRTUAL_CAMERA_MODE}"
    )

    out_root = _prompt_output_root(
        config_path=config_path, input_fn=input_fn, output_fn=output_fn
    )
    if out_root is None:
        output_fn("已取消数据格式转换。")
        return None

    src_dir = Path(summary.root)
    base_slug = f"{src_dir.parent.name}_{src_dir.name}" if summary.is_single_episode else src_dir.name
    suggested_name = f"{base_slug}_table_vc_lerobot_pi05"
    choice = _prompt_target_subdir(
        out_root,
        src_dir,
        suggested_name,
        input_fn=input_fn,
        output_fn=output_fn,
    )
    if choice is None:
        output_fn("已取消数据格式转换。")
        return None
    target_dir, overwrite = choice

    default_prompt_hint = summary.task_prompts[0] if len(summary.task_prompts) == 1 else "自动从 instructions.json / 数据集名推导"
    task_prompt = input_fn(
        f"请输入任务指令 task_prompt（直接回车默认: {default_prompt_hint}）: "
    ).strip()

    table_source = str(table_calibration.expanduser().resolve())
    pivot_sources = [str(p.expanduser().resolve()) for p in pika_pivot_reports] if pika_pivot_reports else None
    if str((out_root / "log.json").resolve()) in [table_source, *(pivot_sources or ())]:
        output_fn("转换日志与标定文件路径冲突，已取消转换。")
        return None
    output_fn(
        "\n--- 转换确认 ---\n"
        f"  转换格式 : {CONVERSION_FORMAT_LABEL}\n"
        f"  输入路径 : {src_dir}\n"
        f"  输出路径 : {target_dir}\n"
        f"  模式/状态: {summary.inferred_mode} / {DEFAULT_TARGET_STATE_FORMAT}\n"
        f"  虚拟相机 : {DEFAULT_VIRTUAL_CAMERA_MODE}\n"
        f"  桌面标定 : {table_source}（请核对基站和桌子自标定后未移动）\n"
        f"  双手参考 : {' / '.join(pivot_sources) if pivot_sources else '驱动名义值，未加载实测 Pivot'}\n"
        f"  任务指令 : {task_prompt or '(自动推导)'}\n"
        f"  结果日志 : {out_root / 'log.json'}"
    )
    if not _prompt_yes_no("确认开始转换？", default=True, input_fn=input_fn, output_fn=output_fn):
        output_fn("已取消数据格式转换。")
        return None

    t0 = time.perf_counter()
    try:
        report = export_dataset_to_pi05_lerobot(
            raw_dir=src_dir,
            target_dir=target_dir,
            dataset_name=target_dir.name,
            overwrite=overwrite,
            task_prompt=task_prompt,
            mode=summary.inferred_mode,
            virtual_camera_mode=DEFAULT_VIRTUAL_CAMERA_MODE,
            table_calibration=table_calibration,
            pika_pivot_reports=pika_pivot_reports,
            trim_double_click=True,
            dry_run=False,
        )
        elapsed = round(time.perf_counter() - t0, 2)
        log_path = append_conversion_log(
            out_root,
            {
                "operation": "pika_raw_to_lerobot_v3",
                "status": "success",
                "source_path": str(src_dir),
                "target_path": str(target_dir),
                "format": CONVERSION_FORMAT_LABEL,
                "params": {
                    "mode": report.get("mode"),
                    "state_format": report.get("expected_state_format"),
                    "virtual_camera_mode": report.get("virtual_camera_mode"),
                    "task_prompt_override": report.get("task_prompt_override"),
                    "trim_double_click": report.get("trim_double_click_enabled"),
                    "alignment_policy": report.get("alignment_policy"),
                    "table_calibration": table_source,
                    "pika_pivot_reports": pivot_sources,
                    "table_fingerprint": (report.get("table_calibration") or {}).get("fingerprint"),
                },
                "summary": {
                    "total_source_episodes": report.get("total_source_episodes"),
                    "total_exported_episodes": report.get("total_exported_episodes"),
                    "total_exported_frames": report.get("total_exported_frames"),
                    "total_double_click_trimmed_frames": report.get("total_double_click_trimmed_frames"),
                    "total_bridged_camera_frames": report.get("total_bridged_camera_frames"),
                    "fps": report.get("fps"),
                    "chunk_size": report.get("chunk_size"),
                    "cameras": list((report.get("camera_feature_map") or {}).values()),
                    "calibration_fingerprint": report.get("calibration_fingerprint"),
                    "duration_s": elapsed,
                },
                "error": None,
            },
        )
        output_fn(
            f"\n[转换完成] ✓ 耗时 {elapsed:.2f}s\n"
            f"  输出目录   : {target_dir}\n"
            f"  导出集数   : {report.get('total_exported_episodes')} episodes (源 {report.get('total_source_episodes')} 条)\n"
            f"  导出帧数   : {report.get('total_exported_frames')} frames "
            f"(双击裁剪 {report.get('total_double_click_trimmed_frames')}f, 单帧桥接 {report.get('total_bridged_camera_frames')}f)\n"
            f"  相机特征   : {', '.join((report.get('camera_feature_map') or {}).values())}\n"
            f"  标定指纹   : {report.get('calibration_fingerprint')}\n"
            f"  转换日志   : {log_path}"
        )
        if "table_calibration" in report:
            output_fn(f"  桌面轨迹   : {target_dir / 'meta' / TABLE_POSES}（双手 E*，单位米）")
            if not report["pika_offset_calibrated"]:
                output_fn("  指尖参考采用驱动名义值，未使用实测 Pivot 残差。")
    except Exception as exc:
        elapsed = round(time.perf_counter() - t0, 2)
        msg = (
            f"缺少运行依赖 {exc.name!r}（请使用已安装 lerobot / opencv / pyarrow 的 Python 环境运行本脚本）"
            if isinstance(exc, ModuleNotFoundError) else f"{type(exc).__name__}: {exc}"
        )
        log_path = append_conversion_log(
            out_root,
            {
                "operation": "pika_raw_to_lerobot_v3",
                "status": "failed",
                "source_path": str(src_dir),
                "target_path": str(target_dir),
                "format": CONVERSION_FORMAT_LABEL,
                "params": {
                    "mode": summary.inferred_mode,
                    "state_format": DEFAULT_TARGET_STATE_FORMAT,
                    "virtual_camera_mode": DEFAULT_VIRTUAL_CAMERA_MODE,
                    "table_calibration": table_source,
                    "pika_pivot_reports": pivot_sources,
                },
                "summary": {"duration_s": elapsed},
                "error": msg,
            },
        )
        output_fn(f"\n[转换失败] ✗ {msg}\n已记录错误至: {log_path}")
        return None

    # 3 路数据转换完成后，直接提供 2 路纯 UMI 剥离入口
    if report.get("mode") == "umi_ego" and _prompt_yes_no(
        "\n是否继续使用 umi_strip 将刚生成的 3 路数据无损剥离为 2 路纯 UMI 数据集？",
        default=False,
        input_fn=input_fn,
        output_fn=output_fn,
    ):
        _run_umi_strip_flow(
            target_dir,
            config_path=config_path,
            output_root=out_root,
            input_fn=input_fn,
            output_fn=output_fn,
        )

    return target_dir


def _select_dataset_path(
    initial_path: Path | None,
    *,
    input_fn: InputFn,
    output_fn: OutputFn,
) -> tuple[str, Path] | None:
    """提示用户输入数据路径，并自动展开多数据集根目录供编号挑选。"""
    pending: Path | None = initial_path
    while True:
        if pending is None:
            raw = _clean_user_path(
                input_fn(
                    "\n请输入 Pika 原始数据路径（支持单条 episode、任务批次目录、多数据集根目录或 LeRobot v3 目录；输入 q 退出）: "
                )
            )
            if raw.lower() == "q":
                return None
            if not raw:
                output_fn("路径不能为空，请重新输入。")
                continue
            cand = Path(raw).expanduser().resolve()
        else:
            cand = pending.expanduser().resolve()
            pending = None

        if not cand.exists():
            output_fn(f"路径不存在: {cand}")
            continue
        if not cand.is_dir():
            output_fn(f"该路径不是目录: {cand}")
            continue

        kind = classify_path(cand)
        if kind in ("raw_single_episode", "raw_dataset"):
            return ("raw", cand)
        if kind == "lerobot_v3":
            return ("lerobot_v3", cand)
        if kind == "collection_root":
            entries = scan_collection_root(cand)
            if not entries:
                output_fn(f"目录下未识别出可用的 Pika 原始数据或 LeRobot v3 数据集: {cand}")
                continue
            output_fn(format_collection_table(cand, entries))
            while True:
                sel = input_fn(
                    f"\n请选择数据集编号 [1-{len(entries)}]（r 重新输入路径 / q 退出）: "
                ).strip().lower()
                if sel == "q":
                    return None
                if sel == "r":
                    break
                if sel.isdigit():
                    idx = int(sel)
                    if 1 <= idx <= len(entries):
                        picked = entries[idx - 1]
                        return ("raw" if picked.kind == "raw_pika" else "lerobot_v3", Path(picked.path))
                output_fn(f"无效输入，请输入 1-{len(entries)}、r 或 q。")
            continue

        output_fn(
            f"未能识别目录结构: {cand}\n"
            "请确认目录包含 episode*/camera/（Pika 原始数据）、camera/（单条 episode）或 meta/info.json（LeRobot v3）。"
        )


def run_interactive_session(
    *,
    initial_input: Path | None = None,
    table_calibration: Path | None = None,
    pika_pivot_reports: tuple[Path, Path] | None = None,
    config_path: Path | None = None,
    input_fn: InputFn = input,
    output_fn: OutputFn = print,
) -> int:
    """运行完整交互式终端会话主循环。"""
    preferences = (config_path or get_default_config_path()).expanduser().resolve()
    inputs = (table_calibration, *(pika_pivot_reports or ()))
    if any(p is not None and p.expanduser().resolve() == preferences for p in inputs):
        output_fn("启动器配置与输入标定不能使用同一文件。")
        return 2
    cfg = load_launcher_config(config_path)
    saved_root = cfg.get("output_root")
    output_fn("=" * 78)
    output_fn("  Pika Data Pipeline 交互式终端启动工具")
    output_fn("  支持能力: 原始数据读取展示 | raw_sync 同步体检 | pika raw -> lerobot V3 (π0.5) | umi_strip")
    output_fn(f"  转换口径: {CONVERSION_FORMAT_LABEL} ({DEFAULT_TARGET_STATE_FORMAT} + {DEFAULT_VIRTUAL_CAMERA_MODE})")
    output_fn(f"  已保存输出根目录: {saved_root or '未设置（首次转换时由用户手动填写）'}")
    output_fn("=" * 78)

    next_initial = initial_input
    next_table = table_calibration
    while True:
        selected = _select_dataset_path(next_initial, input_fn=input_fn, output_fn=output_fn)
        next_initial = None
        if selected is None:
            output_fn("已退出 Pika Data Pipeline 工具。")
            return 0

        kind, selected_path = selected
        table_calibration, next_table = next_table, None
        if initial_input is not None and not selected_path.is_relative_to(initial_input.expanduser().resolve()):
            table_calibration = None
        if kind == "raw":
            try:
                raw_summary = inspect_raw_dataset(selected_path)
            except Exception as exc:
                output_fn(f"读取 Pika 原始数据失败: {type(exc).__name__}: {exc}")
                continue
            output_fn(format_raw_summary(raw_summary))

            while True:
                output_fn(
                    "\n请选择后续操作:\n"
                    f"  [1] 数据格式转换: {CONVERSION_FORMAT_LABEL} (桌面系 + 虚拟相机，转换后可续接 umi_strip)\n"
                    "  [2] 运行 raw_sync 原始多传感器同步体检\n"
                    "  [3] 先运行 raw_sync 体检，再决定是否进行格式转换\n"
                    "  [4] 查看 / 更改已保存的输出根目录\n"
                    "  [5] 切换其他数据路径\n"
                    f"  [6] 设置本批次桌面标定（当前 {table_calibration or '未启用，导出前必填'}）\n"
                    "  [0] 退出"
                )
                act = input_fn("请输入选项编号: ").strip()
                if act in ("2", "3"):
                    _run_raw_sync_flow(
                        raw_summary, config_path=config_path, input_fn=input_fn, output_fn=output_fn
                    )
                    if act == "2" or not _prompt_yes_no(
                        f"\n是否继续执行格式转换（{CONVERSION_FORMAT_LABEL}）？",
                        default=True, input_fn=input_fn, output_fn=output_fn,
                    ):
                        continue
                if act in ("1", "3"):
                    _run_pi05_conversion_flow(
                        raw_summary, config_path=config_path, table_calibration=table_calibration,
                        pika_pivot_reports=pika_pivot_reports, input_fn=input_fn, output_fn=output_fn,
                    )
                elif act == "4":
                    _prompt_output_root(config_path=config_path, input_fn=input_fn, output_fn=output_fn)
                elif act == "5":
                    break
                elif act == "6":
                    raw = _clean_user_path(input_fn("桌面标定 JSON 路径（回车清除，导出前须设置）: "))
                    table_calibration = Path(raw).expanduser().resolve() if raw else None
                    if table_calibration == preferences:
                        output_fn("启动器配置与输入标定不能使用同一文件。")
                        return 2
                elif act in ("0", "q", "Q"):
                    output_fn("已退出 Pika Data Pipeline 工具。")
                    return 0
                else:
                    output_fn("无效选项，请输入 0-6。")
        else:
            try:
                v3_summary: LeRobotDatasetSummary = inspect_lerobot_v3_dataset(selected_path)
            except Exception as exc:
                output_fn(f"读取 LeRobot v3 数据集失败: {type(exc).__name__}: {exc}")
                continue
            output_fn(format_lerobot_summary(v3_summary))

            while True:
                strip_hint = "可无损剥离" if v3_summary.can_umi_strip else f"不可用: {v3_summary.strip_block_reason}"
                output_fn(
                    "\n请选择后续操作:\n"
                    f"  [1] 运行 umi_strip: 3 路 umi_ego -> 2 路纯 UMI 无损剥离 ({strip_hint})\n"
                    "  [2] 查看 / 更改已保存的输出根目录\n"
                    "  [3] 切换其他数据路径\n"
                    "  [0] 退出"
                )
                act = input_fn("请输入选项编号: ").strip()
                if act == "1":
                    if not v3_summary.can_umi_strip:
                        output_fn(f"无法执行 umi_strip: {v3_summary.strip_block_reason}")
                    else:
                        _run_umi_strip_flow(
                            selected_path,
                            config_path=config_path,
                            output_root=None,
                            input_fn=input_fn,
                            output_fn=output_fn,
                        )
                elif act == "2":
                    _prompt_output_root(config_path=config_path, input_fn=input_fn, output_fn=output_fn)
                elif act == "3":
                    break
                elif act in ("0", "q", "Q"):
                    output_fn("已退出 Pika Data Pipeline 工具。")
                    return 0
                else:
                    output_fn("无效选项，请输入 0-3。")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Interactive terminal launcher for data_pipeline (raw_sync, pi0.5 LeRobot v3 export, and umi_strip)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Optional initial input directory (still interactive; no hardcoded default path).",
    )
    parser.add_argument(
        "--table-calibration", type=Path, help="导出必需的当前批次桌面标定 JSON。切换原始数据路径时清除。",
    )
    parser.add_argument(
        "--pika-pivot-reports", nargs=2, type=Path, metavar=("LEFT_JSON", "RIGHT_JSON"),
        help="左右手实测 Pivot 报告，须为 PASS 且与配置的指尖参考点一致。",
    )
    parser.add_argument(
        "--config-file",
        type=Path,
        default=None,
        help="Optional path to launcher config JSON (defaults to ~/.config/pi05_data_pipeline/launcher_config.json).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    try:
        return run_interactive_session(
            initial_input=args.input,
            table_calibration=args.table_calibration,
            pika_pivot_reports=tuple(args.pika_pivot_reports) if args.pika_pivot_reports else None,
            config_path=args.config_file,
        )
    except (KeyboardInterrupt, EOFError):
        print("\n已中断并退出。")
        return 130


__all__ = [
    "CONVERSION_FORMAT_LABEL",
    "DEFAULT_TARGET_STATE_FORMAT",
    "DEFAULT_VIRTUAL_CAMERA_MODE",
    "build_arg_parser",
    "main",
    "run_interactive_session",
]


if __name__ == "__main__":
    raise SystemExit(main())
