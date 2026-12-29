"""选择一条 LeRobot v3 录制轨迹，用固定起手在 AutoLife 三维仿真中回放。"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root / sub) for sub in ("", "core", "embodiment", "policy", "robot_ops")]

from data_pipeline.umi_strip.parquet_io import (
    check_non_overlapping_paths,
    read_json,
    write_json,
)
from inference.configs.loader import (
    DEFAULT_ROBOT_CONFIG_PATH,
    load_config_mapping,
    load_robot_table_calibration,
)
from robot_posture.rollout_init_pose import (
    DEFAULT_INIT_POSE_JSON,
    load_rollout_init_pose_json,
)
from se3_math import as_finite_float, as_finite_int, validate_se3

from verification.ascii_json import sanitize_finite_json
from verification.paths import artifacts_dir
from verification.trajectory_replay import simulate
from verification.trajectory_replay.episode import list_episodes, load_episode
from verification.trajectory_replay.report import save_trajectories, summarize_run


def run_interactive_session(*, input_fn=input, output_fn=print) -> int:
    return main([], input_fn=input_fn, output_fn=output_fn)


def main(argv: list[str] | None = None, *, input_fn=input, output_fn=print) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, help="已导出的桌面系 LeRobot v3 根目录")
    p.add_argument("--episode", type=int, help="只处理一个导出编号，从 0 开始")
    p.add_argument("--list", action="store_true", help="只列出轨迹和帧数")
    p.add_argument("--init-pose-json", type=Path, help="指定全开固定起手快照")
    p.add_argument("--table-calibration", type=Path, help="指定机器人桌面实测标定")
    p.add_argument("--hz", type=float, help="离线仿真频率，默认读取机器人配置")
    p.add_argument("--adaptive-substeps", action=argparse.BooleanOptionalAction, default=None,
                   help="双手同步细分，默认跟随推理配置。可用 --no-adaptive-substeps 对照原时序")
    p.add_argument("--out-dir", type=Path, help="新的输出目录，不覆盖已有文件")
    p.add_argument("--no-video", action="store_true", help="只输出数值结果，不读写视频")
    args = p.parse_args(argv)
    try:
        return _run(args, input_fn, output_fn)
    except KeyboardInterrupt:
        output_fn("轨迹回放已中断。")
        return 130
    except (OSError, RuntimeError, ValueError, KeyError, EOFError) as exc:
        output_fn(f"回放失败：{exc}")
        return 1


def _run(args: argparse.Namespace, input_fn: Callable[[str], str], output_fn: Callable[[str], None]) -> int:
    local = Path.home() / ".config/pi05_rollout/trajectory_replay.json"
    needs_profile = args.dataset is None or not args.list
    profile = load_config_mapping(local) if needs_profile and local.is_file() else {}
    default = Path(profile["dataset"]).expanduser().resolve() if profile.get("dataset") else None
    root = args.dataset
    if root is None and (args.list or args.episode is not None):
        root = default
    if root is None:
        hint = f" [回车使用 {default}]" if default else ""
        answer = input_fn(f"LeRobot 数据集路径{hint}（q 返回）> ").strip().strip("\"'")
        if answer.lower() in ("q", "b"):
            return 0
        root = Path(answer) if answer else default
        if root is None:
            output_fn("请提供数据集路径。")
            return 2
    root = root.expanduser().resolve()
    rows = list_episodes(root)
    output_fn(f"{root.name}  ·  共 {len(rows)} 条 episode  ·  导出编号 0–{len(rows)-1}")
    if args.list or args.episode is None:
        for row in rows:
            output_fn(f"  {row['episode_index']:>4}   {row['length']:>5} 帧   {row['source']}")
    if args.list:
        return 0
    index = args.episode
    if index is None:
        answer = input_fn("选择一条导出编号（q 返回）> ").strip()
        if answer.lower() in ("q", "b"):
            return 0
        try:
            index = int(answer)
        except ValueError:
            output_fn(f"请输入一个整数，导出编号范围为 0 到 {len(rows)-1}。")
            return 2
    if not 0 <= index < len(rows):
        output_fn(f"仅接受 0 到 {len(rows)-1} 之间的单个导出编号。")
        return 2
    ep = load_episode(root, index, with_video=not args.no_video)
    # 本机起手和标定成对使用，避免换数据集或显式换工位时混用。
    if root == default and args.init_pose_json is None and args.table_calibration is None:
        args.init_pose_json = Path(profile["init_pose_json"])
        args.table_calibration = Path(profile["table_calibration"])
    init_path = (args.init_pose_json or DEFAULT_INIT_POSE_JSON).expanduser().resolve()
    robot_config = load_config_mapping(DEFAULT_ROBOT_CONFIG_PATH)
    cfg = robot_config["rollout"]
    k = as_finite_int(cfg["k_exec"], "k_exec", min_val=1)
    hz = as_finite_float(cfg["hz"] if args.hz is None else args.hz, "hz", min_val=0.5, max_val=100)
    adaptive = cfg["adaptive_substeps"] if args.adaptive_substeps is None else args.adaptive_substeps
    parent = artifacts_dir("trajectory_replay")
    if root == default and profile.get("output_root"):
        parent = Path(profile["output_root"])
    out = args.out_dir or parent / f"ep{index:03d}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    out = out.expanduser().resolve()
    check_non_overlapping_paths(root, out)
    if out.exists():
        raise FileExistsError(f"请指定新的输出目录：{out}")
    out.mkdir(parents=True, exist_ok=False)
    frozen = out / "init_pose.json"
    frozen.write_bytes(init_path.read_bytes())
    initial = load_rollout_init_pose_json(frozen)
    raw = read_json(frozen)
    initial["model_only"] = raw.get("model_only")
    table, table_source = None, None
    initial["table_pairing"] = "no_table"
    if args.table_calibration:
        table_source = args.table_calibration.expanduser().resolve()
        frozen_table = out / f"table_calibration{table_source.suffix}"
        frozen_table.write_bytes(table_source.read_bytes())
        table = load_robot_table_calibration(frozen_table)
        layout = load_config_mapping(frozen_table).get("pika_layout_fingerprint")
        if layout is not None and layout != ep.deploy["table_fingerprint"]:
            raise ValueError("机器人标定的 Pika 桌面布局与数据集不匹配。")
        initial["table_pairing"] = "unverified"
        if "T_base_from_table" in raw:
            if not np.allclose(validate_se3(raw["T_base_from_table"]), table, rtol=0, atol=1e-7):
                raise ValueError("起手快照所用桌面变换与指定标定不一致。")
            initial["table_pairing"] = "matched"
        else:
            output_fn("起手快照未内嵌桌面变换。按独立快照模拟，无法确认与本次标定配套。")

    output_fn(f"选中 {index}（{ep.source}） · {len(ep.states)} 帧 · 录制动作回放")
    output_fn(f"固定起手  {init_path}")
    output_fn(f"桌面标定  {table_source or '未提供，跳过桌面绘制和绝对误差'}")
    chunks = ep.action_chunks(k)
    requested_hz = hz
    run = simulate(chunks, init_pose_json=frozen, hz=hz, adaptive_substeps=adaptive)
    initial_jerk = run.max_joint_jerk_ratio
    while adaptive and args.hz is None and not run.stop_reason and hz > .5:
        ratio = run.max_joint_jerk_ratio
        if ratio is None or ratio <= 1:
            break
        # 降频会改变子步数。三次方关系只用于选下一档，每次严格降频后重新验算。
        hz = max(.5, min(math.ceil(hz) - 1, math.floor(hz / np.cbrt(ratio))))
        output_fn(f"关节加加速度估算为配置上限的 {ratio:.2f} 倍，按 {hz:g} Hz 重新回放")
        run = simulate(chunks, init_pose_json=frozen, hz=hz, adaptive_substeps=True)
    if run.max_joint_jerk_ratio is not None and run.max_joint_jerk_ratio > 1:
        output_fn(f"需复核：关节加加速度估算仍为配置上限的 {run.max_joint_jerk_ratio:.2f} 倍")
    executed = len(run.source_ticks) - 1
    substeps = len(run.frames) - 1
    output_fn(f"仿真完成 {executed}/{len(ep.states)-1} 个录制目标，执行 {substeps} 拍   {run.stop_reason or '未触发停止'}")
    output_fn(f"限幅 {run.clamped_steps} 步（腕部 {run.wrist_clamped_steps}，夹爪 {run.gripper_clamped_steps}）"
              f"   腕部单步上限 {run.max_step_m * 1000:g} mm / {run.max_rot_deg:g}°")
    save_trajectories(out, ep, run, hz)
    report = {
        "status": "STOPPED" if run.stop_reason else "COMPLETED",
        "mode": "recorded_trajectory", "dataset": str(root), "episode_index": index,
        "episode_count": len(rows), "source_episode": ep.source, "frames": len(ep.states),
        "state_format": ep.deploy["expected_state_format"], "table_fingerprint": ep.deploy["table_fingerprint"],
        "action_source": ep.deploy["parquet_action_storage"], "camera_mode": ep.deploy["mode"],
        "init_pose": str(init_path), "init_pose_source": raw.get("source"), "model_only": initial["model_only"],
        "table_pairing": initial["table_pairing"], "table_calibration": str(table_source) if table_source else None,
        "T_base_from_table": table, "origin_from_left_mm": ep.origin_from_left_mm,
        "safety_max_step_m": run.max_step_m, "safety_max_rot_deg": run.max_rot_deg,
        "safety_max_gripper_step_01": run.max_gripper_step_01,
        "safety_table_height_m": robot_config["safety"]["table_height_m"],
        "wrist_clamped_steps": run.wrist_clamped_steps, "gripper_clamped_steps": run.gripper_clamped_steps,
        "recorded_fps": ep.fps, "simulation_hz": hz, "k_exec": k,
        "requested_hz": requested_hz, "initial_joint_jerk_ratio": initial_jerk,
        "max_joint_jerk_ratio": run.max_joint_jerk_ratio,
        "joint_jerk_within_limit": None if run.max_joint_jerk_ratio is None else run.max_joint_jerk_ratio <= 1,
        "adaptive_substeps": adaptive, "executed_substeps": substeps, "duration_s": substeps / hz,
        "requested_steps": len(ep.states)-1, "executed_steps": executed, "stop_reason": run.stop_reason,
        "clamped_steps": run.clamped_steps, "planned_steps": len(run.planned["left"])-1,
        "plan_stop_reason": run.plan_stop_reason, "arms": summarize_run(ep, run, table),
    }
    write_json(out / "report.json", sanitize_finite_json(report), indent=2, allow_nan=False)
    output_fn(f"报告及轨迹表  {out}")
    if not args.no_video:
        from verification.trajectory_replay.video import write_video

        video = out / "replay.mp4"
        write_video(video, ep, run, initial, table, hz)
        output_fn(f"视频  {video}")
        hook = os.environ.get("VSCODE_IPC_HOOK_CLI")
        if hook and Path(hook).is_socket() and shutil.which("code"):
            try:
                subprocess.run(["code", "--reuse-window", str(video)], check=True, timeout=10)
            except (OSError, subprocess.SubprocessError):
                output_fn("VS Code 未能打开视频，请直接打开上面的 MP4。")
    return 2 if run.stop_reason else 0


if __name__ == "__main__":
    sys.exit(main())
