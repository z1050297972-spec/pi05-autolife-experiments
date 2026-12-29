#!/usr/bin/env python3
"""按指定 AutoLife init pose JSON（如 rollout_init_pose.json）复位双腕位姿与双爪开度。

默认通过 SSH 调用 AutoLife 310 上已同步的 ``execute_ros2_initial_wrist_pose``
经 ``SafeMotionExecutor`` 平滑分步下发；不驱动头、腰、腿关节。
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent


def _bootstrap_repo_sys_path() -> None:
    for sub in ("robot_ops", "policy", "embodiment", "core", ""):
        cand = REPO_ROOT / sub if sub else REPO_ROOT
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))


_bootstrap_repo_sys_path()

from gripper_mapping import build_gripper_mapper
from robot_posture.config_loader import DEFAULT_ROBOT_POSTURE_CONFIG_PATH, load_posture_config
from robot_posture.rollout_init_pose import DEFAULT_INIT_POSE_JSON, load_rollout_observation
from robot_posture.ros2_prepare_cli import execute_ros2_initial_wrist_pose

_VALID_MODES: tuple[str, ...] = ("closed_loop_safe", "step_confirm", "dry_run", "mock")

_REMOTE_ROS_SETUP = (
    'set -euo pipefail; set +u; '
    'for f in /opt/ros/*/setup.bash /home/ubuntu/ros2_ws/install/setup.bash; do '
    '[ -f "$f" ] && source "$f"; done; set -u; '
    'export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=0 ROBOT_ID=310; '
    'export CYCLONEDDS_URI="<CycloneDDS><Domain><General>'
    '<NetworkInterfaceAddress>127.0.0.1</NetworkInterfaceAddress>'
    '</General></Domain></CycloneDDS>"; '
    'cd "$1"; shift; exec "$@"'
)

_REMOTE_PYTHON_CODE = (
    "import json, sys; "
    "from dataclasses import replace; "
    "import numpy as np; "
    "from robot_posture.config_loader import DEFAULT_ROBOT_POSTURE_CONFIG_PATH, load_posture_config; "
    "from robot_posture.ros2_prepare_cli import execute_ros2_initial_wrist_pose; "
    "from robot_safety import make_default_safe_observation; "
    "p = json.loads(sys.argv[1]); "
    "mode = sys.argv[2]; "
    "node_id = sys.argv[3] or None; "
    "cfg = load_posture_config(DEFAULT_ROBOT_POSTURE_CONFIG_PATH); "
    "target = replace("
    "make_default_safe_observation(), "
    "ts_ns=0, "
    "left_pos=np.asarray(p['left_pos'], dtype=np.float64), "
    "left_quat_xyzw=np.asarray(p['left_quat_xyzw'], dtype=np.float64), "
    "right_pos=np.asarray(p['right_pos'], dtype=np.float64), "
    "right_quat_xyzw=np.asarray(p['right_quat_xyzw'], dtype=np.float64), "
    "left_gripper_01=float(p['left_gripper_01']), "
    "right_gripper_01=float(p['right_gripper_01']), "
    "); "
    "rep = execute_ros2_initial_wrist_pose(target, cfg, ros2_mode=mode, node_id=node_id); "
    "print(json.dumps(rep, ensure_ascii=False, indent=2)); "
    "ok = bool(rep.get('converged')) and not bool(rep.get('estop_active')) and not rep.get('abort_reason'); "
    "raise SystemExit(0 if ok else 1)"
)


def _extract_target_payload(obs: Any) -> dict[str, Any]:
    return {
        "left_pos": [float(v) for v in obs.left_pos],
        "left_quat_xyzw": [float(v) for v in obs.left_quat_xyzw],
        "right_pos": [float(v) for v in obs.right_pos],
        "right_quat_xyzw": [float(v) for v in obs.right_quat_xyzw],
        "left_gripper_01": float(obs.left_gripper_01),
        "right_gripper_01": float(obs.right_gripper_01),
    }


def _build_ssh_command(
    *,
    robot_host: str,
    robot_dir: str,
    robot_python: str,
    payload_json: str,
    mode: str,
    node_id: str | None,
    interactive_tty: bool,
) -> list[str]:
    remote_argv = [
        "bash",
        "-lc",
        _REMOTE_ROS_SETUP,
        "_",
        robot_dir,
        robot_python,
        "-c",
        _REMOTE_PYTHON_CODE,
        payload_json,
        mode,
        "" if node_id is None else node_id,
    ]
    remote_cmdline = " ".join(shlex.quote(arg) for arg in remote_argv)
    ssh_cmd = ["ssh"]
    if interactive_tty:
        ssh_cmd.append("-t")
    ssh_cmd.extend(["-o", "BatchMode=yes", robot_host, remote_cmdline])
    return ssh_cmd


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="按指定的 AutoLife rollout_init_pose.json 直接复位双腕位姿与双爪开度（不驱动头/腰/腿）。"
    )
    p.add_argument(
        "pose_json",
        nargs="?",
        type=Path,
        default=DEFAULT_INIT_POSE_JSON,
        help=f"AutoLife init pose JSON 路径（默认：{DEFAULT_INIT_POSE_JSON}）",
    )
    p.add_argument(
        "--mode",
        choices=_VALID_MODES,
        default="closed_loop_safe",
        help="执行模式：默认 closed_loop_safe 直接平滑复位；可选 step_confirm / dry_run / mock",
    )
    p.add_argument(
        "--robot-host",
        default=os.environ.get("ROBOT_HOST", "ubuntu@10.1.244.50"),
        help="AutoLife 310 SSH 地址（默认：ROBOT_HOST 或 ubuntu@10.1.244.50）",
    )
    p.add_argument(
        "--robot-dir",
        default=os.environ.get("ROBOT_DIR", "/home/ubuntu/code/pi05_rollout"),
        help="AutoLife 310 机载代码根目录（默认：ROBOT_DIR 或 /home/ubuntu/code/pi05_rollout）",
    )
    p.add_argument(
        "--robot-python",
        default=os.environ.get("ROBOT_PYTHON", "/home/ubuntu/miniconda3/envs/robot_env/bin/python"),
        help="AutoLife 310 Python 路径（默认：ROBOT_PYTHON 或 robot_env）",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_ROBOT_POSTURE_CONFIG_PATH,
        help="工作站侧 robot_posture.yaml 路径（用于加载夹爪标定与 mock 执行参数）",
    )
    p.add_argument(
        "--node-id",
        default=None,
        help="可选覆盖 ROS 2 节点后缀（默认使用 robot_posture.yaml 中的 node_id）",
    )
    p.add_argument(
        "--print-only",
        action="store_true",
        help="仅校验 JSON 并打印目标与待执行命令，不连接真机",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    pose_path = args.pose_json.expanduser()
    cfg = load_posture_config(args.config)
    target = load_rollout_observation(pose_path, gripper_mapper=build_gripper_mapper(cfg).autolife)
    payload = _extract_target_payload(target)
    payload_json = json.dumps(payload, separators=(",", ":"), allow_nan=False)

    print(
        f"[RESET] pose={pose_path.resolve()} mode={args.mode} "
        f"left={payload['left_pos']} gL={payload['left_gripper_01']:.3f} "
        f"right={payload['right_pos']} gR={payload['right_gripper_01']:.3f}"
    )

    if args.mode == "mock":
        if args.print_only:
            print(payload_json)
            return 0
        rep = execute_ros2_initial_wrist_pose(target, cfg, ros2_mode="mock", node_id=args.node_id)
        print(json.dumps(rep, ensure_ascii=False, indent=2))
        ok = bool(rep.get("converged")) and not bool(rep.get("estop_active")) and not rep.get("abort_reason")
        return 0 if ok else 1

    ssh_cmd = _build_ssh_command(
        robot_host=args.robot_host,
        robot_dir=args.robot_dir,
        robot_python=args.robot_python,
        payload_json=payload_json,
        mode=args.mode,
        node_id=args.node_id,
        interactive_tty=(sys.stdin.isatty() and sys.stdout.isatty()),
    )
    if args.print_only:
        print(" ".join(shlex.quote(x) for x in ssh_cmd))
        return 0

    print(f"[310 EXEC] host={args.robot_host} dir={args.robot_dir} (Ctrl-C 触发急停)")
    return int(subprocess.run(ssh_cmd, check=False).returncode)


if __name__ == "__main__":
    raise SystemExit(main())
