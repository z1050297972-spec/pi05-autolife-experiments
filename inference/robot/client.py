"""AutoLife 310 同 Wi-Fi 同步滚动推理客户端 —— CLI 入口。

本文件只负责：参数解析 → 参数校验与派生 → 装配 Stage 5 执行器 / 相机 / ``SyncInferenceClient`` → 运行并返回退出码。
主循环见 ``rollout.py``；严格零 ``torch`` / ``lerobot`` / ``pickle``。

用法（310 上）::

    python3 inference/robot/client.py --config inference/configs/robot_autolife_umi_ego.yaml --token ...
"""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
import os
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):  # 以脚本直接运行时，将实验根目录加入导入路径
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from common.contract import VALID_GRIPPER_REFS
from inference.configs.loader import apply_config_defaults_to_parser
from inference.robot.camera_capture import AutoLifeCameraRig, CameraRig, MockCameraRig
from inference.robot.client_config import ClientConfig, SessionSummary
from inference.robot.pre_pose import VALID_PRE_POSES
from inference.robot.rollout import SyncInferenceClient
from inference.robot.stage5_adapter import (
    CANONICAL_BIMANUAL_WS_MIN_M,
    build_stage5_executor,
    load_stage5_api,
)
from inference.robot.state_encoding import CANONICAL_STATE_FORMATS, VALID_STATE_FORMATS
from inference.shared.protocol import DEFAULT_TOKEN_ENV, VALID_IMAGE_ENCODINGS

__all__ = [
    "ClientConfig",
    "SessionSummary",
    "SyncInferenceClient",
    "build_arg_parser",
    "main",
    "parse_client_args",
]

_LOGGER = logging.getLogger("inference.client")


def build_arg_parser() -> argparse.ArgumentParser:
    """构建机器人端 CLI 参数解析器（默认值可被 ``--config`` YAML 覆盖，CLI 显式参数优先）。"""
    parser = argparse.ArgumentParser(
        description="AutoLife 310 same-Wi-Fi synchronous pi0.5 inference client (zero torch/lerobot)."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to robot rollout hyperparameter YAML/JSON (e.g. inference/configs/robot_autolife_umi_ego.yaml); CLI flags override config values",
    )
    parser.add_argument(
        "--server-url",
        default="http://127.0.0.1:8080",
        help="Workstation server URL, e.g. http://<workstation-wifi-ip>:8080 or http://127.0.0.1:8080",
    )
    parser.add_argument(
        "--token",
        default=os.environ.get(DEFAULT_TOKEN_ENV, ""),
        help=f"Bearer token matching server (or set env {DEFAULT_TOKEN_ENV})",
    )
    parser.add_argument(
        "--task",
        default="pick up the object on the table",
        help="Natural language task prompt for pi0.5",
    )
    parser.add_argument(
        "--mode",
        choices=("dry_run", "step_confirm", "closed_loop_safe"),
        default="dry_run",
        help="Stage 5 execution mode (default: dry_run shadow mode)",
    )
    parser.add_argument(
        "--image-encoding",
        choices=VALID_IMAGE_ENCODINGS,
        default="raw_rgb224",
        help="Image wire format: raw_rgb224 (451KB lossless, default) or jpeg_q90 (<60KB)",
    )
    parser.add_argument(
        "--state-format",
        choices=VALID_STATE_FORMATS,
        default="eef20d",
        help=(
            "RobotObservation -> state vector encoding. Use eef20d for pi05_base test, "
            "canonical_c_e_star_20d for fine-tuned umi_ego, or canonical_inter_hand_e_star_20d for pure umi."
        ),
    )
    parser.add_argument(
        "--gripper-reference",
        choices=VALID_GRIPPER_REFS,
        default="pad_bbox_center",
        help="Stage 2.2/2.3 canonical fingertip reference point (default: pad_bbox_center)",
    )
    parser.add_argument(
        "--neck-deg-fallback",
        default=None,
        help="Optional fallback neck angles 'roll,pitch,yaw' in deg when obs lacks head_pose & neck_deg",
    )
    parser.add_argument(
        "--leg-waist-deg-fallback",
        default=None,
        help="Optional fallback leg/waist angles 'ankle,knee,waist_pitch,waist_yaw' in deg when obs lacks head_pose & leg_waist_deg",
    )
    parser.add_argument(
        "--allow-state-format-mismatch",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Disable fail-closed guard blocking mismatched --state-format against calibrated checkpoints",
    )
    parser.add_argument(
        "--pre-pose",
        choices=VALID_PRE_POSES,
        default="none",
        help="Optional Stage 5 safe pre-pose into training t=0 distribution before policy rollout (e.g. umi_ego_ready)",
    )
    parser.add_argument(
        "--pre-pose-state",
        default=None,
        help="Optional custom 20D canonical_c_e_star_20d target state (20 comma-separated floats or JSON file path)",
    )
    parser.add_argument(
        "--pre-pose-max-steps",
        type=int,
        default=80,
        help="Maximum Stage 5 clamped steps allowed for --pre-pose convergence (default: 80)",
    )
    parser.add_argument("--pre-pose-pos-tol-m", type=float, default=0.015)
    parser.add_argument("--pre-pose-rot-tol-deg", type=float, default=3.5)
    parser.add_argument("--pre-pose-gripper-tol-01", type=float, default=0.06)
    parser.add_argument(
        "--strict-init-state",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fail-closed before step 1 if t=0 observation.state exceeds checkpoint [q01, q99] OOD limit",
    )
    parser.add_argument(
        "--init-state-ood-limit",
        type=float,
        default=1.15,
        help="Normalized [-1, 1] threshold used to flag OOD t=0 state dimensions (default: 1.15)",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=5,
        help="Number of receding-horizon chunks to run (<=0 for continuous until Ctrl-C)",
    )
    parser.add_argument("--k-exec", type=int, default=10, help="Steps executed per chunk (default: 10)")
    parser.add_argument("--hz", type=float, default=10.0, help="Execution rate in Hz (default: 10.0)")
    parser.add_argument(
        "--post-chunk-settle-s",
        type=float,
        default=0.0,
        help="Seconds to let robot low-level servo settle after each closed_loop_safe chunk before next anchor/capture",
    )
    parser.add_argument(
        "--active-arms",
        default="auto",
        help="Comma-separated active arms ('left,right', 'right', 'left', or 'auto': bimanual for canonical 20D, right otherwise)",
    )
    parser.add_argument("--max-step-m", type=float, default=0.015)
    parser.add_argument("--max-rot-deg", type=float, default=5.0)
    parser.add_argument("--max-gripper-step-01", type=float, default=0.15)
    parser.add_argument("--test-scale-m", type=float, default=0.01)
    parser.add_argument(
        "--ws-min-m",
        default=None,
        help="Optional wrist-flange workspace lower bound 'x,y,z' in m (defaults to 0.06,-0.60,0.45 for canonical 20D)",
    )
    parser.add_argument(
        "--ws-max-m",
        default=None,
        help="Optional wrist-flange workspace upper bound 'x,y,z' in m (default: Stage 5 0.70,0.60,1.30)",
    )
    parser.add_argument(
        "--table-height-m",
        type=float,
        default=None,
        help="Optional measured table height in meters passed to Stage 5 SafetyConfig",
    )
    parser.add_argument(
        "--node-id",
        default=None,
        help="Optional AutoLife 310 ROS 2 node id (default: Stage 5 auto-resolve '0_310')",
    )

    parser.add_argument(
        "--mock-camera",
        action="store_true",
        help="Use deterministic MockCameraRig instead of AutoLife 310 SHM cameras",
    )
    parser.add_argument(
        "--mock-camera-dir",
        default=None,
        help="Optional local directory of images for MockCameraRig playback",
    )
    robot_group = parser.add_mutually_exclusive_group()
    robot_group.add_argument(
        "--mock-robot",
        action="store_true",
        help="Force mock robot backend in Stage 5 (no ROS 2 hardware needed)",
    )
    robot_group.add_argument(
        "--real-robot",
        action="store_true",
        help="Force real AutoLife 310 ROS 2 backend in Stage 5",
    )
    parser.add_argument("--void-cog-root", default=None, help="Optional path to void-cog autolife_s2 dir")

    parser.add_argument("--connect-timeout-s", type=float, default=1.5)
    parser.add_argument("--read-timeout-s", type=float, default=3.0)
    parser.add_argument("--health-timeout-s", type=float, default=1.0)
    parser.add_argument("--obs-timeout-s", type=float, default=1.0)
    parser.add_argument(
        "--command-timeout-s",
        type=float,
        default=None,
        help="Stage 5 watchdog timeout in seconds (default: max(obs_timeout_s, read_timeout_s + 1.0))",
    )
    parser.add_argument(
        "--anchor-max-age-s",
        type=float,
        default=None,
        help="Stage 5 maximum age of chunk anchor_obs in seconds (default: Stage 5 >= 3.0s)",
    )
    parser.add_argument(
        "--tracking-stall-pos-err-m",
        type=float,
        default=None,
        help="Stage 5 closed-loop tracking stall position error threshold in meters (default: Stage 5 default)",
    )
    parser.add_argument(
        "--tracking-stall-rot-err-deg",
        type=float,
        default=None,
        help="Stage 5 closed-loop tracking stall rotation error threshold in degrees (default: Stage 5 default)",
    )
    parser.add_argument(
        "--max-consecutive-tracking-stall",
        type=int,
        default=None,
        help="Stage 5 consecutive non-converging steps before Tracking Stall E-Stop (default: Stage 5 default)",
    )
    parser.add_argument("--max-frame-age-ms", type=float, default=250.0)
    parser.add_argument("--max-camera-skew-ms", type=float, default=100.0)
    parser.add_argument("--max-consecutive-timeouts", type=int, default=1)
    parser.add_argument(
        "--heartbeat-interval-s",
        type=float,
        default=None,
        help="Background /health heartbeat interval in seconds (default: 0.5 for live modes, 0 for dry_run)",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Directory to write session.jsonl (default: inference/rollouts/<timestamp>_<mode>)",
    )
    parser.add_argument(
        "--save-frames",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save 3x 224x224 RGB frames per step under <log-dir>/frames/",
    )
    parser.add_argument(
        "--require-real-stage5",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fail immediately if real stage_5 package cannot be imported (disable fallback stub)",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
    )
    return parser


def parse_client_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, Path | None]:
    """解析 CLI 参数：先把 ``--config`` 中的超参注入为默认值，再解析命令行；返回 ``(args, 配置路径)``。"""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_arg_parser()
    cfg_path = apply_config_defaults_to_parser(
        parser,
        raw_argv,
        section_keys=frozenset({"connection", "rollout", "pre_pose", "safety", "camera", "robot", "logging"}),
        csv_list_keys=frozenset(
            {
                "active_arms",
                "ws_min_m",
                "ws_max_m",
                "neck_deg_fallback",
                "leg_waist_deg_fallback",
                "pre_pose_state",
            }
        ),
    )
    return parser.parse_args(raw_argv), cfg_path


def _parse_csv_floats(raw: str | None, expected_len: int, flag: str) -> tuple[float, ...] | None:
    """解析逗号分隔浮点串；空值返回 ``None``，个数不符直接退出。"""
    if raw is None or not str(raw).strip():
        return None
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    if len(parts) != expected_len:
        raise SystemExit(f"ERROR: {flag} expects {expected_len} comma-separated floats, got {raw!r}")
    return tuple(float(p) for p in parts)


def _resolve_active_arms(raw: str, state_format: str) -> tuple[str, ...]:
    """``auto``：canonical 20D 用双臂，否则仅右臂；其余按逗号拆分。"""
    raw_arms = raw.strip().lower()
    if raw_arms == "auto":
        active_arms: tuple[str, ...] = (
            ("left", "right") if state_format in CANONICAL_STATE_FORMATS else ("right",)
        )
    else:
        active_arms = tuple(a.strip() for a in raw.split(",") if a.strip())
    if not active_arms:
        raise SystemExit("ERROR: --active-arms must specify at least one arm (left/right).")
    return active_arms


def _load_pre_pose_state(raw: str | None) -> tuple[float, ...] | None:
    """``--pre-pose-state``：既可是 20 个逗号分隔浮点，也可是含 20 元素列表的 JSON 文件路径。"""
    if not raw:
        return None
    cand_path = Path(raw).expanduser()
    if cand_path.is_file():
        loaded = json.loads(cand_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, list) or len(loaded) != 20:
            raise SystemExit(f"ERROR: --pre-pose-state JSON file must contain a 20-float list: {cand_path}")
        return tuple(float(v) for v in loaded)
    return _parse_csv_floats(raw, 20, "--pre-pose-state")


def main(argv: list[str] | None = None) -> int:
    """CLI 主入口；会话成功跑满返回 0，任何急停/提前停止返回 1。"""
    args, cfg_path = parse_client_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    if cfg_path is not None:
        _LOGGER.info("Loaded robot inference hyperparameters from %s", cfg_path)

    token = args.token.strip()
    if not token:
        raise SystemExit(
            f"ERROR: Bearer token is required (--token or env {DEFAULT_TOKEN_ENV})."
        )

    use_mock_camera = bool(args.mock_camera or args.mock_camera_dir)
    if args.real_robot:
        use_mock_robot = False
    elif args.mock_robot:
        use_mock_robot = True
    else:
        # 工作站冒烟测试（`--mock-camera --mode dry_run`）自动使用 mock 机器人。
        use_mock_robot = use_mock_camera

    heartbeat_interval = args.heartbeat_interval_s
    if heartbeat_interval is None:
        heartbeat_interval = 0.0 if args.mode == "dry_run" else 0.5

    if args.log_dir:
        log_dir = Path(args.log_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = Path(__file__).resolve().parents[1] / "rollouts" / f"{stamp}_{args.mode}"

    active_arms = _resolve_active_arms(args.active_arms, args.state_format)

    neck_fallback = _parse_csv_floats(args.neck_deg_fallback, 3, "--neck-deg-fallback")
    leg_waist_fallback = _parse_csv_floats(args.leg_waist_deg_fallback, 4, "--leg-waist-deg-fallback")
    ws_min_m = _parse_csv_floats(args.ws_min_m, 3, "--ws-min-m")
    ws_max_m = _parse_csv_floats(args.ws_max_m, 3, "--ws-max-m")
    if ws_min_m is None and args.state_format in CANONICAL_STATE_FORMATS:
        ws_min_m = CANONICAL_BIMANUAL_WS_MIN_M

    pre_pose_state_20d = _load_pre_pose_state(args.pre_pose_state)

    if args.real_robot and use_mock_camera and args.mode != "dry_run":
        raise SystemExit(
            "ERROR: Refusing --real-robot with --mock-camera in live motion mode "
            f"(--mode {args.mode}); synthetic/replayed images are only allowed in dry_run."
        )
    if not np.isfinite(args.hz) or not (0.5 <= float(args.hz) <= 100.0):
        raise SystemExit(f"ERROR: --hz must be finite in [0.5, 100.0], got {args.hz!r}")
    if args.k_exec < 1:
        raise SystemExit(f"ERROR: --k-exec must be >= 1, got {args.k_exec!r}")

    command_timeout_s = (
        float(args.command_timeout_s)
        if args.command_timeout_s is not None
        else max(float(args.obs_timeout_s), float(args.read_timeout_s) + 1.0)
    )

    stage5_api = load_stage5_api(
        allow_fallback=(not args.require_real_stage5 and use_mock_robot)
    )
    executor = build_stage5_executor(
        stage5_api,
        mode=args.mode,
        active_arms=active_arms,
        max_step_m=args.max_step_m,
        max_rot_deg=args.max_rot_deg,
        max_gripper_step_01=args.max_gripper_step_01,
        command_timeout_s=command_timeout_s,
        anchor_max_age_s=args.anchor_max_age_s,
        table_height_m=args.table_height_m,
        ws_min_m=ws_min_m,  # type: ignore[arg-type]
        ws_max_m=ws_max_m,  # type: ignore[arg-type]
        tracking_stall_pos_err_m=args.tracking_stall_pos_err_m,
        tracking_stall_rot_err_deg=args.tracking_stall_rot_err_deg,
        max_consecutive_tracking_stall=args.max_consecutive_tracking_stall,
        node_id=args.node_id,
        use_mock_robot=use_mock_robot,
        install_signal_handlers=True,
        gripper_reference=args.gripper_reference,
    )

    if use_mock_camera:
        camera_rig: CameraRig = MockCameraRig(image_dir=args.mock_camera_dir)
    else:
        camera_rig = AutoLifeCameraRig(void_cog_root=args.void_cog_root)

    cfg = ClientConfig(
        server_url=args.server_url,
        token=token,
        task=args.task,
        mode=args.mode,
        image_encoding=args.image_encoding,
        state_format=args.state_format,
        steps=args.steps,
        k_exec=args.k_exec,
        hz=args.hz,
        post_chunk_settle_s=max(0.0, float(args.post_chunk_settle_s)),
        active_arms=active_arms,
        max_step_m=args.max_step_m,
        max_rot_deg=args.max_rot_deg,
        max_gripper_step_01=args.max_gripper_step_01,
        test_scale_m=args.test_scale_m,
        connect_timeout_s=args.connect_timeout_s,
        read_timeout_s=args.read_timeout_s,
        health_timeout_s=args.health_timeout_s,
        obs_timeout_s=args.obs_timeout_s,
        max_frame_age_ms=args.max_frame_age_ms,
        max_camera_skew_ms=args.max_camera_skew_ms,
        max_consecutive_timeouts=args.max_consecutive_timeouts,
        heartbeat_interval_s=heartbeat_interval,
        save_frames=args.save_frames,
        log_dir=log_dir,
        gripper_reference=args.gripper_reference,
        neck_deg_fallback=neck_fallback,  # type: ignore[arg-type]
        leg_waist_deg_fallback=leg_waist_fallback,  # type: ignore[arg-type]
        allow_state_format_mismatch=bool(args.allow_state_format_mismatch),
        pre_pose=args.pre_pose,
        pre_pose_state_20d=pre_pose_state_20d,
        pre_pose_max_steps=args.pre_pose_max_steps,
        pre_pose_pos_tol_m=args.pre_pose_pos_tol_m,
        pre_pose_rot_tol_deg=args.pre_pose_rot_tol_deg,
        pre_pose_gripper_tol_01=args.pre_pose_gripper_tol_01,
        strict_init_state=bool(args.strict_init_state),
        init_state_ood_limit=args.init_state_ood_limit,
    )

    client = SyncInferenceClient(
        cfg,
        camera_rig=camera_rig,
        executor=executor,
        stage5_api=stage5_api,
    )
    summary = client.run()
    _LOGGER.info(
        "Session finished | steps=%d estopped=%s stop_reason=%s "
        "rtt_mean=%s infer_mean=%s chunk=%s log=%s",
        summary.steps_completed,
        summary.estopped,
        summary.stop_reason,
        f"{summary.rtt_ms_mean:.1f}ms" if summary.rtt_ms_mean is not None else "n/a",
        f"{summary.infer_ms_mean:.1f}ms" if summary.infer_ms_mean is not None else "n/a",
        summary.last_chunk_shape,
        summary.log_path,
    )
    failed = bool(
        summary.estopped
        or summary.stop_reason is not None
        or (cfg.steps > 0 and summary.steps_completed < cfg.steps)
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
