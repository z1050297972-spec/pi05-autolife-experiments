"""固定基座系腕部目标的安全执行器与离线核验命令。"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
import sys
from typing import Any

import numpy as np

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

from gripper_mapping import build_gripper_mapper
from robot_posture.ar_overlay import resolve_head_link_pose_from_obs
from robot_posture.config_loader import (
    DEFAULT_ROBOT_POSTURE_CONFIG_PATH,
    RobotPostureConfig,
    load_posture_config,
)
from robot_safety import make_default_safe_observation, validate_observation_numerics
from robot_safety.action_adapters import CanonicalEStar20DAdapter
from robot_safety.safe_executor import SafeMotionExecutor
from robot_safety.safety_types import (
    HARD_MAX_HZ,
    HARD_MAX_TEST_SCALE_M,
    HARD_MIN_HZ,
    ArmSide,
    ExecutionMode,
    ObservationReadError,
    RobotObservation,
    SafeStepResult,
    SafetyConfig,
)
from robot_safety.workspace_clamp import lowest_fingertip_z
from se3_math.quaternion import (
    quat_geodesic_angle_deg,
    quat_mul_xyzw,
    quat_xyzw_to_rotmat,
    rotvec_to_quat_xyzw,
)
from se3_math.rotation_matrix import geodesic_angle_deg

_VALID_ROS2_EXEC_MODES: tuple[str, ...] = ("mock", "dry_run", "step_confirm", "closed_loop_safe")
_HEAD_MAX_DRIFT_M: float = 0.040
_HEAD_MAX_DRIFT_DEG: float = 5.0
_LIVE_HEAD_POLL_STRIDE: int = 4
_SLEEP_CHUNK_S: float = 0.02


def _build_mock_seed_observation(
    target: RobotObservation,
    safety_cfg: SafetyConfig,
) -> RobotObservation:
    """在安全工作空间与桌面净空内构造略微偏置的 Mock 初始观测，用于验证多步平滑收敛。"""
    ws_min = np.asarray(safety_cfg.ws_min_m, dtype=np.float64)
    ws_max = np.asarray(safety_cfg.ws_max_m, dtype=np.float64)
    pad = np.minimum(0.005, 0.1 * (ws_max - ws_min))
    lo, hi = ws_min + pad, ws_max - pad

    offsets = {
        "left": np.array([-0.025, +0.015, +0.025], dtype=np.float64),
        "right": np.array([-0.025, -0.015, +0.025], dtype=np.float64),
    }
    rot_offsets_deg = {"left": +4.5, "right": -4.5}

    init_pos: dict[str, np.ndarray] = {}
    init_quat: dict[str, np.ndarray] = {}
    init_grip: dict[str, float] = {}
    for side in ("left", "right"):
        pos, quat = target.get_arm_pose(side)
        init_pos[side] = np.clip(pos + offsets[side], lo, hi)
        dq = rotvec_to_quat_xyzw(np.array([0.0, 0.0, math.radians(rot_offsets_deg[side])], dtype=np.float64))
        init_quat[side] = quat_mul_xyzw(dq, quat)
        g_tgt = target.get_gripper_01(side)
        init_grip[side] = max(0.0, g_tgt - 0.25) if g_tgt >= 0.5 else min(1.0, g_tgt + 0.25)

    return replace(
        make_default_safe_observation(),
        leg_waist_deg=np.zeros(4),
        left_pos=init_pos["left"],
        left_quat_xyzw=init_quat["left"],
        right_pos=init_pos["right"],
        right_quat_xyzw=init_quat["right"],
        left_gripper_01=init_grip["left"],
        right_gripper_01=init_grip["right"],
    )


def _measure_errors(
    obs: RobotObservation,
    target_poses: dict[ArmSide, tuple[np.ndarray, np.ndarray]],
    target_grippers_01: dict[ArmSide, float],
) -> tuple[float, float, float]:
    max_pos = 0.0
    max_rot = 0.0
    max_grip = 0.0
    for side in ("left", "right"):
        cp, cq = obs.get_arm_pose(side)
        tp, tq = target_poses[side]
        max_pos = max(max_pos, float(np.linalg.norm(tp - cp)))
        max_rot = max(max_rot, float(quat_geodesic_angle_deg(cq, tq)))
        max_grip = max(max_grip, abs(float(target_grippers_01[side]) - obs.get_gripper_01(side)))
    return max_pos, max_rot, max_grip


def _measure_commanded_errors(
    step_result: SafeStepResult,
    target_poses: dict[ArmSide, tuple[np.ndarray, np.ndarray]],
    target_grippers_01: dict[ArmSide, float],
) -> tuple[float, float, float]:
    max_pos = 0.0
    max_rot = 0.0
    max_grip = 0.0
    for side, arm_t in (("left", step_result.left), ("right", step_result.right)):
        if arm_t is None:
            continue

        tp, tq = target_poses[side]
        max_pos = max(max_pos, float(np.linalg.norm(tp - arm_t.target_pos)))
        max_rot = max(max_rot, float(quat_geodesic_angle_deg(arm_t.target_quat_xyzw, tq)))

        max_grip = max(max_grip, abs(float(target_grippers_01[side]) - float(arm_t.target_gripper_01)))
    return max_pos, max_rot, max_grip


def _preflight_validate_targets(
    target_poses: dict[ArmSide, tuple[np.ndarray, np.ndarray]],
    safety_cfg: SafetyConfig,
    tip_transforms: dict[ArmSide, np.ndarray],
) -> None:
    ws_min = np.asarray(safety_cfg.ws_min_m, dtype=np.float64)
    ws_max = np.asarray(safety_cfg.ws_max_m, dtype=np.float64)
    if safety_cfg.table_height_m is not None:
        ws_min[2] = max(ws_min[2], safety_cfg.table_height_m)
    tip_positions: dict[ArmSide, np.ndarray] = {}
    for side in ("left", "right"):
        tp, tq = target_poses[side]
        if np.any(tp < ws_min - 1e-9) or np.any(tp > ws_max + 1e-9):
            raise ValueError(
                f"Target wrist for {side!r} arm ({tp.round(4).tolist()}) violates SafetyConfig workspace "
                f"[{ws_min.round(4).tolist()}, {ws_max.round(4).tolist()}]."
            )
        R_arm = quat_xyzw_to_rotmat(tq)
        t_re = np.asarray(tip_transforms[side], dtype=np.float64)[:3, 3]
        tip_pos = tp + (R_arm @ t_re)
        tip_positions[side] = tip_pos
        if safety_cfg.table_height_m is not None:
            tip_floor = float(safety_cfg.table_height_m) - float(safety_cfg.fingertip_table_margin_m)
            min_z = lowest_fingertip_z(tip_pos, R_arm)
            if min_z < tip_floor - 1e-9:
                raise ValueError(
                    f"Target {side!r} fingertip/distal Z={min_z:.4f}m violates "
                    f"SafetyConfig table_height_m={float(safety_cfg.table_height_m):.4f}m."
                )
    if safety_cfg.min_bimanual_tip_sep_m > 0.0:
        tip_sep = float(np.linalg.norm(tip_positions["left"] - tip_positions["right"]))
        wrist_sep = float(np.linalg.norm(target_poses["left"][0] - target_poses["right"][0]))
        if min(tip_sep, wrist_sep) < float(safety_cfg.min_bimanual_tip_sep_m) - 1e-9:
            raise ValueError(
                f"Target bimanual separation (tip={tip_sep:.4f}m, wrist={wrist_sep:.4f}m) below "
                f"min_bimanual_tip_sep_m={float(safety_cfg.min_bimanual_tip_sep_m):.4f}m."
            )


def _check_live_head_static(
    obs: RobotObservation,
    cfg: RobotPostureConfig,
    T_B_head_init: np.ndarray,
) -> str | None:
    try:
        T_B_head_now, _ = resolve_head_link_pose_from_obs(obs, cfg)
    except ValueError as exc:
        return f"Live head observation missing during execution: {exc}"
    head_dp = float(np.linalg.norm(T_B_head_now[:3, 3] - T_B_head_init[:3, 3]))
    head_dr = geodesic_angle_deg(T_B_head_init[:3, :3], T_B_head_now[:3, :3])
    if head_dp > _HEAD_MAX_DRIFT_M or head_dr > _HEAD_MAX_DRIFT_DEG:
        return (
            f"Head/waist frame drifted during execution "
            f"(dp={head_dp * 1000.0:.1f}mm>{_HEAD_MAX_DRIFT_M * 1000.0:.1f}mm or "
            f"dr={head_dr:.2f}deg>{_HEAD_MAX_DRIFT_DEG:.1f}deg); aborting."
        )
    return None


def _sleep_estop_aware(duration_s: float, executor: SafeMotionExecutor) -> bool:
    if duration_s <= 0.0:
        return not executor.is_estopped
    deadline = time.monotonic() + duration_s
    while True:
        if executor.is_estopped:
            return False
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return True
        time.sleep(min(rem, _SLEEP_CHUNK_S))


def execute_ros2_initial_wrist_pose(
    target: RobotObservation,
    cfg: RobotPostureConfig,
    *,
    ros2_mode: str = "mock",
    node_id: str | None = None,
    confirm_fn: Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """通过 ``SafeMotionExecutor`` 分步平滑驱动双腕笛卡尔 EEF 位姿与夹爪至初始目标。"""
    if ros2_mode not in _VALID_ROS2_EXEC_MODES:
        raise ValueError(f"Unsupported ros2_mode {ros2_mode!r}; expected one of {_VALID_ROS2_EXEC_MODES}.")
    ip = cfg.initial_posture_solver
    ak = cfg.autolife_kinematics
    r2 = ip.ros2
    resolved_node_id = r2.node_id if node_id is None else str(node_id)

    exec_mode = ExecutionMode.CLOSED_LOOP_SAFE if ros2_mode == "mock" else ExecutionMode(ros2_mode)
    if not (HARD_MIN_HZ <= float(r2.hz) <= HARD_MAX_HZ):
        raise ValueError(f"ros2.hz={r2.hz} outside [{HARD_MIN_HZ}, {HARD_MAX_HZ}].")
    safety_gm = build_gripper_mapper(cfg).autolife

    safety_cfg = SafetyConfig(
        mode=exec_mode,
        active_arms=("left", "right"),
        max_step_m=r2.max_step_m,
        max_rot_deg=r2.max_rot_deg,
        ws_min_m=tuple(float(v) for v in ak.ws_min_m),
        ws_max_m=tuple(float(v) for v in ak.ws_max_m),
        command_timeout_s=max(1.0, 2.5 / float(r2.hz)),
        table_height_m=ip.table_height_m - ak.real_ground_z_offset_m,
        table_clearance_m=0.0,
        min_bimanual_tip_sep_m=ak.min_bimanual_tip_sep_m,
        max_test_scale_m=min(HARD_MAX_TEST_SCALE_M, float(r2.max_step_m)),
        install_signal_handlers=(ros2_mode in ("step_confirm", "closed_loop_safe")),
    )
    tip_adapter = CanonicalEStar20DAdapter(
        T_left_robot_from_e_star=ak.T_wrist_from_e_star("left", cfg.gripper_reference),
        T_right_robot_from_e_star=ak.T_wrist_from_e_star("right", cfg.gripper_reference),
        gripper_mapper=safety_gm,
    )
    adapters = {"canonical_e_star_20d": tip_adapter}
    target = validate_observation_numerics(target)
    target_poses = {s: target.get_arm_pose(s) for s in ("left", "right")}
    target_grippers_01 = {s: safety_gm.command_target_01(target.get_gripper_01(s)) for s in ("left", "right")}
    _preflight_validate_targets(
        target_poses, safety_cfg, {s: cfg.T_wrist_from_e_star(s) for s in ("left", "right")}
    )

    if ros2_mode == "mock":
        seed_obs = _build_mock_seed_observation(target, safety_cfg)
        executor = SafeMotionExecutor.from_mock(
            safety_cfg,
            initial_obs=seed_obs,
            tracking_alpha=1.0,
            gripper_mapper=safety_gm,
            confirm_fn=confirm_fn,
            adapters=adapters,
        )
    else:
        executor = SafeMotionExecutor.from_ros2(
            safety_cfg,
            node_id=resolved_node_id,
            gripper_mapper=safety_gm,
            confirm_fn=confirm_fn,
            adapters=adapters,
        )

    period_s = 1.0 / float(r2.hz)
    steps_executed = 0
    published_steps = 0
    clamped_steps = 0
    converged = False
    abort_reason: str | None = None
    max_pos_err: float | None = None
    max_rot_err: float | None = None
    max_grip_err: float | None = None

    with executor:
        try:
            cur_obs = seed_obs if ros2_mode == "mock" else executor.read_observation()
            # 头腰只用于监测执行期漂移，不能改变两腕目标。
            T_B_head_init, _ = resolve_head_link_pose_from_obs(cur_obs, cfg)
        except (ObservationReadError, RuntimeError, ValueError) as exc:
            abort_reason = str(exc)
            cur_obs = None

        if cur_obs is not None:
            max_pos_err, max_rot_err, max_grip_err = _measure_errors(cur_obs, target_poses, target_grippers_01)

            for step_idx in range(r2.max_steps):
                if (
                    max_pos_err <= r2.pos_tol_m
                    and max_rot_err <= r2.rot_tol_deg
                    and max_grip_err <= r2.gripper_tol_01
                ):
                    converged = True
                    break
                if executor.is_estopped:
                    abort_reason = executor.estop_reason or "E-Stop latched before step."
                    break

                res = executor.validate_and_step(
                    cur_obs,
                    target_poses=target_poses,
                    target_grippers_01=target_grippers_01,
                    step_index=step_idx,
                    confirm_fn=confirm_fn,
                )
                steps_executed += 1
                if res.published:
                    published_steps += 1
                if res.clamped:
                    clamped_steps += 1
                if not res.accepted:
                    abort_reason = res.rejection_reason
                    break

                if exec_mode == ExecutionMode.DRY_RUN:
                    if res.left is not None and res.right is not None:
                        cur_obs.left_pos = res.left.target_pos.copy()
                        cur_obs.left_quat_xyzw = res.left.target_quat_xyzw.copy()
                        cur_obs.left_gripper_01 = float(res.left.target_gripper_01)
                        cur_obs.right_pos = res.right.target_pos.copy()
                        cur_obs.right_quat_xyzw = res.right.target_quat_xyzw.copy()
                        cur_obs.right_gripper_01 = float(res.right.target_gripper_01)
                        cur_obs.ts_ns = time.time_ns()
                        cur_obs.recv_monotonic_ns = time.monotonic_ns()
                    max_pos_err, max_rot_err, max_grip_err = _measure_errors(cur_obs, target_poses, target_grippers_01)
                else:
                    if not _sleep_estop_aware(period_s, executor):
                        abort_reason = executor.estop_reason or "E-Stop latched during pacing sleep."
                        break

                    cmd_p, cmd_r, cmd_g = _measure_commanded_errors(res, target_poses, target_grippers_01)
                    near_goal = (
                        cmd_p <= r2.pos_tol_m and cmd_r <= r2.rot_tol_deg and cmd_g <= r2.gripper_tol_01
                    )

                    need_post_read = (
                        near_goal
                        or (step_idx + 1 >= r2.max_steps)
                        or (step_idx + 1) % _LIVE_HEAD_POLL_STRIDE == 0
                    )
                    if need_post_read:
                        try:
                            cur_obs = executor.read_observation()
                        except (ObservationReadError, RuntimeError) as exc:
                            abort_reason = str(exc)
                            break
                        abort_reason = _check_live_head_static(cur_obs, cfg, T_B_head_init)
                        if abort_reason is not None:
                            break
                        max_pos_err, max_rot_err, max_grip_err = _measure_errors(
                            cur_obs, target_poses, target_grippers_01
                        )
                    else:
                        max_pos_err, max_rot_err, max_grip_err = cmd_p, cmd_r, cmd_g

                if (
                    max_pos_err <= r2.pos_tol_m
                    and max_rot_err <= r2.rot_tol_deg
                    and max_grip_err <= r2.gripper_tol_01
                ):
                    converged = True
                    break

        estop_active = bool(executor.is_estopped)
        estop_reason = executor.estop_reason

    return {
        "ros2_mode": ros2_mode,
        "execution_mode": exec_mode.value,
        "pose_source": "fixed_base",
        "node_id": resolved_node_id,
        "hz": float(r2.hz),
        "steps_executed": steps_executed,
        "published_steps": published_steps,
        "clamped_steps": clamped_steps,
        "converged": converged,
        "final_max_pos_err_m": max_pos_err,
        "final_max_rot_err_deg": max_rot_err,
        "final_max_gripper_err_01": max_grip_err,
        "tolerances": {
            "pos_tol_m": float(r2.pos_tol_m),
            "rot_tol_deg": float(r2.rot_tol_deg),
            "gripper_tol_01": float(r2.gripper_tol_01),
        },
        "estop_active": estop_active,
        "estop_reason": estop_reason,
        "abort_reason": abort_reason,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="离线核验 AutoLife 固定双腕快照，或运行安全执行器 Mock。")
    parser.add_argument("--config", type=Path, default=DEFAULT_ROBOT_POSTURE_CONFIG_PATH)
    parser.add_argument("--virtual-camera-config", type=Path)
    parser.add_argument("--gripper-config", type=Path)
    parser.add_argument("--init-pose", type=Path, help="工作站 AutoLife rollout_init_pose.json")
    parser.add_argument("--ros2-mode", choices=("none", "mock"), default="none")
    parser.add_argument("--export-json", type=Path)
    parser.add_argument("--export-model-init-pose", type=Path)
    parser.add_argument("--export-rrd", type=Path)
    args = parser.parse_args(argv)
    if args.init_pose is None and (args.ros2_mode != "mock" or args.export_model_init_pose or args.export_rrd):
        parser.error("离线模型核验需要 --init-pose 指定 AutoLife 快照。仅测试执行器可用 --ros2-mode mock。")
    cfg = load_posture_config(
        args.config, virtual_camera_config_path=args.virtual_camera_config, gripper_config_path=args.gripper_config
    )
    summary: dict[str, Any] = {"urdf_model": None}
    if args.init_pose:
        if importlib.util.find_spec("robot_posture.urdf_posture") is None:
            parser.error("--init-pose 仅供工作站离线核验")
        from robot_posture.rollout_init_pose import (
            export_urdf_model_rollout_init_pose_dict,
            load_rollout_observation,
        )
        from robot_posture.urdf_posture import solve_urdf_model_posture

        source = args.init_pose.expanduser()
        try:
            target = load_rollout_observation(source, gripper_mapper=build_gripper_mapper(cfg).autolife)
            for output in (args.export_json, args.export_model_init_pose, args.export_rrd):
                if output and output.expanduser().exists() and output.expanduser().samefile(source):
                    parser.error("导出路径不能覆盖输入快照。")
        except (OSError, ValueError) as exc:
            parser.error(f"--init-pose 需要有效的 AutoLife rollout_init_pose.json。{exc}")

        model = solve_urdf_model_posture(cfg, target)
        summary["urdf_model"] = model.summary_dict()
        print(f"[Model] collision_free={model.collision_free} warnings={model.collision_warnings}")
        if args.export_rrd:
            from robot_posture.rerun_preview import generate_initial_posture_rerun

            generate_initial_posture_rerun(args.export_rrd, cfg, model=model)
        if not model.collision_free:
            if args.export_json:
                _write_json(args.export_json, summary)
            return 1
        if args.export_model_init_pose:
            _write_json(args.export_model_init_pose, export_urdf_model_rollout_init_pose_dict(model, cfg))
    else:
        target = make_default_safe_observation()
        print("[Model] skipped (synthetic mock)")

    ok = True
    if args.ros2_mode == "mock":
        report = execute_ros2_initial_wrist_pose(target, cfg, ros2_mode="mock")
        summary["ros2_execution"] = report
        ok = report["converged"] and not report["estop_active"]
        print(f"[Mock] converged={ok} steps={report['steps_executed']} abort={report['abort_reason']}")
    if args.export_json:
        _write_json(args.export_json, summary)
    return 0 if ok else 1


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path = path.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
