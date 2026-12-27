#!/usr/bin/env python3
"""AutoLife 310 「纸面计算 <-> 真机视觉与物理运动」三关确定性对账探针 CLI。

三关渐进式真机验证（零神经网络依赖，随 310 机载同步）：
  1. eye_ar        : 零运动，抓取原生 640x480 相机与 ROS 2 观测，叠画 live_ba 规范指尖系 E* 与 2x3 虚拟相机拼图；
  2. gripper_ruler : 双臂位置锁死，输入 Pika 毫米开口序列驱动夹爪，编码器回读毫米值与物理直尺对账；
  3. tip_forward   : 指尖沿自身局部 +X/+Y/+Z 直推指定毫米（可选往返归位），对比纸面真值与真机稳态反馈；
  4. tip_pivot_arc : 杠杆臂金标准——绕指尖局部轴原地纯旋转指定角度（手腕走 ~80mm 圆弧，指尖保持不动）；
  5. interactive   : 终端交互输入任意指尖局部增量与 Pika 夹爪毫米开口，先出预览叠画图再按需执行对账；
  6. benchmark_20  : 连续 20 组 Pika 夹爪（开合量程分段标定 + 回差 + 三轴平移 + 杠杆臂纯旋转 + 6-DOF 抓取归位）全链路定量误差基准测试。
"""

from __future__ import annotations

import argparse
from functools import partial
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable, Sequence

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

from embodiment_specs import AUTOLIFE_T_HEAD_LINK_TO_OPTICAL
from gripper_mapping import UnifiedGripperMapper, build_gripper_mapper
from inference.configs.loader import load_robot_table_calibration
import policy_contract as pc
from relative_pose import compute_local_delta_se3
from robot_posture.ar_overlay import render_head_ar_overlay, render_virtual_camera_2x3_grid, resolve_head_link_pose_from_obs
from robot_posture.config_loader import (
    DEFAULT_ROBOT_POSTURE_CONFIG_PATH,
    RobotPostureConfig,
    load_posture_config,
)
from robot_posture.e_star_subdivider import SubdividedTrajectory, subdivide_bimanual_e_star_delta
from robot_safety import (
    CanonicalEStar20DAdapter,
    ExecutionMode,
    HARD_MAX_HZ,
    HARD_MIN_HZ,
    ObservationReadError,
    make_default_safe_observation,
    RobotObservation,
    SafeMotionExecutor,
    SafetyConfig,
)
import se3_math as sm

CHECK_CHOICES: tuple[str, ...] = (
    "eye_ar",
    "gripper_ruler",
    "tip_forward",
    "tip_pivot_arc",
    "interactive",
    "benchmark_20",
)
EXEC_MODE_CHOICES: tuple[str, ...] = ("mock", "dry_run", "step_confirm", "closed_loop_safe")
CAMERA_MODE_CHOICES: tuple[str, ...] = ("none", "mock", "live")
ARM_CHOICES: tuple[str, ...] = ("right", "left", "both")
AXIS_MAP: dict[str, tuple[float, float, float]] = {
    "x": (1.0, 0.0, 0.0),
    "+x": (1.0, 0.0, 0.0),
    "-x": (-1.0, 0.0, 0.0),
    "y": (0.0, 1.0, 0.0),
    "+y": (0.0, 1.0, 0.0),
    "-y": (0.0, -1.0, 0.0),
    "z": (0.0, 0.0, 1.0),
    "+z": (0.0, 0.0, 1.0),
    "-z": (0.0, 0.0, -1.0),
}


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float in probe report: {val}")
        return val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


def _fmt_vec(vec: Any, digits: int = 4) -> str:
    arr = np.asarray(vec, dtype=np.float64).reshape(-1)
    return "[" + ", ".join(f"{float(v):.{digits}f}" for v in arr) + "]"


def _open_camera_rig(camera_mode: str, *, void_cog_root: str | None = None) -> Any | None:
    if camera_mode == "none":
        return None
    if camera_mode == "mock":
        from inference.robot.mock_camera import MockCameraRig

        return MockCameraRig(native_width=640, native_height=480)
    if camera_mode == "live":
        from inference.robot.shm_camera import AutoLifeCameraRig

        return AutoLifeCameraRig(void_cog_root=void_cog_root)
    raise ValueError(f"Unsupported camera_mode {camera_mode!r}; expected one of {CAMERA_MODE_CHOICES}.")


def _save_bgr_image(path: Path, img_bgr: np.ndarray) -> str:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise RuntimeError(f"Failed to write image to {path}")
    return str(path)


def _sleep_estop_aware(duration_s: float, executor: SafeMotionExecutor, sleep_fn: Callable[[float], None]) -> bool:
    if duration_s <= 0.0:
        return not executor.is_estopped
    deadline = time.monotonic() + duration_s
    while True:
        if executor.is_estopped:
            return False
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return True
        sleep_fn(min(rem, 0.02))


def _resolve_active_arms(arm_arg: str) -> tuple[str, ...]:
    if arm_arg == "both":
        return ("left", "right")
    if arm_arg in ("left", "right"):
        return (arm_arg,)
    raise ValueError(f"Unsupported --arm {arm_arg!r}; expected one of {ARM_CHOICES}.")


def _compute_paper_state_summary(
    obs: RobotObservation,
    cfg: RobotPostureConfig,
    gm: UnifiedGripperMapper,
    T_base_from_table: np.ndarray | None,
) -> dict[str, Any]:
    ak = cfg.autolife_kinematics
    ref = cfg.gripper_reference
    arms_summary: dict[str, Any] = {}
    tips: dict[str, np.ndarray] = {}
    for side in ("left", "right"):
        wp, wq = obs.get_arm_pose(side)
        g01 = obs.get_gripper_01(side)
        T_Bw = sm.pose_to_se3(wp, wq)
        opening_m = gm.autolife.gripper_01_to_opening_m(g01)
        T_we = ak.T_wrist_from_e_star(side, ref)
        T_BE = T_Bw @ T_we
        tips[side] = T_BE
        arms_summary[side] = {
            "wrist_pos_m": wp.tolist(),
            "wrist_quat_xyzw": wq.tolist(),
            "wrist_rpy_deg": [float(v) for v in sm.rotmat_to_rpy_deg(T_Bw[:3, :3])],
            "e_star_pos_m": T_BE[:3, 3].tolist(),
            "e_star_rpy_deg": [float(v) for v in sm.rotmat_to_rpy_deg(T_BE[:3, :3])],
            "gripper_01": float(g01),
            "gripper_m": float(opening_m),
            "autolife_open_mm": float(opening_m * 1000.0),
            "autolife_motor_deg": float(gm.autolife.gripper_01_to_motor_deg(g01)),
            "equivalent_pika_open_mm": float(gm.pika.clamp_opening_m(opening_m, clip=True) * 1000.0),
        }

    states: dict[str, Any] = {}
    if T_base_from_table is not None:
        states[pc.CANONICAL_TABLE_STATE_FORMAT] = pc.encode_table_state_20d(
            tips["left"], arms_summary["left"]["gripper_m"], tips["right"], arms_summary["right"]["gripper_m"],
            T_ref_from_table=T_base_from_table, max_open_m=gm.max_policy_open_m,
        ).tolist()
    calibration: dict[str, Any] = {
        "T_base_from_table": T_base_from_table.tolist() if T_base_from_table is not None else None,
    }
    try:
        T_B_head, head_src = resolve_head_link_pose_from_obs(obs, cfg)
        T_B_Ch_live_ba = T_B_head @ cfg.active_autolife_real_extrinsics["head"].T_parent_from_optical
        T_B_Ch_cad = T_B_head @ AUTOLIFE_T_HEAD_LINK_TO_OPTICAL
        calibration["head_pose_source"] = head_src
        calibration["head_cam_live_ba_vs_cad_shift_mm"] = float(
            np.linalg.norm(T_B_Ch_live_ba[:3, 3] - T_B_Ch_cad[:3, 3]) * 1000.0
        )
    except ValueError as exc:
        calibration["head_pose_unavailable_reason"] = str(exc)

    return {"gripper_reference": ref, "arms": arms_summary, "states_20d": states, "calibration": calibration}


def _execute_subdivided_segment(
    *,
    label: str,
    executor: SafeMotionExecutor,
    exec_mode_str: str,
    start_obs: RobotObservation,
    traj: SubdividedTrajectory,
    gripper_sides: tuple[str, ...],
    cfg: RobotPostureConfig,
    gm: UnifiedGripperMapper,
    active_arms: tuple[str, ...],
    hz: float,
    settle_s: float,
    confirm_fn: Callable[[str], bool] | None,
    sleep_fn: Callable[[float], None],
    output_fn: Callable[[str], None],
) -> tuple[RobotObservation, dict[str, Any]]:
    ak = cfg.autolife_kinematics
    ref = cfg.gripper_reference
    cur_obs = start_obs.copy()
    period_s = 1.0 / float(hz)
    steps_executed = 0
    published_steps = 0
    clamped_steps = 0
    converge_tail_steps = 0
    abort_reason: str | None = None
    last_res = None

    for sub_idx in range(1, traj.num_substeps + 1):
        if executor.is_estopped:
            abort_reason = executor.estop_reason or "E-Stop latched before substep."
            break
        wp_poses = {}
        wp_grips = {}
        for side in active_arms:
            T_w = traj.wrist_targets_se3[side][sub_idx]
            wp_poses[side] = (T_w[:3, 3].copy(), sm.rotmat_to_quat_xyzw(T_w[:3, :3]))
            if side in gripper_sides:
                wp_grips[side] = gm.autolife.command_target_01(
                    gm.opening_m_to_autolife_c1_01(float(traj.gripper_targets_m[side][sub_idx]), clip=True)
                )

        res = executor.validate_and_step(
            cur_obs,
            target_poses=wp_poses,  # type: ignore[arg-type]
            target_grippers_01=wp_grips,  # type: ignore[arg-type]
            step_index=steps_executed,
            confirm_fn=confirm_fn,
        )
        last_res = res
        steps_executed += 1
        if res.published:
            published_steps += 1
        if res.clamped:
            clamped_steps += 1
        if not res.accepted:
            abort_reason = res.rejection_reason
            break

        if exec_mode_str == "dry_run":
            for side in active_arms:
                arm_res = res.left if side == "left" else res.right
                if arm_res is not None:
                    setattr(cur_obs, f"{side}_pos", arm_res.target_pos.copy())
                    setattr(cur_obs, f"{side}_quat_xyzw", arm_res.target_quat_xyzw.copy())
                    setattr(cur_obs, f"{side}_gripper_01", float(arm_res.target_gripper_01))
            cur_obs.ts_ns = time.time_ns()
            cur_obs.recv_monotonic_ns = time.monotonic_ns()
        else:
            if exec_mode_str in ("closed_loop_safe", "mock") and period_s > 0.0:
                if not _sleep_estop_aware(period_s, executor, sleep_fn):
                    abort_reason = executor.estop_reason or "E-Stop latched during pacing sleep."
                    break
            elif exec_mode_str == "step_confirm" and res.published:
                # 310 真机伺服存在 ~350ms 相位滞后，每步确认发包后必须等待伺服停稳再进入下一子步抓拍确认前基准
                step_wait_s = max(period_s, settle_s)
                if step_wait_s > 0.0 and not _sleep_estop_aware(step_wait_s, executor, sleep_fn):
                    abort_reason = executor.estop_reason or "E-Stop latched during step_confirm settle."
                    break
            if sub_idx == traj.num_substeps or exec_mode_str == "mock":
                try:
                    cur_obs = executor.read_observation()
                except (ObservationReadError, RuntimeError) as exc:
                    abort_reason = str(exc)
                    break

    # 真实闭环模式下若末步因 310 ~350ms 伺服相位滞后触发单步限幅，补发尾步直至无截断指令完整送达
    if (
        abort_reason is None
        and exec_mode_str == "closed_loop_safe"
        and last_res is not None
        and last_res.clamped
    ):
        final_poses = {
            side: (
                traj.wrist_targets_se3[side][-1][:3, 3].copy(),
                sm.rotmat_to_quat_xyzw(traj.wrist_targets_se3[side][-1][:3, :3]),
            )
            for side in active_arms
        }
        final_grips = wp_grips
        for _ in range(25):
            if executor.is_estopped:
                abort_reason = executor.estop_reason or "E-Stop latched during tail convergence."
                break
            res = executor.validate_and_step(
                cur_obs,
                target_poses=final_poses,  # type: ignore[arg-type]
                target_grippers_01=final_grips,  # type: ignore[arg-type]
                step_index=steps_executed,
                confirm_fn=confirm_fn,
            )
            steps_executed += 1
            converge_tail_steps += 1
            if res.published:
                published_steps += 1
            if res.clamped:
                clamped_steps += 1
            if not res.accepted:
                abort_reason = res.rejection_reason
                break
            if not _sleep_estop_aware(period_s, executor, sleep_fn):
                abort_reason = executor.estop_reason or "E-Stop latched during tail sleep."
                break
            if not res.clamped:
                try:
                    cur_obs = executor.read_observation()
                except (ObservationReadError, RuntimeError) as exc:
                    abort_reason = str(exc)
                break

    if abort_reason is None and exec_mode_str == "closed_loop_safe" and settle_s > 0.0:
        if _sleep_estop_aware(settle_s, executor, sleep_fn):
            try:
                cur_obs = executor.read_observation()
            except (ObservationReadError, RuntimeError) as exc:
                abort_reason = str(exc)
        else:
            abort_reason = executor.estop_reason or "E-Stop latched during post-segment settle."

    arm_comparisons: dict[str, Any] = {}
    for side in active_arms:
        T_we = ak.T_wrist_from_e_star(side, ref)
        T_w_0 = traj.wrist_targets_se3[side][0]
        T_E_0 = traj.tip_targets_se3[side][0]
        T_w_exp = traj.wrist_targets_se3[side][-1]
        T_E_exp = traj.tip_targets_se3[side][-1]
        g_exp_m = float(traj.gripper_targets_m[side][-1])
        g_exp = float(gm.opening_m_to_autolife_c1_01(g_exp_m, clip=True))

        wp_meas, wq_meas = cur_obs.get_arm_pose(side)
        g_meas = cur_obs.get_gripper_01(side)
        T_w_meas = sm.pose_to_se3(wp_meas, wq_meas)
        T_E_meas = T_w_meas @ T_we

        err_w = sm.se3_error(T_w_meas, T_w_exp)
        err_E = sm.se3_error(T_E_meas, T_E_exp)
        paper_wrist_shift_mm = float(np.linalg.norm(T_w_exp[:3, 3] - T_w_0[:3, 3]) * 1000.0)
        meas_wrist_shift_mm = float(np.linalg.norm(T_w_meas[:3, 3] - T_w_0[:3, 3]) * 1000.0)
        paper_tip_shift_mm = float(np.linalg.norm(T_E_exp[:3, 3] - T_E_0[:3, 3]) * 1000.0)
        meas_tip_shift_mm = float(np.linalg.norm(T_E_meas[:3, 3] - T_E_0[:3, 3]) * 1000.0)
        paper_open_mm = float(gm.autolife.gripper_01_to_opening_mm(g_exp))
        command_01 = gm.autolife.command_target_01(g_exp) if side in gripper_sides else None
        command_mm = gm.autolife.gripper_01_to_opening_mm(command_01) if command_01 is not None else None
        reference_mm = paper_open_mm if command_mm is None else command_mm
        command_label = "保持原开度" if command_mm is None else f"执行目标 {command_mm:.1f}mm"
        meas_open_mm = float(gm.autolife.gripper_01_to_opening_mm(g_meas))

        arm_comparisons[side] = {
            "paper_wrist_pos_m": T_w_exp[:3, 3].tolist(),
            "settled_wrist_pos_m": T_w_meas[:3, 3].tolist(),
            "wrist_pos_err_mm": float(err_w["pos_err_mm"]),
            "wrist_rot_err_deg": float(err_w["rot_err_deg"]),
            "paper_tip_pos_m": T_E_exp[:3, 3].tolist(),
            "settled_tip_pos_m": T_E_meas[:3, 3].tolist(),
            "tip_pos_err_mm": float(err_E["pos_err_mm"]),
            "tip_rot_err_deg": float(err_E["rot_err_deg"]),
            "paper_wrist_shift_mm": paper_wrist_shift_mm,
            "settled_wrist_shift_mm": meas_wrist_shift_mm,
            "paper_tip_shift_mm": paper_tip_shift_mm,
            "settled_tip_shift_mm": meas_tip_shift_mm,
            "paper_gripper_m": g_exp_m,
            "paper_gripper_01": g_exp,
            "settled_gripper_01": float(g_meas),
            "paper_autolife_open_mm": paper_open_mm,
            "command_autolife_open_mm": command_mm,
            "command_motor_deg": gm.autolife.gripper_01_to_motor_deg(command_01) if command_01 is not None else None,
            "command_saturation_mm": abs(paper_open_mm - reference_mm),
            "settled_autolife_open_mm": meas_open_mm,
            "autolife_open_err_mm": abs(meas_open_mm - reference_mm),
            "paper_open_err_mm": abs(meas_open_mm - paper_open_mm),
            "paper_motor_deg": float(gm.autolife.gripper_01_to_motor_deg(g_exp)),
        }
        output_fn(
            f"  [{label} | {side:5s}] 子步={traj.num_substeps}(实发{published_steps}/限幅{clamped_steps}) | "
            f"手腕位移: 纸面 {paper_wrist_shift_mm:.2f}mm vs 实测 {meas_wrist_shift_mm:.2f}mm | "
            f"指尖位移: 纸面 {paper_tip_shift_mm:.2f}mm vs 实测 {meas_tip_shift_mm:.2f}mm | "
            f"指尖残差={err_E['pos_err_mm']:.2f}mm/{err_E['rot_err_deg']:.2f}° | "
            f"夹爪标定 {paper_open_mm:.1f}mm，{command_label}，回读 {meas_open_mm:.1f}mm"
        )

    seg_report = {
        "label": label,
        "completed": abort_reason is None and not executor.is_estopped,
        "abort_reason": abort_reason,
        "planned_substeps": traj.num_substeps,
        "max_planned_wrist_substep_mm": traj.max_wrist_step_m * 1000.0,
        "max_planned_wrist_rot_deg": traj.max_wrist_rot_deg,
        "steps_executed": steps_executed,
        "published_steps": published_steps,
        "clamped_steps": clamped_steps,
        "converge_tail_steps": converge_tail_steps,
        "arms": arm_comparisons,
    }
    return cur_obs, seg_report


def _parse_pika_mm_seq(raw: str, gm: UnifiedGripperMapper) -> list[float]:
    tokens = [tok.strip() for tok in raw.replace(" ", ",").split(",") if tok.strip()]
    if not tokens:
        raise ValueError("pika_mm_seq must contain at least one opening value in mm.")
    vals = [float(t) for t in tokens]
    for v in vals:
        gm.pika.clamp_opening_mm(v, clip=False)
    return vals


def _compute_error_stats(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"count": 0, "mean": 0.0, "median_p50": 0.0, "p95": 0.0, "max": 0.0, "min": 0.0, "rmse": 0.0, "std": 0.0}
    return {
        "count": int(arr.size),
        "mean": float(np.mean(arr)),
        "median_p50": float(np.percentile(arr, 50.0)),
        "p95": float(np.percentile(arr, 95.0)),
        "max": float(np.max(arr)),
        "min": float(np.min(arr)),
        "rmse": float(np.sqrt(np.mean(np.square(arr)))),
        "std": float(np.std(arr)),
    }


def _build_pika_20_group_plan(
    init_obs: RobotObservation,
    cfg: RobotPostureConfig,
    gm: UnifiedGripperMapper,
    active_arms: tuple[str, ...],
) -> list[dict[str, Any]]:
    """构造 20 组 Pika 夹爪动作序列并经 20D rot6d 编解码推进无漂移纸面真值轨迹。"""
    ak = cfg.autolife_kinematics
    ref = cfg.gripper_reference
    T_we = {s: ak.T_wrist_from_e_star(s, ref) for s in ("left", "right")}
    T_ew = {s: sm.invert_validated_se3(T_we[s]) for s in ("left", "right")}

    T_E_init = {
        s: sm.pose_to_se3(*init_obs.get_arm_pose(s)) @ T_we[s]
        for s in ("left", "right")
    }
    g_init_m = {s: float(gm.autolife_c1_01_to_opening_m(init_obs.get_gripper_01(s))) for s in ("left", "right")}
    T_E_prev = {s: T_E_init[s].copy() for s in ("left", "right")}
    T_w_prev = {s: T_E_init[s] @ T_ew[s] for s in ("left", "right")}

    # (group_id, label, category, description, dx_mm, dy_out_mm, dz_mm, droll_out_deg, dpitch_deg, dyaw_out_deg, target_autolife_mm_or_None_for_init)
    raw_specs: list[tuple[int, str, str, str, float, float, float, float, float, float, float | None]] = [
        (1, "g01_jaw_knot1_90mm", "jaw_calibration_hysteresis", "Pika 全开 96.7mm -> AutoLife 标定节点1饱和 (90.0mm / 0°)", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 90.0),
        (2, "g02_jaw_mid_67p5mm", "jaw_calibration_hysteresis", "Pika 1:1 物理开度 67.5mm -> AutoLife 67.5mm (90°)", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 67.5),
        (3, "g03_jaw_knot2_52p5mm", "jaw_calibration_hysteresis", "Pika 1:1 物理开度 52.5mm -> AutoLife 标定节点2 (52.5mm / 150°)", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 52.5),
        (4, "g04_jaw_knot3_22p5mm", "jaw_calibration_hysteresis", "Pika 1:1 物理开度 22.5mm -> AutoLife 标定节点3 (22.5mm / 250°)", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 22.5),
        (5, "g05_jaw_knot4_0mm", "jaw_calibration_hysteresis", "Pika 全闭 0.0mm -> AutoLife 标定节点4 (0.0mm / 360°)", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        (6, "g06_jaw_open_hyst_45mm", "jaw_calibration_hysteresis", "Pika 反向张开至 45.0mm -> AutoLife 45.0mm (张开方向回差基准)", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 45.0),
        (7, "g07_tx_pos20mm_jaw30mm", "local_translation_coupled", "指尖局部 +X 前探 20mm + 1:1 物理开度 30.0mm", 20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 30.0),
        (8, "g08_tx_neg20mm_jaw60mm", "local_translation_coupled", "指尖局部 -X 退回 20mm + 1:1 物理开度 60.0mm", -20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 60.0),
        (9, "g09_ty_out20mm_jaw15mm", "local_translation_coupled", "指尖局部外侧平移 20mm + 1:1 物理开度 15.0mm", 0.0, 20.0, 0.0, 0.0, 0.0, 0.0, 15.0),
        (10, "g10_ty_in20mm_jaw10mm", "local_translation_coupled", "指尖局部侧向归位 20mm + 1:1 物理开度 10.0mm", 0.0, -20.0, 0.0, 0.0, 0.0, 0.0, 10.0),
        (11, "g11_tz_up20mm_jaw75mm", "local_translation_coupled", "指尖局部 +Z 上抬 20mm + 1:1 物理开度 75.0mm", 0.0, 0.0, 20.0, 0.0, 0.0, 0.0, 75.0),
        (12, "g12_tz_dn20mm_jaw45mm", "local_translation_coupled", "指尖局部 -Z 落回 20mm + 1:1 物理开度 45.0mm (闭合方向回差对比)", 0.0, 0.0, -20.0, 0.0, 0.0, 0.0, 45.0),
        (13, "g13_pivot_yaw_out15deg_jaw18mm", "lever_arm_pure_rotation", "绕指尖 +Z 原地纯旋转 15° (手腕走 ~60mm 圆弧) + 1:1 开度 18.0mm", 0.0, 0.0, 0.0, 0.0, 0.0, 15.0, 18.0),
        (14, "g14_pivot_yaw_ret15deg_jaw63mm", "lever_arm_pure_rotation", "绕指尖 -Z 原地纯旋转退回 15° + 1:1 开度 63.0mm", 0.0, 0.0, 0.0, 0.0, 0.0, -15.0, 63.0),
        (15, "g15_pivot_roll_out12deg_jaw36mm", "lever_arm_pure_rotation", "绕指尖 X 轴原地纯滚转 12° + 1:1 开度 36.0mm", 0.0, 0.0, 0.0, 12.0, 0.0, 0.0, 36.0),
        (16, "g16_pivot_roll_ret12deg_jaw54mm", "lever_arm_pure_rotation", "绕指尖 X 轴原地纯滚转退回 12° + 1:1 开度 54.0mm", 0.0, 0.0, 0.0, -12.0, 0.0, 0.0, 54.0),
        (17, "g17_6dof_reach_preopen_60mm", "6dof_grasp_lift_return", "6-DOF 复合斜向探出预抓取 (+16,-12,+8mm / RPY 耦合) + 1:1 开度 60.0mm", 16.0, 12.0, 8.0, 5.0, -5.0, 10.0, 60.0),
        (18, "g18_6dof_inplace_pinch_5mm", "6dof_grasp_lift_return", "保持 6-DOF 抓取位姿原地精细闭合至 1:1 开度 5.0mm", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 5.0),
        (19, "g19_6dof_lift_transport_hold5mm", "6dof_grasp_lift_return", "维持 5.0mm 精细夹持执行 6-DOF 抬升搬运 (-8,+6,+12mm / RPY 解旋)", -8.0, -6.0, 12.0, -5.0, 5.0, -5.0, 5.0),
        (20, "g20_6dof_release_return_t0", "6dof_grasp_lift_return", "松爪并精确闭环退回 t=0 初始指尖位姿与初始夹爪开度", 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None),
    ]

    groups_plan: list[dict[str, Any]] = []
    for gid, label, cat, desc, dx_mm, dy_out_mm, dz_mm, dr_out_deg, dp_deg, dyaw_out_deg, al_tgt_mm in raw_specs:
        dT_pika_raw: dict[str, np.ndarray] = {}
        g_pika_raw_m: dict[str, float] = {}
        pika_inputs_by_arm: dict[str, dict[str, Any]] = {}

        for side in ("left", "right"):
            if side not in active_arms:
                dT_pika_raw[side] = np.eye(4, dtype=np.float64)
                g_pika_raw_m[side] = g_init_m[side]
                continue

            out_y = -1.0 if side == "right" else 1.0
            out_yaw = 1.0 if side == "right" else -1.0

            if gid == 20:
                dT_arm = compute_local_delta_se3(T_E_prev[side], T_E_init[side])
                dxyz_arm_mm = (dT_arm[:3, 3] * 1000.0).tolist()
                drpy_arm_deg = [float(v) for v in sm.rotmat_to_rpy_deg(dT_arm[:3, :3])]
                g_m_arm = g_init_m[side]
                pika_mm_arm = float(g_m_arm * 1000.0)
            else:
                dy_mm = dy_out_mm * out_y
                dr_deg = dr_out_deg * out_y
                dyaw_deg = dyaw_out_deg * out_yaw
                rot_arm = sm.rpy_to_rotmat(
                    math.radians(dr_deg),
                    math.radians(dp_deg),
                    math.radians(dyaw_deg),
                )
                dT_arm = sm.make_validated_se3(rot_arm, [dx_mm / 1000.0, dy_mm / 1000.0, dz_mm / 1000.0])
                dxyz_arm_mm = [float(dx_mm), float(dy_mm), float(dz_mm)]
                drpy_arm_deg = [float(dr_deg), float(dp_deg), float(dyaw_deg)]
                assert al_tgt_mm is not None
                pika_mm_arm = float(gm.pika.max_open_mm) if gid == 1 else float(al_tgt_mm)
                g_m_arm = float(gm.pika.clamp_opening_mm(pika_mm_arm, clip=False) / 1000.0)

            dT_pika_raw[side] = dT_arm
            g_pika_raw_m[side] = g_m_arm
            pika_inputs_by_arm[side] = {
                "dxyz_mm": dxyz_arm_mm,
                "drpy_deg": drpy_arm_deg,
                "pika_open_mm": pika_mm_arm,
            }

        # 完整经过 20D rot6d 动作打包与双阈值 Gram-Schmidt 解包流水线（夹爪通道为真实物理米数 m）
        act_20d = pc.pack_bimanual_action_20d(
            dT_pika_raw["left"],
            g_pika_raw_m["left"],
            dT_pika_raw["right"],
            g_pika_raw_m["right"],
            max_open_m=gm.max_policy_open_m,
        )
        unpacked = pc.unpack_bimanual_action_20d(act_20d, max_open_m=gm.max_policy_open_m)

        paper_targets_by_arm: dict[str, dict[str, Any]] = {}
        for side in active_arms:
            dT_dec, g_dec_m = unpacked[side]
            rt_err = sm.se3_error(dT_dec, dT_pika_raw[side])
            T_E_next = sm.validate_se3(T_E_prev[side] @ dT_dec)
            T_w_next = sm.validate_se3(T_E_next @ T_ew[side])
            step_tip_mm = float(np.linalg.norm(T_E_next[:3, 3] - T_E_prev[side][:3, 3]) * 1000.0)
            step_tip_deg = float(sm.geodesic_angle_deg(T_E_prev[side][:3, :3], T_E_next[:3, :3]))
            step_wrist_mm = float(np.linalg.norm(T_w_next[:3, 3] - T_w_prev[side][:3, 3]) * 1000.0)
            al_open_m = float(gm.pika_opening_m_to_autolife_opening_m(g_dec_m))
            al_open_mm = al_open_m * 1000.0
            al_motor_deg = float(gm.pika_opening_m_to_autolife_motor_deg(g_dec_m))
            pika_open_mm = float(g_dec_m * 1000.0)

            paper_targets_by_arm[side] = {
                "T_B_E_paper": T_E_next,
                "T_B_wrist_paper": T_w_next,
                "dT_decoded": dT_dec,
                "gripper_m": float(g_dec_m),
                "gripper_01": float(gm.opening_m_to_autolife_c1_01(g_dec_m, clip=True)),
                "autolife_open_mm": al_open_mm,
                "autolife_motor_deg": al_motor_deg,
                "pika_open_mm": pika_open_mm,
                "step_tip_shift_mm": step_tip_mm,
                "step_tip_rot_deg": step_tip_deg,
                "step_wrist_shift_mm": step_wrist_mm,
                "action_20d_roundtrip_pos_err_mm": float(rt_err["pos_err_mm"]),
                "action_20d_roundtrip_rot_err_deg": float(rt_err["rot_err_deg"]),
            }
            T_E_prev[side] = T_E_next
            T_w_prev[side] = T_w_next

        groups_plan.append(
            {
                "group_id": gid,
                "label": label,
                "category": cat,
                "description": desc,
                "pika_input": pika_inputs_by_arm,
                "action_20d": act_20d.tolist(),
                "paper_targets": paper_targets_by_arm,
            }
        )
    return groups_plan


def _summarize_benchmark_20(
    groups_results: list[dict[str, Any]],
    active_arms: tuple[str, ...],
) -> dict[str, Any]:
    by_arm: dict[str, Any] = {}
    for side in active_arms:
        arm_rows = [g["arms"][side] for g in groups_results if g["completed"] and side in g["arms"]]
        all_open_err = [r["errors"]["autolife_open_err_mm"] for r in arm_rows]
        all_pika_err = [r["errors"]["equivalent_pika_open_err_mm"] for r in arm_rows]
        all_motor_err = [r["errors"]["motor_deg_err"] for r in arm_rows]
        all_tip_pos = [r["errors"]["tip_pos_err_mm"] for r in arm_rows]
        all_tip_rot = [r["errors"]["tip_rot_err_deg"] for r in arm_rows]
        all_wrist_pos = [r["errors"]["wrist_pos_err_mm"] for r in arm_rows]

        active_jaw_rows = [r for r in arm_rows if not r["errors"]["at_mechanical_open_stop"]]
        stop_rows = [r for r in arm_rows if r["errors"]["at_mechanical_open_stop"]]
        motion_rows = [
            g["arms"][side]
            for g in groups_results
            if g["completed"] and side in g["arms"] and g["category"] != "jaw_calibration_hysteresis"
        ]
        pivot_rows = [
            g["arms"][side]
            for g in groups_results
            if g["completed"] and side in g["arms"] and g["category"] == "lever_arm_pure_rotation"
        ]
        coupled_rows = [
            g["arms"][side]
            for g in groups_results
            if g["completed"] and side in g["arms"] and g["category"] == "6dof_grasp_lift_return"
        ]

        g06 = next((g["arms"][side] for g in groups_results if g["group_id"] == 6 and g["completed"]), None)
        g12 = next((g["arms"][side] for g in groups_results if g["group_id"] == 12 and g["completed"]), None)
        hysteresis_info: dict[str, Any] | None = None
        if g06 is not None and g12 is not None:
            open_dir_mm = float(g06["real_measured"]["autolife_open_mm"])
            close_dir_mm = float(g12["real_measured"]["autolife_open_mm"])
            hysteresis_info = {
                "target_autolife_mm": 45.0,
                "g06_opening_dir_measured_mm": open_dir_mm,
                "g12_closing_dir_measured_mm": close_dir_mm,
                "hysteresis_abs_diff_mm": abs(open_dir_mm - close_dir_mm),
            }

        g20 = next((g["arms"][side] for g in groups_results if g["group_id"] == 20 and g["completed"]), None)
        return_t0_info = None if g20 is None else g20["errors"]

        mech_stop_info = None
        if stop_rows:
            r0 = stop_rows[0]
            mech_stop_info = {
                "paper_autolife_open_mm": r0["paper_expected"]["autolife_open_mm"],
                "command_autolife_open_mm": r0["command_target"]["autolife_open_mm"],
                "measured_autolife_open_mm": r0["real_measured"]["autolife_open_mm"],
                "command_saturation_mm": r0["errors"]["command_saturation_mm"],
                "tracking_error_mm": r0["errors"]["autolife_open_err_mm"],
                "mechanical_stop_shortfall_mm": r0["errors"]["paper_open_err_mm"],
                "measured_motor_deg": r0["real_measured"]["autolife_motor_deg"],
            }

        by_arm[side] = {
            "completed_groups": len(arm_rows),
            "algorithm_20d_rot6d_roundtrip": {
                "max_pos_err_mm": max((r["errors"]["action_20d_roundtrip_pos_err_mm"] for r in arm_rows), default=0.0),
                "max_rot_err_deg": max((r["errors"]["action_20d_roundtrip_rot_err_deg"] for r in arm_rows), default=0.0),
            },
            "gripper_autolife_open_err_mm_all_20": _compute_error_stats(all_open_err),
            "gripper_autolife_open_err_mm_active_range_le_85mm": _compute_error_stats(
                [r["errors"]["autolife_open_err_mm"] for r in active_jaw_rows]
            ),
            "gripper_pika_equiv_open_err_mm_active_range_le_85mm": _compute_error_stats(
                [r["errors"]["equivalent_pika_open_err_mm"] for r in active_jaw_rows]
            ),
            "gripper_motor_deg_err_active_range_le_85mm": _compute_error_stats(
                [r["errors"]["motor_deg_err"] for r in active_jaw_rows]
            ),
            "gripper_pika_equiv_open_err_mm_all_20": _compute_error_stats(all_pika_err),
            "gripper_motor_deg_err_all_20": _compute_error_stats(all_motor_err),
            "gripper_mechanical_full_open_stop": mech_stop_info,
            "gripper_hysteresis_45mm": hysteresis_info,
            "fingertip_pos_err_mm_all_20": _compute_error_stats(all_tip_pos),
            "fingertip_rot_err_deg_all_20": _compute_error_stats(all_tip_rot),
            "fingertip_pos_err_mm_motion_14_groups": _compute_error_stats(
                [r["errors"]["tip_pos_err_mm"] for r in motion_rows]
            ),
            "fingertip_rot_err_deg_motion_14_groups": _compute_error_stats(
                [r["errors"]["tip_rot_err_deg"] for r in motion_rows]
            ),
            "fingertip_pos_err_mm_pure_rotation_4_groups": _compute_error_stats(
                [r["errors"]["tip_pos_err_mm"] for r in pivot_rows]
            ),
            "fingertip_rot_err_deg_pure_rotation_4_groups": _compute_error_stats(
                [r["errors"]["tip_rot_err_deg"] for r in pivot_rows]
            ),
            "fingertip_pos_err_mm_coupled_6dof_4_groups": _compute_error_stats(
                [r["errors"]["tip_pos_err_mm"] for r in coupled_rows]
            ),
            "wrist_pos_err_mm_motion_14_groups": _compute_error_stats(
                [r["errors"]["wrist_pos_err_mm"] for r in motion_rows]
            ),
            "wrist_pos_err_mm_all_20": _compute_error_stats(all_wrist_pos),
            "final_t0_return_residual": return_t0_info,
        }
    return by_arm


def run_live_probe(
    *,
    check: str = "eye_ar",
    exec_mode: str = "dry_run",
    camera_mode: str = "none",
    arm: str = "right",
    config_path: Path = DEFAULT_ROBOT_POSTURE_CONFIG_PATH,
    virtual_camera_config_path: Path | None = None,
    gripper_config_path: Path | None = None,
    node_id: str | None = None,
    axis: str = "+x",
    delta_mm: float = 30.0,
    angle_deg: float = 20.0,
    pika_mm_seq: str = "96.7,45.0,0.0,45.0",
    roundtrip: bool = True,
    table_height_m: float | None = None,
    table_calibration: Path | None = None,
    hz: float = 10.0,
    settle_s: float = 0.6,
    substep_mm: float | None = None,
    substep_deg: float | None = None,
    max_frame_age_ms: float | None = 500.0,
    max_camera_skew_ms: float | None = 150.0,
    compare_cad_extrinsic: bool = False,
    head_rectified_to_shell: bool = False,
    void_cog_root: str | None = None,
    out_dir: Path | None = None,
    confirm_fn: Callable[[str], bool] | None = None,
    input_fn: Callable[[str], str] = input,
    output_fn: Callable[[str], None] = print,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """执行三关真机/离线确定性对账并返回结构化报告字典。"""
    if check not in CHECK_CHOICES:
        raise ValueError(f"Unsupported check {check!r}; expected one of {CHECK_CHOICES}.")
    if exec_mode not in EXEC_MODE_CHOICES:
        raise ValueError(f"Unsupported exec_mode {exec_mode!r}; expected one of {EXEC_MODE_CHOICES}.")
    if camera_mode not in CAMERA_MODE_CHOICES:
        raise ValueError(f"Unsupported camera_mode {camera_mode!r}; expected one of {CAMERA_MODE_CHOICES}.")
    axis_key = axis.strip().lower()
    if axis_key not in AXIS_MAP:
        raise ValueError(f"Unsupported axis {axis!r}; expected one of {sorted(AXIS_MAP)}.")

    hz_val = sm.as_finite_float(hz, "hz")
    if not (HARD_MIN_HZ <= hz_val <= HARD_MAX_HZ):
        raise ValueError(f"hz={hz_val} outside allowed range [{HARD_MIN_HZ}, {HARD_MAX_HZ}].")
    settle_val = sm.as_finite_float(settle_s, "settle_s")
    if not (0.0 <= settle_val <= 30.0):
        raise ValueError(f"settle_s={settle_val} outside allowed range [0.0, 30.0].")
    delta_mm_val = sm.as_finite_float(delta_mm, "delta_mm")
    angle_deg_val = sm.as_finite_float(angle_deg, "angle_deg")
    if check == "tip_pivot_arc" and abs(angle_deg_val) > 180.0:
        raise ValueError(f"angle_deg={angle_deg_val} exceeds [-180.0, 180.0] single-segment cable safety bound.")
    age_limit_ms = None if max_frame_age_ms is None else sm.as_finite_float(max_frame_age_ms, "max_frame_age_ms")
    if age_limit_ms is not None and age_limit_ms <= 0.0:
        raise ValueError(f"max_frame_age_ms must be > 0, got {age_limit_ms}.")
    skew_limit_ms = None if max_camera_skew_ms is None else sm.as_finite_float(max_camera_skew_ms, "max_camera_skew_ms")
    if skew_limit_ms is not None and skew_limit_ms <= 0.0:
        raise ValueError(f"max_camera_skew_ms must be > 0, got {skew_limit_ms}.")

    T_base_from_table = load_robot_table_calibration(table_calibration) if table_calibration is not None else None
    cfg = load_posture_config(
        config_path,
        virtual_camera_config_path=virtual_camera_config_path,
        gripper_config_path=gripper_config_path,
    )
    gm = build_gripper_mapper(cfg)
    safety_gm = gm.autolife
    ak = cfg.autolife_kinematics
    ref = cfg.gripper_reference
    active_arms = _resolve_active_arms(arm)

    # 第 1 关 eye_ar 强制锁定只读模式，物理层面杜绝创建任何 ROS 2 运动 publisher
    effective_exec_mode = ("mock" if exec_mode == "mock" else "dry_run") if check == "eye_ar" else exec_mode
    safety_mode_enum = (
        ExecutionMode.CLOSED_LOOP_SAFE if effective_exec_mode == "mock" else ExecutionMode(effective_exec_mode)
    )

    default_sub_mm = 10.0 if effective_exec_mode == "step_confirm" else 6.0
    default_sub_deg = 3.5 if effective_exec_mode == "step_confirm" else 2.0
    sub_m = (default_sub_mm if substep_mm is None else sm.as_finite_float(substep_mm, "substep_mm")) / 1000.0
    sub_deg = default_sub_deg if substep_deg is None else sm.as_finite_float(substep_deg, "substep_deg")
    eff_settle_s = 0.0 if effective_exec_mode in ("mock", "dry_run") else settle_val
    eff_sleep_fn = (lambda _dt: None) if effective_exec_mode == "mock" else sleep_fn

    ws_min = (min(0.06, float(ak.ws_min_m[0])), float(ak.ws_min_m[1]), float(ak.ws_min_m[2]))
    ws_max = (float(ak.ws_max_m[0]), float(ak.ws_max_m[1]), float(ak.ws_max_m[2]))
    eff_table_h = (
        None
        if table_height_m is None
        else sm.as_finite_float(table_height_m, "table_height_m") - float(ak.real_ground_z_offset_m)
    )
    max_step_m = 0.015
    max_rot_deg = 5.0

    safety_cfg = SafetyConfig(
        mode=safety_mode_enum,
        active_arms=active_arms,  # type: ignore[arg-type]
        max_step_m=max_step_m,
        max_rot_deg=max_rot_deg,
        max_gripper_step_01=0.15,
        ws_min_m=ws_min,
        ws_max_m=ws_max,
        table_height_m=eff_table_h,
        table_clearance_m=0.0,
        min_bimanual_tip_sep_m=ak.min_bimanual_tip_sep_m,
        command_timeout_s=max(2.0, 4.0 / hz_val, eff_settle_s + 3.0),
        anchor_max_age_s=max(30.0, eff_settle_s + 15.0),
        tracking_stall_pos_err_m=0.035,
        tracking_stall_rot_err_deg=8.0,
        max_consecutive_tracking_stall=15,
        install_signal_handlers=(effective_exec_mode in ("step_confirm", "closed_loop_safe")),
    )
    T_we_l = ak.T_wrist_from_e_star("left", ref)
    T_we_r = ak.T_wrist_from_e_star("right", ref)
    adapters = {
        pc.EXPECTED_ACTION_SEMANTICS: CanonicalEStar20DAdapter(
            T_left_robot_from_e_star=T_we_l,
            T_right_robot_from_e_star=T_we_r,
            couple_step_limits=True,
            gripper_mapper=safety_gm,
        )
    }

    resolved_node = cfg.initial_posture_solver.ros2.node_id if node_id is None else str(node_id)
    if effective_exec_mode == "mock":
        seed_obs = make_default_safe_observation()
        seed_obs.leg_waist_deg = np.zeros(4)
        seed_obs.left_gripper_01 = seed_obs.right_gripper_01 = 0.5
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
            node_id=resolved_node,
            gripper_mapper=safety_gm,
            confirm_fn=confirm_fn,
            adapters=adapters,
        )

    cam_rig = _open_camera_rig(camera_mode, void_cog_root=void_cog_root)
    saved_images: dict[str, str] = {}
    visual_diagnostics: dict[str, Any] = {}
    segments_report: list[dict[str, Any]] = []

    output_fn("=" * 80)
    output_fn(
        f"  AutoLife 310 纸面计算 <-> 真机对账探针 | check={check} | mode={effective_exec_mode} | "
        f"arms={active_arms} | ref={ref}"
    )
    output_fn("=" * 80)

    try:
        with executor:
            init_obs = executor.read_observation(timeout_s=2.0)
            init_state_info = _compute_paper_state_summary(init_obs, cfg, gm, T_base_from_table)
            for side in ("left", "right"):
                arm_s = init_state_info["arms"][side]
                output_fn(
                    f"  [初始 {side:5s}] 手腕={_fmt_vec(arm_s['wrist_pos_m'])}m -> "
                    f"指尖 E*={_fmt_vec(arm_s['e_star_pos_m'])}m RPY={_fmt_vec(arm_s['e_star_rpy_deg'], 1)}° | "
                    f"夹爪={arm_s['autolife_open_mm']:.1f}mm (Pika等效 {arm_s['equivalent_pika_open_mm']:.1f}mm, "
                    f"电机 {arm_s['autolife_motor_deg']:.1f}°)"
                )

            planned_segments: list[tuple[str, dict[str, np.ndarray], dict[str, float], dict[str, np.ndarray]]] = []
            benchmark_plan: list[dict[str, Any]] = []
            benchmark_results: list[dict[str, Any]] = []
            if check == "benchmark_20":
                benchmark_plan = _build_pika_20_group_plan(init_obs, cfg, gm, active_arms)
            elif check == "gripper_ruler":
                mm_vals = _parse_pika_mm_seq(pika_mm_seq, gm)
                for idx, p_mm in enumerate(mm_vals, start=1):
                    p_m = gm.pika.clamp_opening_mm(p_mm, clip=False) / 1000.0
                    al_mm = gm.pika_opening_mm_to_autolife_opening_mm(p_mm)
                    dT_map = {s: np.eye(4, dtype=np.float64) for s in active_arms}
                    g_map = {s: p_m for s in active_arms}
                    planned_segments.append((f"grip_{idx}_pika_{p_mm:g}mm_to_al_{al_mm:.1f}mm", dT_map, g_map, {}))
            elif check == "tip_forward":
                ax_vec = np.asarray(AXIS_MAP[axis_key], dtype=np.float64)
                disp_m = (delta_mm_val / 1000.0) * ax_vec
                dT_out = sm.make_validated_se3(np.eye(3), disp_m)
                planned_segments.append(
                    (f"tip_push_{axis_key}_{delta_mm_val:+g}mm", {s: dT_out for s in active_arms}, {}, {})
                )
                if roundtrip:
                    dT_back = sm.make_validated_se3(np.eye(3), -disp_m)
                    planned_segments.append(
                        (f"tip_return_{axis_key}_{-delta_mm_val:+g}mm", {s: dT_back for s in active_arms}, {}, {})
                    )
            elif check == "tip_pivot_arc":
                ax_vec = np.asarray(AXIS_MAP[axis_key], dtype=np.float64)
                dT_rot = sm.delta_se3_from_axis_angle(ax_vec, angle_deg_val, (0.0, 0.0, 0.0))
                rv_out = math.radians(angle_deg_val) * ax_vec
                planned_segments.append(
                    (
                        f"tip_pivot_{axis_key}_{angle_deg_val:+g}deg",
                        {s: dT_rot for s in active_arms},
                        {},
                        {s: rv_out for s in active_arms},
                    )
                )
                if roundtrip:
                    dT_back = sm.delta_se3_from_axis_angle(ax_vec, -angle_deg_val, (0.0, 0.0, 0.0))
                    rv_back = -rv_out
                    planned_segments.append(
                        (
                            f"tip_pivot_return_{axis_key}_{-angle_deg_val:+g}deg",
                            {s: dT_back for s in active_arms},
                            {},
                            {s: rv_back for s in active_arms},
                        )
                    )
            elif check == "interactive":
                raw_line = input_fn(
                    f"  输入指尖局部增量 [dx_mm dy_mm dz_mm droll_deg dpitch_deg dyaw_deg pika_open_mm] "
                    f"(作用臂={active_arms}, 直接回车默认 '25 0 0 0 0 15 45.0'): "
                ).strip()
                if not raw_line:
                    raw_line = "25 0 0 0 0 15 45.0"
                toks = raw_line.replace(",", " ").split()
                if len(toks) != 7:
                    raise ValueError(f"Expected 7 numbers, got {len(toks)}: {raw_line!r}")
                vals = [sm.as_finite_float(float(x), f"interactive[{i}]") for i, x in enumerate(toks)]
                if any(abs(vals[idx]) >= 180.0 for idx in (3, 4, 5)):
                    raise ValueError("Interactive RPY deltas must be strictly within (-180, 180) deg; use tip_pivot_arc for +-180 deg.")
                g_m = gm.pika.clamp_opening_mm(vals[6], clip=False) / 1000.0
                rot = sm.rpy_to_rotmat(math.radians(vals[3]), math.radians(vals[4]), math.radians(vals[5]))
                rv_out = sm.rotmat_to_rotvec(rot)
                dT_custom = sm.make_validated_se3(rot, [vals[0] / 1000.0, vals[1] / 1000.0, vals[2] / 1000.0])
                planned_segments.append(
                    (
                        "interactive_outbound",
                        {s: dT_custom for s in active_arms},
                        {s: g_m for s in active_arms},
                        {s: rv_out for s in active_arms},
                    )
                )
                if roundtrip:
                    dT_inv = sm.invert_validated_se3(dT_custom)
                    g_orig = {s: float(gm.autolife_c1_01_to_opening_m(init_obs.get_gripper_01(s))) for s in active_arms}
                    planned_segments.append(
                        ("interactive_return", {s: dT_inv for s in active_arms}, g_orig, {s: -rv_out for s in active_arms})
                    )

            T_we_by_side = {"left": T_we_l, "right": T_we_r}

            def plan_trajectory(
                obs: RobotObservation,
                deltas: dict[str, np.ndarray],
                grips: dict[str, float],
                rotvecs: dict[str, np.ndarray],
            ) -> SubdividedTrajectory:
                return subdivide_bimanual_e_star_delta(
                    sm.pose_to_se3(*obs.get_arm_pose("left")),
                    sm.pose_to_se3(*obs.get_arm_pose("right")),
                    gm.autolife_c1_01_to_opening_m(obs.left_gripper_01),
                    gm.autolife_c1_01_to_opening_m(obs.right_gripper_01),
                    T_wrist_from_e_star_left=T_we_l, T_wrist_from_e_star_right=T_we_r,
                    dT_e_star_left=deltas.get("left"), dT_e_star_right=deltas.get("right"),
                    rotvec_e_star_left=rotvecs.get("left"), rotvec_e_star_right=rotvecs.get("right"),
                    g_left_target=grips.get("left"), g_right_target=grips.get("right"),
                    max_wrist_substep_m=sub_m, max_rot_substep_deg=sub_deg, max_open_m=gm.max_policy_open_m,
                )

            def benchmark_trajectory(obs: RobotObservation, group: dict[str, Any]) -> SubdividedTrajectory:
                targets = group["paper_targets"]
                deltas = {}
                for side in active_arms:
                    current = sm.pose_to_se3(*obs.get_arm_pose(side)) @ T_we_by_side[side]
                    deltas[side] = compute_local_delta_se3(current, targets[side]["T_B_E_paper"])
                grips = {s: float(targets[s]["gripper_m"]) for s in active_arms}
                return plan_trajectory(obs, deltas, grips, {})

            execute_segment = partial(
                _execute_subdivided_segment, executor=executor, exec_mode_str=effective_exec_mode,
                cfg=cfg, gm=gm, active_arms=active_arms, hz=hz_val, settle_s=eff_settle_s,
                confirm_fn=confirm_fn, sleep_fn=eff_sleep_fn, output_fn=output_fn,
            )
            render_overlay = partial(
                render_head_ar_overlay, cfg=cfg, active_arms=active_arms,
                head_rectified_to_shell=head_rectified_to_shell, compare_cad_extrinsic=compare_cad_extrinsic,
            )

            first_preview_traj = None
            if check == "benchmark_20" and benchmark_plan:
                preview = next((g for g in benchmark_plan if g["group_id"] == 13), benchmark_plan[0])
                first_preview_traj = benchmark_trajectory(init_obs, preview)
            elif planned_segments:
                first_preview_traj = plan_trajectory(init_obs, *planned_segments[0][1:])

            before_head_bgr: np.ndarray | None = None
            if cam_rig is not None:
                native_before = cam_rig.capture_native_bgr(
                    max_frame_age_ms=age_limit_ms, max_skew_ms=skew_limit_ms
                )
                before_head_bgr = native_before.bgr_images["head"]
                before_overlay_bgr, head_diag = render_overlay(before_head_bgr, init_obs, planned_traj=first_preview_traj)
                grid_bgr, grid_diag = render_virtual_camera_2x3_grid(native_before.bgr_images, cfg, obs=init_obs)
                visual_diagnostics["before_head_ar"] = head_diag
                visual_diagnostics["virtual_cameras_2x3"] = grid_diag
                if out_dir is not None:
                    saved_images["head_ar_overlay"] = _save_bgr_image(out_dir / "head_ar_overlay.jpg", before_overlay_bgr)
                    saved_images["virtual_cameras_2x3"] = _save_bgr_image(
                        out_dir / "virtual_cameras_2x3.jpg", grid_bgr
                    )
                    output_fn(f"  [视觉叠画] 已保存头摄 AR 叠画图: {saved_images['head_ar_overlay']}")
                    output_fn(f"  [视觉叠画] 已保存 2x3 虚拟相机图: {saved_images['virtual_cameras_2x3']}")

            def save_comparison(label: str, measured: RobotObservation, overlay: np.ndarray) -> None:
                if out_dir is None or before_head_bgr is None:
                    return
                before, _ = render_overlay(
                    before_head_bgr, init_obs, planned_traj=first_preview_traj, after_obs=measured,
                    title_ascii=f"Before + Planned Arc vs Settled Cross ({label})",
                )
                saved_images["before_after_ar"] = _save_bgr_image(
                    out_dir / "before_after_ar.jpg", np.hstack([before, overlay])
                )

            cur_obs = init_obs
            if check == "benchmark_20":
                keyframe_ids = {5, 13, 18, 20}
                keyframe_panels: list[np.ndarray] = []
                for grp in benchmark_plan:
                    gid = int(grp["group_id"])
                    seg_label = str(grp["label"])
                    # 基准组按当前实测起点重算，不复用初始预览。
                    seg_traj = benchmark_trajectory(cur_obs, grp)
                    cur_obs, seg_rep = execute_segment(
                        label=seg_label, start_obs=cur_obs, traj=seg_traj, gripper_sides=active_arms,
                    )
                    segments_report.append(seg_rep)

                    grp_arms_out: dict[str, Any] = {}
                    for side in active_arms:
                        pt = grp["paper_targets"][side]
                        T_E_paper = pt["T_B_E_paper"]
                        T_w_paper = pt["T_B_wrist_paper"]
                        g_paper = float(pt["gripper_01"])
                        al_paper_mm = float(pt["autolife_open_mm"])
                        pika_paper_mm = float(pt["pika_open_mm"])
                        motor_paper_deg = float(pt["autolife_motor_deg"])
                        command = seg_rep["arms"][side]
                        command_mm = command["command_autolife_open_mm"]
                        command_deg = command["command_motor_deg"]

                        wp_m, wq_m = cur_obs.get_arm_pose(side)
                        g_meas = float(cur_obs.get_gripper_01(side))
                        T_w_meas = sm.pose_to_se3(wp_m, wq_m)
                        T_E_meas = T_w_meas @ T_we_by_side[side]
                        al_meas_mm = float(gm.autolife.gripper_01_to_opening_mm(g_meas))
                        pika_meas_mm = float(
                            gm.pika.clamp_opening_m(gm.autolife.gripper_01_to_opening_m(g_meas), clip=True) * 1000.0
                        )
                        motor_meas_deg = float(gm.autolife.gripper_01_to_motor_deg(g_meas))

                        err_E = sm.se3_error(T_E_meas, T_E_paper)
                        err_w = sm.se3_error(T_w_meas, T_w_paper)
                        grp_arms_out[side] = {
                            "paper_expected": {
                                "tip_pos_m": T_E_paper[:3, 3].tolist(),
                                "wrist_pos_m": T_w_paper[:3, 3].tolist(),
                                "gripper_01": g_paper,
                                "autolife_open_mm": al_paper_mm,
                                "autolife_motor_deg": motor_paper_deg,
                                "pika_open_mm": pika_paper_mm,
                                "step_tip_shift_mm": pt["step_tip_shift_mm"],
                                "step_tip_rot_deg": pt["step_tip_rot_deg"],
                                "step_wrist_shift_mm": pt["step_wrist_shift_mm"],
                            },
                            "command_target": {
                                "autolife_open_mm": command_mm,
                                "autolife_motor_deg": command_deg,
                            },
                            "real_measured": {
                                "tip_pos_m": T_E_meas[:3, 3].tolist(),
                                "wrist_pos_m": T_w_meas[:3, 3].tolist(),
                                "gripper_01": g_meas,
                                "autolife_open_mm": al_meas_mm,
                                "autolife_motor_deg": motor_meas_deg,
                                "equivalent_pika_open_mm": pika_meas_mm,
                            },
                            "errors": {
                                "autolife_open_err_mm": abs(al_meas_mm - command_mm),
                                "autolife_open_signed_err_mm": al_meas_mm - command_mm,
                                "paper_open_err_mm": abs(al_meas_mm - al_paper_mm),
                                "command_saturation_mm": command["command_saturation_mm"],
                                "equivalent_pika_open_err_mm": abs(pika_meas_mm - pika_paper_mm),
                                "motor_deg_err": abs(motor_meas_deg - command_deg),
                                "at_mechanical_open_stop": bool(al_paper_mm > 85.0),
                                "tip_pos_err_mm": float(err_E["pos_err_mm"]),
                                "tip_rot_err_deg": float(err_E["rot_err_deg"]),
                                "wrist_pos_err_mm": float(err_w["pos_err_mm"]),
                                "wrist_rot_err_deg": float(err_w["rot_err_deg"]),
                                "action_20d_roundtrip_pos_err_mm": pt["action_20d_roundtrip_pos_err_mm"],
                                "action_20d_roundtrip_rot_err_deg": pt["action_20d_roundtrip_rot_err_deg"],
                            },
                        }

                    benchmark_results.append(
                        {
                            "group_id": gid,
                            "label": seg_label,
                            "category": grp["category"],
                            "description": grp["description"],
                            "completed": seg_rep["completed"],
                            "pika_input": grp["pika_input"],
                            "arms": grp_arms_out,
                        }
                    )
                    if not seg_rep["completed"]:
                        break

                    if cam_rig is not None and gid in keyframe_ids:
                        native_kf = cam_rig.capture_native_bgr(
                            max_frame_age_ms=age_limit_ms, max_skew_ms=skew_limit_ms
                        )
                        kf_overlay, kf_diag = render_overlay(
                            native_kf.bgr_images["head"], cur_obs, title_ascii=f"G{gid:02d}: {seg_label}"
                        )
                        keyframe_panels.append(kf_overlay)
                        visual_diagnostics[f"keyframe_g{gid:02d}_ar"] = kf_diag
                        if gid == 13:
                            save_comparison(seg_label, cur_obs, kf_overlay)

                if out_dir is not None and len(keyframe_panels) == 4:
                    top_row = np.hstack([keyframe_panels[0], keyframe_panels[1]])
                    bot_row = np.hstack([keyframe_panels[2], keyframe_panels[3]])
                    saved_images["benchmark_20_keyframes_ar"] = _save_bgr_image(
                        out_dir / "benchmark_20_keyframes_ar.jpg", np.vstack([top_row, bot_row])
                    )
                    output_fn(f"  [20组关键帧拼图] 已保存 2x2 AR 实证图: {saved_images['benchmark_20_keyframes_ar']}")

            for seg_idx, (seg_label, dT_map, g_map, rv_map) in enumerate(planned_segments):
                if seg_idx == 0 and first_preview_traj is not None:
                    seg_traj = first_preview_traj
                else:
                    seg_traj = plan_trajectory(cur_obs, dT_map, g_map, rv_map)
                cur_obs, seg_rep = execute_segment(
                    label=seg_label, start_obs=cur_obs, traj=seg_traj, gripper_sides=tuple(g_map),
                )
                segments_report.append(seg_rep)
                if not seg_rep["completed"]:
                    break

                if seg_idx == 0 and cam_rig is not None:
                    native_peak = cam_rig.capture_native_bgr(
                        max_frame_age_ms=age_limit_ms, max_skew_ms=skew_limit_ms
                    )
                    peak_overlay, peak_diag = render_overlay(
                        native_peak.bgr_images["head"], cur_obs, title_ascii=f"AutoLife 310 Peak Settled ({seg_label})"
                    )
                    visual_diagnostics["peak_head_ar"] = peak_diag
                    save_comparison(seg_label, cur_obs, peak_overlay)
                    if out_dir is not None:
                        output_fn(f"  [前后对比图] 已保存动作前后 AR 对账图: {saved_images['before_after_ar']}")

            overall_pass = all(seg["completed"] for seg in segments_report) and (not executor.is_estopped)
            estop_active = bool(executor.is_estopped)
            estop_reason = executor.estop_reason
    finally:
        if cam_rig is not None:
            cam_rig.close()

    benchmark_20_payload: dict[str, Any] | None = None
    if check == "benchmark_20":
        bench_summary = _summarize_benchmark_20(benchmark_results, active_arms)
        benchmark_20_payload = {
            "num_planned_groups": len(benchmark_plan),
            "num_completed_groups": sum(1 for g in benchmark_results if g["completed"]),
            "summary_by_arm": bench_summary,
            "groups": benchmark_results,
        }
        for side, s_stat in bench_summary.items():
            g_act = s_stat["gripper_autolife_open_err_mm_active_range_le_85mm"]
            g_all = s_stat["gripper_autolife_open_err_mm_all_20"]
            p_mot = s_stat["fingertip_pos_err_mm_motion_14_groups"]
            r_mot = s_stat["fingertip_rot_err_deg_motion_14_groups"]
            output_fn("-" * 80)
            output_fn(
                f"  [20组汇总 | {side:5s}] 夹爪误差(有效行程19组): Mean={g_act['mean']:.2f}mm, "
                f"P50={g_act['median_p50']:.2f}mm, P95={g_act['p95']:.2f}mm, Max={g_act['max']:.2f}mm "
                f"(含G01全开目标20组跟踪误差 Mean={g_all['mean']:.2f}mm)"
            )
            output_fn(
                f"  [20组汇总 | {side:5s}] 指尖E*位置误差(14组运动段): Mean={p_mot['mean']:.2f}mm, "
                f"P50={p_mot['median_p50']:.2f}mm, P95={p_mot['p95']:.2f}mm, Max={p_mot['max']:.2f}mm | "
                f"姿态误差: Mean={r_mot['mean']:.2f}°, Max={r_mot['max']:.2f}°"
            )

    report = _sanitize_json(
        {
            "overall_pass": overall_pass,
            "check": check,
            "exec_mode": effective_exec_mode,
            "camera_mode": camera_mode,
            "active_arms": list(active_arms),
            "node_id": resolved_node,
            "estop_active": estop_active,
            "estop_reason": estop_reason,
            "initial_paper_state": init_state_info,
            "segments": segments_report,
            "benchmark_20": benchmark_20_payload,
            "visual_diagnostics": visual_diagnostics,
            "saved_images": saved_images,
        }
    )
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        report_path = out_dir / "probe_report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        output_fn(f"  [对账报告] 已保存 JSON 报告: {report_path}")
    output_fn("=" * 80)
    output_fn(f"  结果: {'PASS' if overall_pass else 'ABORTED/FAILED'} (段数={len(segments_report)}, estop={estop_active})")
    output_fn("=" * 80)
    return report


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AutoLife 310 纸面计算 <-> 真机视觉与物理运动三关对账探针 CLI")
    p.add_argument("--check", choices=CHECK_CHOICES, default="eye_ar", help="对账关卡（默认 eye_ar 零运动视觉叠画）")
    p.add_argument("--exec-mode", choices=EXEC_MODE_CHOICES, default="dry_run", help="执行模式（mock/dry_run/step_confirm/closed_loop_safe）")
    p.add_argument("--camera", choices=CAMERA_MODE_CHOICES, default="none", help="相机模式（none/mock/live）")
    p.add_argument("--arm", choices=ARM_CHOICES, default="right", help="作用机械臂（right/left/both，未选侧自动锁定安全锚点）")
    p.add_argument("--config", type=Path, default=DEFAULT_ROBOT_POSTURE_CONFIG_PATH, help="config/robot_posture.yaml 路径")
    p.add_argument("--virtual-camera-config", type=Path, default=None, help="可选覆盖 config/virtual_camera.yaml 路径")
    p.add_argument("--gripper-config", type=Path, default=None, help="可选覆盖 config/gripper_mapping.yaml 路径")
    p.add_argument("--node-id", type=str, default=None, help="覆盖 AutoLife 310 ROS 2 node_id（默认 0_310）")
    p.add_argument("--axis", type=str, default=None, help="局部 E* 坐标轴（默认 tip_forward 用 +x，tip_pivot_arc 用 +z）")
    p.add_argument("--delta-mm", type=float, default=30.0, help="tip_forward 沿局部轴推进毫米数（默认 30.0）")
    p.add_argument("--angle-deg", type=float, default=20.0, help="tip_pivot_arc 绕指尖局部轴原地旋转角度（默认 20.0）")
    p.add_argument("--pika-mm-seq", type=str, default="96.7,48.35,0.0,48.35", help="gripper_ruler 输入的 Pika 夹爪开口序列(mm)")
    p.add_argument("--no-roundtrip", action="store_true", help="动作完成后不自动退回起始位姿")
    p.add_argument("--table-calibration", type=Path, help="提供 AutoLife 实测桌面标定后，额外输出桌面系 20D")
    p.add_argument("--table-height-m", type=float, default=None, help="桌面保护高度（m，建议上机实动填 0.76）")
    p.add_argument("--hz", type=float, default=10.0, help="闭环发送频率 Hz（默认 10.0）")
    p.add_argument("--settle-s", type=float, default=0.6, help="真机每段结束后等待伺服停稳秒数（默认 0.6s）")
    p.add_argument("--substep-mm", type=float, default=None, help="细分子步手腕位移上限 mm")
    p.add_argument("--substep-deg", type=float, default=None, help="细分子步手腕旋转上限 deg")
    p.add_argument("--max-frame-age-ms", type=float, default=500.0, help="相机最大允许帧龄 ms（默认 500.0，拦截冻结 SHM 旧帧）")
    p.add_argument("--max-camera-skew-ms", type=float, default=150.0, help="三路相机最大时间偏斜 ms（默认 150.0）")
    p.add_argument("--compare-cad-extrinsic", action="store_true", help="在头摄画面同屏画出 CAD 外参灰点以对比 live_ba 修正量")
    p.add_argument("--head-rectified-to-shell", action="store_true", help="头摄采用外壳对齐名义仰角旋转外参")
    p.add_argument("--void-cog-root", type=str, default=None, help="可选 void-cog 仓库路径（SHM 相机回退用）")
    p.add_argument("--out-dir", type=Path, default=None, help="输出叠画图 (.jpg) 与对账报告 (probe_report.json) 的目录")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    default_axis = "+z" if args.check == "tip_pivot_arc" else "+x"
    resolved_axis = default_axis if args.axis is None else args.axis
    rep = run_live_probe(
        check=args.check,
        exec_mode=args.exec_mode,
        camera_mode=args.camera,
        arm=args.arm,
        config_path=args.config,
        virtual_camera_config_path=args.virtual_camera_config,
        gripper_config_path=args.gripper_config,
        node_id=args.node_id,
        axis=resolved_axis,
        delta_mm=args.delta_mm,
        angle_deg=args.angle_deg,
        pika_mm_seq=args.pika_mm_seq,
        roundtrip=not bool(args.no_roundtrip),
        table_height_m=args.table_height_m,
        table_calibration=args.table_calibration,
        hz=args.hz,
        settle_s=args.settle_s,
        substep_mm=args.substep_mm,
        substep_deg=args.substep_deg,
        max_frame_age_ms=args.max_frame_age_ms,
        max_camera_skew_ms=args.max_camera_skew_ms,
        compare_cad_extrinsic=bool(args.compare_cad_extrinsic),
        head_rectified_to_shell=bool(args.head_rectified_to_shell),
        void_cog_root=args.void_cog_root,
        out_dir=args.out_dir,
    )
    return 0 if rep["overall_pass"] else 1


__all__ = ["CHECK_CHOICES", "EXEC_MODE_CHOICES", "main", "run_live_probe"]

if __name__ == "__main__":
    raise SystemExit(main())
