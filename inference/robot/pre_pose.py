"""预置姿态与 dry_run 位姿推演：反解 20D 就绪目标，并经 ``robot_safety`` C1 平滑移入训练 t=0 分布。

严格保留 GPT P0-01 契约：反解 rot6d 时传 ``norm_eps=1e-8, collinear_eps=1e-6``。
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

import numpy as np

from inference.robot.client_config import ClientConfig
from inference.robot.state_encoder import resolve_head_camera_pose_from_obs
from relative_pose.gripper_norm import parse_gripper_01
from rigid_body.autolife_extrinsics import get_autolife_T_robot_from_e_star
from se3_math.quaternion import quat_geodesic_angle_deg, quat_xyzw_to_rotmat, rotmat_to_quat_xyzw
from se3_math.rot6d import rot6d_col_major_to_rotmat
from se3_math.se3_transform import invert_se3, make_se3
from se3_math.validators import as_finite_vec

__all__ = [
    "DEFAULT_UMI_EGO_READY_STATE_20D",
    "VALID_PRE_POSES",
    "apply_step_targets",
    "canonical_c_state_to_autolife_wrist_targets",
    "run_pre_pose",
]

_LOGGER = logging.getLogger("inference.client")

VALID_PRE_POSES: tuple[str, ...] = ("none", "umi_ego_ready")

# 经 48 集合并数据集核验的真实回合起点 canonical_c_e_star_20d 就绪姿态（全开双爪 1.0，0 OOD 维）
DEFAULT_UMI_EGO_READY_STATE_20D: np.ndarray = np.array(
    [
        -0.224100, 0.026600, 0.505700,
        0.252828, -0.473525, 0.843713, -0.937950, -0.333876, 0.093683,
        1.000000,
        0.203850, 0.077891, 0.520000,
        -0.138526, -0.492992, 0.858935, -0.963107, -0.135000, -0.232811,
        1.000000,
    ],
    dtype=np.float32,
)
DEFAULT_UMI_EGO_READY_STATE_20D.setflags(write=False)

_HEAD_MAX_DRIFT_M = 0.040
_HEAD_MAX_DRIFT_DEG = 5.0

Poses = dict[str, tuple[np.ndarray, np.ndarray]]


def apply_step_targets(obs: Any, step_result: Any) -> None:
    """dry_run 影子模式位姿推演：把一步已接受目标原地写回内存观测 ``obs``（零运动）。"""
    if getattr(step_result, "left", None) is not None:
        obs.left_pos = step_result.left.target_pos.copy()
        obs.left_quat_xyzw = step_result.left.target_quat_xyzw.copy()
        obs.left_gripper_01 = float(step_result.left.target_gripper_01)
    if getattr(step_result, "right", None) is not None:
        obs.right_pos = step_result.right.target_pos.copy()
        obs.right_quat_xyzw = step_result.right.target_quat_xyzw.copy()
        obs.right_gripper_01 = float(step_result.right.target_gripper_01)


def canonical_c_state_to_autolife_wrist_targets(
    obs: Any,
    target_state_20d: Any | None = None,
    *,
    reference: str = "pad_bbox_center",
    T_B_C_robot: Any | None = None,
    neck_deg_fallback: Any | None = None,
    leg_waist_deg_fallback: Any | None = None,
    require_full_head_pose: bool = False,
) -> tuple[Poses, dict[str, float]]:
    """把 20D ``canonical_c_e_star_20d`` 状态映射为 AutoLife base 系手腕位姿与夹爪目标。"""
    st = (
        DEFAULT_UMI_EGO_READY_STATE_20D.astype(np.float64, copy=False)
        if target_state_20d is None
        else as_finite_vec(target_state_20d, 20, "target_state_20d")
    )
    left_g, _ = parse_gripper_01(st[9], "left_gripper", clip=False)
    right_g, _ = parse_gripper_01(st[19], "right_gripper", clip=False)

    T_BC = resolve_head_camera_pose_from_obs(
        obs,
        T_B_C_robot=T_B_C_robot,
        neck_deg_fallback=neck_deg_fallback,
        leg_waist_deg_fallback=leg_waist_deg_fallback,
        require_full_head_pose=require_full_head_pose,
    )
    target_poses: Poses = {}
    target_grippers: dict[str, float] = {}
    for side, i0, g_val in (("left", 0, left_g), ("right", 10, right_g)):
        T_CE = make_se3(
            rot6d_col_major_to_rotmat(st[i0 + 3 : i0 + 9], norm_eps=1e-8, collinear_eps=1e-6),
            st[i0 : i0 + 3],
        )
        T_er = invert_se3(get_autolife_T_robot_from_e_star(side, reference=reference))
        T_Bw = T_BC @ T_CE @ T_er
        target_poses[side] = (T_Bw[:3, 3].copy(), rotmat_to_quat_xyzw(T_Bw[:3, :3]))
        target_grippers[side] = g_val
    return target_poses, target_grippers


def _tracking_errors(obs: Any, tgt_poses: Poses, tgt_grippers: dict[str, float]) -> tuple[float, float, float]:
    max_pos_err = max(float(np.linalg.norm(obs.get_arm_pose(s)[0] - tgt_poses[s][0])) for s in tgt_poses)
    max_rot_err = max(quat_geodesic_angle_deg(obs.get_arm_pose(s)[1], tgt_poses[s][1]) for s in tgt_poses)
    max_grip_err = max(abs(float(obs.get_gripper_01(s)) - tgt_grippers[s]) for s in tgt_grippers)
    return max_pos_err, max_rot_err, max_grip_err


def _validate_targets_against_safety(executor: Any, tgt_poses: Poses, reference: str) -> None:
    """首条实机指令下发前按 SafetyConfig 预检最终手腕/指尖位姿（工作空间、桌面、双臂间距）。"""
    exec_cfg = getattr(executor, "config", None)
    if exec_cfg is None:
        return
    ws_min = np.asarray(exec_cfg.ws_min_m, dtype=np.float64)
    ws_max = np.asarray(exec_cfg.ws_max_m, dtype=np.float64)
    table_h = getattr(exec_cfg, "table_height_m", None)
    min_sep = float(getattr(exec_cfg, "min_bimanual_tip_sep_m", 0.025))
    pre_tips: dict[str, np.ndarray] = {}
    for s in tgt_poses:
        tp, tq = tgt_poses[s]
        if np.any(tp < ws_min - 1e-9) or np.any(tp > ws_max + 1e-9):
            raise ValueError(
                f"pre_pose target wrist for {s!r} arm ({tp.round(4).tolist()}) outside workspace [{ws_min.tolist()}, {ws_max.tolist()}]"
            )
        T_re = get_autolife_T_robot_from_e_star(s, reference=reference)
        tip_p = tp + (quat_xyzw_to_rotmat(tq) @ T_re[:3, 3])
        pre_tips[s] = tip_p
        if table_h is not None and float(tip_p[2]) < float(table_h) - 1e-9:
            raise ValueError(
                f"pre_pose target fingertip for {s!r} arm Z={tip_p[2]:.4f}m violates table_height_m={float(table_h):.4f}m"
            )
    if "left" in pre_tips and "right" in pre_tips and min_sep > 0.0:
        if float(np.linalg.norm(pre_tips["left"] - pre_tips["right"])) < min_sep:
            raise ValueError("pre_pose target fingertips violate bimanual collision separation")


def _check_head_frame_static(T_BC_init: np.ndarray, T_BC_now: np.ndarray) -> None:
    head_dp = float(np.linalg.norm(T_BC_now[:3, 3] - T_BC_init[:3, 3]))
    tr_rel = float(np.trace(T_BC_init[:3, :3].T @ T_BC_now[:3, :3]))
    head_dr = float(np.degrees(np.arccos(max(-1.0, min(1.0, 0.5 * (tr_rel - 1.0))))))
    if head_dp > _HEAD_MAX_DRIFT_M or head_dr > _HEAD_MAX_DRIFT_DEG:
        raise RuntimeError(
            f"Head/waist camera frame moved during pre_pose (dp={head_dp*1000:.1f}mm, dr={head_dr:.2f}deg); aborting pre_pose."
        )


def run_pre_pose(
    config: ClientConfig,
    executor: Any,
    safety_api: Any,
    *,
    should_stop: Callable[[], bool],
    signal_reason: Callable[[], str | None],
) -> tuple[dict[str, Any], Any | None]:
    """经 ``robot_safety`` C1 限幅步进，把活动臂与夹爪平滑移动到分布内起始姿态。"""
    if config.pre_pose == "none":
        return {"enabled": False}, None
    if config.pre_pose not in VALID_PRE_POSES:
        raise ValueError(f"Unsupported pre_pose={config.pre_pose!r}; expected one of {VALID_PRE_POSES}")
    if not getattr(safety_api, "is_real_safety", getattr(safety_api, "is_real_stage5", False)):
        raise RuntimeError("pre_pose requires real robot_safety SafeMotionExecutor (not fallback stub)")

    if config.pre_pose_state_20d is not None:
        target_vec = as_finite_vec(config.pre_pose_state_20d, 20, "target_state_20d")
        parse_gripper_01(target_vec[9], "left_gripper", clip=False)
        parse_gripper_01(target_vec[19], "right_gripper", clip=False)
    else:
        target_vec = DEFAULT_UMI_EGO_READY_STATE_20D
    cur_obs = executor.read_observation(timeout_s=config.obs_timeout_s)
    require_full_head = config.require_full_head_pose
    T_BC_init = resolve_head_camera_pose_from_obs(
        cur_obs,
        neck_deg_fallback=config.neck_deg_fallback,
        leg_waist_deg_fallback=config.leg_waist_deg_fallback,
        require_full_head_pose=require_full_head,
    )
    all_poses, all_grippers = canonical_c_state_to_autolife_wrist_targets(
        cur_obs, target_state_20d=target_vec, reference=config.gripper_reference, T_B_C_robot=T_BC_init
    )
    active = tuple(config.active_arms)
    tgt_poses = {s: all_poses[s] for s in active if s in all_poses}
    tgt_grippers = {s: all_grippers[s] for s in active if s in all_grippers}
    if not tgt_poses:
        raise ValueError(f"No valid active_arms in {active} for pre_pose")

    _validate_targets_against_safety(executor, tgt_poses, config.gripper_reference)
    _LOGGER.info(
        "Starting pre-pose %r for arms=%s (mode=%s, max_steps=%d, hz=%.1f)",
        config.pre_pose, active, config.mode, config.pre_pose_max_steps, config.hz,
    )
    period_s = 1.0 / max(config.hz, 0.5)
    steps_taken, converged = 0, False
    max_pos_err = max_rot_err = max_grip_err = float("inf")

    def _within_tolerance() -> bool:
        return (
            max_pos_err <= config.pre_pose_pos_tol_m
            and max_rot_err <= config.pre_pose_rot_tol_deg
            and max_grip_err <= config.pre_pose_gripper_tol_01
        )

    for step_idx in range(max(1, int(config.pre_pose_max_steps))):
        if should_stop():
            raise RuntimeError(signal_reason() or executor.estop_reason or "pre_pose_interrupted")
        if config.mode != "dry_run" and step_idx > 0:
            cur_obs = executor.read_observation(timeout_s=config.obs_timeout_s)
            T_BC_now = resolve_head_camera_pose_from_obs(
                cur_obs,
                neck_deg_fallback=config.neck_deg_fallback,
                leg_waist_deg_fallback=config.leg_waist_deg_fallback,
                require_full_head_pose=require_full_head,
            )
            _check_head_frame_static(T_BC_init, T_BC_now)

        max_pos_err, max_rot_err, max_grip_err = _tracking_errors(cur_obs, tgt_poses, tgt_grippers)
        if _within_tolerance():
            converged = True
            break

        t_step0 = time.perf_counter()
        res = executor.validate_and_step(
            cur_obs,
            target_poses=tgt_poses,
            target_grippers_01=tgt_grippers,
            step_index=step_idx,
            obs_timeout_s=config.obs_timeout_s,
        )
        if not res.accepted:
            raise RuntimeError(f"Safety executor rejected pre_pose step {step_idx}: {getattr(res, 'rejection_reason', 'rejected')}")
        steps_taken += 1

        if config.mode == "dry_run":
            apply_step_targets(cur_obs, res)
            cur_obs.ts_ns, cur_obs.recv_monotonic_ns = time.time_ns(), time.monotonic_ns()
        elif config.mode == "closed_loop_safe":
            rem_s = period_s - (time.perf_counter() - t_step0)
            if rem_s > 0.0:
                time.sleep(rem_s)
        elif config.mode == "step_confirm" and period_s > 0.0:
            time.sleep(period_s)

    if not converged:
        if config.mode != "dry_run":
            cur_obs = executor.read_observation(timeout_s=config.obs_timeout_s)
        max_pos_err, max_rot_err, max_grip_err = _tracking_errors(cur_obs, tgt_poses, tgt_grippers)
        converged = _within_tolerance()
        if not converged:
            raise RuntimeError(
                f"pre_pose did not converge within {config.pre_pose_max_steps} steps "
                f"(pos_err={max_pos_err*1000:.1f}mm, rot_err={max_rot_err:.2f}deg, grip_err={max_grip_err:.3f})"
            )

    dry_run_obs = cur_obs.copy() if config.mode == "dry_run" else None
    _LOGGER.info(
        "Pre-pose %r converged in %d step(s) (pos_err=%.2fmm, rot_err=%.2fdeg, grip_err=%.3f)",
        config.pre_pose, steps_taken, max_pos_err * 1000.0, max_rot_err, max_grip_err,
    )
    return (
        {
            "enabled": True,
            "preset": config.pre_pose,
            "steps_taken": steps_taken,
            "converged": converged,
            "pos_err_mm": round(max_pos_err * 1000.0, 3),
            "rot_err_deg": round(max_rot_err, 3),
            "grip_err_01": round(max_grip_err, 4),
        },
        dry_run_obs,
    )
