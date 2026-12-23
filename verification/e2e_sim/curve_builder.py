"""四组对照曲线（未处理/处理后 UMI+Ego vs AutoLife）量化构造与四元数流连续性统计。"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from relative_pose.local_action_delta import compute_local_delta_se3, unpack_bimanual_action_20d
from relative_pose.camera_relative_state import unpack_state_20d
from relative_pose.canonical_frame import autolife_wrist_to_canonical
from robot_safety import ArmSide, VALID_ARM_SIDES
from se3_math.axis_angle import rotmat_to_rotvec
from se3_math.euler_rpy import rotmat_to_rpy_deg
from se3_math.se3_transform import invert_se3

__all__ = [
    "build_four_curve_series",
    "local_step_deltas",
    "pearson_corr",
    "verify_quat_stream_continuity",
]


def local_step_deltas(T_seq: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """计算相邻 SE(3) 序列的局部坐标系增量 ``(dp_mm: (N,3), drpy_deg: (N,3))``，首帧为 0。"""
    n = len(T_seq)
    dp_mm = np.zeros((n, 3), dtype=np.float64)
    drpy_deg = np.zeros((n, 3), dtype=np.float64)
    for k in range(1, n):
        dT = compute_local_delta_se3(T_seq[k - 1], T_seq[k])
        dp_mm[k] = dT[:3, 3] * 1000.0
        drpy_deg[k] = np.degrees(rotmat_to_rotvec(dT[:3, :3]))
    return dp_mm, drpy_deg


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个一维序列的皮尔逊相关系数（退化常值序列返回 0.0）。"""
    if len(a) < 2 or len(b) < 2:
        return 0.0
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def verify_quat_stream_continuity(
    eef_cmds: Sequence[Mapping[str, Any]],
    *,
    expected_commands: int | None = None,
) -> dict[str, Any]:
    """验证 ROS 2 EEF 下发四元数序列非空、命令数完整且零符号翻转。"""
    n_cmds = len(eef_cmds)
    count_ok = n_cmds > 0 and (expected_commands is None or n_cmds == expected_commands)
    out: dict[str, Any] = {"command_count": n_cmds}
    all_ok = count_ok
    for side in VALID_ARM_SIDES:
        key = f"quat_{side}_in_robot"
        dots: list[float] = []
        flips = 0
        prev_q: np.ndarray | None = None
        for cmd in eef_cmds:
            q = np.asarray(cmd[key], dtype=np.float64)
            if prev_q is not None:
                d = float(np.dot(prev_q, q))
                dots.append(d)
                if d < 0.0:
                    flips += 1
            prev_q = q
        min_dot = min(dots) if dots else (1.0 if count_ok else 0.0)
        ok = count_ok and flips == 0 and min_dot >= 0.0
        all_ok = all_ok and ok
        out[side] = {
            "status": "PASS" if ok else "FAIL",
            "transitions": len(dots),
            "sign_flips": flips,
            "min_adjacent_dot": round(min_dot, 8),
        }
    out["status"] = "PASS" if all_ok else "FAIL"
    return out


def build_four_curve_series(
    *,
    raw_aligned: Mapping[str, Any],
    actions: np.ndarray,
    states: np.ndarray,
    frame_states: Sequence[Mapping[str, Any]],
    T_B_E_ref: Mapping[ArmSide, Sequence[np.ndarray]],
    T_B_C_robot: np.ndarray,
    reference: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """构造四组曲线（未处理 UMI+Ego / 未处理 AutoLife / 处理后 UMI+Ego / 处理后 AutoLife）并量化收益。"""
    n_avail = min(len(frame_states), len(states), int(raw_aligned["n_frames"]))
    T_CB = invert_se3(T_B_C_robot)

    curves: dict[str, Any] = {"n_frames": n_avail}
    metrics: dict[str, Any] = {"n_frames": n_avail}

    for side in VALID_ARM_SIDES:
        raw_pika_Ts = raw_aligned[f"T_W_pika_{side}"][:n_avail]
        raw_auto_Ts = [np.asarray(frame_states[i][side]["T_wrist"], dtype=np.float64) for i in range(n_avail)]
        proc_auto_E_Ts = [autolife_wrist_to_canonical(Tw, side, reference=reference) for Tw in raw_auto_Ts]
        proc_pika_E_Ts = list(T_B_E_ref[side][:n_avail])

        raw_pika_xyz = np.array([T[:3, 3] for T in raw_pika_Ts], dtype=np.float64).reshape(n_avail, 3)
        raw_auto_xyz = np.array([T[:3, 3] for T in raw_auto_Ts], dtype=np.float64).reshape(n_avail, 3)
        raw_pika_dp_mm, raw_pika_dr_deg = local_step_deltas(raw_pika_Ts)
        raw_auto_dp_mm, raw_auto_dr_deg = local_step_deltas(raw_auto_Ts)

        proc_pika_dp_mm = np.zeros((n_avail, 3), dtype=np.float64)
        proc_pika_dr_deg = np.zeros((n_avail, 3), dtype=np.float64)
        for k in range(1, n_avail):
            ua = unpack_bimanual_action_20d(actions[k - 1])[side][0]
            proc_pika_dp_mm[k] = ua[:3, 3] * 1000.0
            proc_pika_dr_deg[k] = np.degrees(rotmat_to_rotvec(ua[:3, :3]))
        proc_auto_dp_mm, proc_auto_dr_deg = local_step_deltas(proc_auto_E_Ts)

        proc_pika_c_xyz = np.array([(T_CB @ T)[:3, 3] for T in proc_pika_E_Ts], dtype=np.float64).reshape(n_avail, 3)
        proc_auto_c_xyz = np.array([(T_CB @ T)[:3, 3] for T in proc_auto_E_Ts], dtype=np.float64).reshape(n_avail, 3)
        proc_pika_c_rpy_deg = np.array(
            [rotmat_to_rpy_deg((T_CB @ T)[:3, :3]) for T in proc_pika_E_Ts], dtype=np.float64
        ).reshape(n_avail, 3)
        proc_auto_c_rpy_deg = np.array(
            [rotmat_to_rpy_deg((T_CB @ T)[:3, :3]) for T in proc_auto_E_Ts], dtype=np.float64
        ).reshape(n_avail, 3)

        raw_pika_grip_mm = np.asarray(raw_aligned[f"raw_gripper_mm_{side}"][:n_avail], dtype=np.float64)
        raw_auto_grip_deg = np.array([float(frame_states[i][side]["motor_deg"]) for i in range(n_avail)], dtype=np.float64)
        g_col = 9 if side == "left" else 19
        proc_pika_grip_01 = np.asarray(states[:n_avail, g_col], dtype=np.float64)
        proc_auto_grip_01 = np.array([float(frame_states[i][side]["gripper_01"]) for i in range(n_avail)], dtype=np.float64)

        curves[side] = {
            "raw_pika_world_xyz_m": raw_pika_xyz,
            "raw_autolife_base_xyz_m": raw_auto_xyz,
            "raw_pika_local_dp_mm": raw_pika_dp_mm,
            "raw_autolife_wrist_dp_mm": raw_auto_dp_mm,
            "raw_pika_local_dr_deg": raw_pika_dr_deg,
            "raw_autolife_wrist_dr_deg": raw_auto_dr_deg,
            "proc_pika_estar_dp_mm": proc_pika_dp_mm,
            "proc_autolife_estar_dp_mm": proc_auto_dp_mm,
            "proc_pika_estar_dr_deg": proc_pika_dr_deg,
            "proc_autolife_estar_dr_deg": proc_auto_dr_deg,
            "proc_pika_cam_xyz_m": proc_pika_c_xyz,
            "proc_autolife_cam_xyz_m": proc_auto_c_xyz,
            "proc_pika_cam_rpy_deg": proc_pika_c_rpy_deg,
            "proc_autolife_cam_rpy_deg": proc_auto_c_rpy_deg,
            "raw_pika_gripper_mm": raw_pika_grip_mm,
            "raw_autolife_motor_deg": raw_auto_grip_deg,
            "proc_pika_gripper_01": proc_pika_grip_01,
            "proc_autolife_gripper_01": proc_auto_grip_01,
        }

        raw_pos_gap_m = float(np.max(np.linalg.norm(raw_pika_xyz - raw_auto_xyz, axis=1))) if n_avail > 0 else 0.0
        raw_dp_diff_mm = float(np.max(np.linalg.norm(raw_pika_dp_mm - raw_auto_dp_mm, axis=1))) if n_avail > 1 else 0.0
        raw_dy_diff_mm = float(np.max(np.abs(raw_pika_dp_mm[:, 1] - raw_auto_dp_mm[:, 1]))) if n_avail > 1 else 0.0
        raw_dr_diff_deg = float(np.max(np.linalg.norm(raw_pika_dr_deg - raw_auto_dr_deg, axis=1))) if n_avail > 1 else 0.0
        proc_dp_diff_mm = float(np.max(np.linalg.norm(proc_pika_dp_mm - proc_auto_dp_mm, axis=1))) if n_avail > 1 else 0.0
        proc_dy_diff_mm = float(np.max(np.abs(proc_pika_dp_mm[:, 1] - proc_auto_dp_mm[:, 1]))) if n_avail > 1 else 0.0
        proc_dr_diff_deg = float(np.max(np.linalg.norm(proc_pika_dr_deg - proc_auto_dr_deg, axis=1))) if n_avail > 1 else 0.0
        proc_cam_diff_mm = (
            float(np.max(np.linalg.norm(proc_pika_c_xyz - proc_auto_c_xyz, axis=1)) * 1000.0) if n_avail > 0 else 0.0
        )
        proc_grip_diff = float(np.max(np.abs(proc_pika_grip_01 - proc_auto_grip_01))) if n_avail > 0 else 0.0

        metrics[side] = {
            "raw_world_vs_base_max_pos_gap_m": round(raw_pos_gap_m, 4),
            "raw_local_step_max_pos_diff_mm": round(raw_dp_diff_mm, 4),
            "raw_local_step_dy_max_diff_mm": round(raw_dy_diff_mm, 4),
            "raw_local_step_max_rot_diff_deg": round(raw_dr_diff_deg, 4),
            "raw_gripper_pearson_corr": round(pearson_corr(raw_pika_grip_mm, raw_auto_grip_deg), 6),
            "proc_estar_step_max_pos_diff_mm": round(proc_dp_diff_mm, 6),
            "proc_estar_step_dy_max_diff_mm": round(proc_dy_diff_mm, 6),
            "proc_estar_step_max_rot_diff_deg": round(proc_dr_diff_deg, 6),
            "proc_cam_c_max_pos_diff_mm": round(proc_cam_diff_mm, 6),
            "proc_gripper_01_max_abs_diff": round(proc_grip_diff, 6),
            "proc_gripper_pearson_corr": round(pearson_corr(proc_pika_grip_01, proc_auto_grip_01), 6),
        }

    inter_pika_xyz = np.zeros((n_avail, 3), dtype=np.float64)
    inter_auto_xyz = np.zeros((n_avail, 3), dtype=np.float64)
    for i in range(n_avail):
        us = unpack_state_20d(states[i])
        H_pika = invert_se3(us["left"][0]) @ us["right"][0]
        T_el_a = autolife_wrist_to_canonical(frame_states[i]["left"]["T_wrist"], "left", reference=reference)
        T_er_a = autolife_wrist_to_canonical(frame_states[i]["right"]["T_wrist"], "right", reference=reference)
        H_auto = invert_se3(T_el_a) @ T_er_a
        inter_pika_xyz[i] = H_pika[:3, 3]
        inter_auto_xyz[i] = H_auto[:3, 3]
    curves["inter_hand_pika_xyz_m"] = inter_pika_xyz
    curves["inter_hand_autolife_xyz_m"] = inter_auto_xyz
    inter_max_diff_mm = (
        float(np.max(np.linalg.norm(inter_pika_xyz - inter_auto_xyz, axis=1)) * 1000.0) if n_avail > 0 else 0.0
    )
    metrics["inter_hand_H_t_max_pos_diff_mm"] = round(inter_max_diff_mm, 6)

    def _rng(arr: np.ndarray) -> list[float]:
        return [round(float(arr.min()), 4), round(float(arr.max()), 4)] if len(arr) > 0 else [0.0, 0.0]

    metrics["groups"] = {
        "1_raw_umi_ego": {
            "frame": "pika_steamvr_world_W_and_tracker",
            "gripper_unit": "mm_open_high",
            "right_gripper_range": _rng(curves["right"]["raw_pika_gripper_mm"]),
        },
        "2_raw_autolife": {
            "frame": "autolife_base_B_and_wrist_flange",
            "gripper_unit": "motor_deg_open_low",
            "right_gripper_range": _rng(curves["right"]["raw_autolife_motor_deg"]),
        },
        "3_processed_umi_ego": {
            "frame": "canonical_E_star_and_camera_C",
            "gripper_unit": "normalized_01_open_high",
            "right_gripper_range": _rng(curves["right"]["proc_pika_gripper_01"]),
        },
        "4_processed_autolife": {
            "frame": "canonical_E_star_and_camera_C_from_7dof_fk",
            "gripper_unit": "normalized_01_open_high",
            "right_gripper_range": _rng(curves["right"]["proc_autolife_gripper_01"]),
        },
    }
    return curves, metrics
