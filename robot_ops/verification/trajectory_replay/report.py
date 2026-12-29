"""保存桌面系录制轨迹、统一起手展开的目标及实际仿真反馈。"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from embodiment_specs import VALID_ARM_SIDES
from gripper_mapping import DEFAULT_AUTOLIFE_GRIPPER_MAPPER
from policy_contract import ARM_OFFSETS
from relative_pose import map_reference_pose_to_world
from se3_math import pose9d_col_major_to_se3, se3_error

from .episode import Episode
from .simulation import Simulation


def _errors(observed, expected) -> dict:
    values = [se3_error(a, b) for a, b in zip(observed, expected, strict=True)]
    return {name: {k: float(fn([v[k] for v in values])) for k in ("pos_err_mm", "rot_err_deg")}
            for name, fn in (("mean", np.mean), ("max", np.max))}


def summarize_run(ep: Episode, run: Simulation, table: np.ndarray | None) -> dict:
    gm = DEFAULT_AUTOLIFE_GRIPPER_MAPPER
    n = len(run.source_ticks)
    arms = {}
    for side, offset in zip(VALID_ARM_SIDES, ARM_OFFSETS, strict=True):
        grip = ep.actions[:n-1, offset + 9]
        targets = [gm.gripper_01_to_opening_m(gm.command_target_01(gm.opening_m_to_01(g, clip=True))) for g in grip]
        arm = {
            "executed_vs_goal": _errors(run.actual[side], run.planned[side][:n]),
            "max_ik_position_mm": max(f[side]["pos_err_mm"] for f in run.frames),
            "max_ik_rotation_deg": max(f[side]["rot_err_deg"] for f in run.frames),
            "max_joint_step_deg": max(f[side]["max_joint_step_deg"] for f in run.frames),
            "max_joint_speed_ratio": run.arm_speed_ratio[side],
            "max_gripper_speed_ratio": run.gripper_speed_ratio[side],
            "max_gripper_saturation_mm": float(np.max(np.abs(grip - targets), initial=0.) * 1000),
        }
        if table is not None:
            measured = [map_reference_pose_to_world(table, pose9d_col_major_to_se3(row[offset:offset+9]))
                        for row in ep.states[:n]]
            arm["initial_vs_recorded"] = se3_error(run.actual[side][0], measured[0])
            arm["executed_vs_recorded"] = _errors(run.actual[side], measured)
        arms[side] = arm
    return arms


def save_trajectories(out: Path, ep: Episode, run: Simulation, hz: float) -> None:
    np.savez_compressed(
        out / "trajectory.npz", recorded_states=ep.states, recorded_actions=ep.actions,
        goal_left=run.planned["left"], goal_right=run.planned["right"],
        feedback_left=run.actual["left"], feedback_right=run.actual["right"],
        source_ticks=np.asarray(run.source_ticks, dtype=np.int64),
        substep_joints_rad=np.array([[f[s]["q_rad"] for s in VALID_ARM_SIDES] for f in run.frames]),
        substep_gap_m=np.array([[f[s]["gap_cm"] / 100 for s in VALID_ARM_SIDES] for f in run.frames]),
    )
    with (out / "frames.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_index", "recorded_s", "simulation_s", "arm",
                         "table_x_m", "table_y_m", "table_z_m", "recorded_gripper_m",
                         "goal_x_m", "goal_y_m", "goal_z_m", "requested_gripper_m",
                         "feedback_x_m", "feedback_y_m", "feedback_z_m", "feedback_gripper_mm",
                         "motor_deg", *(f"q{i}_deg" for i in range(1, 8))])
        for i, recorded in enumerate(ep.states):
            tick = run.source_ticks[i] if i < len(run.source_ticks) else None
            for side, offset in zip(VALID_ARM_SIDES, ARM_OFFSETS, strict=True):
                requested = ep.actions[i-1, offset+9] if i else ""
                goal = run.planned[side][i, :3, 3] if i < len(run.planned[side]) else [""] * 3
                row = [i, i / ep.fps, tick / hz if tick is not None else "", side,
                       *recorded[offset:offset+3], recorded[offset+9], *goal, requested]
                if tick is not None:
                    state = run.frames[tick][side]
                    row.extend([*run.actual[side][i, :3, 3], 10 * state["gap_cm"], state["motor_deg"],
                                *np.degrees(state["q_rad"])])
                else:
                    row.extend([""] * 12)
                writer.writerow(row)
