"""``verification.e2e_sim`` —— AutoLife 310 全链路端到端闭环仿真、四组对照曲线与 Rerun 3D 回放台。"""

from __future__ import annotations

from embodiment_specs import AUTOLIFE_LEG_WAIST_JOINTS
from robot_kinematics import Bimanual7DofArmIK, ParallelFourBarGripperKinematics
from robot_posture.rollout_init_pose import load_rollout_init_pose_json
from verification.e2e_sim.pipeline import run_stage_1_to_5_e2e
from verification.e2e_sim.rerun_viz import generate_stage_1_to_5_rerun
from verification.e2e_sim.sim_clock import VirtualClock
from verification.e2e_sim.svg_report import generate_stage_1_to_5_svg
from verification.e2e_sim.urdf_sim_backend import (
    AutolifeUrdfSimBackend,
    make_autolife_arm_ik,
    make_autolife_gripper_kinematics,
    make_autolife_gripper_spec,
)

__all__ = [
    "AUTOLIFE_LEG_WAIST_JOINTS",
    "AutolifeUrdfSimBackend",
    "Bimanual7DofArmIK",
    "ParallelFourBarGripperKinematics",
    "VirtualClock",
    "generate_stage_1_to_5_rerun",
    "generate_stage_1_to_5_svg",
    "load_rollout_init_pose_json",
    "make_autolife_arm_ik",
    "make_autolife_gripper_kinematics",
    "make_autolife_gripper_spec",
    "run_stage_1_to_5_e2e",
]
