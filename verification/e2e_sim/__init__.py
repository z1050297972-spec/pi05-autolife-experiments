"""``verification.e2e_sim`` —— AutoLife 310 全链路端到端闭环仿真、四组对照曲线与 Rerun 3D 回放台。"""

from __future__ import annotations

from rigid_body.arm_ik_7dof import Autolife7DofArmIK
from rigid_body.autolife_extrinsics import AUTOLIFE_LEG_WAIST_JOINTS
from rigid_body.gripper_four_bar import AutolifeGripperKinematics
from rigid_body.rollout_init_pose import load_rollout_init_pose_json
from verification.e2e_sim.pipeline import run_stage_1_to_5_e2e
from verification.e2e_sim.rerun_viz import generate_stage_1_to_5_rerun
from verification.e2e_sim.sim_clock import VirtualClock
from verification.e2e_sim.svg_report import generate_stage_1_to_5_svg
from verification.e2e_sim.urdf_sim_backend import AutolifeUrdfSimBackend

__all__ = [
    "AUTOLIFE_LEG_WAIST_JOINTS",
    "Autolife7DofArmIK",
    "AutolifeGripperKinematics",
    "AutolifeUrdfSimBackend",
    "VirtualClock",
    "generate_stage_1_to_5_rerun",
    "generate_stage_1_to_5_svg",
    "load_rollout_init_pose_json",
    "run_stage_1_to_5_e2e",
]
