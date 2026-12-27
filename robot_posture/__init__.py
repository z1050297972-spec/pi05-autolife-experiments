"""``robot_posture`` —— 固定双腕目标、离线模型核验与实机对账探针。"""

from __future__ import annotations

from pathlib import Path

from robot_posture.config_loader import (
    DEFAULT_ROBOT_POSTURE_CONFIG_PATH,
    AutolifeKinematicsConfig,
    InitialPostureSolverConfig,
    RobotPostureConfig,
    Ros2PrepareConfig,
    load_posture_config,
)
from robot_posture.e_star_subdivider import (
    SubdividedTrajectory,
    subdivide_bimanual_e_star_delta,
)


def __getattr__(name: str):
    if name in ("UrdfModelPostureSolution", "solve_urdf_model_posture") and (_PKG_DIR / "urdf_posture.py").is_file():
        from robot_posture import urdf_posture

        return getattr(urdf_posture, name)
    if name == "execute_ros2_initial_wrist_pose":
        from robot_posture.ros2_prepare_cli import execute_ros2_initial_wrist_pose

        return execute_ros2_initial_wrist_pose
    if name == "generate_initial_posture_rerun":
        from robot_posture.rerun_preview import generate_initial_posture_rerun

        return generate_initial_posture_rerun
    if name == "run_live_probe":
        from robot_posture.live_probe_cli import run_live_probe

        return run_live_probe
    if name in ("resolve_head_link_pose_from_obs", "project_points_in_camera_to_raw_uv", "render_head_ar_overlay", "render_virtual_camera_2x3_grid"):
        from robot_posture import ar_overlay

        return getattr(ar_overlay, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_ROBOT_POSTURE_CONFIG_PATH",
    "AutolifeKinematicsConfig",
    "InitialPostureSolverConfig",
    "RobotPostureConfig",
    "Ros2PrepareConfig",
    "SubdividedTrajectory",
    "execute_ros2_initial_wrist_pose",
    "load_posture_config",
    "project_points_in_camera_to_raw_uv",
    "render_head_ar_overlay",
    "render_virtual_camera_2x3_grid",
    "resolve_head_link_pose_from_obs",
    "run_live_probe",
    "subdivide_bimanual_e_star_delta",
]

_PKG_DIR = Path(__file__).resolve().parent
if (_PKG_DIR / "urdf_posture.py").is_file():
    __all__.extend(["UrdfModelPostureSolution", "solve_urdf_model_posture"])
if (_PKG_DIR / "rerun_preview.py").is_file():
    __all__.append("generate_initial_posture_rerun")
