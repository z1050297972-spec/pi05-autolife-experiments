"""``spatial_calibration`` —— 离线三维空间标定纯数学核心与通用位姿采集 IO 模块。"""

from __future__ import annotations

from spatial_calibration.handeye_axxb import (
    evaluate_axxb_residuals,
    octahedral_signed_permutations,
    select_axxb_rotation_pairs,
    solve_axxb_rotation_pairs,
    solve_park_martin_rotation,
)
from spatial_calibration.pivot_solver import solve_pivot_calibration
from spatial_calibration.pose_capture_io import (
    load_calibrated_pivot_translation,
    load_pivot_capture_json,
    load_pivot_capture_with_metadata,
    load_pose_dir,
    load_pose_json_se3,
    run_synthetic_pivot_benchmark,
)

__all__ = [
    "evaluate_axxb_residuals",
    "load_calibrated_pivot_translation",
    "load_pivot_capture_json",
    "load_pivot_capture_with_metadata",
    "load_pose_dir",
    "load_pose_json_se3",
    "octahedral_signed_permutations",
    "run_synthetic_pivot_benchmark",
    "select_axxb_rotation_pairs",
    "solve_axxb_rotation_pairs",
    "solve_park_martin_rotation",
    "solve_pivot_calibration",
]
