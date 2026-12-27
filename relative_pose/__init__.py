"""``relative_pose`` —— 纯 L0 相对位姿投影、块锚定连乘/展开与局部测地细分的通用几何算子包。"""

from __future__ import annotations

from relative_pose.chunk_composition import (
    compose_bimanual_20d_step_to_chunk_anchored,
    decompose_bimanual_20d_chunk_to_step_deltas,
)
from relative_pose.frame_projection import (
    express_bimanual_in_inter_hand_frame,
    express_pose_in_reference,
    express_trajectory_from_initial,
    map_reference_pose_to_world,
    transform_bimanual_20d_to_inter_hand,
)
from relative_pose.geodesic_subdivider import (
    SubdividedBimanualTrajectory,
    subdivide_bimanual_tool_delta,
)
from relative_pose.pose_delta import (
    IDENTITY_POSE9D_F32,
    IDENTITY_POSE9D_F64,
    compute_local_delta_se3,
    encode_chunk_anchored_deltas_pose9d,
    encode_step_deltas_pose9d,
)
from relative_pose.trajectory_rollout import (
    apply_tool_delta_to_body,
    rollout_bimanual_tool_deltas,
)

__all__ = [
    "IDENTITY_POSE9D_F32",
    "IDENTITY_POSE9D_F64",
    "SubdividedBimanualTrajectory",
    "apply_tool_delta_to_body",
    "compose_bimanual_20d_step_to_chunk_anchored",
    "compute_local_delta_se3",
    "decompose_bimanual_20d_chunk_to_step_deltas",
    "encode_chunk_anchored_deltas_pose9d",
    "encode_step_deltas_pose9d",
    "express_bimanual_in_inter_hand_frame",
    "express_pose_in_reference",
    "express_trajectory_from_initial",
    "map_reference_pose_to_world",
    "rollout_bimanual_tool_deltas",
    "subdivide_bimanual_tool_delta",
    "transform_bimanual_20d_to_inter_hand",
]
