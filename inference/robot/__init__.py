"""AutoLife 310 robot-side inference runtime package (strictly zero torch/lerobot/pickle)."""

from __future__ import annotations

from inference.robot.client_config import ClientConfig, SessionSummary
from inference.robot.rollout_loop import SyncInferenceClient
from inference.robot.state_encoder import (
    CANONICAL_STATE_FORMATS,
    STATE_20D_DIM_NAMES,
    STATE_20D_SHORT_NAMES,
    VALID_HEAD_EXTRINSIC_PRESETS,
    VALID_STATE_FORMATS,
    encode_robot_observation_state_20d,
    evaluate_state_distribution,
    load_runtime_gripper_config,
    load_runtime_virtual_camera_config,
    observation_to_state_vector,
    resolve_autolife_gripper_bounds_m,
    resolve_head_camera_pose_from_obs,
    resolve_head_link_to_optical_extrinsic,
)

__all__ = [
    "CANONICAL_STATE_FORMATS",
    "ClientConfig",
    "STATE_20D_DIM_NAMES",
    "STATE_20D_SHORT_NAMES",
    "SessionSummary",
    "SyncInferenceClient",
    "VALID_HEAD_EXTRINSIC_PRESETS",
    "VALID_STATE_FORMATS",
    "encode_robot_observation_state_20d",
    "evaluate_state_distribution",
    "load_runtime_gripper_config",
    "load_runtime_virtual_camera_config",
    "observation_to_state_vector",
    "resolve_autolife_gripper_bounds_m",
    "resolve_head_camera_pose_from_obs",
    "resolve_head_link_to_optical_extrinsic",
]
