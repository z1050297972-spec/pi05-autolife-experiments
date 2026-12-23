"""ROS 2 与 Mock 机器人后端聚合门面（向后兼容 ``ros2_bridge`` 导入路径）。"""

from __future__ import annotations

from robot_safety.mock_backend import MockRobotBackend
from robot_safety.ros2_backend import (
    ReadOnlyBackendView,
    RobotBackend,
    Ros2RobotBackend,
    build_topic_names,
    combine_feedback_to_observation,
    make_default_safe_observation,
    parse_eef_pose_payload,
    parse_joints_status_payload,
    resolve_node_id,
)

__all__ = [
    "MockRobotBackend",
    "ReadOnlyBackendView",
    "RobotBackend",
    "Ros2RobotBackend",
    "build_topic_names",
    "combine_feedback_to_observation",
    "make_default_safe_observation",
    "parse_eef_pose_payload",
    "parse_joints_status_payload",
    "resolve_node_id",
]
