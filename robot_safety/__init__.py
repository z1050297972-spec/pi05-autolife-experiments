"""``robot_safety`` —— AutoLife 310 真机安全围栏、夹爪标定与 ROS 2 收发契约（C1）。

零 torch / 零 lerobot / 零 aiohttp / 零 pickle / 零 common / 零顶层 rclpy 依赖。
完整导出 65 项冻结契约 C1 公开符号。
"""

from __future__ import annotations

from se3_math.quaternion import (
    align_quat_hemisphere,
    normalize_quat_xyzw,
    quat_geodesic_angle_deg,
    quat_geodesic_angle_rad,
    quat_mul_xyzw,
    quat_slerp_xyzw,
    quat_xyzw_to_rotmat,
    rotmat_to_quat_xyzw,
    rotvec_to_quat_xyzw,
)

from robot_safety.action_adapters import (
    ActionAdapter,
    BaseUncalibratedTestAdapter,
    CanonicalEStar20DAdapter,
    DeltaEef7DAdapter,
    DesiredArmTargets,
    create_default_adapters,
    format_step_confirm_prompt,
)
from robot_safety.estop_signals import (
    install_process_signal_handlers,
    restore_process_signal_handlers,
)
from robot_safety.gripper_mapper import (
    DEFAULT_GRIPPER_CALIBRATION_KNOTS,
    DEFAULT_GRIPPER_MAPPER,
    DEFAULT_PIKA_MAX_GAP_M,
    FACTORY_GRIPPER_CLOSE_DEG,
    FACTORY_GRIPPER_OPEN_DEG,
    GripperMapper,
    GripperStepClampResult,
)
from robot_safety.mock_backend import MockRobotBackend
from robot_safety.payload_validators import (
    validate_eef_command_payload,
    validate_gripper_command_payload,
)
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
from robot_safety.safe_executor import SafeMotionExecutor
from robot_safety.safety_guard import ReadOnlyGuardView, SafetyGuard
from robot_safety.safety_types import (
    ActionChunkInput,
    ActionSemantics,
    ArmBubbleConstraint,
    ArmCommandTarget,
    ArmSide,
    ChunkExecutionReport,
    DEFAULT_NODE_ID,
    ESTOP_MANUAL_RESET_ACK,
    ExecutionMode,
    FACTORY_EEF_MAX_STEP_M,
    FACTORY_EEF_WS_MAX_M,
    FACTORY_EEF_WS_MIN_M,
    HARD_MAX_HZ,
    HARD_MAX_ROT_DEG,
    HARD_MAX_TEST_SCALE_M,
    HARD_MIN_HZ,
    ObservationReadError,
    PublishAbortedError,
    REQUIRED_EEF_COMMAND_KEYS,
    RobotObservation,
    SafeStepResult,
    SafetyConfig,
    VALID_ACTION_SEMANTICS,
    VALID_ARM_SIDES,
    rot6d_col_major_to_rotmat,
)

__all__ = [
    "ActionAdapter", "ActionChunkInput", "ActionSemantics", "ArmBubbleConstraint",
    "ArmCommandTarget", "ArmSide", "BaseUncalibratedTestAdapter", "CanonicalEStar20DAdapter",
    "ChunkExecutionReport", "DEFAULT_GRIPPER_CALIBRATION_KNOTS", "DEFAULT_GRIPPER_MAPPER",
    "DEFAULT_NODE_ID", "DEFAULT_PIKA_MAX_GAP_M", "DeltaEef7DAdapter", "DesiredArmTargets",
    "ESTOP_MANUAL_RESET_ACK", "ExecutionMode", "FACTORY_EEF_MAX_STEP_M", "FACTORY_EEF_WS_MAX_M",
    "FACTORY_EEF_WS_MIN_M", "FACTORY_GRIPPER_CLOSE_DEG", "FACTORY_GRIPPER_OPEN_DEG",
    "GripperMapper", "GripperStepClampResult", "HARD_MAX_HZ", "HARD_MAX_ROT_DEG",
    "HARD_MAX_TEST_SCALE_M", "HARD_MIN_HZ", "MockRobotBackend", "ObservationReadError",
    "PublishAbortedError", "REQUIRED_EEF_COMMAND_KEYS", "ReadOnlyBackendView",
    "ReadOnlyGuardView", "RobotBackend", "RobotObservation", "Ros2RobotBackend",
    "SafeMotionExecutor", "SafeStepResult", "SafetyConfig", "SafetyGuard",
    "VALID_ACTION_SEMANTICS", "VALID_ARM_SIDES", "align_quat_hemisphere", "build_topic_names",
    "combine_feedback_to_observation", "create_default_adapters", "format_step_confirm_prompt",
    "install_process_signal_handlers", "make_default_safe_observation", "normalize_quat_xyzw",
    "parse_eef_pose_payload", "parse_joints_status_payload", "quat_geodesic_angle_deg",
    "quat_geodesic_angle_rad", "quat_mul_xyzw", "quat_slerp_xyzw", "quat_xyzw_to_rotmat",
    "resolve_node_id", "restore_process_signal_handlers", "rot6d_col_major_to_rotmat",
    "rotmat_to_quat_xyzw", "rotvec_to_quat_xyzw", "validate_eef_command_payload",
    "validate_gripper_command_payload",
]
