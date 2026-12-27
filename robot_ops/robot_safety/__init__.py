"""``robot_safety`` —— AutoLife 310 机载四重安全围栏、三道物理熔断、动作语义适配器与延迟加载 ROS 2 执行器。

仅依赖标准库、NumPy 与机载 L0/L1/协议包（``se3_math``、``rigid_body``、``embodiment_specs``、
``device_connect.autolife_ros2_protocol``、``gripper_mapping``、``policy_contract``）；
``rclpy`` 仅在 ``Ros2RobotBackend.connect()`` 内延迟导入。
"""

from __future__ import annotations

from gripper_mapping import (
    AutolifeGripperRangeMapper,
    DEFAULT_AUTOLIFE_GRIPPER_MAPPER,
    GripperStepClampResult,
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
from robot_safety.kinematic_fuses import KinematicFuseMonitor
from robot_safety.mock_backend import MockRobotBackend
from robot_safety.payload_validators import (
    resolve_autolife_gripper_mapper,
    validate_eef_command_payload,
    validate_gripper_command_payload,
    validate_observation_numerics,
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
    ALLOWED_GRIPPER_COMMAND_KEYS,
    ActionChunkInput,
    ActionSemantics,
    ArmBubbleConstraint,
    ArmCommandTarget,
    ArmSide,
    ChunkExecutionReport,
    DEFAULT_MIN_BIMANUAL_TIP_SEP_M,
    DEFAULT_NODE_ID,
    DEFAULT_SAFE_WS_MAX_M,
    DEFAULT_SAFE_WS_MIN_M,
    ESTOP_MANUAL_RESET_ACK,
    ExecutionMode,
    FACTORY_EEF_MAX_STEP_M,
    FACTORY_EEF_WS_MAX_M,
    FACTORY_EEF_WS_MIN_M,
    HARD_MAX_HZ,
    HARD_MAX_ROT_DEG,
    HARD_MAX_TEST_SCALE_M,
    HARD_MIN_HZ,
    MAX_FUTURE_SKEW_S,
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
    "ALLOWED_GRIPPER_COMMAND_KEYS",
    "ActionAdapter",
    "ActionChunkInput",
    "ActionSemantics",
    "ArmBubbleConstraint",
    "ArmCommandTarget",
    "ArmSide",
    "AutolifeGripperRangeMapper",
    "BaseUncalibratedTestAdapter",
    "CanonicalEStar20DAdapter",
    "ChunkExecutionReport",
    "DEFAULT_AUTOLIFE_GRIPPER_MAPPER",
    "DEFAULT_MIN_BIMANUAL_TIP_SEP_M",
    "DEFAULT_NODE_ID",
    "DEFAULT_SAFE_WS_MAX_M",
    "DEFAULT_SAFE_WS_MIN_M",
    "DeltaEef7DAdapter",
    "DesiredArmTargets",
    "ESTOP_MANUAL_RESET_ACK",
    "ExecutionMode",
    "FACTORY_EEF_MAX_STEP_M",
    "FACTORY_EEF_WS_MAX_M",
    "FACTORY_EEF_WS_MIN_M",
    "GripperStepClampResult",
    "HARD_MAX_HZ",
    "HARD_MAX_ROT_DEG",
    "HARD_MAX_TEST_SCALE_M",
    "HARD_MIN_HZ",
    "KinematicFuseMonitor",
    "MAX_FUTURE_SKEW_S",
    "MockRobotBackend",
    "ObservationReadError",
    "PublishAbortedError",
    "REQUIRED_EEF_COMMAND_KEYS",
    "ReadOnlyBackendView",
    "ReadOnlyGuardView",
    "RobotBackend",
    "RobotObservation",
    "Ros2RobotBackend",
    "SafeMotionExecutor",
    "SafeStepResult",
    "SafetyConfig",
    "SafetyGuard",
    "VALID_ACTION_SEMANTICS",
    "VALID_ARM_SIDES",
    "build_topic_names",
    "combine_feedback_to_observation",
    "create_default_adapters",
    "format_step_confirm_prompt",
    "install_process_signal_handlers",
    "make_default_safe_observation",
    "parse_eef_pose_payload",
    "parse_joints_status_payload",
    "resolve_autolife_gripper_mapper",
    "resolve_node_id",
    "restore_process_signal_handlers",
    "rot6d_col_major_to_rotmat",
    "validate_eef_command_payload",
    "validate_gripper_command_payload",
    "validate_observation_numerics",
]
