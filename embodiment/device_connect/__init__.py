"""``device_connect`` —— 工作站 Pika 本地硬件与 AutoLife 310 远端 SSH / 原厂 ROS 2 协议独立模块。

机载同步包入口、``autolife_ros2_protocol``、``onboard_gripper_agent`` 和 ``umi_stream``。
包级导出包含原厂协议与夹爪代理，工作站模块存在时扩展。UMI 收发与连接入口从各自子模块导入。
"""

from __future__ import annotations

from embodiment_specs import ArmSide
from device_connect.autolife_ros2_protocol import (
    ALLOWED_GRIPPER_COMMAND_KEYS,
    FACTORY_GRIPPER_MAX_MOTOR_DEG,
    FACTORY_GRIPPER_MIN_MOTOR_DEG,
    REQUIRED_EEF_COMMAND_KEYS,
    build_topic_names,
    parse_eef_pose_payload,
    parse_joints_status_raw_payload,
    resolve_node_id,
    validate_eef_command_payload,
    validate_gripper_command_payload,
)
from device_connect.onboard_gripper_agent import (
    build_validated_gripper_command,
    drain_fd_lines,
    parse_autolife_gripper_feedback,
)

__all__ = [
    "ALLOWED_GRIPPER_COMMAND_KEYS",
    "ArmSide",
    "FACTORY_GRIPPER_MAX_MOTOR_DEG",
    "FACTORY_GRIPPER_MIN_MOTOR_DEG",
    "REQUIRED_EEF_COMMAND_KEYS",
    "build_topic_names",
    "build_validated_gripper_command",
    "drain_fd_lines",
    "parse_autolife_gripper_feedback",
    "parse_eef_pose_payload",
    "parse_joints_status_raw_payload",
    "resolve_node_id",
    "validate_eef_command_payload",
    "validate_gripper_command_payload",
]

try:
    from device_connect.autolife_ssh import (
        DEFAULT_ROBOT_DIR,
        DEFAULT_ROBOT_HOST,
        DEFAULT_ROBOT_PYTHON,
        ONBOARD_AGENT_REL_PATH,
        AutolifeDualSnapshot,
        AutolifeGripperClientProtocol,
        AutolifeSideSnapshot,
        MockAutolifeGripperClient,
        PreflightStepResult,
        SshAutolifeGripperClient,
        build_remote_ssh_cmdline,
        format_preflight_report,
        parse_and_validate_user_host,
        run_autolife_preflight,
    )
except ModuleNotFoundError as _exc:
    if _exc.name != "device_connect.autolife_ssh":
        raise
else:
    __all__ += [
        "AutolifeDualSnapshot",
        "AutolifeGripperClientProtocol",
        "AutolifeSideSnapshot",
        "DEFAULT_ROBOT_DIR",
        "DEFAULT_ROBOT_HOST",
        "DEFAULT_ROBOT_PYTHON",
        "MockAutolifeGripperClient",
        "ONBOARD_AGENT_REL_PATH",
        "PreflightStepResult",
        "SshAutolifeGripperClient",
        "build_remote_ssh_cmdline",
        "format_preflight_report",
        "parse_and_validate_user_host",
        "run_autolife_preflight",
    ]

try:
    from device_connect.pika_link import (
        PIKA_MAX_ENCODER_RAD,
        PIKA_SERIAL_BAUD,
        DirectSerialPikaReader,
        DockerRosPikaReader,
        MockPikaReader,
        PikaReaderProtocol,
        PikaSideSnapshot,
        PikaSourceMode,
        PikaStudioBinding,
        detect_serial_holder,
        discover_pika_studio_binding,
        extract_json_objects_from_buffer,
        open_best_pika_reader,
        parse_pika_serial_json_frame,
        pika_rad_to_distance_m,
    )
except ModuleNotFoundError as _exc:
    if _exc.name != "device_connect.pika_link":
        raise
else:
    __all__ += [
        "DirectSerialPikaReader",
        "DockerRosPikaReader",
        "MockPikaReader",
        "PIKA_MAX_ENCODER_RAD",
        "PIKA_SERIAL_BAUD",
        "PikaReaderProtocol",
        "PikaSideSnapshot",
        "PikaSourceMode",
        "PikaStudioBinding",
        "detect_serial_holder",
        "discover_pika_studio_binding",
        "extract_json_objects_from_buffer",
        "open_best_pika_reader",
        "parse_pika_serial_json_frame",
        "pika_rad_to_distance_m",
    ]

try:
    from device_connect.pika_ros2_capture import capture_live_pika_poses
except ModuleNotFoundError as _exc:
    if _exc.name != "device_connect.pika_ros2_capture":
        raise
else:
    __all__ += ["capture_live_pika_poses"]
