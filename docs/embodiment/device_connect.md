# `device_connect`（[`embodiment/device_connect/`](../../embodiment/device_connect/)）

L1 设备通信与原厂消息线缆协议独立模块（工作站位于 `embodiment/device_connect/`，仅依赖标准库、`numpy`、`se3_math` 与 `embodiment_specs`；彻底零 `robot_safety` / `gripper_mapping` / `virtual_camera` / `robot_posture` 反向依赖）。机载子集（`__init__.py`、`autolife_ros2_protocol.py`、`onboard_gripper_agent.py`、`umi_stream.py`）随 [`scripts/sync_to_310.sh`](../../scripts/sync_to_310.sh) 扁平同步至 AutoLife 310 `device_connect/`。

## 模块划分

| 模块 | 部署侧 | 职责 | 核心导出符号 |
| :--- | :--- | :--- | :--- |
| `autolife_ros2_protocol.py` | 机载 + 工作站 | AutoLife 310 原厂 ROS 2 节点 ID、话题模板、EEF 位姿与关节状态原始 JSON 解析及 EEF/夹爪下发负载校验 | `REQUIRED_EEF_COMMAND_KEYS`, `ALLOWED_GRIPPER_COMMAND_KEYS`, `FACTORY_GRIPPER_MIN_MOTOR_DEG`, `FACTORY_GRIPPER_MAX_MOTOR_DEG`, `resolve_node_id`, `build_topic_names`, `parse_eef_pose_payload`, `parse_joints_status_raw_payload`, `validate_eef_command_payload`, `validate_gripper_command_payload` |
| `onboard_gripper_agent.py` | 机载 + 工作站 | 310 机载夹爪专属 ROS 2 流代理（仅订阅 `joints_status` 并按需发布 `gripper_target`，零 EEF 机械臂 Publisher，`rclpy` 延迟导入） | `parse_autolife_gripper_feedback`, `build_validated_gripper_command`, `drain_fd_lines`, `run_probe_once`, `run_stream_agent` |
| `autolife_ssh.py` | 工作站 | AutoLife 310 三步连接预检（Ping → SSH 免密与机载目录 → 夹爪 ROS 2 探针）与 `SshAutolifeGripperClient` 长连接客户端 | `AutolifeDualSnapshot`, `AutolifeSideSnapshot`, `MockAutolifeGripperClient`, `SshAutolifeGripperClient`, `run_autolife_preflight`, `format_preflight_report` |
| `pika_link.py` | 工作站 | Pika Studio udev 软链发现与串口占用互斥检测（空闲时 `pyserial` 直读，运行 `pika_ros` 容器时自动切为容器 ROS 订阅） | `DirectSerialPikaReader`, `DockerRosPikaReader`, `MockPikaReader`, `discover_pika_studio_binding`, `open_best_pika_reader`, `pika_rad_to_distance_m` |
| `pika_ros2_capture.py` | 工作站 | Pika 位姿标定采集、双手位姿与开度只读采样 | `capture_live_pika_poses`、`open_pika_hand_stream` |
| `umi_stream.py` | 机载 + 工作站 | [UMI 遥操](../umi_teleop.md) 消息收发，工作站用 `autolife_ssh.open_umi_agent` 建立临时会话 | `open_channel`、`read_packet`、`write_packet` |
| `interactive_cli.py` | 工作站 | Pika 绑定/占口诊断、编码器弧度/串口帧换算、AutoLife 310 SSH 三步预检与原厂 ROS 2 快照核验交互终端 | `run_interactive_session`, `run_offline_self_checks`, `main` |

## 验证

```bash
python scripts/cli.py embodiment                         # 通过 embodiment 分类聚合菜单启动
python scripts/cli.py device_connect --self-check        # 透传参数直达本模块交互诊断工具
python embodiment/device_connect/interactive_cli.py --self-check
bash scripts/run_tests.sh device_connect
```
