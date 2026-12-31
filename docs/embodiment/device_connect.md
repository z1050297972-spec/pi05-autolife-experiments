# 设备连接与反馈协议

[文档导航](../README.md) · [device_connect 源码](../../embodiment/device_connect/) · [测试](../../tests/embodiment/device_connect/)

工作站负责 Pika 采样、SSH 预检与会话建立。310 保留原厂 ROS 2 消息解析、夹爪代理和 UMI 流传输。控制动作的幅度和净空检查由 [robot_safety](../robot_ops/robot_safety.md) 负责。

## 从离线样本到设备预检

1. 运行 `python scripts/cli.py device_connect --inspect-snapshots`，用[仓库快照](../../assets/autolife_310/)检查解析结果。`--self-check` 使用模拟连接和本地样本，通过后仍要单独检查现场网络和话题。
2. 实机连接前，在 `python scripts/cli.py device_connect` 中检查 Pika 串口绑定和占用。串口空闲时可直读。由 ROS 容器持有时，使用容器内的订阅路径，避免两个进程争抢同一串口。
3. AutoLife 的 `run_autolife_preflight` 依次检查网络、SSH 与目标目录、机载夹爪反馈。若第三项显示 `SKIP`，先确认代理是否已按[同步清单](../../scripts/sync_to_310.sh)部署。
4. 排查反馈缺失时先核对节点后缀。`resolve_node_id` 先用显式参数，再读 `AUTOLIFE_NODE_ID`，其次用 `ROS_DOMAIN_ID` 与 `ROBOT_ID` 拼接，最后使用默认值。`build_topic_names` 返回双腕反馈、关节状态、腕位命令和夹爪目标四个话题。

```python
from device_connect.autolife_ros2_protocol import build_topic_names, resolve_node_id

node = resolve_node_id(env={"ROS_DOMAIN_ID": "0", "ROBOT_ID": "310"})
assert node == "0_310"
print(build_topic_names(node)["eef_current"])
```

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

## 推理同步和遥操临时会话

[推理部署](../policy/inference.md)使用持久目录。`open_umi_agent` 则按传入的主机名在本地临时打包，通过 SSH 在 310 的临时目录启动[遥操代理](../umi_teleop.md)。标定文件仅可随默认主机的清单传送。向其他设备打包时，`--host` 必须对应实际目标。启用 `live` 前务必退出其他控制任务。

## 验证

```bash
python scripts/cli.py device_connect --inspect-snapshots
python scripts/cli.py device_connect --self-check
bash scripts/run_tests.sh device_connect
```
