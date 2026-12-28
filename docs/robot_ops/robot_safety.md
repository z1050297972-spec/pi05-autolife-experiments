# `robot_safety`（[`robot_ops/robot_safety/`](../../robot_ops/robot_safety/)）

L2 AutoLife 310 机载安全围栏、三道物理熔断、动作语义适配器与延迟加载 ROS 2 闭环执行器（工作站位于 `robot_ops/robot_safety/`，核心 14 个机载文件随 `scripts/sync_to_310.sh` 扁平同步至 AutoLife 310 `robot_safety/`，离线交互沙盒 `interactive_cli.py` 由同步脚本排除；仅依赖机载 L0/L1/协议包 `se3_math`、`rigid_body`、`relative_pose`、`embodiment_specs`、`device_connect`、`gripper_mapping`、`policy_contract`，`rclpy` 仅在 `Ros2RobotBackend.connect()` 内延迟导入）。

> 夹爪 4 点分段电机角标定统一复用并重导出 `gripper_mapping.AutolifeGripperRangeMapper`（零重复标定表）；原厂 ROS 2 JSON 线缆协议统一委托 `device_connect.autolife_ros2_protocol`。

## 模块划分

| 模块 | 职责 |
| :--- | :--- |
| `__init__.py` | 包公开入口，统一导出安全执行器、状态机、类型常量及夹爪映射/ROS 2 桥接符号 |
| `safety_types.py` | 安全常量、`ExecutionMode`、异常、`RobotObservation`、`SafetyConfig`、`SafeStepResult`、`ChunkExecutionReport` 等核心数据类 |
| `payload_validators.py` | 基于 `device_connect.autolife_ros2_protocol` 与 `AutolifeGripperRangeMapper` 的下发负载与观测数值 Fail-Closed 校验 |
| `estop_signals.py` | 进程级无锁链式 `SIGINT`/`SIGTERM` 急停锁存安装与恢复调度器 |
| `workspace_clamp.py` | 工作空间盒截断、单步球面投影、双重 SLERP 限幅与指尖/双臂防碰净空 |
| `kinematic_fuses.py` | 实测末端超速/跳变、7 轴零空间甩肘（度制）与闭环连续追踪堵转三道物理熔断（`KinematicFuseMonitor`） |
| `safety_guard.py` | `ReadOnlyGuardView` 与 `SafetyGuard` 安全状态机 |
| `action_adapters.py` | `ActionAdapter` 协议及 `BaseUncalibratedTestAdapter`、`DeltaEef7DAdapter`、`CanonicalEStar20DAdapter`（含指尖耦合缩步） |
| `safe_executor.py` | `SafeMotionExecutor` 三级执行模式 20 Hz 闭环安全执行器 |
| `ros2_parsers.py` | 基于 `device_connect.autolife_ros2_protocol` 与 `AutolifeGripperRangeMapper` 的反馈融合 `combine_feedback_to_observation` |
| `ros2_backend.py` | `RobotBackend` 协议与仅在 `connect()` 内延迟导入 `rclpy` 的 `Ros2RobotBackend` |
| `mock_backend.py` | 确定性离线 `MockRobotBackend`（零 ROS 2 依赖） |
| `ros2_bridge.py` | `RobotBackend` / `Ros2RobotBackend` / `MockRobotBackend` 与解析辅助聚合门面 |
| `dry_run_cli.py` | 离线 Mock 安全验收与 AutoLife 310 Level 0/1 试动 CLI |
| `interactive_cli.py` | 工作站离线安全围栏单步注入、20D 杠杆臂耦合试算与急停锁存复位交互沙盒（不随 310 同步） |

## 离线验收与回归测试

```bash
python scripts/cli.py robot_ops                      # 通过 robot_ops 分类聚合菜单启动安全演练沙盒
python scripts/cli.py robot_safety --self-check      # 透传参数直达离线安全自检
python robot_ops/robot_safety/dry_run_cli.py --mode mock --steps 20
python robot_ops/robot_safety/interactive_cli.py --self-check
bash scripts/run_tests.sh robot_safety
```
