# 机载安全执行与控制报告

[文档导航](../README.md) · [robot_safety 源码](../../robot_ops/robot_safety/) · [测试](../../tests/robot_ops/robot_safety/)

`SafeMotionExecutor` 接收动作、反馈和安全配置，逐拍判断是否可执行。工作站可用模拟后端验证同一套约束。机载端由[同步清单](../../scripts/sync_to_310.sh)部署，ROS 2 在连接后端时加载。

## 三种执行模式

| 模式 | 行为 | 核对方式 |
| --- | --- | --- |
| `dry_run` | 做动作校验和模拟推进，读取真机观测时也不发布运动 | `published_steps` 应为 0。影子观测不能作为硬件到位证据 |
| `step_confirm` | 每拍提示确认，再读取新反馈并重新计算安全目标 | 默认终端下回车或 `y` 批准当前拍，`n` 拒绝，`q` 或 `e` 请求软件急停 |
| `closed_loop_safe` | 在反馈、时效和保护条件允许时按设定频率连续发布 | 逐拍检查限幅、拒绝、双路发布、跟踪和停止原因 |

启动程序或停止发布都不会让双臂自动回到起手。软件停止不能撤销控制器已接收的指令。现场须保有独立的实体急停。手腕、指尖与桌面检查无法覆盖整臂、负载和环境中所有障碍物。

## 动作如何变成控制拍

1. 推理从块首选取最多 `k_exec` 个原始目标。启用 `adaptive_substeps` 后，[substeps.py](../../robot_ops/robot_safety/substeps.py) 依据腕部平移、转动、夹爪变化和锚点有效期安排双臂同步子步。每个子步仍要通过执行器。
2. `dynamic_e` 使用[随开度变化的工具外参](../embodiment/embodiment_specs.md)。起点由实测开度得到，目标受[控制器指令区间](../embodiment/gripper_mapping.md)和当前步限幅约束。安全层还检查腕部范围、桌面净空与两侧间距。
3. [推理配置](../../config/robot_autolife_umi_ego.yaml)的 10 Hz、25 mm、6.5° 是特定运行配置。控制频率变化时有效角度和开度上限还受速度约束。起点漂移检查独立生效。直接构造 `SafetyConfig` 和 [UMI 遥操](../umi_teleop.md)各有自己的参数。
4. 末端超速或跳变、关节异常跳变、连续追踪停滞均可能触发保护。若发生中止，检查原因、实测姿态与障碍物，再决定如何恢复。

## 读懂执行报告

使用 [`ChunkExecutionReport`](../../robot_ops/robot_safety/safety_types.py) 区分 `requested_steps`、`executed_steps` 和 `published_steps`。`clamped_steps` 统计限幅，`rejected_steps` 统计拒绝。`eef_published_steps`、`gripper_published_steps`、`partial_publish_steps` 分别反映腕部、夹爪与部分发布。发现部分发布时，逐项核对 `step_results` 和后续实机反馈。

[推理归档](../policy/inference.md#会话归档)中的 `plan.source_ticks` 将策略目标映射到控制拍。`control` 记录拍前观测和两个通道的发布标志，`step.safety_report` 汇总整块。中断时可能只有部分事件，需结合 `estop` 和 `session_end` 查看。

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
| `substeps.py` | `plan_substeps` 生成双臂同步控制序列和原始目标边界 |
| `safe_executor.py` | `SafeMotionExecutor` 实现三种模式、反馈复核与逐拍执行 |
| `ros2_parsers.py` | 基于 `device_connect.autolife_ros2_protocol` 与 `AutolifeGripperRangeMapper` 的反馈融合 `combine_feedback_to_observation` |
| `ros2_backend.py` | `RobotBackend` 协议与仅在 `connect()` 内延迟导入 `rclpy` 的 `Ros2RobotBackend` |
| `mock_backend.py` | 确定性离线 `MockRobotBackend`（零 ROS 2 依赖） |
| `ros2_bridge.py` | `RobotBackend` / `Ros2RobotBackend` / `MockRobotBackend` 与解析辅助聚合门面 |
| `dry_run_cli.py` | 离线 Mock 安全验收与 AutoLife 310 Level 0/1 试动 CLI |
| `interactive_cli.py` | 工作站离线安全围栏单步注入、20D 杠杆臂耦合试算与急停锁存复位交互沙盒（不随 310 同步） |

## 离线验收与回归测试

```bash
python scripts/cli.py robot_safety --self-check
python robot_ops/robot_safety/dry_run_cli.py --mode mock --steps 20
bash scripts/run_tests.sh robot_safety
```
