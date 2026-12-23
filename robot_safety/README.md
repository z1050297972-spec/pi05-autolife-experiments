# `robot_safety`

AutoLife 310 真机安全围栏、4 点夹爪标定与 ROS 2 收发契约（C1，65 项冻结导出，纯标准库 + `numpy` + `se3_math`，随 310 机载同步）。

## 模块划分

| 模块 | 职责 |
| :--- | :--- |
| `__init__.py` | 包公开入口，完整导出 65 项冻结契约 C1 符号 |
| `safety_types.py` | 原厂安全常量、`ExecutionMode`、异常、P1-01 `rot6d_col_major_to_rotmat` 与核心数据类 |
| `payload_validators.py` | AutoLife 310 必填 4 字段 EEF 与夹爪目标下发负载 Fail-Closed 校验 |
| `estop_signals.py` | 进程级无锁链式 `SIGINT`/`SIGTERM` 急停锁存调度器 |
| `workspace_clamp.py` | 工作空间盒截断、单步球面投影、双重 SLERP 限幅与指尖/双臂防碰净空 |
| `kinematic_fuses.py` | 实测末端超速/跳变、7 轴零空间甩肘（度制）与闭环连续追踪堵转三道物理熔断 |
| `safety_guard.py` | `ReadOnlyGuardView` 与 `SafetyGuard` 状态机（兼容重导出 C1 类型与几何原语） |
| `action_adapters.py` | `ActionAdapter` 协议与三种内置适配器（含耦合指尖缩步） |
| `safe_executor.py` | `SafeMotionExecutor` 三级门禁 20 Hz 闭环执行器 |
| `gripper_mapper.py` | `AutolifeGripperMapper`（`GripperMapper`）4 点分段线性标定与变化率限幅 |
| `ros2_parsers.py` | ROS 2 节点 ID、话题模板与双格式 EEF/关节反馈 JSON 解析器 |
| `ros2_backend.py` | `RobotBackend` 协议与仅在 `connect()` 内延迟导入 `rclpy` 的 `Ros2RobotBackend` |
| `mock_backend.py` | 确定性离线 `MockRobotBackend`（零 ROS 2 依赖） |
| `ros2_bridge.py` | `RobotBackend` / `Ros2RobotBackend` / `MockRobotBackend` 与解析辅助函数聚合门面 |
| `dry_run_cli.py` | 离线 Mock 7 项安全验收与 AutoLife 310 Level 0/1 试动 CLI |

## 离线验收与回归测试

```bash
/home/shawn/miniconda3/envs/lerobot/bin/python -m pytest -W ignore robot_safety/tests
/usr/bin/python3 robot_safety/dry_run_cli.py --mode mock --steps 20
```
