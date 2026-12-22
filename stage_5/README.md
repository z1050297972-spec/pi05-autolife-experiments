# Stage 5：AutoLife 310 真机安全围栏、夹爪标定与 ROS 2 收发契约（C1）

本目录是纯粹的 **AutoLife 310 机载安全执行库（跨线程契约 `C1`，状态：`frozen`）**，可直接经 [`../scripts/sync_to_310.sh`](../scripts/sync_to_310.sh) 同步到机器人本机运行：
- **机载零重型依赖红线**：仅依赖 Python 标准库 + `numpy` + 顶层纯 `numpy` 公共库 [`../common/`](../common/)（**零 `torch` / 零 `lerobot` / 零 `pickle` / 零顶层 `rclpy`**），真机模式下仅在 `Ros2RobotBackend.connect()` 按需延迟导入 `rclpy`/`std_msgs`；
- **首轮即用 + 后续无缝升级**：内置 `base_uncalibrated_test`（供未微调 `lerobot/pi05_base` 联调）、`delta_eef_7d` 与 `canonical_e_star_20d`（规范指尖系 `E*` 耦合缩步插槽）。

> [!NOTE]
> 原先放在本目录的 **Stage 1 → Stage 5 离线端到端仿真回放、7-DOF IK、Rerun 3D 回放台与验证 Notebook** 已完整迁往独立包 [`../e2e/`](../e2e/README.md)，AutoLife 310 实机快照与初姿文件已归档至 [`../assets/autolife_310/`](../assets/autolife_310/)，保持 `stage_5/` 轻量干净、可一键同步上车。

---

## 1. 逐文件说明

| 文件 | 职责 | 常用入口 / 说明 |
| :--- | :--- | :--- |
| [`__init__.py`](__init__.py) | 包公开入口，完整重导出契约 `C1` 全部 **65 个冻结公开符号** | `from stage_5 import SafeMotionExecutor, SafetyConfig, ExecutionMode` |
| [`safety_interface.py`](safety_interface.py) | 契约 `C1` 权威执行入口：`SafeMotionExecutor`（含 `from_mock`/`from_ros2`）与 3 种 `ActionAdapter` | 供 [`../inference/robot/`](../inference/README.md) 与上层脚本直接导入 |
| [`safety_types.py`](safety_types.py) | 契约 `C1` 原厂安全常量、枚举 `ExecutionMode`、异常 `ObservationReadError`/`PublishAbortedError`、严格类型与下发负载校验、核心数据类（`RobotObservation`、`SafetyConfig`、`ActionChunkInput`、`ArmBubbleConstraint`、`ArmCommandTarget`、`SafeStepResult`、`ChunkExecutionReport`） | 纯契约数据层（复用 `common.geometry`） |
| [`safety_guard.py`](safety_guard.py) | 运行时安全状态机：进程级无锁信号调度器、四重硬性安全围栏、多重凸集限幅、三道实测物理熔断、`ReadOnlyGuardView`、`SafetyGuard`，并**完整重导出 `safety_types` 与数学原语** | 由 `SafeMotionExecutor` 内部强制调用，并保持 `from stage_5.safety_guard import ...` 100% 兼容 |
| [`gripper_mapper.py`](gripper_mapper.py) | AutoLife 310 夹爪 4 点实测分段线性标定（`0↔9.00cm, 150↔5.25cm, 250↔2.25cm, 360↔0.00cm`）与变化率限幅 | `DEFAULT_GRIPPER_MAPPER` |
| [`ros2_bridge.py`](ros2_bridge.py) | 延迟导入 `rclpy` 的 `Ros2RobotBackend`、确定性离线 `MockRobotBackend` 与双格式 JSON 解析 | 离线用 Mock，310 真机用 ROS 2 |
| [`dry_run_cli.py`](dry_run_cli.py) | 离线 Mock 7 项安全验收（默认读取 `assets/autolife_310/live_snapshot_*.json`）与 AutoLife 310 真机 Level 0/1 方向试动 CLI | 见第 4 节验收命令 |
| [`tests/test_safety.py`](tests/test_safety.py) | 自动化核心回归套件（18 项：零重依赖与 65 项 C1 导出、物理安全、三道实测熔断、Mock/Fake ROS 2、310 实机快照） | `bash scripts/run_tests.sh stage_5` |
| [`artifacts/stage_5_dry_run_report.json`](artifacts/stage_5_dry_run_report.json) | 离线 Mock 7 项安全验收报告快照 | 由 `stage_5/dry_run_cli.py --mode mock --out-json ...` 生成 |

---

## 2. 核心安全防线与关键参数

### 2.1 四重硬性安全围栏

1. **急停锁存状态机（E-Stop Latch）**
   - 触发源：手动 `trigger_estop(reason)`、可选无锁 `SIGINT`/`SIGTERM` 信号处理（`install_signal_handlers=True`）、`CLOSED_LOOP_SAFE` 同步+后台看门狗超时（`command_timeout_s`）、连续陈旧观测达上限（`max_consecutive_stale_obs`）、非活动臂漂移超限或后端发布失败（含部分发布）。
   - 锁存后所有运动入口 Fail-Closed 拒绝；须显式 `reset_estop(operator_ack="CONFIRM_MANUAL_RESET")` 解锁并原子清空锚点、速度、关节与堵转历史。
2. **Fail-Closed 数值与时序校验**
   - 拒收 `NaN`/`Inf`/`bool`/`str`/`complex`/`timedelta64`/`MaskedArray`、零范数四元数、非法维度、缺失左右臂字段、超限夹爪编码器读数、陈旧观测（`obs_max_age_s`）与 EEF/关节源时间偏斜（`max_sync_skew_s`）。
3. **嵌套工作空间安全盒 + 指尖桌面/双臂防碰**
   - `SafetyConfig` 为不可变 dataclass（`frozen=True`），严格嵌套在原厂 `FACTORY_EEF_WS_MIN_M=(0.05, -0.75, 0.25)` ~ `FACTORY_EEF_WS_MAX_M=(0.80, 0.75, 1.45)` 内；
   - 默认收紧至桌面上方 `(0.15, -0.60, 0.45)` ~ `(0.70, 0.60, 1.30)`，支持 `table_height_m + table_clearance_m` 自动抬升 `z_min` 与指尖桌面净空校验、双臂手腕/指尖最小间距（`min_bimanual_tip_sep_m`）防碰；
   - 活动臂起始远离安全盒超 `ws_entry_tol_m` 直接 Fail-Closed 拒收，杜绝瞬间拉回盒内。
4. **等比例平移 + 无奇异 SLERP 旋转 + P2-01 双重约束 + 非活动臂锚点锁死**
   - 同时约束相对实时 `obs` 与相对上条已发 `prev_cmd` 的单步平移（`max_step_m < 0.05`，默认 `0.015 m`）与旋转（`max_rot_deg`，默认 `5.0°`），四元数 `[qx, qy, qz, qw]` 单位化并做同半球连续对齐（`dot >= 0`）；
   - 默认 `active_arms=("right",)`，非活动臂锁死在安全锚点（漂移超 `max_anchor_drift_m` / `max_anchor_rot_drift_deg` 触发 E-Stop），下发前强制校验 AutoLife 310 必填 4 字段完整且合法。

### 2.2 三道反馈式实测物理熔断（软件级保护，不替代实体急停拍钮）

可写实时模式（`STEP_CONFIRM` / `CLOSED_LOOP_SAFE`）默认启用 `enable_runtime_kinematic_fuses=True`：

| 熔断防线 | 默认 `SafetyConfig` 阈值 | 防护目标 |
| :--- | :--- | :--- |
| ① 末端线/角超速熔断 | `min_vel_dt_s=0.02`, `vel_pos_deadzone_m=0.004`, `vel_rot_deadzone_deg=1.0`, `max_measured_eef_vel_mps=0.40`, `max_measured_eef_rot_vel_dps=90.0` | 防末端控制话题无速度参数导致瞬时过快；设最小 `dt` 下界与死区防抖动误杀，回看历史防短周期反转盲区 |
| ② 7 轴关节甩肘熔断 | `joint_deadzone_deg=1.0`, `max_measured_joint_step_deg=15.0`, `max_measured_joint_vel_dps=90.0` | 监测活动臂 7 轴实测关节角（**度制 `deg`**），拦截末端微动但 7-DOF IK 换分支导致的肘/肩高速甩动 |
| ③ 闭环追踪误差/堵转熔断 | `tracking_stall_pos_err_m` (`min(0.012, 0.8*max_step_m)`), `tracking_stall_rot_err_deg` (`min(4.0, 0.8*max_rot_deg)`), `max_consecutive_tracking_stall=5` | `CLOSED_LOOP_SAFE` 下连续 N 步误差超限且无收敛进展（自适应收紧覆盖 10mm 顶死），立即急停停止继续推顶 |

### 2.3 三级执行门禁与三种动作适配器

- **执行门禁（`ExecutionMode`）**：
  - `DRY_RUN`（默认，Level 0）：完整校验与影子推演，绝不创建也不调用任何 ROS 2 publisher（`published_steps == 0`）。
  - `STEP_CONFIRM`（Level 1）：通过 `confirm_fn`（默认 CLI：`Enter/y` 放行、`n` 安全中止、`q/e/Ctrl-C` 急停）人工确认，批准后强制重读实时观测并拦截确认期漂移。
  - `CLOSED_LOOP_SAFE`（Level 2）：固定频率 `hz`（跨 chunk 保持节拍与 100 Hz 硬下界）+ 同步/后台看门狗 + 部分发布原子保留 EEF 历史并锁存 E-Stop。
- **动作适配器（`ActionAdapter`）**：
  - `base_uncalibrated_test`：`tanh` 单位球缩放 + 跨 chunk 会话安全气泡 + 默认冻结夹爪（供未微调 `pi05_base` 联调）。
  - `delta_eef_7d`：7 维单臂末端增量（支持 `base`/`eef` 坐标系、`01`/`neg1_1` 夹爪与反向开关）。
  - `canonical_e_star_20d`：20 维双臂规范指尖系 `E*`（chunk-anchored `ΔT(t0 -> t0+k+1)`、列优先 `rot6d` Gram-Schmidt + 耦合指尖缩步）。

---

## 3. 契约 C1 常用调用速查（消费方：`inference/robot/`）

```python
from stage_5 import ActionChunkInput, ExecutionMode, SafeMotionExecutor, SafetyConfig

cfg = SafetyConfig(mode=ExecutionMode.DRY_RUN, active_arms=("right",), max_step_m=0.015, max_rot_deg=5.0)
with SafeMotionExecutor.from_mock(cfg) as executor:  # 真机使用 SafeMotionExecutor.from_ros2(cfg, node_id="0_310")
    obs = executor.read_observation(timeout_s=1.0)
    rep = executor.execute_chunk(
        ActionChunkInput(frame_seq=1, anchor_obs=obs, raw_chunk=chunk, action_semantics="base_uncalibrated_test"),
        k_exec=10,
        hz=10.0,
    )
    # rep 暴露 executed_steps / published_steps / clipped_steps / rejected_steps / estopped / stop_reason / to_dict()
```

### AutoLife 310 ROS 2 话题与负载规范

| 方向 | 话题模板（默认 `NODE_ID=0_310`） | 负载格式 / 必填键 |
| :--- | :--- | :--- |
| 订阅 EEF | `/topic_arm_current_robot_eef_pose_{NODE_ID}` | 兼容嵌套 `left_eef_pose.{position,rotation}` 与平铺 `pos_left_in_robot`/`quat_left_in_robot` |
| 订阅关节 | `/topic_arm_whole_body_and_gripper_current_joints_status_{NODE_ID}` | `left/right_arm_joint_state`（7 轴**度制**）、`neck_joint_state`（3 轴**度制**，含 `-46.763°`）、`left/right_gripper_state` |
| 发布 EEF | `/topic_arm_move_eef_pose_in_robot_frame_{NODE_ID}` | 必填 4 字段：`pos_left_in_robot`, `quat_left_in_robot`, `pos_right_in_robot`, `quat_right_in_robot` |
| 发布夹爪 | `/topic_arm_gripper_target_joints_position_{NODE_ID}` | `left_gripper_target_joints_position` / `right_gripper_target_joints_position`（`0°=9.0cm 全开, 360°=0cm 全闭`） |

---

## 4. 离线与真机验收命令

### 工作站离线验收（零硬件、零 ROS 2）

```bash
cd "/home/shawn/Desktop/pi0.5微调实验记录"

# 1. 运行 Stage 5 与推理联调自动化回归测试（18 + 26 passed）
bash scripts/run_tests.sh stage_5 inference

# 2. 运行离线 Mock 7 项安全验收（默认加载 assets/autolife_310/live_snapshot_*.json）
PYTHONDONTWRITEBYTECODE=1 /home/shawn/miniconda3/envs/lerobot/bin/python \
  stage_5/dry_run_cli.py --mode mock --steps 20 --out-json stage_5/artifacts/stage_5_dry_run_report.json
PYTHONDONTWRITEBYTECODE=1 /home/shawn/miniconda3/envs/lerobot/bin/python \
  stage_5/dry_run_cli.py --mode mock --arm left --steps 20
```

### AutoLife 310 真机同步与 Level 0 / Level 1 验收

```bash
# 0. 在工作站安全同步 common/ + stage_5/ + inference/（仅机载子集）到 310
bash scripts/sync_to_310.sh --dry-run
bash scripts/sync_to_310.sh

# 1. 在 310 本机执行 Level 0：只读 Dry-Run（零 publisher，核验话题接收、单位与目标差值）
python3 stage_5/dry_run_cli.py --mode live-dry-run --node-id 0_310 --arm right --dx 0.01

# 2. 在 310 本机执行 Level 1：人工回车单步方向确认（确认后重读实时反馈并重跑围栏；输入 q 或 Ctrl-C 立即急停）
python3 stage_5/dry_run_cli.py --mode live-step-confirm --node-id 0_310 --arm right --dx 0.01 --dy 0.0 --dz 0.0
```

---

## 5. AutoLife 310 真机实测注意项与跨线程约定

> [!IMPORTANT]
> - **休止位姿就位前提**：AutoLife 310 自然下垂休止态下腕部 `X ≈ 0.02–0.03 m`，低于原厂安全盒下限 `0.05 m` 与默认安全盒 `x_min=0.15 m`。对休止态直接发令会被安全围栏**正确 Fail-Closed 拒绝**；进入 Level 1/2 前须先将活动臂移入安全工作空间内（非活动臂可合法保留在休止态由锚点锁死）。
> - **实机关节度制与颈部俯仰**：关节反馈均为**度（`deg`）**（非部分文档误写的弧度），实测颈部俯仰可达 **`-46.763°`**，解析器与 7 轴关节熔断均严格按度制处理。
> - **静态快照与实机初姿位置**：AutoLife 310 只读实机快照（`live_snapshot_eef.json`、`live_snapshot_joints.json`）与对称起手位（`rollout_init_pose.json`）统一维护在 [`../assets/autolife_310/`](../assets/autolife_310/) 并由 `common.paths` 集中导出。
> - **跨线程信号约定**：默认由 Stage 5 无锁调度器接管 `SIGINT`/`SIGTERM`。若上层客户端（如 `inference/robot/rollout.py`）自管信号，请传 `SafetyConfig(..., install_signal_handlers=False)`，在信号处理器中**仅调用无锁入口 `executor.request_estop_from_signal(reason)`**，并在退出清理时先恢复外层信号处理器再调用 `executor.close()`。

---

## 6. 端到端离线仿真闭环验证（已迁往 `e2e/`）

完整的 **Stage 1 → Stage 5 离线闭环验证**（33 关节实机初姿同步 `assets/autolife_310/rollout_init_pose.json`、`PRE-ROLL → TASK` 两阶段执行、7-DOF 解析雅可比 IK、4 连杆夹爪运动学、四组对照曲线、6 面板 SVG 与 Rerun 3D 回放台）已独立为顶层模块 [`../e2e/`](../e2e/)，详细说明与复现命令请查阅 **[`../e2e/README.md`](../e2e/README.md)**。
