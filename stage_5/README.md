# Stage 5：AutoLife 310 真机安全围栏、夹爪标定与 ROS 2 收发契约（C1）

本目录交付 **Stage 5（跨线程契约 `C1`，状态：`frozen`）** 的轻量化安全执行库与 AutoLife 310 ROS 2 桥接：
- **零重型依赖**：仅依赖 Python 标准库 + `numpy`（零 `torch` / 零 `lerobot` / 零顶层 `rclpy`），真机模式下仅在 `Ros2RobotBackend.connect()` 按需延迟导入 `rclpy`/`std_msgs`；
- **首轮即用 + 后续无缝升级**：内置 `base_uncalibrated_test`（供未微调 `lerobot/pi05_base` 联调）、`delta_eef_7d` 与 `canonical_e_star_20d`（规范指尖系 `E*` 耦合缩步插槽）。

---

## 1. 逐文件说明

| 文件 | 职责 | 常用入口 / 命令 |
| :--- | :--- | :--- |
| [`__init__.py`](__init__.py) | 包公开入口，完整重导出契约 `C1` 全部 65 个符号 | `from stage_5 import SafeMotionExecutor, SafetyConfig, ExecutionMode` |
| [`safety_interface.py`](safety_interface.py) | 契约 `C1` 权威定义：`SafeMotionExecutor`（含 `from_mock`/`from_ros2`）与 3 种 `ActionAdapter` | 供 `inference/`（F2）与上层脚本直接导入 |
| [`safety_guard.py`](safety_guard.py) | 四重硬性安全围栏 + 三道实测运动熔断 + SO(3)/四元数原语 + 进程无锁信号调度器 | 由 `SafeMotionExecutor` 内部强制调用 |
| [`gripper_mapper.py`](gripper_mapper.py) | AutoLife 310 夹爪 4 点实测分段线性标定（`0↔9.00cm, 150↔5.25cm, 250↔2.25cm, 360↔0.00cm`）与变化率限幅 | `DEFAULT_GRIPPER_MAPPER` |
| [`ros2_bridge.py`](ros2_bridge.py) | 延迟导入 `rclpy` 的 `Ros2RobotBackend`、确定性离线 `MockRobotBackend` 与双格式 JSON 解析 | 离线用 Mock，310 真机用 ROS 2 |
| [`dry_run_cli.py`](dry_run_cli.py) | 离线 Mock 7 项安全验收与 AutoLife 310 真机 Level 0/1 方向试动 CLI | 见第 4 节验收命令 |
| [`test_stage_5_safety.py`](test_stage_5_safety.py) | 自动化核心回归套件（物理安全、三道实测熔断、Mock/Fake ROS 2、310 实机快照、C1 导出） | 见第 4 节验收命令 |
| [`stage_1_to_5_e2e_playback.py`](stage_1_to_5_e2e_playback.py) | **（新增端到端验证）** Stage 1→5 真实闭环连贯执行（第 0 帧全 33 关节同步 `rollout_init_pose.json` 对称初姿 → 24 步 Stage 5 平滑 `PRE-ROLL` 过渡 → 728 帧 `TASK` 跟随 + 7-DOF URDF IK + 4 连杆夹爪 + 四组曲线对比 + Rerun/SVG 生成） | 见第 7 节 |
| [`test_stage_1_to_5_e2e_playback.py`](test_stage_1_to_5_e2e_playback.py) | **（新增端到端单测）** 实机 33 关节初姿 FK/篡改拦截、两阶段 `PRE-ROLL` 到点与首步限幅即停、7-DOF FK/雅可比/IK、361 点夹爪单调、跨源/多文件 Parquet、四组曲线、SVG/三时间轴 RRD 回归套件 | 见第 7 节 |
| [`stage_1_to_5_e2e_report.json`](stage_1_to_5_e2e_report.json) | 真实 `bottle_transfer_3camera_1`（`episode3`/`ep0`，728 帧 + 24 步实机起手过渡）全链路闭环与四组曲线量化验收报告 | 由 `stage_1_to_5_e2e_playback.py` 生成 |
| [`stage_1_to_5_e2e_autolife.rrd`](stage_1_to_5_e2e_autolife.rrd) | **AutoLife 310 实机同步全身 33 关节两阶段 3D 操作回放（`frame=0` 实机对称起手 → `12` 帧 `PRE-ROLL` → `365` 帧 `TASK`，共 `377` 帧）+ 三路同步相机 + 4-Tab 四组曲线对比**（纯 ASCII 零告警） | `rerun stage_5/stage_1_to_5_e2e_autolife.rrd` |
| [`images/stage_1_to_5_e2e_proof.svg`](images/stage_1_to_5_e2e_proof.svg) | 6 面板端到端证明图（Stage 2–3 `dY`、4 组夹爪、Stage 4 深度/双臂 `H_t`、Stage 5 左右臂四元数） | 见 Notebook 与第 7 节 |
| [`stage_1_to_5_e2e_verify.ipynb`](stage_1_to_5_e2e_verify.ipynb) | 已执行交互式端到端验证 Notebook（100% 逐行中文注释、0 报错、内嵌 6 面板证明图） | 在 Jupyter / VS Code 中直接打开 |

---

## 2. 核心安全防线与关键参数

### 2.1 四重硬性安全围栏

1. **急停锁存状态机（E-Stop Latch）**
   - 触发源：手动 `trigger_estop(reason)`、可选无锁 `SIGINT`/`SIGTERM` 信号处理（`install_signal_handlers=True`）、`CLOSED_LOOP_SAFE` 同步+后台看门狗超时（`command_timeout_s`）、连续陈旧观测达上限（`max_consecutive_stale_obs`）、非活动臂漂移超限或后端发布失败（含部分发布）。
   - 锁存后所有运动入口 Fail-Closed 拒绝；须显式 `reset_estop(operator_ack="CONFIRM_MANUAL_RESET")` 解锁并原子清空锚点、速度、关节与堵转历史。
2. **Fail-Closed 数值与时序校验**
   - 拒收 `NaN`/`Inf`/`bool`/`str`/`complex`/`timedelta64`/`MaskedArray`、零范数四元数、非法维度、缺失左右臂字段、超限夹爪编码器读数、陈旧观测（`obs_max_age_s`）与 EEF/关节源时间偏斜（`max_sync_skew_s`）。
3. **嵌套工作空间安全盒**
   - `SafetyConfig` 为不可变 dataclass（`frozen=True`），严格嵌套在原厂 `FACTORY_EEF_WS_MIN_M=(0.05, -0.75, 0.25)` ~ `FACTORY_EEF_WS_MAX_M=(0.80, 0.75, 1.45)` 内；
   - 默认收紧至桌面上方 `(0.15, -0.60, 0.45)` ~ `(0.70, 0.60, 1.30)`，支持 `table_height_m + table_clearance_m` 自动抬升 `z_min`；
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

## 3. 契约 C1 常用调用速查（消费方：`inference/`）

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

### 常用安全围栏参数与默认值

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `mode` | `ExecutionMode.DRY_RUN` | 默认只读演练，必须显式切至 `STEP_CONFIRM` / `CLOSED_LOOP_SAFE` 才可下发 |
| `active_arms` | `("right",)` | 默认仅右臂活动；非活动臂自动锁死在锚点（支持单左/单右/双臂） |
| `max_step_m` | `0.015` | 单步欧氏平移上限，强制 `< 0.05`（低于原厂 `EEF_MAX_STEP_M`） |
| `max_rot_deg` | `5.0` | 单步 SLERP 测地旋转上限（硬上限 `30.0°`） |
| `max_gripper_step_01` | `0.15` | 单步夹爪归一化开合度变化率上限 |
| `ws_min_m` / `ws_max_m` | `(0.15,-0.60,0.45)` ~ `(0.70,0.60,1.30)` | 桌面上方安全盒，严禁超出原厂 `(0.05,-0.75,0.25)` ~ `(0.80,0.75,1.45)` |
| `table_height_m` / `table_clearance_m` | `None` / `0.05` | 实测桌面高度 + 净空，自动抬升 `ws_min_m[2]` |
| `command_timeout_s` | `1.0` | `CLOSED_LOOP_SAFE` 看门狗超时自动急停阈值 |
| `obs_max_age_s` / `max_sync_skew_s` | `1.0` / `0.2` | 实时观测最大年龄与 EEF/关节双路源时间同步偏斜上限 |
| `base_test_allow_gripper_motion` | `False` | `base_uncalibrated_test` 默认冻结夹爪，防未校准噪声误夹持 |
| `install_signal_handlers` | `True` | 默认由 Stage 5 无锁调度器接管 `SIGINT`/`SIGTERM` |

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
cd "/home/shawn/Desktop/pi0.5微调实验记录/stage_5"

# 1. 运行自动化回归测试（系统 Python 3.14 / Conda lerobot Python 3.12）
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /usr/bin/pytest -q -p no:cacheprovider -W error test_stage_5_safety.py

# 2. 运行离线 Mock 7 项安全验收（右臂 / 左臂）
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 dry_run_cli.py --mode mock --steps 20
PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 dry_run_cli.py --mode mock --arm left --steps 20

# 3. 跨目录 F2 推理客户端联调回归（20 项单测）
cd "/home/shawn/Desktop/pi0.5微调实验记录/inference"
PYTHONDONTWRITEBYTECODE=1 /home/shawn/miniconda3/envs/lerobot/bin/python -m unittest -v test_inference_comm.py
```

### AutoLife 310 真机 Level 0 / Level 1 验收（仅在 310 本机由人工现场执行）

```bash
# Level 0：只读 Dry-Run（零 publisher，仅核验话题接收、单位与目标差值）
python3 stage_5/dry_run_cli.py --mode live-dry-run --node-id 0_310 --arm right --dx 0.01

# Level 1：人工回车单步方向确认（确认后强制重读实时反馈并重跑围栏；输入 q 或 Ctrl-C 立即急停）
python3 stage_5/dry_run_cli.py --mode live-step-confirm --node-id 0_310 --arm right --dx 0.01 --dy 0.0 --dz 0.0
```

---

## 5. AutoLife 310 真机实测注意项与跨线程约定

> [!IMPORTANT]
> - **休止位姿就位前提**：AutoLife 310 自然下垂休止态下腕部 `X ≈ 0.02–0.03 m`，低于原厂安全盒下限 `0.05 m` 与默认安全盒 `x_min=0.15 m`。对休止态直接发令会被安全围栏**正确 Fail-Closed 拒绝**；进入 Level 1/2 前须先人工将活动臂就位至安全工作空间内（非活动臂可合法保留在休止态由锚点锁死）。
> - **实机关节度制与颈部俯仰**：`/topic_arm_whole_body_and_gripper_current_joints_status_{NODE_ID}` 手臂与颈部反馈均为**度（`deg`）**（非文档误写的弧度），实测颈部俯仰可达 **`-46.763°`**，解析器与 7 轴关节熔断均严格按度制处理。
> - **ROS 2 话题与负载键**：
>   - EEF 反馈：`/topic_arm_current_robot_eef_pose_{NODE_ID}`（同时兼容嵌套 `left_eef_pose` 与平铺 `pos_left_in_robot`）；
>   - 关节反馈：`/topic_arm_whole_body_and_gripper_current_joints_status_{NODE_ID}`；
>   - EEF 控制：`/topic_arm_move_eef_pose_in_robot_frame_{NODE_ID}`（必填 4 字段 `pos_left_in_robot` / `quat_left_in_robot` / `pos_right_in_robot` / `quat_right_in_robot`）；
>   - 夹爪控制：`/topic_arm_gripper_target_joints_position_{NODE_ID}`（`left_gripper_target_joints_position` / `right_gripper_target_joints_position`，`0°=9.0cm 全开, 360°=0cm 全闭`）。
> - **跨线程信号约定**：默认由 Stage 5 无锁调度器接管 `SIGINT`/`SIGTERM`。若上层客户端（如 `inference/client.py`）自管信号，请传 `SafetyConfig(..., install_signal_handlers=False)`，在信号处理器中**仅置位无锁标志并调用无锁入口 `executor.request_estop_from_signal(reason)`**（勿在信号处理器中调用 `trigger_estop` 或 `threading.Event.set()` 防死锁），并在退出清理时**先恢复外层信号处理器再调用 `executor.close()`**。

---

## 6. 审查加固与轻量化封板摘要

本模块先经 `gpt-6.3-astra (ultra)` 多轮安全审查沉淀全部真机核心防线（提交槽急停防泄露、确认后重读防漂移、P2-01 双重限幅、`canonical_e_star_20d` 耦合指尖缩步、`base_uncalibrated_test` 会话气泡与夹爪冻结、三道实测物理熔断与复位原子清零），随后按现场可维护性目标执行轻量化瘦身封板——剥离非必要的 CPython 字节码/解释器微探针，回归标准 `threading.RLock()` 与清晰可读的模块化结构，在完整保留全部 11 项真机物理安全防线与 65 个 `C1` 公开导出的前提下将生产代码精简至 ~2,500 行内并正式冻结契约 `C1`。

---

## 7. Stage 1 → Stage 5 端到端闭环连贯验证与 AutoLife 310 Rerun 操作回放

在不触碰任何冻结 `C1` 与实机采集文件的前提下，本目录新增端到端闭环验证与 Rerun 3D 人形可视化工具链，采用**两阶段闭环回放**：
- **第 0 帧全 33 关节零误差同步**：与实机 [`rollout_init_pose.json`](rollout_init_pose.json) 逐位对齐（下肢/腰部 `Ankle=+30.159°, Knee=+58.925°, Waist_Pitch=+28.699°, Waist_Yaw=-0.002°`，颈部 `[-0.011°, -29.693°, -4.994°]`，**双臂 14 轴与双夹爪 12 轴对称起手位误差 `0.000000°`**；实机腕部 FK 复核误差 `0.000320 mm / 0.000045°`，头部 `Link_Neck_Yaw_to_Head` 误差 `0.020765 mm / 0.021902°`）；
- **Phase 1 `PRE-ROLL`（24 步）→ Phase 2 `TASK`（728 帧）**：经由真实 Stage 5 `SafeMotionExecutor(CLOSED_LOOP_SAFE)` 逐拍平滑余弦 + 测地 SO(3) 过渡至 `episode3` 起手位（到点误差 **`0.000509 mm / 0.00007°`**，`0` 限幅、`0` 急停；若限幅或异常则首步即停且阻断 Phase 2），再无缝执行全部 `727` 步人类示教任务跟随（已通过 `gpt-6.3-astra (ultra)` 与独立 `Neon` 双模型 Round 3 只读交叉审计双 `PASS`，`0 P1 / 0 P2`）。

### 7.1 四组曲线对照结果（真实 `bottle_transfer_3camera_1` `episode3`/`ep0`，728 帧）

| 对照维度 | 未处理两曲线（`1_raw_pika` vs `2_raw_autolife`） | 经 Stage 2–4 处理后（`3_proc_pika` vs `4_proc_autolife`） | 结论 |
| :--- | :--- | :--- | :--- |
| 坐标系 / 位置 | Pika SteamVR 世界系 `W` vs AutoLife 实机屈腿基座系 `B`（最大差距 **`1.11–1.21 m`**） | Stage 4 头部相机系 `C`（**`0.0006–0.0009 mm`**）与双臂相对位姿 `H_t`（**`0.000839 mm`**） | Stage 4 生效 |
| 局部单步平移 / 旋转 | Raw tracker vs Raw wrist（含 `Rx(+90°)` 轴交换与 `229.08 mm` 杠杆臂，差 **`4.65–6.45 mm / 1.55–2.07°`**） | Stage 2–3 规范指尖系 `E*` 局部增量（重合至 **`0.00018 mm / 0.00005°`**，右臂 `dY: 6.14 → 0.0001 mm`） | Stage 2 & 3 生效 |
| 夹爪开合 | Pika `0..96.7 mm`（越大越开）vs AutoLife 电机 `0..360°`（`0°` 全开、`360°` 全闭），相关系数 **`r = -1.000`** | 统一归一化 `g ∈ [0, 1]`，最大误差 **`0.000000`**，相关系数 **`r = +1.0000`** | Stage 2 & 5 生效 |
| 两阶段运动学 & 安全 | — | `CLOSED_LOOP_SAFE @ 8.0 Hz`：`24` 步 `PRE-ROLL`（到点 `0.000509 mm`）+ `727` 步任务 = **`751/751` 步发布**、`0` 急停、`0` 限幅、`0` 四元数翻转、7-DOF IK 误差 **`<= 0.000099 mm`**、全 33 关节（`752/752` 帧，`Z=0.98–1.17 m`）100% 位于默认安全盒且 URDF 速度 `0` 超限 | Stage 5 生效 |

### 7.2 复现与 Rerun 观看命令

```bash
cd "/home/shawn/Desktop/pi0.5微调实验记录"

# 1. 重跑 Stage 1->5 两阶段闭环并重新生成 JSON / 6 面板 SVG / Rerun RRD（默认 24 步 PRE-ROLL + 同步 rollout_init_pose.json；可用 --preroll-steps 0 关闭过渡或 --no-init-pose 退回直立零位）
PYTHONDONTWRITEBYTECODE=1 /home/shawn/miniconda3/envs/lerobot/bin/python stage_5/stage_1_to_5_e2e_playback.py

# 2. 运行全部回归测试（冻结 C1 18 项 + 端到端 9 项 = 27 passed）
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/shawn/miniconda3/envs/lerobot/bin/python \
  -c "import sys; sys.path.append('/usr/lib/python3/dist-packages'); import pytest; raise SystemExit(pytest.main(['-v', '-p', 'no:cacheprovider', 'stage_5/test_stage_5_safety.py', 'stage_5/test_stage_1_to_5_e2e_playback.py']))"

# 3. 工作站本机打开 Rerun 3D AutoLife 操作回放与 4-Tab 四组曲线对比
/home/shawn/miniconda3/envs/lerobot/bin/rerun stage_5/stage_1_to_5_e2e_autolife.rrd

# 4. 远程 MacBook Pro 通过浏览器查看（工作站端启动静态 web-viewer，完成后 Ctrl-C 关闭）
/home/shawn/miniconda3/envs/lerobot/bin/rerun --serve-web --bind 0.0.0.0 --web-viewer-port 9090 --port 9876 stage_5/stage_1_to_5_e2e_autolife.rrd
```

> [!TIP]
> 在 Rerun 界面中：左侧为 **AutoLife 310 完整 3D URDF（33 关节：下肢/腰部 4 轴 + 颈部 3 轴 + 双臂 7-DOF 14 轴 + 双手 4 连杆夹爪 12 轴，共 377 帧 = `12` 帧 `PRE-ROLL` + `365` 帧 `TASK`，9,809 条关节变换、1,131 帧三路相机 JPEG）** 与 Stage 5 默认安全盒——第 0 帧双臂与实机 [`rollout_init_pose.json`](rollout_init_pose.json) 完全对称一致，随后平滑过渡至 `episode3` 起手位并完整跟随；右上为**三路同步真实相机视频**，右下为 **4 个可切换标签页**——默认 **Tab 1** 直接对比四组曲线，**Tab 2 / Tab 3 / Tab 4** 分别展示 Stage 2（原始手腕 vs `E*`）、Stage 4（前额相机系 `C` XYZ/RPY 与双臂 `H_t`）和 Stage 5（ROS 2 四元数零翻转与 7-DOF IK 误差）。
