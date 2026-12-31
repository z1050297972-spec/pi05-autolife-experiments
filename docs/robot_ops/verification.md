# 选择离线验收、轨迹回放或会话复盘

[文档导航](../README.md) · [verification 源码](../../robot_ops/verification/) · [测试](../../tests/robot_ops/verification/)

这些工具在工作站运行。先按手里的材料选择入口，避免把仿真输出与实际发布记录混用。

| 已有材料 | 入口 | 能回答的问题 |
| --- | --- | --- |
| 无设备、数据或权重 | `python scripts/cli.py verification --preset default_3step` | 可否用合成轨迹完成姿态换算和安全限幅 |
| URDF 与模型快照 | [合成闭环回放](#在离线回放中核对-310-控制器) | 逆解、控制器限速与跟踪是否通过 |
| 单个 LeRobot 数据集 | [trajectory_replay](../../robot_ops/verification/trajectory_replay/README.md) | 从固定起手执行某条录制动作会发生什么。可省略机器人标定，此时没有桌面绝对误差 |
| 原始采集、导出编号和机器人标定 | [端到端验收](#原始采集与导出数据的端到端验收) | 经同步和导出的状态与动作是否闭合，哪些阶段引入偏差 |
| 已有一次模型运行的会话目录 | [rollout_debug](../../robot_ops/verification/rollout_debug/README.md) | 哪些模型预测进入控制计划，哪些目标被限幅、拒绝或发布 |

## 目录结构与单功能模块分工

### 1. 公共支撑模块
- `dataset_checks.py` 供动作、状态验收与闭环回放共享数据读取。Stage 3 和 Stage 4 共用 Parquet 段序检查、统计复算与双臂闭合误差计算。
- `paths.py`：实验根目录、`assets/`、`artifacts/verification/<stage>` 与外部依赖路径单一真源。
- `ascii_json.py`：Rerun / OpenCV 纯 ASCII UI 文本断言与严格有限 JSON 清洗。
- `external_isolation.py`：机载安全包（仓内 `robot_ops/robot_safety/*.py` 与仓外扁平 `robot_safety/*.py`）防假绿隔离加载器。
- `interactive_probe.py`：离线多阶段交互验算探针。

### 2. 分阶段离线验收门禁（`stage_audits/`）
- **朝向与手眼（Stage 2.1）**：`handeye_pika_audit.py`（复用 `spatial_calibration.handeye_axxb`）、`orientation_audit.py`（复用 `robot_kinematics` 与 `embodiment_specs`）、`orientation_viz.py`、`orientation_cli.py`、`flat_pose_check.py`。
- **杠杆臂平移（Stage 2.2）**：`translation_audit.py`（复用 `robot_kinematics.four_bar_contact` 与 `embodiment_specs`）、`translation_viz.py`、`translation_cli.py`。
- **指尖原地圆弧 `SE(3)` 闭环（Stage 2.3）**：`se3_arc_audit.py`、`se3_arc_viz.py`、`se3_arc_cli.py`。
- **20D 相对动作编解码（Stage 3）**：`action_roundtrip_audit.py`、`action_parquet_checks.py`、`action_dataset_audit.py`、`action_delta_viz.py`、`action_delta_cli.py`（复用 `policy_contract` 与 `relative_pose`）。
- **桌面系双手状态（Stage 4）** 由 `state_cli.py` 调用 `state_dataset_audit.py` 和 `state_parquet_checks.py`，核对桌面旁表、双手各自的单步闭合、手间关系、夹爪开度、统计量和原始片段。两路和三路图像使用相同的几何检查。独立的 `head_calibration_audit.py` 核验光轴、头部正运动学和反馈快照。

### 3. 端到端闭环仿真回放（`e2e_sim/`）
- `sim_clock.py`：确定性虚拟时钟 `VirtualClock`。
- `urdf_sim_backend.py`：基于 `robot_kinematics.Bimanual7DofArmIK` 与 `ParallelFourBarGripperKinematics` 实现 `robot_safety.RobotBackend` 的 `AutolifeUrdfSimBackend`。
- `dataset_episode_loader.py` + `video_frame_decoder.py`：原始/LeRobot v3.0 episode 对齐与三路视频帧解码。
- `upstream_gates.py` + `curve_builder.py`：前置门禁、四组对照曲线量化与四元数连续性审计。
- `closed_loop_gates.py` + `preroll_executor.py` + `pipeline.py`：从统一的 `rollout_init_pose.json` 展开局部动作，默认无起手偏移和预过渡。报告分别给出基座系跟踪误差、相对示范的双爪偏差及每手桌面偏差。
- `rerun_blueprint.py` + `rerun_viz.py` + `svg_report.py` + `playback.py`：Rerun 3D `.rrd`、6 面板 SVG 报告与 CLI 入口。

## 单条录制轨迹回放

从 `python scripts/cli.py` 的第 4 类选择第 3 项，或者运行 `python scripts/cli.py trajectory_replay`。选定数据集后会列出总条数、编号和帧数。输入一条导出编号，按录制动作和固定全开起手生成 MP4 与误差报告。无需模型权重，不连接真机。详见[回放参数与工位配置](../../robot_ops/verification/trajectory_replay/README.md)。

## 已有会话的逐模块复盘

有 `session.jsonl` 的工作站会话可直接本地重建索引。将 `SESSION_ID` 设为已有目录名。这会更新派生报告，不连接 310，也不再次运行模型。

```bash
PYTHONPATH=.:core:embodiment:policy:robot_ops python -m verification.rollout_debug \
  "artifacts/rollouts/$SESSION_ID" --session-id "$SESSION_ID"
```

先查 `index.json` 中的 `issues`、`missing_model_frames` 和 `module_io.files`。再用逐拍页核对预测、计划与控制。若缺少机器人原始文件，按[会话归档](../policy/inference.md#会话归档)使用 `collect` 补收。只有补收需要连接原设备。

## 原始采集与导出数据的端到端验收

`RAW_EPISODE` 为该段对应的原始采集目录，`DATASET` 为桌面系导出，`EPISODE_INDEX` 为导出编号，`LOCAL_TABLE` 为工作站上的 [AutoLife 实测桌面标定](../policy/inference.md#机器人桌面标定)。原始编号与导出编号的对应可查 `meta/pi05_export_report.json`。使用随仓库提供的工位标定时，请核对[起手配对](robot_posture.md#怎样选择起手快照)，并用 `--init-pose-json` 指定配套快照。

```bash
python robot_ops/verification/e2e_sim/playback.py \
  --raw-episode "$RAW_EPISODE" --lerobot-dataset "$DATASET" \
  --episode-index "$EPISODE_INDEX" --table-calibration "$LOCAL_TABLE"
```

`table_pose_error` 按左右手列出起手偏差和动作块边界（含末帧）的最大偏差。它只用于描述差异，不新增起手约束。原有安全、跟踪和手间闭合检查照常执行。即使机器人准确执行了局部动作，起手偏差仍可能使它偏离示范的桌面位置。合成回放使用明确标记的虚构桌面，不能据此认定真机对准了桌面。

## 在离线回放中核对 310 控制器

默认采用采集时的 `ASYNC` 限速，双臂每轴 120°/s。使用 `--controller-mode SYNC` 可按同步模式的七轴限速表重算。此选项只影响工作站回放。原厂 URDF、更严格的控制器限速以及已有安全熔断分别检查。

```bash
PYTHONPATH=.:core:embodiment:policy:robot_ops python -m verification.e2e_sim.playback \
  --offline-synthetic --controller-mode ASYNC --init-pose-json assets/autolife_310/rollout_init_pose.json \
  --out-json "$(mktemp -d)/310-replay.json" --skip-svg --skip-rrd
```

- Stage 5 的 `urdf_velocity_limits_ok` 报告 URDF 速度检查，`effective_velocity_limits_ok` 还要求符合所选控制器的逐轴限速。二者均须通过。
- `gripper_motor_range_deg` 包含初始状态，`gripper_command_range_deg` 只统计已发目标。`gripper_command_saturation_max_mm` 给出标定开度与可执行目标之间的最大差值。轨迹的执行误差仍按可执行目标逐帧核对。
- [控制器参数](../../assets/autolife_310/arm_controller.json) 记录了来源版本、速度、加速度、加加速度及伺服设置。[SDK 摩擦文件](../../assets/autolife_s2_urdf/descriptions/dynamics/robot_v2_2.json) 与机载版本逐字节一致，双臂共 14 组系数。腿腰条目为零，颈部和夹爪未提供系数。当前后端只做运动学回放，不模拟力矩、摩擦、接触或伺服时延。

## 常用命令与验证

各脚本的 `--help` 只打印参数。需要原始数据、标定或额外资产时，请先核对路径。测试脚本支持模块名和单文件路径。

```bash
python scripts/cli.py verification --preset default_3step
python robot_ops/verification/stage_audits/orientation_cli.py --help
python robot_ops/verification/stage_audits/translation_cli.py --help
python robot_ops/verification/stage_audits/se3_arc_cli.py --help
python robot_ops/verification/stage_audits/action_delta_cli.py --help
python robot_ops/verification/stage_audits/state_cli.py --help
python robot_ops/verification/e2e_sim/playback.py --help
bash scripts/run_tests.sh verification
```
