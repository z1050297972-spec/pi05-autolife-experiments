# `verification`

L2 工作站离线分阶段验收门禁、7-DOF URDF 端到端闭环仿真与多步交互验算探针包。

全仓其余 16 个顶层包对 `verification/` 保持 **100% 零反向依赖**；本包仅单向组装上游 L0/L1/L2 模块（`se3_math`、`rigid_body`、`relative_pose`、`robot_kinematics`、`spatial_calibration`、`embodiment_specs`、`virtual_camera`、`gripper_mapping`、`device_connect`、`policy_contract`、`robot_safety`、`robot_posture`、`data_pipeline`、`train`、`inference`），严禁双写底层标定表或运动学实现。

---

## 目录结构与单功能模块分工

### 1. 公共支撑模块
- `dataset_checks.py` 供动作、状态验收与闭环回放共享数据读取。Stage 3 和 Stage 4 共用 Parquet 段序检查、统计复算与双臂闭合误差计算。
- `paths.py`：实验根目录、`assets/`、`artifacts/verification/<stage>` 与外部依赖路径单一真源。
- `ascii_json.py`：Rerun / OpenCV 纯 ASCII UI 文本断言与严格有限 JSON 清洗。
- `pinhole_reprojection.py`：3D 规范坐标轴 `E*` → 头摄 RGB 针孔 + 畸变 2D 重投影与 2×3 接触表拼图。
- `external_isolation.py`：机载安全包（`robot_safety/*.py`）防假绿隔离加载器。
- `interactive_probe.py`：离线多阶段交互验算探针。

### 2. 分阶段离线验收门禁（`stage_audits/`）
- **朝向与手眼（Stage 2.1）**：`handeye_pika_audit.py`（复用 `spatial_calibration.handeye_axxb`）、`orientation_audit.py`（复用 `robot_kinematics` 与 `embodiment_specs`）、`orientation_viz.py`、`orientation_cli.py`、`flat_pose_check.py`。
- **杠杆臂平移（Stage 2.2）**：`translation_audit.py`（复用 `robot_kinematics.four_bar_contact` 与 `embodiment_specs`）、`translation_viz.py`、`translation_cli.py`。
- **指尖原地圆弧 `SE(3)` 闭环（Stage 2.3）**：`se3_arc_audit.py`、`se3_arc_viz.py`、`se3_arc_cli.py`。
- **20D 相对动作编解码（Stage 3）**：`action_roundtrip_audit.py`、`action_parquet_checks.py`、`action_dataset_audit.py`、`action_delta_viz.py`、`action_delta_cli.py`（复用 `policy_contract` 与 `relative_pose`）。
- **20D 相对状态与重投影（Stage 4）**：`state_sequence_loader.py`、`state_gate1_invariance.py`、`state_gate2_head_fk.py`、`state_reprojection_helpers.py`、`state_gate3_reprojection.py`、`state_parquet_checks.py`、`state_gate4_dataset.py`、`state_camera_viz.py`、`state_camera_cli.py`。

Stage 4 的数据集验收按 `expected_state_format` 选择几何检查。头摄坐标系要求正深度和左右手顺序。双手相对坐标系要求左手为单位位姿，支持两路或三路相机。下方闭环仿真依赖头摄参考系和手眼外参。

### 3. 端到端闭环仿真回放（`e2e_sim/`）
- `sim_clock.py`：确定性虚拟时钟 `VirtualClock`。
- `urdf_sim_backend.py`：基于 `robot_kinematics.Bimanual7DofArmIK` 与 `ParallelFourBarGripperKinematics` 实现 `robot_safety.RobotBackend` 的 `AutolifeUrdfSimBackend`。
- `dataset_episode_loader.py` + `video_frame_decoder.py`：原始/LeRobot v3.0 episode 对齐与三路视频帧解码。
- `upstream_gates.py` + `curve_builder.py`：前置门禁、四组对照曲线量化与四元数连续性审计。
- `closed_loop_gates.py` + `preroll_executor.py` + `pipeline.py`：前置平滑过渡、`SafeMotionExecutor` 闭环步进与 `run_stage_1_to_5_e2e` 主编排。
- `rerun_blueprint.py` + `rerun_viz.py` + `svg_report.py` + `playback.py`：Rerun 3D `.rrd`、6 面板 SVG 报告与 CLI 入口。

## 常用命令与验证

```bash
PY=/home/shawn/miniconda3/envs/lerobot/bin/python
$PY verification/stage_audits/orientation_cli.py --help
$PY verification/stage_audits/translation_cli.py --help
$PY verification/stage_audits/se3_arc_cli.py --help
$PY verification/stage_audits/action_delta_cli.py --help
$PY verification/stage_audits/state_camera_cli.py --help
$PY verification/e2e_sim/playback.py --help

PYTHONPATH=. bash scripts/run_tests.sh verification
```
