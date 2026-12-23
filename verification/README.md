# `verification/` —— 离线分阶段验收门禁、端到端闭环仿真与实验产物归档

`verification/` 集中管理所有**离线验证门禁、可视化生成器、7-DOF URDF 闭环仿真回放、历史实验产物与验证报告 Notebook**。全仓 7 个核心功能包（`se3_math`、`rigid_body`、`relative_pose`、`robot_safety`、`data_pipeline`、`train`、`inference`）对本包保持 **100% 零反向依赖**；本包底层几何、运动学、相对位姿与安全控制一律复用这 7 个核心功能包，不重复实现底层算法。

---

## 目录结构与单功能模块分工

### 1. 公共支撑模块
- [`paths.py`](paths.py)：实验根目录、`assets/`、`verification/artifacts/<stage>` 与外部依赖路径单一真源。
- [`ascii_json.py`](ascii_json.py)：Rerun / OpenCV 纯 ASCII UI 文本断言与严格有限 JSON 清洗。
- [`pinhole_reprojection.py`](pinhole_reprojection.py)：3D 规范坐标轴 `E*` → 头摄 RGB 针孔 + 畸变 2D 重投影与 2×3 接触表拼图。
- [`external_isolation.py`](external_isolation.py)：外部机载安全包（`robot_safety/*.py` 与历史 `stage_5/safety_interface.py`）防假绿隔离加载器（P1-02）。

### 2. 分阶段离线验收门禁（[`stage_audits/`](stage_audits/)）
- **朝向与手眼（Stage 2.1）**：
  - `handeye_pika_audit.py`：Pika 腕摄 D405 非循环手眼 `AX=XB` 验证、静态单轴诊断与上游不确定度汇总；
  - `orientation_audit.py`：AutoLife URDF / 真机 EEF 朝向统一校验核心门禁；
  - `orientation_viz.py`：头摄 2D 三轴投影与 Rerun 3D 验证台；
  - `orientation_cli.py`：Stage 2.1 CLI 入口与公共符号导出；
  - `flat_pose_check.py`：AutoLife 310 单对反馈平伸数值核验独立 CLI。
- **杠杆臂平移（Stage 2.2）**：
  - `translation_audit.py`：AutoLife 四连杆偏移核验与 Pika 驱动二进制内置偏移反汇编检查；
  - `translation_viz.py`：四连杆开合动画、杠杆臂矢量与 Pivot 收敛 Rerun 3D 可视化；
  - `translation_cli.py`：Stage 2.2 CLI 入口。
- **指尖原地圆弧 `SE(3)` 闭环（Stage 2.3）**：
  - `se3_arc_audit.py`：绕指尖原地旋转 90° 闭环验收、群同态律与跨本体轨迹核验；
  - `se3_arc_viz.py`：闭合夹爪 STL 网格合并、Rerun 3D 圆弧动画与俯视消融 SVG 图；
  - `se3_arc_cli.py`：Stage 2.3 CLI 入口。
- **20D 相对动作编解码（Stage 3）**：
  - `action_roundtrip_audit.py`：原始轨迹对齐、无噪往返、加噪 Gram-Schmidt 抗漂移与 6 底座不变性；
  - `action_parquet_checks.py`：LeRobot Parquet 动作清单与 50 步块锚定统计量重算；
  - `action_dataset_audit.py`：LeRobot 数据集、`pika_to_lerobot_pi05.py` 与 `robot_safety` 跨端对齐总控；
  - `action_delta_viz.py` + `action_delta_cli.py`：Rerun 3D 联动、双联证明 SVG 与 CLI 入口。
- **20D 头摄相对状态与重投影（Stage 4）**：
  - `state_sequence_loader.py`：原始采集序列 int64 纳秒对齐与离线合成序列构造；
  - `state_gate1_invariance.py`：Gate 1 世界/底座 6 姿态不变性与胸前映射往返；
  - `state_gate2_head_fk.py`：Gate 2 AutoLife 前额相机光学系、真机快照零截断 FK 与 `robot_safety` 桥接核验；
  - `state_reprojection_helpers.py` + `state_gate3_reprojection.py`：Gate 3 工作空间包围盒、合成/实拍重投影与内参交叉核对；
  - `state_parquet_checks.py` + `state_gate4_dataset.py`：Gate 4 LeRobot 清单契约、统计量重算、纯 UMI 消融与四大门禁总编排；
  - `state_camera_viz.py` + `state_camera_cli.py`：纯 ASCII Rerun 3D/2D 验证台、双联工程证明 SVG 与 CLI 入口。

### 3. 端到端闭环仿真回放（[`e2e_sim/`](e2e_sim/)）
- `sim_clock.py`：确定性虚拟时钟 `VirtualClock` 与轻量数值/SE(3) 守卫；
- `urdf_sim_backend.py`：实现 `robot_safety.RobotBackend` 的原子提交 7-DOF URDF IK 仿真后端 `AutolifeUrdfSimBackend`；
- `dataset_episode_loader.py` + `video_frame_decoder.py`：原始/LeRobot v3.0 episode 严格对齐、离线合成轨迹与 AV1/MP4 三路帧解码；
- `upstream_gates.py`：前置 Stage 1–3 门禁、跨源身份绑定、块锚定窗口合成与实机初姿 FK 核验；
- `curve_builder.py`：四组对照曲线（未处理/处理后 UMI+Ego vs AutoLife）量化构造与四元数流连续性统计；
- `closed_loop_gates.py` + `preroll_executor.py` + `pipeline.py`：余弦缓动前置过渡、`SafeMotionExecutor` 闭环步进、隔帧反号压测与 `run_stage_1_to_5_e2e` 主编排；
- `rerun_blueprint.py` + `rerun_viz.py` + `svg_report.py` + `playback.py`：纯 ASCII Rerun 3D + 4-Tab 曲线 `.rrd`、6 面板 SVG 证明图与 CLI 入口。

### 4. 产物归档与测试
- [`artifacts/`](artifacts/)：`stage_1/`、`stage_2/`、`stage_3/`、`stage_4/`、`stage_5/`、`e2e/` 全部验证报告 JSON、SVG/JPG 图像、Rerun `.rrd` 与交互式 `.ipynb` 验收笔记。
- [`tests/`](tests/)：6 套完整回归单测（`test_orientation_audit.py`、`test_translation_audit.py`、`test_se3_arc_audit.py`、`test_action_delta_audit.py`、`test_state_camera_audit.py`、`test_e2e_playback.py`）。

---

## 常用命令行入口

```bash
PY=/home/shawn/miniconda3/envs/lerobot/bin/python

$PY verification/stage_audits/orientation_cli.py --help
$PY verification/stage_audits/flat_pose_check.py --help
$PY verification/stage_audits/translation_cli.py --help
$PY verification/stage_audits/se3_arc_cli.py --help
$PY verification/stage_audits/action_delta_cli.py --help
$PY verification/stage_audits/state_camera_cli.py --help
$PY verification/e2e_sim/playback.py --help

# 运行 verification 全部回归单测
bash scripts/run_tests.sh verification
```
