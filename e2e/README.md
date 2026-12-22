# `e2e/` — Stage 1 → Stage 5 端到端闭环验证与 AutoLife 310 回放台

本模块在真实采集数据（`bottle_transfer_3camera_1` / `episode3` / LeRobot v3.0 `ep0`）或离线合成轨迹上，将 **Stage 1（同步筛选）→ Stage 2（SE(3) 指尖对齐与 4 连杆夹爪）→ Stage 3（20D 单步/块锚定动作连乘）→ Stage 4（头摄光学系 `C` 状态闭环）→ Stage 5（`SafeMotionExecutor` 闭环安全门禁）** 全链路贯通，并在 AutoLife 310 完整 3D URDF（双臂 7-DOF 阻尼最小二乘 IK + 双手 4 连杆夹爪）中量化验证四组对照曲线，产出 JSON 报告、6 面板工程证明 SVG 与纯 ASCII Rerun `.rrd` 回放台。

---

## 模块地图

| 模块 | 职责 | 核心导出符号 |
| :--- | :--- | :--- |
| [`validation.py`](validation.py) | 基于 `common.geometry` 的严格数值 / SE(3) / 单位四元数 / 纯 ASCII / JSON 校验原语 | `req_strict_int`, `req_finite_float`, `parse_finite_vec`, `validate_se3_matrix`, `se3_error`, `pose_to_se3`, `assert_pure_ascii`, `sanitize_json_strict` |
| [`kinematics.py`](kinematics.py) | AutoLife 310 全身/双臂 7-DOF 解析雅可比与阻尼最小二乘 IK、4 连杆夹爪 361 点单调运动学、实机 `rollout_init_pose.json` 严格解析（**供外部 `pika_studio` 直接复用**） | `AUTOLIFE_LEG_WAIST_JOINTS`, `Autolife7DofArmIK`, `AutolifeGripperKinematics`, `load_rollout_init_pose_json`, `DEFAULT_URDF`, `DEFAULT_INIT_POSE_JSON`, `DEFAULT_NECK_DEG` |
| [`sim_backend.py`](sim_backend.py) | 确定性虚拟时钟与实现 Stage 5 `RobotBackend` 协议的原子提交 7-DOF URDF 仿真后端 | `VirtualClock`, `AutolifeUrdfSimBackend` |
| [`dataset_loader.py`](dataset_loader.py) | `pika_to_lerobot_pi05.py` 动态加载、原始 episode 跨源同源对齐、LeRobot v3.0 manifest/Parquet 严格核验（复用 `common.contract`）、离线合成轨迹构造与 AV1 相机帧解码 | `load_pika_exporter_module`, `load_raw_episode_aligned_to_exporter`, `load_lerobot_episode_strict`, `build_synthetic_e2e_episode`, `decode_lerobot_camera_frames` |
| [`stage_checks.py`](stage_checks.py) | Stage 1→3 前置门禁核验、跨源身份绑定、SE(3) 块锚定窗口合成（复用 `common.action`）与实机初姿 FK 校核 | `verify_stage_1`, `verify_stage_2`, `verify_stage_3`, `resolve_source_identity`, `verify_init_pose_fk`, `build_chunk_anchored_window` |
| [`metrics.py`](metrics.py) | 四组对照曲线（未处理/处理后 UMI+Ego vs AutoLife）量化构造、Stage 5 四元数流连续性、前置过渡与 Stage 4/5 闭环追踪/速度/工作空间门禁评估 | `local_step_deltas`, `pearson_corr`, `verify_quat_stream_continuity`, `build_four_curve_series`, `evaluate_preroll_gate`, `evaluate_closed_loop_reports` |
| [`pipeline.py`](pipeline.py) | 余弦缓动前置过渡（preroll）、Stage 5 `SafeMotionExecutor` 闭环步进、四元数隔帧反号压力测试与 Stage 1→5 端到端主编排 | `build_preroll_step_deltas`, `run_stage_1_to_5_e2e` |
| [`rerun_viz.py`](rerun_viz.py) | 100% 纯 ASCII Rerun 3D AutoLife URDF + 三时间轴（`frame` / `dataset_time_s` / `sim_time_s`）+ 4-Tab 曲线 + 三路相机画面 `.rrd` 生成 | `generate_stage_1_to_5_rerun` |
| [`svg_report.py`](svg_report.py) | 6 面板 Stage 2–5 工程证明 SVG 渲染（精确坐标轴缩放、0 步安全、零文本碰撞） | `fmt_pct`, `generate_stage_1_to_5_svg` |
| [`playback.py`](playback.py) | CLI 参数解析、`main()` 编排入口、默认 `e2e/artifacts/` 输出路径与顶层公共符号重导出 | `build_arg_parser`, `main`, `DEFAULT_OUT_JSON`, `DEFAULT_OUT_RRD`, `DEFAULT_OUT_SVG` |
| [`__init__.py`](__init__.py) | 包级公开导出（覆盖 `e2e.kinematics`、仿真后端、闭环主流程与可视化入口） | 见 `__all__` |
| [`tests/test_playback.py`](tests/test_playback.py) | 端到端闭环、7-DOF FK/雅可比/IK、361 点夹爪单调、实机初姿篡改拦截、Parquet 严格变异、SVG 几何与 Rerun RRD 回归测试 | `pytest e2e` |

> **外部复用说明**：`pika_studio/assets/pika_ros_scripts/live_viz/host_live_viz.py` 可直接从 `e2e.kinematics`（或顶层 `e2e` / `e2e.playback`）导入 `AUTOLIFE_LEG_WAIST_JOINTS`、`Autolife7DofArmIK`、`AutolifeGripperKinematics` 与 `load_rollout_init_pose_json`，零 PyArrow / PyAV / OpenCV / Rerun / torch 依赖。

---

## 常用运行命令

### 1. 真机数据完整回放与产物生成（默认落盘至 `e2e/artifacts/`）

```bash
cd "/home/shawn/Desktop/pi0.5微调实验记录"
PYTHONDONTWRITEBYTECODE=1 /home/shawn/miniconda3/envs/lerobot/bin/python e2e/playback.py
```

### 2. 离线合成自检（零外部数据集依赖）

```bash
cd "/home/shawn/Desktop/pi0.5微调实验记录"
PYTHONDONTWRITEBYTECODE=1 /home/shawn/miniconda3/envs/lerobot/bin/python e2e/playback.py \
  --offline-synthetic \
  --ready-offset-x-m 0.0 \
  --out-json /tmp/e2e_syn_report.json \
  --out-svg /tmp/e2e_syn_proof.svg \
  --out-rrd /tmp/e2e_syn.rrd
```

### 3. 查看生成的 Rerun 3D 回放台

```bash
# 本机打开
/home/shawn/miniconda3/envs/lerobot/bin/rerun "/home/shawn/Desktop/pi0.5微调实验记录/e2e/artifacts/stage_1_to_5_e2e_autolife.rrd"

# 远程 Web 查看
/home/shawn/miniconda3/envs/lerobot/bin/rerun --serve-web --bind 0.0.0.0 --web-viewer-port 9090 --port 9876 \
  "/home/shawn/Desktop/pi0.5微调实验记录/e2e/artifacts/stage_1_to_5_e2e_autolife.rrd"
```

---

## 验收测试命令

```bash
# 单元与回归测试
cd "/home/shawn/Desktop/pi0.5微调实验记录" && \
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
  /home/shawn/miniconda3/envs/lerobot/bin/python -m pytest -W ignore e2e

# 从任意工作目录执行 CLI 冒烟测试
cd /tmp && /home/shawn/miniconda3/envs/lerobot/bin/python "/home/shawn/Desktop/pi0.5微调实验记录/e2e/playback.py" --help
```
