# Stage 4：头摄光学系 `C` 状态对齐、AutoLife URDF 胸前映射、纯 UMI 消融与 2D 视觉重投影

本阶段彻底消除 **训练侧基站系 $W$** 与 **真机侧 AutoLife 310 底座系 $B$** 之间的 `observation.state` 分布偏移（OOD）：将双端 20 维状态统一映射到**头部相机光学坐标系 `C`**（`+X` 向右、`+Y` 向下、`+Z` 沿光轴向前），同步核验纯 UMI 消融切片兼容性，并以「3D→2D 头摄视频重投影 + AutoLife URDF 胸前 3D 映射」双视图联动完成闭环验证。

- **双模型交叉只读审计状态**：已通过 **`gpt-6.3-astra (ultra)`** 与 **独立 `gemini-4-neon (xhigh)`** 四轮交叉只读终审，**双模型共同签收 `PASS`**（0 项 P1/P2 残留，全部 8 项自动化测试通过，RRD/JPEG/SVG/JSON 均独立复现一致）。
- **实拍视觉重投影签收状态**：诚实标注为 **`PENDING_DUAL_LH_RECAL`**（因 12 月 19 日 `episode3` 存在挪动双基站后的 `~45~60 px` 静态左偏且 12 月 16 日 `ego_extrinsics.yaml` RMSE 为 `8.46 px`；数学/内参/合成重投影/深度/手性均已 `PASS`，待重标双基站与手眼后一行命令复跑验证即可转绿）。

---

## 模块结构与文件清单

### 代码模块（依赖自下而上，零循环依赖，复用 `common/` 单一真源）

| 模块 | 职责 | 核心导出符号 |
| :--- | :--- | :--- |
| [`encoding.py`](encoding.py) | 手眼外参/内参加载、20D 状态编解码、AutoLife 前额相机光学系 FK、胸前映射与 2D 针孔重投影 | `load_ego_extrinsics_se3`, `load_camera_intrinsics`, `encode_pika_state_20d`, `unpack_state_20d`, `compute_autolife_head_camera_pose`, `encode_autolife_state_20d`, `encode_robot_observation_state_20d`, `map_camera_state_to_autolife_chest`, `project_canonical_axes_to_head_image`, `R_LINK_FROM_OPTICAL` |
| [`kinematics_gates.py`](kinematics_gates.py) | 原始/合成序列加载、Gate 1 6 姿态参考系不变性与胸前映射往返、Gate 2 额头光学系与真机快照零截断 FK 核验 | `verify_frame_invariance_and_roundtrip`, `verify_autolife_head_camera_and_live_snapshot` |
| [`reprojection_gate.py`](reprojection_gate.py) | 合成针孔重投影精度、内参 vs 手眼 YAML 交叉核对、2×3 接触表拼图与 Gate 3 实拍重投影/胸前安全工作空间验收 | `verify_real_episode_reprojection_and_chest_mapping` |
| [`dataset_gate.py`](dataset_gate.py) | LeRobot v3.0 Parquet 严格读取、Gate 4 `umi_ego` / `umi` 双模式契约与 `pika_to_lerobot_pi05.py` 对齐、Stage 4 四大门禁总编排 | `verify_lerobot_state_and_umi_ablation`, `verify_stage_4_state_alignment` |
| [`viz.py`](viz.py) | 100% 纯 ASCII Rerun 3D/2D 联动 `.rrd` 验证台生成与双联工程证明 SVG 绘制 | `generate_stage_4_rerun`, `generate_stage_4_proof_svg` |
| [`state_camera.py`](state_camera.py) | 薄 CLI 参数解析、`main()` 入口与全量兼容符号重导出（供 `e2e`、`inference` 与 `pika_studio` 通过 `from stage_4 import state_camera as s4` 调用） | `build_arg_parser`, `main` 及全部公共/兼容符号 |
| [`__init__.py`](__init__.py) | 包级核心公共 API 导出 | 见 `__all__` |
| [`tests/test_state_camera.py`](tests/test_state_camera.py) | Stage 4 自动化单元与负向变异回归测试（覆盖 `R_z(+90°)`、免限位 `-46.763°` FK、内参 `cy+80px`/缺块、倒置 `180°` 与 `L↔R` 手性、负深度、纯 UMI 左臂单位阵、`rot6d` 列范数、布尔统计量、浮点/倒序/交错 Parquet 索引、非 `NaN` 严格 JSON 与 SVG 零重叠） | `pytest stage_4` |

### 验收产物（`stage_4/artifacts/`）

| 产物 | 作用 |
| :--- | :--- |
| [`artifacts/stage_4_verify.ipynb`](artifacts/stage_4_verify.ipynb) | **Stage 4 完整验证报告（推荐先看）**，内嵌 SVG 双联图与 2×3 重投影网格图，汇总四大门禁与胸前工作空间实测数据 |
| [`artifacts/stage_4_report.json`](artifacts/stage_4_report.json) | Stage 4 严格 JSON 量化报告（`allow_nan=False`），记录 6 姿态不变性、真机快照 FK、`episode3` 749 帧重投影与 1,885 帧导出统计量 |
| [`artifacts/stage_4_verify.rrd`](artifacts/stage_4_verify.rrd) | **Stage 4 Rerun 3D/2D 双视图联动验证台**（AutoLife 胸前映射 + 头摄 2D 重投影视频，纯英文 ASCII，0 告警） |
| [`artifacts/images/stage_4_head_reprojection_grid.jpg`](artifacts/images/stage_4_head_reprojection_grid.jpg) | 2×3 多帧头摄 RGB 2D 重投影网格图（纯英文横幅自适应无截断） |
| [`artifacts/images/stage_4_state_alignment_proof.svg`](artifacts/images/stage_4_state_alignment_proof.svg) | 光学深度/胸前工作空间（诚实区分指尖 vs Stage 5 手腕）与 6 姿态不变性双联矢量图 |

---

## 常用运行与验收命令

```bash
# 1. 全量验收 + 生成 RRD/JPEG/SVG/JSON（默认输出至 stage_4/artifacts/）
cd "/home/shawn/Desktop/pi0.5微调实验记录" && \
  PYTHONDONTWRITEBYTECODE=1 /home/shawn/miniconda3/envs/lerobot/bin/python stage_4/state_camera.py

# 2. 显式离线合成自检（零外部数据集依赖）
cd "/home/shawn/Desktop/pi0.5微调实验记录" && \
  PYTHONDONTWRITEBYTECODE=1 /home/shawn/miniconda3/envs/lerobot/bin/python stage_4/state_camera.py \
    --offline-synthetic --skip-rerun \
    --out-report /tmp/stage_4_offline_report.json \
    --out-svg /tmp/stage_4_offline_proof.svg

# 3. 自动化单元测试与负向变异回归
cd "/home/shawn/Desktop/pi0.5微调实验记录" && \
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
  /home/shawn/miniconda3/envs/lerobot/bin/python -m pytest -W ignore stage_4

# 4. 任意工作目录下以绝对路径执行 CLI 冒烟测试
cd /tmp && /home/shawn/miniconda3/envs/lerobot/bin/python \
  "/home/shawn/Desktop/pi0.5微调实验记录/stage_4/state_camera.py" --help

# 5. 查看 Rerun 3D/2D 联动验证台
/home/shawn/miniconda3/envs/lerobot/bin/rerun \
  "/home/shawn/Desktop/pi0.5微调实验记录/stage_4/artifacts/stage_4_verify.rrd"
# 或远程网页查看：
/home/shawn/miniconda3/envs/lerobot/bin/rerun --serve-web --port 9876 --web-viewer-port 9090 \
  "/home/shawn/Desktop/pi0.5微调实验记录/stage_4/artifacts/stage_4_verify.rrd"
```

---

## 核心结果与工程备忘速览

1. **AutoLife 310 额头相机光学系锁定**
   - `rgbd_head`（`native-realsense-rs`）对应 URDF `Link_Camera_Head_Forehead`，其到 OpenCV 光学系 `C_robot`（`+X` 右 / `+Y` 下 / `+Z` 前）的精确常旋转为 **$R_{\text{link}\leftarrow C} = R_z(+90^\circ)$**（经 URDF + STL 独立实证，复用 `common.autolife.AUTOLIFE_R_LINK_FROM_OPTICAL`）；
   - 实机快照 `neck_joint_state = [+0.186°, -46.763°, -1.934°]` 略超 URDF `-45°` 软限位，免限位 FK 与机载 `head_pose` 吻合至 **`2.11e-17 m / 1.35e-14°`**；实机双手在 `C_robot` 下均位于前方 `z_C ≈ 0.82~0.87 m` 且左负右正；
   - `-25°` 工作颈角下头摄俯仰为 `-47.0°`，与 `episode3` 人类头盔中位俯仰 `-45.03°` 仅差 `2.0°`。
2. **四大门禁关键数据**
   - **门禁 1（6 姿态参考系不变性与胸前映射往返）**：最大位置误差 **`1.13e-15 m`**、旋转误差 **`1.89e-13°`**，胸前映射闭环 **`1.27e-16 m / 6.69e-15°`**；
   - **门禁 2（AutoLife 实机快照 & Stage 5 `RobotObservation`）**：`combine_feedback_to_observation` 到 20D 状态对齐误差 **`5.55e-16`（`umi_ego`） / `3.89e-16`（纯 `umi`）**；
   - **门禁 3（749 帧 `episode3` 重投影 & 胸前工作空间）**：内参交叉误差 **`0.0`**、合成重投影误差 **`1.27e-13 px`**、**`100%`** 帧满足 $z_C > 0$ 与左右手性正确；在 `-25°` 工作颈角下**指尖 `E*` `100%/100%` 入盒，Stage 5 实际限幅的手腕法兰盘为左 `100%` / 右 `73.8%`（`553/749`，`min_x = 0.0554 m < 0.15 m`）**；
   - **门禁 4（1,885 帧 LeRobot Parquet & 纯 UMI 消融）**：6 项统计量重算误差 **`0.0`**、夹爪对齐误差 **`0.0`**、双臂 $SE(3)$ 闭合误差 **`≤ 1.00e-7 m`**，纯 UMI 消融切片（`empty_cameras = 1`、`expected_state_format = "canonical_inter_hand_e_star_20d"`）及 `pika_to_lerobot_pi05.py` 双模式对齐均为 **`0.0`**。
