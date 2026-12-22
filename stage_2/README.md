# Stage 2：末端三轴朝向、刚体偏移与中立指尖 `E*` 对齐

本目录按三个递进子进度组织交付，**逐个验收通过后再推进下一子进度**：

- **Stage 2.1（已完成并放行）**：末端三轴朝向统一（$R_{\text{pika}\leftarrow E^*} = I_3$、$R_{\text{robot}\leftarrow E^*} = R_x(+90^\circ)$）。AutoLife 双腕 700/700 实机反馈与 URDF/STL 浮点级一致，四张实拍 2 孔/4 孔正反面 6/6 唯一命中 $R_x(+90^\circ)$；Pika 左腕独立 `AX=XB` `1.68° PASS`，右腕独立深度桌面法线 `1.00°`（保持 $I_3$ 显著优于补偿 `2.30°`）且近景双指前向误差 `0.23°`（新录 `episode3/5` 独立 `AX=XB` 进一步确认右腕 `2.89° / 3.38° PASS`）。
- **Stage 2.2（已完成并放行）**：末端**刚体参考点平移差距**高精度标定（AutoLife `< 0.1 mm` 已锁定；Pika 驱动二进制内置 `+172, 0, -76 mm` 已实证且 `< 1 mm` 定点旋转工具已通过 `gpt-6.3-astra ultra` 三轮签收 `PASS`）。
- **Stage 2.3（已完成并通过 `gpt-6.3-astra ultra` 三轮只读终审 `PASS`，待你验收放行 Stage 3）**：**中立指尖中心 `E*`** 4×4 `SE(3)` 外参组装与推理侧相似变换闭环验证（含「指尖原地转 90°」`6.21e-17 m` / `2.78e-17 m` 数值验收、三组消融对照、真实 `episode3` 跨本体闭环与 Rerun 91 帧零告警圆弧动画）。

---

## Stage 2.1 文件清单与逐文件说明

| 文件 / 目录 | 作用 | 常用查看 / 运行命令 |
| :--- | :--- | :--- |
| [`README.md`](README.md) | 本目录说明文档 | 查阅各文件定位与一键运行命令 |
| [`stage_2_1_verify.ipynb`](stage_2_1_verify.ipynb) | **Stage 2.1 完整验证报告（推荐先看）** | 结论先行、新手友好、每行代码带中文注释，含三轴对照图、非循环 `AX=XB` 误差对照、AutoLife URDF 验证与真实画面投影 |
| [`stage_2_1_orientation.py`](stage_2_1_orientation.py) | Stage 2.1 核心朝向对齐库与 CLI 验证工具 | `/home/shawn/miniconda3/envs/lerobot/bin/python stage_2_1_orientation.py --out-rrd stage_2_1_verify.rrd --out-json stage_2_1_report.json` |
| [`verify_autolife_flat_pose.py`](verify_autolife_flat_pose.py) | 单对反馈核验。分开判断源时间差、双腕位置与旋转、夹爪模型轴、平伸姿态。 | `python3 verify_autolife_flat_pose.py --eef-json autolife_live_snapshot_eef.json --joints-json autolife_live_snapshot_joints.json` |
| [`test_stage_2_1_orientation.py`](test_stage_2_1_orientation.py) | Stage 2.1 数学与真机快照回归测试（含位置/符号/单位/四元数/时差错误注入） | `PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /usr/bin/pytest -q -p no:cacheprovider test_stage_2_1_orientation.py -k "not pika_wrist_handeye and not pika_static_axes"` |
| [`stage_2_1_report.json`](stage_2_1_report.json) | Stage 2.1 严格 JSON 量化报告（`allow_nan=False`） | 完整记录 URDF/STL 验证、非循环 `AX=XB`、单轴诊断及上游告警 |
| [`autolife_live_snapshot_eef.json`](autolife_live_snapshot_eef.json) / [`autolife_live_snapshot_joints.json`](autolife_live_snapshot_joints.json) / [`autolife_live_verify_result.json`](autolife_live_verify_result.json) | AutoLife 310 真机（`10.1.244.50`）只读快照与核验结果（源时差 `1.95 ms`） | `python3 verify_autolife_flat_pose.py --eef-json autolife_live_snapshot_eef.json --joints-json autolife_live_snapshot_joints.json` |
| [`stage_2_1_verify.rrd`](stage_2_1_verify.rrd) | **Stage 2.1 Rerun 3D 验证台（22.7 MB，全 3 段 145 帧）** | `/home/shawn/miniconda3/envs/lerobot/bin/rerun "/home/shawn/Desktop/pi0.5微调实验记录/stage_2/stage_2_1_verify.rrd"` |
| [`images/`](images/) | 报告配套图集 | `stage_2_1_axes_concept.svg`、`stage_2_1_pika_axes_projection.jpg`、`stage_2_1_static_motion_proof.jpg`、`stage_2_1_autolife_holes_proof.png`（2孔/4孔实拍正反面实证）、`stage_2_2_lever_arm_concept.svg`、`stage_2_2_episode3_head_reproj.jpg`（`episode3` 头部投影诊断图）、`stage_2_3_se3_arc_proof.svg`（绕指尖 90° 圆弧与消融俯视图） |

---

## Stage 2.1 核心结果与验收范围

1. **松灵 Pika 端：$R_{\text{pika} \leftarrow E^*} = I_3$**
   - 底层驱动 `three_locator_node` 内部已固定右乘 `pitch=+70°, yaw=180°`（抵消背面斜支架）；
   - 独立腕部 D405 `去畸变 PnP-RANSAC + 250 Hz SLERP + Park-Martin AX=XB` 验证：
     - **左腕**：实测距 $I_3$ 仅 **`1.68°`**（中位残差 `0.83°`，奇偶/时序拆半 `0.67° / 2.26°`，全 24 轴置换裕度 `+86.9°`）→ **`PASS`**；
     - **右腕**：实测距 $I_3$ **`6.85°`**（中位残差 `1.21°`，全 24 轴置换裕度 `+77.4°`）；独立深度桌面法线复核（319 帧）显示**保持 $I_3$ 跨段中位误差仅 `1.00°`**，强行施加 `6.85°` 补偿反恶化至 `2.30°`，近景双指前向误差仅 `0.23°` → **维持 $I_3$、不加偏置补偿**；
   - 反循环回归检验：人为注入 `+15°` 俯仰误差会被独立验证立即抓出拒绝。
2. **AutoLife 310 端：$R_{\text{robot} \leftarrow E^*} = R_x(+90^\circ)$（URDF + 真机 + 实拍闭环）**
   - 机载与本地 `robot_v2_2.urdf` 及 4 个手指 STL 网格 SHA-256 逐字节一致，零假设几何推导误差仅 `0.0352°`（左）/ `0.0001°`（右）；
   - **真机只读复核**：700/700 对 7 轴非零实机反馈与 URDF FK 误差 `< 1e-13° / 1e-12 mm`（源时差中位 `1.91 ms`）；**四张实拍复核**通过连接板正面 2 孔 / 背面 4 孔非对称结构 6/6 唯一命中 $R_x(+90^\circ)$（反号 $R_x(-90^\circ)$ 为 0/6）；
   - **后续阶段需牢记的真机发现**：`/topic_arm_whole_body_and_gripper_current_joints_status_0_310` 实测单位为**度（deg）**（仓库文档写弧度有误，Stage 5 必防）；颈部俯仰反馈 `-46.763°` 略低于 URDF 下限 `-45.000°`（Stage 4 头部外参留意）。

---

## Stage 2.2 文件清单与逐文件说明（已通过 `gpt-6.3-astra ultra` 三轮签收 PASS）

| 文件 / 目录 | 作用 | 常用查看 / 运行命令 |
| :--- | :--- | :--- |
| [`stage_2_2_verify.ipynb`](stage_2_2_verify.ipynb) | **Stage 2.2 完整验证报告（推荐先看）** | 结论先行、新手友好、100% 逐行中文注释，含双端刚体平移对照图、AutoLife 三口径与四连杆回缩曲线、Pika 求解器抗跳变/抗滑移压力对照 |
| [`stage_2_2_translation.py`](stage_2_2_translation.py) | Stage 2.2 核心刚体平移精算库与 CLI | `/home/shawn/miniconda3/envs/lerobot/bin/python stage_2_2_translation.py`（支持 `--pika-pivot-left/--pika-pivot-right` 接入实机定点旋转） |
| [`calibrate_pika_pivot.py`](calibrate_pika_pivot.py) | **松灵 Pika `< 1 mm` 3D 定点旋转标定独立工具** | 实时：`python3 calibrate_pika_pivot.py --side left --live --duration 15 --save-raw pika_pivot_left_raw.json --out-json pika_pivot_left.json`<br>离线：`python3 calibrate_pika_pivot.py --side left --pose-dir <ep>/localization/pose/pika_l` |
| [`test_stage_2_2_translation.py`](test_stage_2_2_translation.py) | Stage 2.2 自动化单元测试与变异回归测试（8 项全过） | `PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /usr/bin/pytest -v -p no:cacheprovider test_stage_2_2_translation.py` |
| [`stage_2_2_report.json`](stage_2_2_report.json) | Stage 2.2 严格 JSON 量化报告（`allow_nan=False`） | 完整记录 AutoLife 三口径向量、SHA-256 核验、四连杆 0~90 mm 曲线、Pika 驱动实证与仿真基准 |
| [`stage_2_2_verify.rrd`](stage_2_2_verify.rrd) | **Rerun 3D 交互式验证台（14.4 MB，90 帧）** | `/home/shawn/miniconda3/envs/lerobot/bin/rerun "/home/shawn/Desktop/pi0.5微调实验记录/stage_2/stage_2_2_verify.rrd"` |
| [`images/stage_2_2_lever_arm_concept.svg`](images/stage_2_2_lever_arm_concept.svg) | 双端刚体平移与侧偏/四连杆对照矢量图 | 嵌入于 `stage_2_2_verify.ipynb` |

### Stage 2.2 核心结果速览

1. **AutoLife 310 端：$t_{\text{robot}\leftarrow E^*}$ 已锁定至 `< 0.1 mm`（机载同源 SHA-256 URDF + STL）**
   - 推荐默认 **闭合接触面中心 `pad_bbox_center`**（距最前端后退 `12.500 mm`）：
     - 左臂（手腕系）：**`[+229.074, -0.156, -30.347] mm`**（规范方向：前 `+229.074`、左 `-30.347`、上 `+0.156`）
     - 右臂（手腕系）：**`[+229.080, 0.000, -30.350] mm`**（规范方向：前 `+229.080`、左 `-30.350`、上 `0.000`）
     - 闭合最前端 `distal_tip` 为 `+241.580 mm`；左右臂对称差仅 **`0.156 mm`**；
   - **必须补偿的 `-30.350 mm` 恒定侧偏**：若忽略该侧向偏心，绕指尖转 $90^\circ$ 将产生 **`42.92 mm`** 甩偏（忽略整段杠杆臂甩偏高达 **`326.8 mm`**）；
   - **四连杆开合前向回缩**：`0 mm → 45 mm` 仅回缩 `-3.27 mm`，满开 `90 mm` 回缩 `-18.09 mm`。
2. **松灵 Pika 端：$t_{\text{pika}\leftarrow E^*}$ 二进制实证 + `< 1 mm` 定点旋转工具就绪**
   - `three_locator_node` 已在底层依次右乘 `M_rot(0,+70°,180°)` 与 `M_trans(+172.0, 0.0, -76.0) mm`（标称已指向指尖，**切勿重复加 `+172 mm`**）；直线导轨开合前向回缩恒为 `0.00 mm`；
   - 实机残余平移向量可通过 [calibrate_pika_pivot.py](calibrate_pika_pivot.py) 做 15 秒定点旋转直接标定至 `< 1 mm`（含 RANSAC 抗大跳变、3×3 Schur 补 Huber IRLS、5~6 窗往返滑移拦截与元数据防误用）。

---

## Stage 2.3 文件清单与逐文件说明（已通过 `gpt-6.3-astra ultra` 三轮签收 PASS）

| 文件 / 目录 | 作用 | 常用查看 / 运行命令 |
| :--- | :--- | :--- |
| [`stage_2_3_verify.ipynb`](stage_2_3_verify.ipynb) | **Stage 2.3 完整验证报告（推荐先看）** | 结论先行、100% 逐行中文注释、0 报错 / 0 stderr，含双端 4×4 外参汇总、俯视圆弧与三组消融矢量图、群同态律及 `episode3` 跨本体闭环表 |
| [`stage_2_3_se3_alignment.py`](stage_2_3_se3_alignment.py) | **Stage 2.3 核心 $SE(3)$ 对齐与推理相似变换库 + CLI** | `/home/shawn/miniconda3/envs/lerobot/bin/python stage_2_3_se3_alignment.py`（支持 `--reference` 及 `--pika-pivot-{left,right}` 接入实机 Pivot 报告并严格校验参考点一致） |
| [`test_stage_2_3_se3_alignment.py`](test_stage_2_3_se3_alignment.py) | Stage 2.3 自动化单元与回归测试（含闭合网格间隙、参考点错配、SVG 零碰撞与 Rerun 校验） | `PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /usr/bin/pytest -v -p no:cacheprovider test_stage_2_3_se3_alignment.py` |
| [`stage_2_3_report.json`](stage_2_3_report.json) | Stage 2.3 严格 JSON 量化报告（`allow_nan=False`） | 完整记录常量与实时 URDF 一致性、双臂三轴/多姿态 90° 旋转指标、三组消融误差、群复合/可逆律及 `episode3` 跨本体验证 |
| [`stage_2_3_verify.rrd`](stage_2_3_verify.rrd) | **Stage 2.3 Rerun 3D 交互式圆弧验证台（18.5 MB，91 帧，0 告警）** | `/home/shawn/miniconda3/envs/lerobot/bin/rerun "/home/shawn/Desktop/pi0.5微调实验记录/stage_2/stage_2_3_verify.rrd"` |
| [`images/stage_2_3_se3_arc_proof.svg`](images/stage_2_3_se3_arc_proof.svg) | 绕指尖原地转 90° 俯视圆弧与三组消融对照矢量图 | 嵌入于 `stage_2_3_verify.ipynb` |

### Stage 2.3 核心结果速览

1. **推理侧核心相似变换公式**：
   $$T_{B \leftarrow \text{robot}}^{\text{cmd}} = T_{B \leftarrow \text{robot}}(t) \cdot T_{\text{robot} \leftarrow E^*} \cdot \Delta T_{E^*} \cdot T_{\text{robot} \leftarrow E^*}^{-1}$$
2. **绕指尖原地旋转 $90^\circ$ 数值门禁（要求 `< 1e-6 m`）**：
   - 左右臂在平伸 `q_reach`、零位 `q_zero` 及任意 3D 基座姿态下，绕 `+Z/+Y/+X` 三正交轴旋转 $90^\circ$ 的最大指尖位置误差仅 **`6.21e-17 m`（左）/ `2.78e-17 m`（右）**，手腕严格沿半径 **`231.08 mm`**、弦长 **`326.80 mm`** 的平面圆弧移动；
   - **三组消融定量对照（右手绕 `+Z_E*` 转 $90^\circ$）**：
     - 完整 Stage 2.3 对齐：指尖误差 **`2.78e-17 m`**，朝向误差 **`0.0000°`**（PASS）；
     - 漏掉 `-30.35 mm` 侧偏：指尖甩偏 **`42.92 mm`**；
     - 仅做旋转对齐（$t = 0$）：指尖甩偏 **`326.80 mm`**；
     - 完全不对齐（$T = I_4$）：指尖甩偏 **`323.97 mm`** 且绕错轴产生 **`120.0°`** $SO(3)$ 朝向误差；
3. **跨本体实测闭环与 Rerun 验证**：
   - 以新录 `bottle_transfer_3camera_1/episode3` 双手 10 段真实位姿变化驱动 AutoLife 相似变换（同时验证标称零平移与非零 `[+20, -15, +10] mm` Pika 杠杆臂），局部运动等价误差 `< 1e-15 m`；
   - Rerun 3D 验证台经 `gpt-6.3-astra ultra` 逐帧核验：**91 帧零重复帧/零缺变换告警**，第 0 帧静态底座闭合夹爪与动态对齐夹爪网格重合至 **`0.143 µm`**。
