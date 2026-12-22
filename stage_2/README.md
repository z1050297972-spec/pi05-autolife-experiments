# Stage 2：末端三轴朝向、刚体偏移与中立指尖 `E*` 对齐

本目录按三个递进子进度组织交付，**逐个验收通过后再推进下一子进度**：

- **Stage 2.1（已完成并放行）**：末端三轴朝向统一（$R_{\text{pika}\leftarrow E^*} = I_3$、$R_{\text{robot}\leftarrow E^*} = R_x(+90^\circ)$）。AutoLife 双腕 700/700 实机反馈与 URDF/STL 浮点级一致，四张实拍 2 孔/4 孔正反面 6/6 唯一命中 $R_x(+90^\circ)$；Pika 左腕独立 `AX=XB` `1.68° PASS`，右腕独立深度桌面法线 `1.00°`（保持 $I_3$ 显著优于补偿 `2.30°`）且近景双指前向误差 `0.23°`（新录 `episode3/5` 独立 `AX=XB` 进一步确认右腕 `2.89° / 3.38° PASS`）。
- **Stage 2.2（已完成并放行）**：末端**刚体参考点平移差距**高精度标定（AutoLife `< 0.1 mm` 已锁定；Pika 驱动二进制内置 `+172, 0, -76 mm` 已实证且 `< 1 mm` 定点旋转工具已通过 `gpt-6.3-astra ultra` 三轮签收 `PASS`）。
- **Stage 2.3（已完成并通过 `gpt-6.3-astra ultra` 三轮只读终审 `PASS`）**：**中立指尖中心 `E*`** 4×4 `SE(3)` 外参组装与推理侧相似变换闭环验证（含「指尖原地转 90°」`6.21e-17 m` / `2.78e-17 m` 数值验收、三组消融对照、真实 `episode3` 跨本体闭环与 Rerun 91 帧零告警圆弧动画）。

---

## 模块地图（代码与门面结构）

下游 `stage_4`、`e2e` 与外部可视化通过 3 个稳定门面模块（`stage_2.orientation`、`stage_2.translation`、`stage_2.se3_alignment`）访问全部公共函数与常量；底层按职责拆分为单一职责子模块：

| 模块 | 所属子进度 | 职责 |
| :--- | :--- | :--- |
| [`urdf_kinematics.py`](urdf_kinematics.py) | 公共底层 | URDF 运动学树解析（含 `<mimic>` 传播 FK）与二进制 STL 顶点/三角面片读取 |
| [`canonical_frames.py`](canonical_frames.py) | 公共底层（零环叶子） | 规范朝向系 `E*` 常量、基础旋转正逆变换与 Stage 2 严格 `SO(3)` 原语（`rotmat_to_quat_xyzw` / `_rotmat_to_rotvec`） |
| [`gripper_geometry.py`](gripper_geometry.py) | Stage 2.2（零环叶子） | AutoLife 四连杆平行夹爪接触面几何、开度二分与 `t_{robot<-E*}` 提取（供 `translation` / `translation_viz` / `se3_viz` 共享） |
| [`orientation.py`](orientation.py) | Stage 2.1（门面 + CLI） | AutoLife URDF 朝向与真机 EEF 反馈校验、`main()` 入口与完整门面重导出 |
| [`axxb_handeye.py`](axxb_handeye.py) | Stage 2.1 | Pika 腕部 D405 非循环 Park-Martin `AX=XB` 手眼求解、静态单轴窗口诊断与 Stage 1 上游不确定度汇总 |
| [`orientation_viz.py`](orientation_viz.py) | Stage 2.1 | 头摄 RGB 2D 规范三轴投影绘制与 Stage 2.1 Rerun 3D 验证台生成 |
| [`flat_pose_check.py`](flat_pose_check.py) | Stage 2.1（独立 CLI） | AutoLife 310 单对 EEF/关节反馈平伸数值核验与实时 ROS 2 订阅工具 |
| [`translation.py`](translation.py) | Stage 2.2（门面 + CLI） | Pika 驱动二进制偏移核查、`main()` 入口与完整门面重导出 |
| [`pivot_solver.py`](pivot_solver.py) | Stage 2.2 | Pika 3D 定点旋转 RANSAC + 3×3 Schur 补 Huber IRLS 求解、位姿目录/捕捉 JSON 加载与仿真基准 |
| [`translation_viz.py`](translation_viz.py) | Stage 2.2 | Stage 2.2 AutoLife 四连杆夹爪开合动画、杠杆臂与 Pivot 收敛 Rerun 3D 可视化 |
| [`pivot_calibration.py`](pivot_calibration.py) | Stage 2.2（独立 CLI） | 松灵 Pika `< 1 mm` 3D 定点旋转离线/实时 ROS 2 标定工具 |
| [`se3_transforms.py`](se3_transforms.py) | Stage 2.3 | 严格 `SE(3)` 原语、双端 4×4 外参组装（含 Pivot JSON 校验）与推理侧 `SE(3)` 相似变换 |
| [`se3_viz.py`](se3_viz.py) | Stage 2.3 | 闭合夹爪 STL 网格合并、Stage 2.3 Rerun 3D 圆弧动画与俯视消融证明 SVG 图生成 |
| [`se3_alignment.py`](se3_alignment.py) | Stage 2.3（门面 + CLI） | 绕指尖原地旋转 90° 闭环验收、群同态律与跨本体轨迹核验、`main()` 入口与完整门面重导出 |

---

## 常用运行与验收命令

在实验根目录 `/home/shawn/Desktop/pi0.5微调实验记录` 下执行（所有 CLI 脚本亦支持从任意工作目录直接调用）：

- **全部 Stage 2 单元测试**：
  ```bash
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
    /home/shawn/miniconda3/envs/lerobot/bin/python -m pytest -W ignore stage_2
  ```
- **Stage 2.1 朝向验证 + Rerun**：
  ```bash
  /home/shawn/miniconda3/envs/lerobot/bin/python stage_2/orientation.py \
    --out-rrd stage_2/artifacts/stage_2_1_verify.rrd \
    --out-json stage_2/artifacts/stage_2_1_report.json
  ```
- **AutoLife 310 真机单对快照平伸核验**：
  ```bash
  python3 stage_2/flat_pose_check.py \
    --eef-json assets/autolife_310/live_snapshot_eef.json \
    --joints-json assets/autolife_310/live_snapshot_joints.json
  ```
- **Stage 2.2 刚体平移标定 + Rerun**：
  ```bash
  /home/shawn/miniconda3/envs/lerobot/bin/python stage_2/translation.py
  ```
- **松灵 Pika `< 1 mm` 3D 定点旋转标定**：
  ```bash
  # 实时订阅 ROS 2
  python3 stage_2/pivot_calibration.py --side left --live --duration 15 \
    --save-raw pika_pivot_left_raw.json --out-json pika_pivot_left.json
  # 离线读取目录
  python3 stage_2/pivot_calibration.py --side left --pose-dir <ep>/localization/pose/pika_l
  ```
- **Stage 2.3 `SE(3)` 闭环与圆弧验证 + Rerun**：
  ```bash
  /home/shawn/miniconda3/envs/lerobot/bin/python stage_2/se3_alignment.py
  ```

---

## 产物与测试文件清单

| 文件 / 目录 | 作用 |
| :--- | :--- |
| [`tests/test_orientation.py`](tests/test_orientation.py) | Stage 2.1 数学、URDF mimic、非循环 `AX=XB` 与真机快照回归测试 |
| [`tests/test_translation.py`](tests/test_translation.py) | Stage 2.2 URDF+STL 平移、Pika 驱动反汇编与 Pivot 求解器抗跳变/滑移回归测试 |
| [`tests/test_se3_alignment.py`](tests/test_se3_alignment.py) | Stage 2.3 `SE(3)` 原语、绕指尖 90° 旋转、消融对照、闭合网格与 SVG/Rerun 回归测试 |
| [`artifacts/stage_2_1_verify.ipynb`](artifacts/stage_2_1_verify.ipynb) / [`stage_2_1_report.json`](artifacts/stage_2_1_report.json) / [`stage_2_1_verify.rrd`](artifacts/stage_2_1_verify.rrd) | Stage 2.1 报告、严格 JSON 量化结果与 Rerun 3D 验证台 |
| [`artifacts/stage_2_2_verify.ipynb`](artifacts/stage_2_2_verify.ipynb) / [`stage_2_2_report.json`](artifacts/stage_2_2_report.json) / [`stage_2_2_verify.rrd`](artifacts/stage_2_2_verify.rrd) | Stage 2.2 报告、严格 JSON 量化结果与 Rerun 3D 验证台 |
| [`artifacts/stage_2_3_verify.ipynb`](artifacts/stage_2_3_verify.ipynb) / [`stage_2_3_report.json`](artifacts/stage_2_3_report.json) / [`stage_2_3_verify.rrd`](artifacts/stage_2_3_verify.rrd) | Stage 2.3 报告、严格 JSON 量化结果与 Rerun 3D 圆弧验证台 |
| [`artifacts/images/`](artifacts/images/) | 各子阶段报告配套配图与证明矢量图 |

---

## 核心结果速览

### Stage 2.1（朝向统一）
1. **松灵 Pika 端：$R_{\text{pika} \leftarrow E^*} = I_3$**
   - 底层驱动 `three_locator_node` 内部已固定右乘 `pitch=+70°, yaw=180°`；
   - 左腕独立 `AX=XB` 距 $I_3$ 仅 **`1.68°`**（中位残差 `0.83°`，全 24 轴置换裕度 `+86.9°`）→ **`PASS`**；
   - 右腕独立深度桌面法线复核保持 $I_3$ 仅 `1.00°`，近景双指前向误差 `0.23°` → **维持 $I_3$、不加偏置补偿**。
2. **AutoLife 310 端：$R_{\text{robot} \leftarrow E^*} = R_x(+90^\circ)$**
   - URDF/STL 机载同源 SHA-256 逐字节一致，零假设几何推导误差仅 `0.0352°`（左）/ `0.0001°`（右）；
   - 700/700 对真机实测反馈与 URDF FK 误差 `< 1e-13° / 1e-12 mm`，四张实拍 2 孔/4 孔 6/6 唯一命中 $R_x(+90^\circ)$；
   - 关节状态话题实测单位为**度（deg）**，颈部俯仰反馈可达 `-46.763°`（略低于 URDF 下限 `-45°`）。

### Stage 2.2（刚体平移）
1. **AutoLife 310 端（`pad_bbox_center`，距最前端后退 `12.500 mm`）**：
   - 左臂（手腕系）：**`[+229.074, -0.156, -30.347] mm`**
   - 右臂（手腕系）：**`[+229.080, 0.000, -30.350] mm`**
   - 忽略 `-30.350 mm` 侧偏绕指尖转 $90^\circ$ 将产生 **`42.92 mm`** 甩偏；四连杆张开 `0 → 45 → 90 mm` 前向回缩 `-3.27 → -18.09 mm`。
2. **松灵 Pika 端**：
   - `three_locator_node` 已内置 `M_rot(0,+70°,180°) @ M_trans(+172.0, 0.0, -76.0) mm`（标称指向指尖，**切勿重复加 `+172 mm`**）；直线导轨回缩恒为 `0.00 mm`。

### Stage 2.3（`SE(3)` 组装与相似变换）
1. **推理侧核心相似变换公式**：
   $$T_{B \leftarrow \text{robot}}^{\text{cmd}} = T_{B \leftarrow \text{robot}}(t) \cdot T_{\text{robot} \leftarrow E^*} \cdot \Delta T_{E^*} \cdot T_{\text{robot} \leftarrow E^*}^{-1}$$
2. **绕指尖原地旋转 $90^\circ$ 数值门禁（要求 `< 1e-6 m`）**：
   - 最大指尖位置误差仅 **`6.21e-17 m`（左）/ `2.78e-17 m`（右）**，手腕沿半径 **`231.08 mm`**、弦长 **`326.80 mm`** 平面圆弧移动；
   - 消融对照：漏侧偏甩偏 **`42.92 mm`**、仅旋转无平移甩偏 **`326.80 mm`**、完全不对齐甩偏 **`323.97 mm` / `120.0°`**。
