# π0.5 微调与 AutoLife 310 真机部署实验仓库

本仓库沉淀「**松灵 Pika 人类示教采集（UMI+Ego / 纯 UMI）→ 3D 刚体几何与桌面系 20D 状态 → LeRobot v3.0 数据处理 → π0.5 块锚定微调 → 工作站/机载推理部署 → 全阶段离线验收与闭环仿真**」全链路代码、验证产物与自动化回归测试。

全仓 16 个核心功能包按**严格四层单向无环 DAG（L0 纯算子 → L1 硬件规格与单域模块 → L2 策略契约 → L2 业务应用）**彻底解耦，物理归组为 `core/`、`embodiment/`、`policy/`、`robot_ops/` 四大纯分类目录（无 `__init__.py`，保持顶层短包名导入），并由 [`tests/architecture/test_architecture_decoupling.py`](tests/architecture/test_architecture_decoupling.py) 六道门禁自动守护零硬件污染、零重复造轮子、机载零重依赖与目录分层边界。

> 完整设计思路、数学口径说明与按角色阅读路线见文档中心 [`docs/README.md`](docs/README.md)。

---

## 设计思路与核心功能逻辑

### 核心设计思路

1. **跨本体语义统一（Pika 示教 → AutoLife 310 真机）**
   - **指尖统一系 $E^*$**：两端末端位姿与相对动作统一定义在规范指尖坐标系 $E^*$（两指闭合中心、`+X` 前/`+Y` 左/`+Z` 上），机载下发时经共轭相似变换 $T_{B \leftarrow \text{wrist}}^{\text{cmd}} = T_{B \leftarrow \text{wrist}} T_{\text{wrist} \leftarrow E^*} \Delta T_{E^*} T_{\text{wrist} \leftarrow E^*}^{-1}$ 还原为手腕指令，消除杠杆臂甩偏；旋转全程采用列优先 `rot6d`。
   - **夹爪 `1:1` 物理米口径**：主链路不做 `[0, 1]` 跨本体归一化，全程传递真实物理开口米数 `m`（Pika `0–0.0967 m`、AutoLife `0–0.0900 m` 经 4 点分段电机角标定精确换算，超 `0.0900 m` 自然饱和）。
   - **视觉对齐与档案隔离**：三路相机重映射严格区分 `pika`、`autolife_real`（实测 `live_ba`）与 `autolife_model`（仿真 `urdf_cad`），避免真机误用 CAD 外参。
2. **20D 块锚定契约：单步存储 + 实时块锚定连乘**
   - 双腕 `umi` 和三路 `umi_ego` 只使用**桌面系 20D 状态**。左右各记录相对同一桌面的 `xyz(3) + rot6d(6) + gripper_m(1)`，动作保留各手局部增量和绝对开度。
   - 导出前准备 [Pika 桌面标定](docs/policy/data_pipeline.md#桌面标定与逐帧离桌高度)。录制回放和推理另需 [AutoLife 基座系下的桌面标定](docs/policy/inference.md#机器人桌面标定)。旧状态数据需从原件重导并重新训练。
   - 数据集磁盘存单步增量，训练读窗时实时连乘为 50 步块锚定动作并注入块统计量，零侵入上游 `lerobot` 源码。
3. **四层单向 DAG、单一真源与双态安全部署**
   - 算子与硬件参数彻底剥离（`core/` 零硬件标识，配置唯一收敛至 `config/*.yaml` 与 `embodiment/embodiment_specs/`）。
   - 工作站 GPU 推理服务（重 ML 依赖）与 AutoLife 310 机载客户端（纯 NumPy、延迟导入 `rclpy`/`cv2`/`yaml`）经零 `pickle` 二进制 C2 HTTP 协议解耦；机载端通过白名单脚本扁平同步，并强制经由四重安全围栏、三道物理熔断与 `dry_run → step_confirm → closed_loop_safe` 分级放行。

### 端到端功能逻辑

```text
① 标定与示教采集      spatial_calibration / virtual_camera / gripper_mapping / init_pose_capture
   │                  桌面、手眼与夹爪标定 + Pika 起手门禁录制原始多传感器流
   ▼
② 同步导出与纯 UMI 剥离  policy/data_pipeline/ (raw_sync → pi05_export → umi_strip)
   │                  纳秒对齐/去重/双击裁剪 → 桌面系 E* 20D LeRobot v3.0 (umi_ego) → 可选无损剥离纯 umi
   ▼
③ 离线门禁与闭环仿真   robot_ops/verification/ (stage_audits + e2e_sim)
   │                  Stage 2–4 几何/状态/动作审计 + 7-DOF URDF 闭环仿真回放（验收通过再训/上机）
   ▼
④ 块锚定微调训练      policy/train/ (chunk_anchored + domain_adapt)
   │                  零 GPU 预检 → 实时 50 步 SE(3) 块连乘 + 域适应增广 → 产出权重与部署元数据
   ▼
⑤ 双端安全闭环推理     scripts/sync_to_310.sh + policy/inference/ + robot_ops/{robot_posture,robot_safety}/
                      工作站 RTX 3090 服务端 ◄── C2 二进制 HTTP / 心跳 ──► 310 机载 20 Hz 安全闭环控制
```

---

## 四层解耦架构总览（四大分类目录 → 310 扁平机载同步）

```text
┌───────────────────────────────────────────────────────────────────────────────┐
│ core/ —— L0 纯数学、运动学与空间标定算子层（核心算子 100% 零硬件身份）        │
│   [core/se3_math/] ──► [core/rigid_body/] ──► [core/relative_pose/]（上机）   │
│                              │                                                │
│                              └──► [core/robot_kinematics/]（工作站离线 URDF） │
│   [core/spatial_calibration/]（3D Pivot + Park-Martin AX=XB 求解与 CLI，离线）│
└───────────────────────────┬───────────────────────────────────────────────────┘
                            ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│ embodiment/ —— L1 硬件规格与单域模块层（单一数据真源 + config/*.yaml 驱动）   │
│   [embodiment/embodiment_specs/]（物理结构、E* 外参、解析头摄 FK，整包上机）  │
│   [embodiment/virtual_camera/]  （三路 RGB 内外参与虚拟相机重映射，核心上机） │
│   [embodiment/gripper_mapping/] （双端 1:1 物理米量程与 4 点标定，核心上机）  │
│   [embodiment/device_connect/]  （Pika 采集 + AutoLife SSH/ROS 2，子集上机）  │
└───────────────────────────┬───────────────────────────────────────────────────┘
                            ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│ policy/ —— L2 策略契约、数据管线、微调训练与双端推理                          │
│   [policy/policy_contract/]（20D 块锚定状态/动作 Schema 与编解码，整包上机）  │
│   [policy/data_pipeline/]  （raw_sync / pi05_export / umi_strip，离线）       │
│   [policy/train/]          （π0.5 20D 块锚定微调与跨本体域适应，离线）        │
│   [policy/inference/]      （workstation GPU 服务端 + shared/robot 机载端）   │
└───────────────────────────┬───────────────────────────────────────────────────┘
                            ▼
┌───────────────────────────────────┐   C2 二进制协议   ┌───────────────────────┐
│ AutoLife 310 扁平机载部署（白名单）│ ◄───────────────► │ robot_ops/            │
│   scripts/sync_to_310.sh 暂存映射 │  HTTP + 20D S/A   │   [robot_ops/         │
│   [robot_safety/]                 │                   │     robot_safety/]    │
│   [robot_posture/ 机载子集]        │                   │   [robot_ops/         │
│   [inference/ {configs,shared,    │                   │     robot_posture/]   │
│                robot}]            │                   │   [robot_ops/         │
│   [config/ 机载 4-YAML 白名单]     │                   │     verification/]    │
└───────────────────────────────────┘                   └───────────────────────┘
```

---

## 目录、职责与模块输入 / 输出（4 大分类目录 16 个包 + 配置与资产）

[`docs/`](docs/) 与 [`tests/`](tests/) 按同样四大分类目录镜像归组（跨模块文档与架构门禁保留在顶层），各模块更细粒度的输入/输出与核心变换见 [`docs/README.md`](docs/README.md)。

| 目录与说明 | 层级 / 机载 310 | 核心输入 | 核心输出 |
| :--- | :--- | :--- | :--- |
| [`core/se3_math/`](core/se3_math/) [说明](docs/core/se3_math.md) | **L0 纯算子**（整包扁平同步） | 原始数值/数组、四元数 `xyzw`/RPY/轴角/列优先 `rot6d`/$SO(3)$/$SE(3)$、单调标定节点 `(x, y)` | 校验后只读有限数组、正交 $SO(3)$/$SE(3)$ 与测地误差、互转位姿（含 9D）、分段正反插值结果 |
| [`core/rigid_body/`](core/rigid_body/) [说明](docs/core/rigid_body.md) | **L0 纯算子**（整包扁平同步） | 主体 $SE(3)$ 位姿、主体→工具固连外参 $B$、工具局部增量 $\Delta$；或串联关节规格 `SerialJointSpec` 与关节角 | 附着/拆卸后的工具或主体位姿、共轭增量 $B \Delta B^{-1}$；或末端及中间关节原点 4×4 解析 FK 位姿 |
| [`core/relative_pose/`](core/relative_pose/) [说明](docs/core/relative_pose.md) | **L0 纯算子**（整包扁平同步） | 参考系与目标 $SE(3)$ 序列、双臂 20D 单步或块锚定增量 `(K, 20)`、工具外参与细分限步阈值 | 参考系投影/双臂手间相对系 $(I_4, T_L^{-1} T_R)$、双向连乘/逆差分 20D 动作块、共轭展开轨迹与 $SE(3)$ 测地子步轨迹 |
| [`core/robot_kinematics/`](core/robot_kinematics/) [说明](docs/core/robot_kinematics.md) | **L0 纯算子**（工作站离线） | 通用 URDF 与二进制 STL 网格、上游注入的双臂 7-DOF/四连杆规格与夹爪曲线、目标双腕位姿或关节角 | URDF 连杆与相机光学系 FK、合并三角网格、解析雅可比与 DLS 7-DOF 逆解、四连杆指垫几何偏移与运动学 |
| [`core/spatial_calibration/`](core/spatial_calibration/) [说明](docs/core/spatial_calibration.md) | **L0/L1 标定**（工作站离线） | 离线位姿 JSON/目录或实时 Pika ROS 2 `PoseStamped` 球窝旋转流、双端旋转配对、指尖回退量 | 3D Pivot 平移外参与残差（RANSAC+Huber IRLS）、Park-Martin $AX=XB$ 旋转解与 24 轴置换审计、外参 JSON |
| [`embodiment/embodiment_specs/`](embodiment/embodiment_specs/) [说明](docs/embodiment/embodiment_specs.md) | **L1 硬件规格**（整包扁平同步） | 左右臂标识、指尖参考点枚举、Pika/AutoLife 位姿或躯干+颈部关节角（零磁盘 I/O） | 只读物理常数/拓扑/安全空间范围、规范指尖系 $E^*$ 外参及互转位姿、零 URDF 头摄/躯干解析 FK、IK/四连杆参数字典 |
| [`embodiment/virtual_camera/`](embodiment/virtual_camera/) [说明](docs/embodiment/virtual_camera.md) | **L1 单域模块**（核心 5 文件扁平同步） | [`config/virtual_camera.yaml`](config/virtual_camera.yaml)（或单文件标定）、设备档案（`pika`/`autolife_real`/`autolife_model`）、三路原始 RGB 帧及可选头姿 | 校验后相机配置对象、统一虚拟相机重映射后的三路 RGB 帧、重力横滚调平图像与 3D→原始像素 `(u, v)` 投影 |
| [`embodiment/gripper_mapping/`](embodiment/gripper_mapping/) [说明](docs/embodiment/gripper_mapping.md) | **L1 单域模块**（核心 3 文件扁平同步） | [`config/gripper_mapping.yaml`](config/gripper_mapping.yaml)、Pika 物理米开度（`0–0.0967 m`）或 AutoLife 电机角（`0°–360°`）/`gripper_01`、单步限幅参数 | 双端 `1:1` 物理米开口（`m`）↔ AutoLife 电机角/`gripper_01` 双向映射、限幅结果 `GripperStepClampResult` 与实机对账误差报告 |
| [`embodiment/device_connect/`](embodiment/device_connect/) [说明](docs/embodiment/device_connect.md) | **L1 设备连接**（机载 4 文件扁平同步） | Pika 本地串口/`pika_ros` ROS 2 流、AutoLife 310 IP/SSH 凭据、原厂 ROS 2 `eef_pose`/`joints_status` JSON 与待发指令载荷 | Pika 编码器开口与实时 `PoseStamped` 流、解析后的 AutoLife 双侧反馈快照、SSH 三步预检报告、线缆校验后的夹爪控制指令、UMI 遥操消息传输 |
| [`policy/policy_contract/`](policy/policy_contract/) [说明](docs/policy/policy_contract.md) | **L2 策略契约**（整包扁平同步） | 双臂 $SE(3)$ 轨迹/单帧位姿 + 物理米开度、模式（`umi_ego`/`umi`）与状态格式、已读取的元数据与块统计字典 | 规范 20D 状态与动作向量（单步↔块锚定双向转换）、AutoLife 手腕系展开目标轨迹、元数据与块样本误差 Fail-Fast 校验结果 |
| [`policy/data_pipeline/`](policy/data_pipeline/) [说明](docs/policy/data_pipeline.md) | **L2 数据管线**（工作站离线） | Pika 原始多传感器录制目录、相机/手眼/夹爪配置；或已导出的三路 `umi_ego` LeRobot v3.0 数据集 | `raw_sync` 过滤切段计划 `plan.json`、[桌面标定与双手高度](docs/policy/data_pipeline.md#桌面标定与逐帧离桌高度)、标准 LeRobot v3.0 20D 块锚定数据集（Parquet+视频+统计+部署元数据）、无损剥离的纯 `umi` 数据集与验收报告 |
| [`policy/train/`](policy/train/) [说明](docs/policy/train.md) | **L2 微调训练**（工作站离线） | LeRobot v3.0 20D 块锚定数据集、π0.5 预训练权重目录、训练超参与域适应预设（`v1`/`v2_vis_servo`/`v3_virtual_cam`） | `--dry-run-check` 零 GPU 预检报告；微调产出 `pretrained_model/` 与 `pretrained_model_ema/` 检查点及随包部署元数据 |
| [`policy/inference/`](policy/inference/) [说明](docs/policy/inference.md) | **L2 双端推理**（`configs`+`shared`+`robot` 扁平同步） | 工作站：[`workstation_pi05.yaml`](config/workstation_pi05.yaml)+微调权重+310 C2 二进制请求（三路 RGB+20D 状态）；机载：[`robot_autolife_umi_ego.yaml`](config/robot_autolife_umi_ego.yaml)+三路相机+观测+50 步动作块 | 工作站：HTTP C2 二进制 50 步 20D 动作块与 `/health` 契约；机载：经 OOD 门禁与 `robot_safety` 下发的 20 Hz 控制指令及 JSONL/RGB 遥测日志 |
| [`robot_ops/robot_safety/`](robot_ops/robot_safety/) [说明](docs/robot_ops/robot_safety.md) | **L2 机载安全**（核心 14 文件扁平同步） | 策略/CLI 局部或绝对动作（含 20D $E^*$ 动作块）、ROS 2/Mock 双腕与 7 轴关节/夹爪反馈、围栏与熔断阈值及三级执行模式 | 经 $E^*$ 共轭还原、工作空间截断、SLERP/步长限幅与净空检查后的安全控制指令及执行报告（超限触发物理熔断或急停锁存） |
| [`robot_ops/robot_posture/`](robot_ops/robot_posture/) [说明](docs/robot_ops/robot_posture.md) | **L2 位姿准备与遥操**（机载 9 文件扁平同步） | [`config/robot_posture.yaml`](config/robot_posture.yaml)、AutoLife 基座系双腕快照（如 `rollout_init_pose.json`）、URDF 或机载实时相机/关节反馈 | 离线双臂 IK/碰撞/净空核验 JSON、模型回放快照与 Rerun `.rrd` 预览、实机三路相机/夹爪对账探针报告、分步安全复位动作、[UMI 双手遥操与现场验收](docs/umi_teleop.md) |
| [`robot_ops/verification/`](robot_ops/verification/) [说明](docs/robot_ops/verification.md) | **L2 离线验收**（工作站离线） | 原始采集或 LeRobot v3.0 数据集、AutoLife URDF 与实机快照资产、各阶段标定与配置参数 | Stage 2–4 几何/状态/动作量化审计 JSON 与可视化图、7-DOF URDF 闭环仿真回放报告（JSON + 6 面板 SVG + Rerun `.rrd`，输出至 `artifacts/verification/`） |
| [`config/`](config/) | **集中配置**（机载 4-YAML 白名单） | 标定与部署超参（人工维护或标定产物回填） | 全仓唯一受管 YAML 配置：`virtual_camera.yaml`、`gripper_mapping.yaml`、`robot_posture.yaml`、`robot_autolife_umi_ego.yaml`、`workstation_pi05.yaml` |
| [`tests/`](tests/) | **自动化护栏**（工作站离线） | 全仓 16 模块源码、受管配置、合成与快照测试夹具 | 16 模块单元回归结果与 [`tests/architecture/`](tests/architecture/) 6 道解耦/机载隔离/镜像布局门禁报告 |
| [`docs/`](docs/) / [`assets/`](assets/) / `artifacts/` / [`scripts/`](scripts/) | 文档、静态资产、产物与脚本 | 模块说明、URDF/STL 与实机快照、测试与同步参数 | [文档中心](docs/README.md)与[调研笔记](docs/record.ipynb)、[静态资产](assets/)、训练/验收/回放产物、[聚合交互入口 `cli.py`、测试与 310 同步脚本](scripts/) |

为兼容历史检查点和日志读取工具，当前工作站的 `policy/train/outputs` 和 `policy/inference/rollouts` 分别链接到 `../../artifacts/train` 和 `../../artifacts/rollouts`。这两个链接仅在本地保留。AutoLife 310 机载端保持扁平目录结构，机载日志路径仍为 `inference/rollouts/`。

---

## 常用工程命令

```bash
cd "/home/shawn/Desktop/pi0.5微调实验记录"

# 0. 按四大分类聚合的统一交互终端（打开总菜单 / 直达某分类 / 直达真机推理向导 / 一键离线自检）
/home/shawn/miniconda3/envs/lerobot/bin/python scripts/cli.py
/home/shawn/miniconda3/envs/lerobot/bin/python scripts/cli.py rollout
/home/shawn/miniconda3/envs/lerobot/bin/python scripts/cli.py embodiment
/home/shawn/miniconda3/envs/lerobot/bin/python scripts/cli.py --self-check

# 直接回放一条录制轨迹（总菜单 4 → 3）。输入数据集目录，再选一条导出编号。
/home/shawn/miniconda3/envs/lerobot/bin/python scripts/cli.py trajectory_replay

# 1. 全仓回归测试 + 六道架构解耦门禁，或按模块选择（run_tests.sh 自动配置 5 项 PYTHONPATH）
bash scripts/run_tests.sh
bash scripts/run_tests.sh tests/architecture se3_math robot_safety

# Pika UMI 双手遥操离线模拟演练（详见 docs/umi_teleop.md）
PYTHONPATH=core:embodiment:policy:robot_ops /usr/bin/python3 -m robot_posture.umi_teleop

# 2. 开训前零 GPU 端到端预检（校验元数据、SE(3) 块连乘与 20D processor 往返）
/home/shawn/miniconda3/envs/lerobot/bin/python policy/train/train_pi05.py \
  --dry-run-check \
  --dataset-root /home/shawn/pika_datasets/<你的任务>_lerobot_pi05

# 3. 端到端 Stage 1→5 离线闭环回放（产出 JSON / 6 面板 SVG / Rerun 3D .rrd 至 artifacts/verification/e2e/）
PYTHONDONTWRITEBYTECODE=1 /home/shawn/miniconda3/envs/lerobot/bin/python robot_ops/verification/e2e_sim/playback.py \
  --offline-synthetic --init-pose-json assets/autolife_310/rollout_init_pose.json

# 4. AutoLife 310 机载最小运行时安全同步（工作站嵌套源 → 310 扁平目标；先 --dry-run 核对白名单清单）
bash scripts/sync_to_310.sh --dry-run
bash scripts/sync_to_310.sh

# 5. 真机实时推理（可直接跑上方 `python scripts/cli.py rollout` 交互向导，或用下方一键脚本；详见 docs/policy/inference.md）
# 终端 1（工作站 GPU 服务端）：
bash scripts/launch_real_rollout.sh server --checkpoint /path/to/finetuned_pi05/pretrained_model --device cuda:0 --port 18080
# 终端 2（按 dry -> step -> run 渐进驱动 310；$ROBOT_TABLE 为 310 本机实测桌面标定路径）：
bash scripts/launch_real_rollout.sh dry  --port 18080 --table-calibration "$ROBOT_TABLE"
bash scripts/launch_real_rollout.sh step --port 18080 --table-calibration "$ROBOT_TABLE"
bash scripts/launch_real_rollout.sh run  --port 18080 --table-calibration "$ROBOT_TABLE"
```
