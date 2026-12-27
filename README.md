# π0.5 微调与 AutoLife 310 真机部署实验仓库

本仓库沉淀「**松灵 Pika 人类示教采集（UMI+Ego / 纯 UMI）→ 3D 刚体几何与 20D 相对坐标统一 → LeRobot v3.0 数据处理 → 方案 A π0.5 微调 → 工作站/机载推理部署 → 全阶段离线验收与闭环仿真**」全链路代码、验证产物与自动化回归测试。

全仓 17 个顶层代码包按**严格四层单向无环 DAG（L0 纯算子 → L1 硬件规格与单域模块 → L2 策略契约 → L2 业务应用）**彻底解耦，并由 [`tests/architecture/test_architecture_decoupling.py`](tests/architecture/test_architecture_decoupling.py) 自动守护零硬件污染、零重复造轮子与机载零重依赖边界。

---

## 四层解耦架构总览

```text
┌───────────────────────────────────────────────────────────────────────────────┐
│ L0 纯数学与运动学算子层（100% 零硬件身份 / 零业务词汇）                         │
│   [se3_math/]  ──►  [rigid_body/]  ──►  [relative_pose/]   （整包随 310 同步）│
│                           │                                                   │
│                           └──────────►  [robot_kinematics/]（工作站离线 URDF） │
└───────────────────────────┬───────────────────────────────────────────────────┘
                            ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│ L1 硬件规格、空间标定与单域模块层（单一数据真源 + config/*.yaml 集中驱动）      │
│   [embodiment_specs/]（Pika / AutoLife 物理结构、E* 外参、解析头摄 FK，整包上机）│
│   [virtual_camera/]  （三路 RGB 内外参与虚拟相机重映射，整包上机）              │
│   [gripper_mapping/] （双端 1:1 物理米量程与 4 点标定，核心 3 文件上机）        │
│   [device_connect/]  （Pika 串口/ROS + AutoLife SSH/ROS 2 协议，机载子集上机） │
│   [spatial_calibration/]（3D Pivot + Park-Martin AX=XB 求解器与 CLI，离线）   │
└───────────────────────────┬───────────────────────────────────────────────────┘
                            ▼
┌───────────────────────────────────────────────────────────────────────────────┐
│ L2 策略协议契约层                                                              │
│   [policy_contract/] （方案 A 20D 状态/动作 Schema 与双端轨迹编解码，整包上机） │
└───────────────────────────┬───────────────────────────────────────────────────┘
                            ▼
┌───────────────────────────────────┐   C2 二进制协议   ┌───────────────────────┐
│ AutoLife 310 机载运行时（白名单）  │ ◄───────────────► │ 工作站训练、推理与验收 │
│   [robot_safety/]                 │  HTTP + 20D S/A   │   [data_pipeline/]    │
│   [robot_posture/ 机载子集]        │                   │   [train/]            │
│   [inference/ {configs,shared,    │                   │   [inference/         │
│                robot}]            │                   │     workstation/]     │
│   [config/ 机载 4-YAML 白名单]     │                   │   [verification/]     │
│                                   │                   │   [studio/]           │
└───────────────────────────────────┘                   └───────────────────────┘
```

---

## 目录与职责（17 个代码模块 + 配置与资产）

按模块名可在 [`docs/`](docs/) 查阅说明，在 [`tests/`](tests/) 运行单元回归与架构门禁测试。

| 目录与说明 | 层级 / 机载 310 | 定位与核心内容 |
| :--- | :--- | :--- |
| [`se3_math/`](se3_math/) [说明](docs/se3_math.md) | **L0 纯算子**（整包同步） | 全仓唯一数值/类型校验（`validators`）、单调分段线性插值（`MonotonicPiecewiseLinear1D`）、光学系↔FLU 旋转、四元数/欧拉角/轴角/列优先 `rot6d`、$SO(3)/SE(3)$ |
| [`rigid_body/`](rigid_body/) [说明](docs/rigid_body.md) | **L0 纯算子**（整包同步） | 通用刚体远端附着/拆卸/共轭增量变换（`attachment.py`）、通用串联关节链解析正运动学（`serial_chain.py`） |
| [`relative_pose/`](relative_pose/) [说明](docs/relative_pose.md) | **L0 纯算子**（整包同步） | 局部相对 $\Delta T$、参考系投影与双臂消元、20D 单步↔块锚定 $SE(3)$ 连乘/逆差分、工具增量轨迹展开、局部 $SE(3)$ 测地子步细分 |
| [`robot_kinematics/`](robot_kinematics/) [说明](docs/robot_kinematics.md) | **L0 纯算子**（工作站离线） | 二进制 STL 网格、通用 URDF 运动学树、参数化双臂 7-DOF 解析雅可比与 DLS IK（`Bimanual7DofArmIK`）、平行四连杆接触面提取与运动学 |
| [`spatial_calibration/`](spatial_calibration/) [说明](docs/spatial_calibration.md) | **L0/L1 标定**（工作站离线） | 球窝 3D Pivot RANSAC+Huber IRLS 求解器、Park-Martin $AX=XB$ 手眼旋转求解器、位姿采集 JSON IO、`pivot_cli.py` 与 `interactive_cli.py` |
| [`embodiment_specs/`](embodiment_specs/) [说明](docs/embodiment_specs.md) | **L1 硬件规格**（整包同步） | Pika 与 AutoLife 310 只读物理结构常数、连杆/关节拓扑、规范指尖系 $E^*$ 外参唯一真源与零 URDF 解析头摄/躯干 FK（零磁盘 I/O） |
| [`virtual_camera/`](virtual_camera/) [说明](docs/virtual_camera.md) | **L1 单域模块**（核心 5 文件同步） | 三路 RGB 相机内外参（[`config/virtual_camera.yaml`](config/virtual_camera.yaml)）、传统单文件标定 IO（`legacy_io.py`）、统一虚拟相机重映射与离线 `interactive_cli.py` |
| [`gripper_mapping/`](gripper_mapping/) [说明](docs/gripper_mapping.md) | **L1 单域模块**（核心 3 文件同步） | Pika `0–0.0967 m` 与 AutoLife `0–0.0900 m` 1:1 物理量程及 4 点分段电机角标定（[`config/gripper_mapping.yaml`](config/gripper_mapping.yaml)）、工作站 `live_tester` / `interactive_cli` |
| [`device_connect/`](device_connect/) [说明](docs/device_connect.md) | **L1 设备连接**（机载 3 文件同步） | AutoLife 原厂 ROS 2 JSON 线缆协议（`autolife_ros2_protocol.py`）、机载夹爪流代理（`onboard_gripper_agent.py`）、310 SSH 预检、Pika 串口/ROS 2 采集与 `interactive_cli.py` |
| [`policy_contract/`](policy_contract/) [说明](docs/policy_contract.md) | **L2 策略契约**（整包同步） | 方案 A 20D 状态/动作 Schema 常量、相机特征映射与 Pika / AutoLife 双端轨迹↔20D 向量编解码（`schema_20d.py`, `codec_20d.py`） |
| [`robot_safety/`](robot_safety/) [说明](docs/robot_safety.md) | **L2 机载安全**（核心 14 文件同步） | AutoLife 310 四重安全围栏、三道物理熔断、动作语义适配器、延迟加载 `rclpy` 的 `Ros2RobotBackend` / `SafeMotionExecutor` 与离线 `interactive_cli.py` |
| [`robot_posture/`](robot_posture/) [说明](docs/robot_posture.md) | **L2 位姿准备**（机载 6 文件同步） | 固定双腕目标安全执行、AutoLife 快照离线核验、三路相机与夹爪探针、URDF 碰撞检查和 Rerun 预览 |
| [`data_pipeline/`](data_pipeline/) [说明](docs/data_pipeline.md) | **L2 数据管线**（工作站离线） | `raw_sync/`（多传感器纳秒对齐与切段）、[桌面标定与双手高度](docs/data_pipeline.md#桌面标定与逐帧离桌高度)、`pi05_export/`（LeRobot v3.0 导出）、`umi_strip/`（三路→纯 UMI 无损剥离与自包含契约验收）、`interactive_cli.py` |
| [`train/`](train/) [说明](docs/train.md) | **L2 微调训练**（工作站离线） | 方案 A π0.5 微调包装（`scheme_a/` 实时 $SE(3)$ 块锚定连乘、分位数统计注入、零 GPU 预检）、跨本体域适应增广（`domain_adapt/`）与 `interactive_cli.py` |
| [`inference/`](inference/) [说明](docs/inference.md) | **L2 双端推理**（`configs`+`shared`+`robot` 同步） | 工作站 GPU 服务端（`workstation/`）、AutoLife 310 机载客户端（`robot/`）、C2 二进制协议（`shared/`）、配置加载器（`configs/`）与离线 `interactive_cli.py` |
| [`verification/`](verification/) [说明](docs/verification.md) | **L2 离线验收**（工作站离线） | 分阶段几何/状态/动作门禁审计（`stage_audits/`）、AutoLife 7-DOF URDF 端到端闭环仿真（`e2e_sim/`）与 `interactive_probe.py`（零反向被依赖） |
| [`studio/`](studio/) [说明](docs/studio.md) | **L2 控制台**（工作站离线） | 本地 Web 工作台与 Tauri v2 桌面端（`backend/`、`frontend/`、`src-tauri/`，独立零侵入业务包） |
| [`config/`](config/) | **集中配置**（机载 4-YAML 白名单） | 全仓唯一受管 YAML 目录：`virtual_camera.yaml`、`gripper_mapping.yaml`、`robot_posture.yaml`、`robot_autolife_umi_ego.yaml`、`workstation_pi05.yaml` |
| [`tests/`](tests/) | **自动化护栏**（工作站离线） | 17 模块单元测试与 [`tests/architecture/`](tests/architecture/) 五道全仓解耦/防重复造轮子/机载隔离门禁 |
| [`docs/`](docs/) / [`assets/`](assets/) / `artifacts/` / [`scripts/`](scripts/) | 文档、静态资产、产物与脚本 | 模块架构说明与[调研笔记](docs/record.ipynb)、[URDF/快照资产](assets/)、训练/验收产物、[统一测试与 310 同步脚本](scripts/) |

为兼容历史检查点和日志读取工具，当前工作站的 `train/outputs` 和 `inference/rollouts` 分别链接到 `artifacts/train` 和 `artifacts/rollouts`。这两个链接仅在本地保留。310 机载日志路径仍为 `inference/rollouts/`。

---

## 常用工程命令

```bash
cd "/home/shawn/Desktop/pi0.5微调实验记录"

# 1. 全仓回归测试 + 五道架构解耦门禁，或按模块选择
PYTHONPATH=. bash scripts/run_tests.sh
PYTHONPATH=. bash scripts/run_tests.sh tests/architecture se3_math robot_safety

# 2. 开训前零 GPU 端到端预检（校验元数据、SE(3) 块连乘与 20D processor 往返）
/home/shawn/miniconda3/envs/lerobot/bin/python train/train_pi05_scheme_a.py \
  --dry-run-check \
  --dataset-root /home/shawn/pika_datasets/<你的任务>_lerobot_pi05

# 3. 端到端 Stage 1→5 离线闭环回放（产出 JSON / 6 面板 SVG / Rerun 3D .rrd 至 artifacts/verification/e2e/）
PYTHONDONTWRITEBYTECODE=1 /home/shawn/miniconda3/envs/lerobot/bin/python verification/e2e_sim/playback.py

# 4. AutoLife 310 机载最小运行时安全同步（先 --dry-run 核对白名单清单，再去掉 --dry-run 正式同步）
bash scripts/sync_to_310.sh --dry-run
bash scripts/sync_to_310.sh
```
