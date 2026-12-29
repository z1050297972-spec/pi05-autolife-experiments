# 设计思路、功能逻辑与文档导航

本文档面向首次接触本仓库的协作者，系统说明**「松灵 Pika 人类示教 → π0.5 微调 → AutoLife 310 双臂真机部署」**背后的核心设计原则、跨本体数学/物理对齐口径、端到端功能链路以及全仓文档检索路径。

> 仓库总览与常用命令见根目录 [`README.md`](../README.md)；架构硬约束见 [`AGENTS.md`](../AGENTS.md)。

---

## 一、我们要解决的核心问题：跨本体部署的四道鸿沟

本仓库的目标是用**人类手持松灵 Pika（UMI+Ego 三路视角或纯 UMI 双腕视角）**采集示教数据，微调 π0.5 策略，并在 **AutoLife 310 双臂轮式机器人**上安全闭环执行。两端硬件不同，不能直接“采完就训、训完就下发”，必须先消解四道底层差异：

1. **末端坐标系与杠杆臂差异**：Pika 定位器参考点与 AutoLife 手腕法兰盘的三轴朝向、到指尖中心的偏移量完全不同；若直接对齐手腕位姿，旋转动作会让机器人指尖沿错误半径被“甩偏”。
2. **夹爪量程与传动非线性**：Pika 最大物理开口为 `96.7 mm`（`0.0967 m`），AutoLife 为 `90.0 mm`（`0.0900 m`）且电机角（`0°–360°`）与物理开口呈非线性关系；若直接做 `[0, 1]` 归一化，同一策略输出在两端对应不同的真实抓握宽度。
3. **三路相机内外参与视场差异**：Pika 与 AutoLife 的头摄/双腕相机内参、畸变、安装外参不同，且 AutoLife 真机实测标定外参（`live_ba`）与仿真 URDF/CAD 外参（`urdf_cad`）存在物理装配偏差，混用会导致视觉引导漂移。
4. **算力与运行时隔离**：训练与 GPU 推理依赖 `torch`、`lerobot`、`aiohttp`、URDF/Rerun 等重依赖；而 AutoLife 310 机载端只应保留轻量、可审计、Fail-Closed 的 Python 控制链路，并与工作站通过网络解耦。

---

## 二、五大核心设计思路

### 1. 几何统一：规范指尖坐标系 $E^*$ 与共轭相似变换

全仓统一在**规范夹爪指尖坐标系 $E^*$**（原点位于两指闭合时的指尖中心，右手系 `+X` 朝前、`+Y` 向左、`+Z` 朝上）中定义任务运动：

- **采集端对齐**：将 Pika 定位器位姿右乘常数刚体外参 $T_{\text{pika} \leftarrow E^*}$，转换到指尖系 $T_{W \leftarrow E^*} = T_{W \leftarrow \text{pika}} \, T_{\text{pika} \leftarrow E^*}$。
- **动作定义**：相邻帧或块内相对动作统一表达为 $E^*$ 下的局部增量 $\Delta T_{E^*} = T_{E^*, t}^{-1} T_{E^*, t'}$，脱离具体机器人基座与采集站世界系。
- **机载端共轭还原**：推理下发给 AutoLife 时，在手腕系与指尖系之间执行共轭相似变换：
  $$T_{B \leftarrow \text{wrist}}^{\text{cmd}} = T_{B \leftarrow \text{wrist}}(t) \, T_{\text{wrist} \leftarrow E^*} \, \Delta T_{E^*} \, T_{\text{wrist} \leftarrow E^*}^{-1}$$
  保证指尖按策略意图原地旋转或平移时，手腕自动沿对应圆弧联动，消除杠杆臂甩偏。
- **旋转表示**：全程采用**列优先 6D 旋转（`rot6d`）**（取旋转矩阵前两列展平，还原时执行 Gram-Schmidt 正交化与叉乘补第三列），规避四元数双覆盖跳变与欧拉角万向锁；长步运动通过局部 $SE(3)$ 测地插值做子步细分。

### 2. 20D 块锚定策略契约与 `1:1` 夹爪物理米口径

[`policy/policy_contract/`](policy/policy_contract.md) 作为全仓唯一策略数据协议，使数据导出、剥离验收、微调训练与真机推理共用同一套数学语义：

- **20D 向量结构**：左臂 10D + 右臂 10D，每臂为 `xyz (3) + rot6d (6) + gripper_m (1)`。
- **桌面系双手状态**仅使用 `canonical_table_e_star_20d`。`umi_ego` 与 `umi` 都将左右 E* 投影到同一桌面坐标系，夹爪开度以米计。相机数量只影响图像。手间关系可由两手位姿计算。
- **单步落盘、训练时实时块锚定连乘**：Parquet 磁盘统一存储单步局部增量 $\Delta T_{t \to t+1}$，便于按任意切片检查、校验与无损剥离；微调阶段由 [`ChunkAnchoredDataset`](policy/train.md) 在读窗时实时右乘连乘为 50 步块锚定动作 $\Delta T_{t \to t+k}$，并注入预先精确计算的块锚定分位数统计量（`pi05_chunk_anchored_stats.json`），零侵入上游 `lerobot` 源码。
- **夹爪全程 `1:1` 物理米（`m`）**：拒绝跨本体 `[0, 1]` 归一化。Pika 实测开口（`0–0.0967 m`）按米直接写入数据集；AutoLife 机载端通过 [`config/gripper_mapping.yaml`](../config/gripper_mapping.yaml) 中的 4 点实测分段线性曲线 `(0°, 0.0900 m) – (150°, 0.0525 m) – (250°, 0.0225 m) – (360°, 0.0000 m)` 实现电机角 ↔ 物理米双向精确换算，全开反馈可为 0°。新下发的夹爪命令另受控制器行程限制，详见[夹爪映射](embodiment/gripper_mapping.md)。

### 3. 视觉对齐、档案隔离与无损消融

- **三档视觉档案严格隔离**：[`virtual_camera`](embodiment/virtual_camera.md) 强制区分 `"pika"`、`"autolife_real"`（真机标定板 BA 外参 `live_ba`）与 `"autolife_model"`（仅限 URDF 仿真/Rerun 的 `urdf_cad`），杜绝真机推理误读 CAD 外参。
- **虚拟相机层与域适应**：推理端支持将三路原始相机重映射至统一虚拟相机内参/视角；训练端通过 [`domain_adapt`](policy/train.md) 提供 `v1` / `v2_vis_servo` / `v3_virtual_cam` 三档 FOV 仿射、光度扰动与位置/开度加噪增广，提升跨本体泛化能力。
- **同源无损剥离纯 UMI 消融组**：[`umi_strip`](policy/data_pipeline.md) 可从三路 `umi_ego` LeRobot v3.0 数据集中无损剥离头摄通道，复算统计量并执行 Episode 级双爪 $SE(3)$ 闭合一致性与契约验收，确保 `umi_ego` 与纯 `umi` 消融实验数据严格同源。

### 4. 四层严格单向无环 DAG 与单一真源

全仓 16 个核心包归入四个纯分类目录（无 `__init__.py`，保持顶层短包名导入）：

| 层级 | 目录 | 职责边界 | 核心红线 |
| :--- | :--- | :--- | :--- |
| **L0 纯算子** | `core/` | 校验、插值、$SO(3)/SE(3)$、刚体附着、相对位姿、URDF/IK、通用标定求解 | **零硬件身份**（严禁出现 `pika`/`autolife`/连杆名/话题名/量程常数） |
| **L1 硬件规格与单域** | `embodiment/` | 只读物理规格（`embodiment_specs`）、相机重映射、夹爪标定映射、设备连接 | 单一真源，配置集中于 `config/*.yaml`，零反向依赖上层 |
| **L2 策略链路** | `policy/` | 20D 策略契约（`policy_contract`）、数据管线、块锚定微调、双端推理 | 机载子集零 `torch`/`lerobot`/`aiohttp` |
| **L2 安全、位姿与验收** | `robot_ops/` | 机载安全执行、双腕位姿核验、全阶段离线验收与 7-DOF URDF 闭环仿真 | `verification` 零反向被依赖；`rclpy` 延迟导入 |

上述边界全部由 [`tests/architecture/test_architecture_decoupling.py`](../tests/architecture/test_architecture_decoupling.py) 的 **6 道自动化门禁**守护：L0 零硬件污染、零重复造轮子、严格 DAG 无环、单一受管 YAML 目录、310 机载最小运行时隔离导入、四分类与 `docs/`/`tests/` 镜像布局一致。

### 5. 工作站 ↔ 310 双态分离与 Fail-Closed 纵深安全

- **白名单扁平同步**：工作站源码按四分类嵌套存放；部署到 AutoLife 310 时，[`scripts/sync_to_310.sh`](../scripts/sync_to_310.sh) 按白名单仅同步机载必需的纯 Python/NumPy 子集与 4 份受管 YAML，并自动映射为 310 机载扁平目录，同时自动清理退役路径、保留机载 `inference/rollouts/` 日志。
- **跨机二进制通信（C2 协议）**：工作站 RTX 3090 运行 `aiohttp` GPU 服务，310 机载客户端通过零 `pickle` 的二进制 HTTP 协议发送三路 RGB + 20D 状态，接收 50 步动作块；具备 Token 鉴权、单卡互斥锁、429 背压、`/health` 契约校验、初始状态 OOD 门禁与后台心跳看门狗。
- **分级放行与四重围栏 + 三道熔断**：真机执行强制遵循 `dry_run` → `step_confirm` → `closed_loop_safe` 三级递进；每步下发经过工作空间盒截断、单步平移/SLERP 旋转限幅、指尖耦合缩步与桌面/双臂防碰净空，运行期间持续监测**实测末端超速/跳变、7 轴零空间甩肘、闭环连续追踪堵转**三道物理熔断及进程级 `SIGINT`/`SIGTERM` 急停锁存。

---

## 三、端到端功能逻辑（全链路数据流）

```text
[1. 标定与示教采集]
  Pika 双爪 + Ego 头盔 ──► 起手姿势门禁 (init_pose_capture) ──► 原始多传感器录制
  + 3D Pivot / AX=XB 手眼标定 (spatial_calibration) + 相机/夹爪配置 (config/*.yaml)
           │
           ▼
[2. 同步体检、格式导出与消融剥离]  policy/data_pipeline/
  raw_sync (纳秒对齐 / DP 去重帧 / 跳变体检 / 双击裁剪)
     ──► pi05_export (Pika 桌面标定 + 双手 E* 桌面状态 + 局部单步动作) ──► LeRobot v3.0 (umi_ego)
     ──► umi_strip (可选：无损剥离头摄 + 统计重算 + 闭合验收) ──► LeRobot v3.0 (纯 umi)
           │
           ▼
[3. 离线验收门禁与闭环仿真]  robot_ops/verification/
  Stage 2.1–2.3 朝向/杠杆臂/指尖圆弧审计 ──► Stage 3 动作编解码审计 ──► Stage 4 状态审计
     ──► e2e_sim (AutoLife 7-DOF URDF + 四连杆仿真后端 + 真实 SafeMotionExecutor 闭环回放)
           │  (确认几何、契约、安全围栏 100% 闭环后再训练/上机)
           ▼
[4. π0.5 块锚定微调]  policy/train/
  --dry-run-check 零 GPU 预检 (独立 4x4 矩阵核对块连乘与统计量)
     ──► ChunkAnchoredDataset (实时 50 步块连乘 + domain_adapt 域适应)
     ──► LeRobot 微调产出 pretrained_model / pretrained_model_ema + 部署元数据
           │
           ▼
[5. 双端同步与真机安全闭环推理]  scripts/sync_to_310.sh + scripts/launch_real_rollout.sh + policy/inference/ + robot_ops/
  [工作站 GPU] server.py (strict 权重与契约校验 ──► 接收 C2 请求 ──► 输出 50 步 20D 动作块)
          ▲                                                          │
          │  Wi-Fi HTTP (C2 二进制协议 + Token + /health 心跳)       │
          │                                                          ▼
  [AutoLife 310] client.py (SHM 三路采样 + 虚拟相机重映射 + 基座实测桌面标定 + 20D 状态编码 + OOD 门禁)
                    ──► robot_safety SafeMotionExecutor (E* 共轭还原 + 四重围栏 + 三道熔断)
                    ──► ROS 2 10–20 Hz 双腕与夹爪控制 + JSONL/RGB 遥测留存（dry → step → run 渐进上机）
```

---

## 四、全仓 16 个模块输入 / 输出契约总览

### 1. `core/` —— L0 纯数学、运动学与通用标定层

| 模块与文档 | 输入 | 核心处理 | 输出 |
| :--- | :--- | :--- | :--- |
| [`se3_math`](core/se3_math.md) | 原始数值/数组；四元数 `xyzw`、RPY、轴角、列优先 `rot6d`、3×3 / 4×4 矩阵；严格单调标定节点 `(x, y)` | Fail-Closed 校验与只读冻结、$SO(3)$ 正交投影与测地插值/角误差、光学系↔FLU 旋转、位姿表示互转、一维单调分段双射插值 | 校验后的有限数值/数组、规范 $SO(3)$/$SE(3)$ 矩阵与列优先 9D 位姿、测地角度误差、分段正反插值与 `[0, 1]` 映射值 |
| [`rigid_body`](core/rigid_body.md) | 主体 4×4 $SE(3)$ 位姿、主体→远端工具固连外参 $B$、工具局部相对增量 $\Delta$；或串联关节规格 `SerialJointSpec` 与关节角字典 | 刚体附着/拆卸、局部相对增量共轭相似变换 $B \Delta B^{-1}$、参数化串联关节链解析正运动学 | 远端工具或主体 4×4 位姿、主体坐标系下等价增量矩阵、末端及任意中间关节原点解析 FK 位姿 |
| [`relative_pose`](core/relative_pose.md) | 参考系与目标 $SE(3)$ 序列、双臂 20D 单步或块锚定增量 `(K, 20)` / `(B, K, 20)`、工具外参与限步细分阈值 | 参考系投影与双臂手间消元、20D 单步↔块锚定双向 $SE(3)$ 连乘/逆差分、工具增量共轭展开、局部 $SE(3)$ 测地插值细分 | 相对位姿序列与手间相对系 $(I_4, T_L^{-1} T_R)$、转换后的 20D 动作块、双臂主体目标轨迹、细分后的子步轨迹及弦长/弧长指标 |
| [`robot_kinematics`](core/robot_kinematics.md) | 通用 URDF 与二进制 STL 网格；上游注入的 `Bimanual7DofArmSpec` / `ParallelGripperSpec` 与夹爪曲线；目标双腕位姿或关节角 | URDF 树与 `<mimic>` 求值、STL 变换拼装、双臂 7-DOF 解析几何雅可比与 DLS IK、平行四连杆接触面提取与 SHA-256 资产校验 | 连杆与相机光学系 FK、合并后的整机视觉三角网格、7-DOF 逆运动学关节解、平行四连杆指垫偏移与张合关节状态 |
| [`spatial_calibration`](core/spatial_calibration.md) | 离线位姿 JSON/目录或经 `device_connect` 采集的 Pika 实时 `PoseStamped` 球窝旋转流、双端旋转配对、指尖回退量参数 | RANSAC + $3\times 3$ Schur 补 Huber IRLS 球窝 3D Pivot 求解、Park-Martin $AX=XB$ 手眼旋转闭式解与 24 轴置换审计 | 3D Pivot 平移外参与残差统计、手眼旋转矩阵与稳定性评估结果、标准化外参 JSON 文件 |

### 2. `embodiment/` —— L1 硬件规格、单域模块与设备连接层

| 模块与文档 | 输入 | 核心处理 | 输出 |
| :--- | :--- | :--- | :--- |
| [`embodiment_specs`](embodiment/embodiment_specs.md) | 左右臂标识、指尖参考点枚举、Pika/AutoLife 原始位姿或躯干+颈部关节角（零磁盘 I/O） | 提供 CAD/URDF/固件只读物理常数、封装规范指尖系 $E^*$ 外参互转与零 URDF 头摄/躯干串联解析 FK | 物理结构与安全工作空间常数、$T_{\text{pika}\leftarrow E^*}$ / $T_{\text{robot}\leftarrow E^*}$ 与互转位姿、头摄/躯干 FK 位姿、离线 IK/四连杆规格字典 |
| [`virtual_camera`](embodiment/virtual_camera.md) | [`config/virtual_camera.yaml`](../config/virtual_camera.yaml)（或单文件手眼 YAML/内参 JSON）、档案 `profile`（`pika` / `autolife_real` / `autolife_model`）、三路原始 RGB 帧及可选头部姿态 | 三档内外参严格隔离加载、去畸变与统一虚拟相机 LUT 重映射、Pika 头部重力横滚调平、3D 点投影 | 校验后的相机配置对象、统一虚拟相机视角的三路 RGB 图像、调平后头摄图像、3D 点→原始图像像素坐标 `(u, v)` |
| [`gripper_mapping`](embodiment/gripper_mapping.md) | [`config/gripper_mapping.yaml`](../config/gripper_mapping.yaml)、Pika 夹爪物理米开度（`0–0.0967 m`）或 AutoLife 电机角（`0°–360°`）/`gripper_01`、单步变化率限幅参数 | 4 点实测分段线性电机角曲线双向换算、物理量程钳制（超 `0.0900 m` 自然饱和）、单步平滑限幅与工作站实机对账 | 双端 `1:1` 物理米开口（`m`）↔ AutoLife 电机角（`deg`）/`gripper_01` 映射值、限幅结果 `GripperStepClampResult`、卡尺物理误差审计 |
| [`device_connect`](embodiment/device_connect.md) | Pika udev 串口或 `pika_ros` ROS 2 话题流、AutoLife 310 IP/SSH 凭据、原厂 ROS 2 `eef_pose`/`joints_status` JSON、待发 EEF/夹爪 JSON | 串口/容器占口自动切换、SSH 三步预检（Ping→免密目录→ROS 2 探针）、原厂 JSON 协议解析与下发负载校验、机载夹爪专属流代理 | Pika 编码器米数与实时 `PoseStamped` 位姿流、解析后的 AutoLife 双侧快照 `AutolifeDualSnapshot`、预检报告、校验通过的夹爪控制指令 |

### 3. `policy/` —— L2 策略契约、数据管线、微调训练与双端推理层

| 模块与文档 | 输入 | 核心处理 | 输出 |
| :--- | :--- | :--- | :--- |
| [`policy_contract`](policy/policy_contract.md) | 双臂 $SE(3)$ 轨迹或单帧位姿 + 物理米开度、模式（`umi_ego`/`umi`）与状态格式、已读取的 `info.json`/部署元数据/块统计字典 | 20D 块锚定状态/动作编解码、单步↔块锚定双向连乘/逆差分、AutoLife 手腕系动作展开、元数据与块样本误差 Fail-Fast 校验 | 标准 20D 状态与动作向量（统一桌面系 + 夹爪物理米）、AutoLife 手腕目标序列、契约校验结论与量化误差 |
| [`data_pipeline`](policy/data_pipeline.md) | Pika 原始多传感器录制目录（三路图像+定位器 JSON+夹爪）、相机/手眼/夹爪配置；或三路 `umi_ego` LeRobot v3.0 数据集 | `raw_sync` 纳秒对齐/DP 去重帧/跳变体检/双击裁剪；`pi05_export` $E^*$ 对齐与原子暂存导出；`umi_strip` 无损剥离头摄、重算统计与闭合验收 | 过滤切段计划 `plan.json`、标准 LeRobot v3.0 20D 块锚定数据集（Parquet 单步 20D + 视频 + 统计 + `autolife_deploy_meta.json`）、纯双腕 `umi` 消融数据集与验收报告 |
| [`train`](policy/train.md) | LeRobot v3.0 20D 块锚定数据集、π0.5 预训练权重目录、训练超参与域适应预设（`v1` / `v2_vis_servo` / `v3_virtual_cam`） | 离线元数据 fail-fast 校验、32D→20D 输入特征重置、读窗实时 50 步 $SE(3)$ 块连乘、跨本体 FOV/光度/位置增广、零侵入钩子包装 `lerobot_train` | `--dry-run-check` 零 GPU 端到端预检报告；正式训练产出 `pretrained_model/` 与 `pretrained_model_ema/` 检查点及双目录部署元数据 |
| [`inference`](policy/inference.md) | **工作站**：[`workstation_pi05.yaml`](../config/workstation_pi05.yaml)、微调检查点、Token、310 发来的 C2 二进制请求（三路 224×224 RGB + 20D 状态）；<br>**机载 310**：[`robot_autolife_umi_ego.yaml`](../config/robot_autolife_umi_ego.yaml)、SHM/Mock 三路相机帧、机器人观测、50 步动作块 | **工作站**：strict 权重/契约校验、Token 鉴权、单卡互斥锁、429 背压与 GPU 推理；<br>**机载 310**：等比 letterbox/虚拟相机重映射、20D 状态编码、`/health` 心跳与 OOD 门禁、对接 `robot_safety` 20 Hz 滚动执行 | **工作站**：C2 二进制 50 步 20D 动作块 HTTP 响应与 `/health` 契约信息；<br>**机载 310**：经安全围栏下发的 20 Hz 双腕/夹爪控制指令、JSONL 遥测轨迹与可选 RGB 留存帧（`rollouts/`） |

### 4. `robot_ops/` —— L2 安全执行、位姿核验与离线验收

| 模块与文档 | 输入 | 核心处理 | 输出 |
| :--- | :--- | :--- | :--- |
| [`robot_safety`](robot_ops/robot_safety.md) | 策略或 CLI 给出的 20D $E^*$ / 7D 动作、ROS 2 或 Mock 后端反馈（双腕位姿、7 轴关节角、夹爪电机角）、安全围栏与熔断阈值及三级模式 | 负载与观测 Fail-Closed 校验、$E^*$ 共轭还原、工作空间盒截断、单步平移/SLERP 限幅、指尖耦合缩步与防碰净空、三道物理熔断与急停锁存 | 安全限幅后的双腕/夹爪控制指令、单步与块级执行报告（`SafeStepResult` / `ChunkExecutionReport`），超限时熔断或急停锁存 |
| [`robot_posture`](robot_ops/robot_posture.md) | [`config/robot_posture.yaml`](../config/robot_posture.yaml)、AutoLife 基座系双腕目标快照（如 `rollout_init_pose.json`）、URDF 模型或机载实时相机/关节反馈 | 固定头腰颈角下的双臂 7-DOF IK 求解、碰撞/桌面净空/双臂间距核验、三路相机/夹爪实机对账探针、经 `SafeMotionExecutor` 分步执行 | 离线核验报告 JSON、模型回放初始化快照、Rerun 3D `.rrd` 预览、真机对账探针输出、安全到位后的双腕准备位姿 |
| [`verification`](robot_ops/verification.md) | 原始采集或 LeRobot v3.0 数据集、AutoLife URDF 与实机快照资产、各阶段标定与配置参数 | Stage 2.1–2.3 朝向/杠杆臂/指尖圆弧审计、Stage 3 动作编解码审计、Stage 4 桌面系双爪状态与头摄标定审计、7-DOF URDF + 四连杆闭环仿真回放 | 各阶段量化审计 JSON 与可视化图、端到端闭环仿真产物（JSON 指标、6 面板 SVG 报告与 Rerun 3D `.rrd`，输出至 `artifacts/verification/`） |

---

## 五、统一交互终端、推荐阅读路线与顶层专题文档

### 统一交互工具箱（[`scripts/cli.py`](../scripts/cli.py)）

工具箱按四大分类提供 11 个交互工具，自动注入 `PYTHONPATH` 并默认开启离线保护。总菜单选 4 进入 `robot_ops`，再选 3 进入[单条录制轨迹回放](../robot_ops/verification/trajectory_replay/README.md)，选 4 进入 [Pika UMI 双手遥操](umi_teleop.md)。

```bash
python scripts/cli.py                          # 打开四大分类总菜单
python scripts/cli.py rollout                  # 直接进入「真机实时推理启动向导」（双终端 server + dry/step/run）
python scripts/cli.py core                     # 进入「空间标定与方向校准」菜单
python scripts/cli.py embodiment               # 进入「硬件连接与设备校准」菜单
python scripts/cli.py policy                   # 进入「数据整理、训练与推理」菜单
python scripts/cli.py robot_ops                # 进入「真机安全与离线验算」菜单
python scripts/cli.py trajectory_replay        # 输入数据集目录，列出并回放一个 episode
python scripts/cli.py robot_ops umi_teleop     # 选择模式，可指定 310 SSH 地址，q / 0 返回
python scripts/cli.py umi_teleop --mode demo   # 离线模拟，不连接 Pika 或 310
python scripts/cli.py --list                   # 查看全部分类和工具说明
python scripts/cli.py --self-check             # 一键运行全仓离线自检并输出汇总表
python scripts/cli.py <工具名> [原模块参数...]   # 直达单个工具并透传参数（如 gripper_mapping --show-table）
```

### 按角色推荐阅读顺序

- **新手先上手工具箱**：直接运行 `python scripts/cli.py`（或按分类运行 `python scripts/cli.py embodiment` / `policy` / `robot_ops` / `core`）
- **快速理解整体链路**：根目录 [`README.md`](../README.md) → 本文档 → [`policy/policy_contract.md`](policy/policy_contract.md) → [`robot_ops/verification.md`](robot_ops/verification.md)
- **数据采集与微调训练**：[`init_pose_capture.md`](init_pose_capture.md) → [`policy/data_pipeline.md`](policy/data_pipeline.md) → [`policy/train.md`](policy/train.md)
- **硬件标定与跨本体对齐**：[`embodiment/embodiment_specs.md`](embodiment/embodiment_specs.md) → [`core/spatial_calibration.md`](core/spatial_calibration.md) → [`embodiment/virtual_camera.md`](embodiment/virtual_camera.md) → [`embodiment/gripper_mapping.md`](embodiment/gripper_mapping.md)
- **真机部署与实时推理**：[`embodiment/device_connect.md`](embodiment/device_connect.md) → [`robot_ops/robot_posture.md`](robot_ops/robot_posture.md) → [`robot_ops/robot_safety.md`](robot_ops/robot_safety.md) → [`policy/inference.md`](policy/inference.md#真机实时推理完整操作流程)（含 `scripts/launch_real_rollout.sh` 一键 `dry → step → run` 实操流程）

### 顶层专题文档

| 文档 | 说明 |
| :--- | :--- |
| [`init_pose_capture.md`](init_pose_capture.md) | Pika Studio 采集端起手姿势模板录制、回位门禁与跨批次复用工作流（附参考图 `init_pose_reference.png` / `init_pose_table_calibration.png`） |
| [`umi_teleop.md`](umi_teleop.md) | 双手遥操的五种模式、双端预检、现场使能和停发排查。仅 `live` 模式可驱动真机 |
| [`record.ipynb`](record.ipynb) | AutoLife S2 / Pika 硬件参数、坐标系调研与阶段性实验记录笔记 |
