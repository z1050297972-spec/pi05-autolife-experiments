# π0.5 微调与 AutoLife 310 真机部署实验仓库

本仓库沉淀「**松灵 Pika 人类示教采集（UMI+Ego / 纯 UMI）→ Stage 1–4 跨本体几何/动作/状态对齐 → 方案 A π0.5 微调 → E2E 仿真闭环 → Stage 5 + Inference AutoLife 310 真机部署**」全链路代码、验证产物与自动化回归测试。

---

## 架构总览与端到端数据流

```text
Pika 采集原始数据 (3 相机 + 3 定位器 + 2 夹爪)
        │
        ▼
  [stage_1/]  精确 int64 纳秒对齐、10 组频率体检、SO(3) 跳变筛查与连续切段
        │
        ▼
  [stage_2/]  末端朝向统一 (Rx(+90°)) + 刚体杠杆臂 (-30.35 mm 侧偏) + 中立指尖 SE(3) 对齐 (E*)
        │
        ▼
  [stage_3/]  20D 局部相对 SE(3) 动作（列优先 6D + [0,1] 夹爪）与方案 A 块锚定连乘抗漂移
        │
        ▼
  [stage_4/]  头摄光学系 C 20D 状态统一（及纯 UMI 双爪相对系消融）+ 胸前映射与 2D 重投影
        │
        ├──────────────────────────────┐
        ▼                              ▼
  [data_tools/] + [train/]        [e2e/]
  三路→纯 UMI 无损剥离            Stage 1→5 离线闭环验证台
  方案 A π0.5 微调与域适应        (7-DOF URDF IK + 四组曲线 + Rerun 3D)
        │
        ▼
  [stage_5/] + [inference/]       AutoLife 310 真机部署
  RTX 3090 推理服务 (workstation) ◄── C2 二进制协议 ──► 310 机载客户端 (robot) + C1 安全围栏 (stage_5)
```

---

## 全目录模块地图

| 目录 / 文件 | 定位与职责 | 文档 / 入口 |
| :--- | :--- | :--- |
| [`common/`](common/) | **跨模块单一真源（纯 stdlib + `numpy`，零 ML / 零 ROS 依赖）** | `geometry.py`、`contract.py`、`action.py`、`autolife.py`、`paths.py` |
| [`assets/`](assets/) | 静态只读资产：AutoLife S2 `robot_v2_2` URDF/STL 模型与 310 实机快照/起手初姿 | `assets/autolife_s2_urdf/`、`assets/autolife_310/` |
| [`docs/`](docs/) | 顶层设计文档与前期调研记录 | [`docs/数据处理方法.md`](docs/数据处理方法.md)、[`docs/record.ipynb`](docs/record.ipynb) |
| [`stage_1/`](stage_1/) | 原始多传感器纳秒对齐、频率/同步统计与连续切段工具（`models` / `alignment` / `data_filter`） | [`stage_1/README.md`](stage_1/README.md) |
| [`stage_2/`](stage_2/) | 2.1 末端三轴朝向 → 2.2 刚体平移与 Pivot 标定 → 2.3 中立指尖 `E*` $SE(3)$ 相似变换 | [`stage_2/README.md`](stage_2/README.md) |
| [`stage_3/`](stage_3/) | 20D 局部相对 $SE(3)$ 动作编解码、方案 A 块锚定连乘与跨底座不变性验证 | [`stage_3/README.md`](stage_3/README.md) |
| [`stage_4/`](stage_4/) | 头摄光学系 `C` 状态对齐、AutoLife 额头 FK、胸前映射与 2D 视觉重投影 | [`stage_4/README.md`](stage_4/README.md) |
| [`stage_5/`](stage_5/) | **AutoLife 310 机载安全库（冻结契约 C1，65 公开导出）**：四重安全围栏、三道物理熔断、夹爪标定与延迟加载 ROS 2 桥接 | [`stage_5/README.md`](stage_5/README.md) |
| [`e2e/`](e2e/) | Stage 1→5 离线端到端闭环验证、7-DOF IK 仿真后端（供 `pika_studio` 复用）与 Rerun 3D 回放台 | [`e2e/README.md`](e2e/README.md) |
| [`data_tools/`](data_tools/) | 三路 `umi_ego` 无损剥离为纯双腕 `umi`（LeRobot v3.0 零视频重编码与几何/统计重算） | [`data_tools/README.md`](data_tools/README.md) |
| [`train/`](train/) | 方案 A π0.5 微调包装脚本（实时 $SE(3)$ 块锚定连乘、分位数注入、域适应增广与零 GPU 预检） | [`train/README.md`](train/README.md) |
| [`inference/`](inference/) | 双端分块推理架构：工作站 GPU 服务（`workstation/`）、310 机载客户端（`robot/`）、C2 协议（`shared/`）与 YAML 超参（`configs/`） | [`inference/README.md`](inference/README.md) |
| [`scripts/`](scripts/) | 工程实用脚本：一键全量/子目录测试与 AutoLife 310 机载安全同步 | [`scripts/run_tests.sh`](scripts/run_tests.sh)、[`scripts/sync_to_310.sh`](scripts/sync_to_310.sh) |

---

## `common/` 单一真源说明

全仓库共享几何、契约与路径定义全部收敛至 [`common/`](common/)（仅依赖 Python 标准库与 `numpy`，**零 `torch` / `lerobot` / `rclpy`**），确保离线验证、训练包装与 AutoLife 310 机载部署共用同一套数值真值、消除跨文件漂移：

- [`common/geometry.py`](common/geometry.py)：严格数值校验、四元数（`xyzw`）SLERP/测地角/同半球对齐、列优先 `rot6d` Gram-Schmidt 与 $SO(3)$ / $SE(3)$ 原语；
- [`common/contract.py`](common/contract.py)：方案 A 20D 动作/状态语义、列优先 `rot6d` 顺序、相机键名与元数据指纹常量；
- [`common/action.py`](common/action.py)：单步增量 $\Delta T(t\to t+1)$ 到块锚定增量 $\Delta T(t_0\to t_0+k+1)$ 的 $SE(3)$ 连乘核心；
- [`common/autolife.py`](common/autolife.py)：AutoLife 310 双臂 $T_{\text{robot}\leftarrow E^*}$ 与额头相机光学系 $R_{\text{link}\leftarrow C} = R_z(+90^\circ)$ 正运动学；
- [`common/paths.py`](common/paths.py)：根目录、`assets/`（URDF 与 310 实机快照）、各模块 `artifacts/` 及工作站外部依赖路径单一入口。

---

## 最常用 4 条命令

```bash
cd "/home/shawn/Desktop/pi0.5微调实验记录"

# 1. 一键运行全量自动化单测（也可指定子目录，如 bash scripts/run_tests.sh stage_1 stage_5 inference）
bash scripts/run_tests.sh

# 2. 开训前零 GPU 端到端预检（校验元数据、SE(3) 块连乘与 20D processor 往返）
/home/shawn/miniconda3/envs/lerobot/bin/python train/train_pi05_scheme_a.py \
  --dry-run-check \
  --dataset-root /home/shawn/pika_datasets/<你的任务>_lerobot_pi05

# 3. 端到端 Stage 1→5 离线闭环回放（生成 JSON / 6 面板 SVG / Rerun 3D .rrd 至 e2e/artifacts/）
PYTHONDONTWRITEBYTECODE=1 /home/shawn/miniconda3/envs/lerobot/bin/python e2e/playback.py

# 4. AutoLife 310 机载安全同步（先 --dry-run 核对清单，再去掉 --dry-run 正式同步）
bash scripts/sync_to_310.sh --dry-run
bash scripts/sync_to_310.sh
```
