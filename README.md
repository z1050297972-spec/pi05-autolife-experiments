# π0.5 微调与 AutoLife 310 真机部署实验仓库

本仓库沉淀「**松灵 Pika 人类示教采集（UMI+Ego / 纯 UMI）→ 3D 刚体几何与 20D 相对坐标统一 → LeRobot v3.0 数据处理 → 方案 A π0.5 微调 → 工作站/机载推理部署 → 全阶段离线验收与闭环仿真**」全链路代码、验证产物与自动化回归测试。

---

## 8 大功能域架构总览

```text
                    ┌─────────────────────────────────────────────────────┐
                    │       AutoLife 310 机载最小运行时（5 模块同步）        │
                    │                                                     │
                    │   [se3_math/]  ──►  [rigid_body/ 3核心]              │
                    │         │                  │                        │
                    │         ▼                  ▼                        │
                    │   [robot_safety/] ◄── [relative_pose/]              │
                    │         │                  │                        │
                    │         └────────┬─────────┘                        │
                    │                  ▼                                  │
                    │       [inference/ {shared, robot, configs}]         │
                    └─────────────────────────────────────────────────────┘
                                       ▲
                          C2 二进制协议 │ (HTTP/JPEG + 20D State/Action)
                                       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                          工作站训练与推理侧                               │
│                                                                         │
│  [data_pipeline/]   原始多传感器 int64 纳秒对齐与切段 + 三路→纯 UMI 剥离  │
│         │                                                               │
│         ▼                                                               │
│  [train/]           方案 A π0.5 微调（实时 SE(3) 块锚定连乘 + 零 GPU 预检）│
│         │                                                               │
│         ▼                                                               │
│  [inference/workstation/]  RTX 3090 推理服务端 + Checkpoint 离线核验     │
└─────────────────────────────────────────────────────────────────────────┘
                                       │
              (7 个核心功能包对 verification/ 100% 零反向依赖)
                                       ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  [verification/]    离线分阶段门禁审计 + AutoLife 7-DOF 端到端闭环仿真   │
│                     + 历史验证产物/Notebook 归档 + 跨模块回归测试        │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 全仓目录与职责表

| 目录 / 文件 | 定位与职责 | 核心内容 / 文档 |
| :--- | :--- | :--- |
| [`se3_math/`](se3_math/) | **纯三维刚体数学原语**（仅 stdlib + `numpy`，随 310 同步） | 数值守卫、四元数 `xyzw`、欧拉角、轴角、列优先 `rot6d` Gram-Schmidt、$SO(3)/SE(3)$ |
| [`rigid_body/`](rigid_body/) | **双端刚体标定、URDF 运动学与 7-DOF IK**（3 文件核心随 310 同步） | `autolife_extrinsics.py`、`rigid_attachment.py`、`urdf_loader.py`、`arm_ik_7dof.py`、`gripper_four_bar.py`、`handeye_axxb.py`、`pivot_cli.py`、`rollout_init_pose.py` |
| [`relative_pose/`](relative_pose/) | **异构坐标统一与 20D 相对动作/状态编解码**（纯 NumPy，随 310 同步） | 规范指尖系 `E*`、20D 契约、单步↔块锚定 $SE(3)$ 连乘、头摄光学系 `C` 状态、纯 UMI 双爪相对状态 |
| [`robot_safety/`](robot_safety/) | **AutoLife 310 机载安全库（冻结契约 C1，65 公开导出，随 310 同步）** | 四重安全围栏、三道物理熔断、四点分段夹爪标定、延迟加载 ROS 2 桥接与 `SafeMotionExecutor` |
| [`data_pipeline/`](data_pipeline/) | **离线数据采集清洗与数据集转换** | `raw_sync/`（多传感器纳秒对齐、频稳体检、跳变检测与切段）、`umi_strip/`（三路→纯双腕 UMI 无损剥离） |
| [`train/`](train/) | **方案 A π0.5 微调包装与预检** | 实时 $SE(3)$ 块锚定连乘、分位数统计注入、域适应增广与零 GPU 预检（[`train/README.md`](train/README.md)） |
| [`inference/`](inference/) | **双端分块推理系统**（`robot/`+`shared/`+`configs/` 随 310 同步） | 工作站 GPU 服务端（`workstation/`）、310 机载客户端（`robot/`）、C2 二进制协议（`shared/`）（[`inference/README.md`](inference/README.md)） |
| [`verification/`](verification/) | **离线分阶段验收门禁、端到端闭环仿真与实验产物归档** | `stage_audits/`、`e2e_sim/`、`artifacts/`、`tests/`（[`verification/README.md`](verification/README.md)） |
| [`assets/`](assets/) | 静态只读资产：AutoLife S2 `robot_v2_2` URDF/STL 与 310 实机快照/起手初姿 | `assets/autolife_s2_urdf/`、`assets/autolife_310/` |
| [`docs/`](docs/) | 顶层设计文档与前期调研笔记 | [`docs/数据处理方法.md`](docs/数据处理方法.md)、[`docs/record.ipynb`](docs/record.ipynb) |
| [`scripts/`](scripts/) | 工程实用脚本：全仓 8 模块单测与 AutoLife 310 机载 5 模块安全同步 | [`scripts/run_tests.sh`](scripts/run_tests.sh)、[`scripts/sync_to_310.sh`](scripts/sync_to_310.sh) |

---

## 常用工程命令

```bash
cd "/home/shawn/Desktop/pi0.5微调实验记录"

# 1. 一键运行全仓 8 大模块自动化单测（也可指定子目录，如 bash scripts/run_tests.sh se3_math robot_safety verification）
bash scripts/run_tests.sh

# 2. 开训前零 GPU 端到端预检（校验元数据、SE(3) 块连乘与 20D processor 往返）
/home/shawn/miniconda3/envs/lerobot/bin/python train/train_pi05_scheme_a.py \
  --dry-run-check \
  --dataset-root /home/shawn/pika_datasets/<你的任务>_lerobot_pi05

# 3. 端到端 Stage 1→5 离线闭环回放（产出 JSON / 6 面板 SVG / Rerun 3D .rrd 至 verification/artifacts/e2e/）
PYTHONDONTWRITEBYTECODE=1 /home/shawn/miniconda3/envs/lerobot/bin/python verification/e2e_sim/playback.py

# 4. AutoLife 310 机载 5 模块安全同步（先 --dry-run 核对清单，再去掉 --dry-run 正式同步）
bash scripts/sync_to_310.sh --dry-run
bash scripts/sync_to_310.sh
```
