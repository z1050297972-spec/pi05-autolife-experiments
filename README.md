# π0.5 微调与 AutoLife 310 双臂部署

这个仓库把 Pika 双手示范转换为 LeRobot v3.0 数据，微调 π0.5，并在 AutoLife 310 上执行和复盘双臂任务。工作站负责标定、训练、GPU 推理和离线验算，310 负责采集观测、检查动作和发布控制指令。

[文档导航](docs/README.md) · [数据导出](docs/policy/data_pipeline.md) · [训练](docs/policy/train.md) · [真机推理](docs/policy/inference.md) · [会话复盘](robot_ops/verification/rollout_debug/README.md) · [UMI 遥操](docs/umi_teleop.md)

## 首次运行

在仓库根目录使用已安装依赖的 Python 3.10 或更高版本。[pyproject.toml](pyproject.toml) 声明了 Python 版本要求，依赖需按任务准备。先用以下命令检查入口，无需连接设备、下载权重或启动训练。

```bash
python scripts/cli.py --list
python scripts/cli.py --self-check
python scripts/cli.py umi_teleop --mode demo
```

- 工具箱共 11 个工具。`--self-check` 自动运行 9 项，`data_pipeline` 和 `trajectory_replay` 需要指定数据集。`rollout` 与 `server` 是推理快捷入口。
- 几何与配置用 NumPy、PyYAML。相机和复盘还用 OpenCV、Pillow、PyAV。数据与训练环境另需 PyArrow、PyTorch、LeRobot 及本地模型缓存。详细要求见[环境与入口](docs/README.md#环境与入口)。
- 测试脚本默认使用本工作站的 `lerobot` 环境。在其他机器上先激活目标环境，再指定 `PYTHON_BIN`。全套测试会在本机回环地址启动模拟 HTTP 服务。

```bash
export PYTHON_BIN="$(command -v python)"
bash scripts/run_tests.sh tests/architecture
bash scripts/run_tests.sh
```

## 按任务选择起点

| 目标 | 在仓库根目录运行 | 接下来检查 |
| --- | --- | --- |
| 采集同一起手的多批示范 | 在 Pika Studio 按[起手采集指南](docs/init_pose_capture.md)操作 | 模板版本、三路图像和批次绑定 |
| 导出或剥离数据 | `python scripts/cli.py data_pipeline` | [Pika 桌面标定](docs/policy/data_pipeline.md#桌面标定与逐帧离桌高度)、导出报告、状态旁表 |
| 检查一条录制轨迹 | `python scripts/cli.py trajectory_replay` | [固定起手、限幅和跟踪误差](robot_ops/verification/trajectory_replay/README.md) |
| 准备训练 | `python scripts/cli.py train` | [块统计、相机模式和预检](docs/policy/train.md) |
| 离线检查机器人几何 | `python scripts/cli.py verification --preset default_3step` | [阶段验收与闭环仿真](docs/robot_ops/verification.md) |
| 预览双端推理命令 | `python scripts/cli.py rollout`，按 `g` | [权重、服务地址、310 标定路径](docs/policy/inference.md#真机实时推理完整操作流程) |
| 分析已有模型运行 | 打开 `artifacts/rollouts/会话ID/index.html` | [模型输入、逐拍目标和实际发布记录](robot_ops/verification/rollout_debug/README.md) |
| 用手柄直接遥操 | `python scripts/cli.py umi_teleop` | [先模拟，再只读预演](docs/umi_teleop.md)。仅 `live` 可以驱动真机 |

## 从数据到权重

双腕 `umi` 与三路 `umi_ego` 使用相同的[桌面系 20D 状态](docs/policy/policy_contract.md)。每手依次为位置、列优先 6D 旋转和米制夹爪开度。磁盘保存单步局部位姿增量和下一帧的绝对开度，训练读窗时转换为相对同一块起点的目标。标准块长为 50。

已有导出数据时，把 `DATASET` 设为含 `meta/info.json` 的目录。下面两条命令分别列出录制编号、检查数据与训练处理器。预检优先使用本地模型快照，离线运行需准备分词器资源。

```bash
python scripts/cli.py trajectory_replay --dataset "$DATASET" --list
python policy/train/train_pi05.py --dry-run-check --dataset-root "$DATASET"
```

工作站的训练输出通常放在 `artifacts/train/`，运行归档放在 `artifacts/rollouts/`。这些目录和本机兼容软链都不随克隆提供。

## 上机前确认

**采集端和机器人端各自标定桌面。** Pika 的 `T_world_from_table` 用于导出。310 读取本工位实测的 `T_base_from_table`。采集模板和离线回放快照不能代替实机标定，也不会自动让双臂复位。

- 仓库提供[默认 310 工位的桌面标定](table_calib/autolife_table.json)。复现该工位的录制回放时，显式配对 [rollout_init_pose_new.json](assets/autolife_310/rollout_init_pose_new.json)，见[回放示例](robot_ops/verification/trajectory_replay/README.md#用仓库标定核对起手)。标定记录 `motion_authorized=false`，其他设备另行[实测标定](docs/policy/inference.md#机器人桌面标定)。
- `python scripts/cli.py server` 直接启动工作站服务，需有可用的微调权重。`python scripts/cli.py rollout` 打开向导。启动脚本覆盖部分 YAML 默认值，详见[双端参数表](docs/policy/inference.md#入口与默认值)。
- 标准配置开启动态指间 E、双臂自适应细分和[实时分块推理（RTC）](policy/inference/RTC.md)。`dry` 读取真机观测但不发布运动。`step` 保持同步，逐拍确认后可以运动。`run` 是实机闭环，默认 10 Hz，每轮最多选择 8 个原始目标，细分后控制拍数可能更多。
- 在现场完成起手、净空、控制权和实体急停检查后，按[上机流程](docs/policy/inference.md#真机实时推理完整操作流程)逐级验证。离线自检与干跑都不能验证硬件实际到位。

## 代码布局

| 目录 | 维护内容 |
| --- | --- |
| [core/](core/) | 三维几何、刚体变换、相对位姿、运动学和空间标定 |
| [embodiment/](embodiment/) | 硬件规格、相机、夹爪映射与设备通信 |
| [policy/](policy/) | 20D 契约、数据整理、训练及双端推理 |
| [robot_ops/](robot_ops/) | 安全执行、位姿准备、遥操、仿真和复盘 |
| [config/](config/) · [assets/](assets/) · [table_calib/](table_calib/) | 受管 YAML、URDF、网格、控制器参数、起手快照与工位标定 |
| [scripts/](scripts/) · [tests/](tests/) | 工具箱、测试、机载白名单同步与推理启动脚本 |

四个分类目录下共有 16 个功能包。工作站按短包名导入，310 按[同步白名单](scripts/sync_to_310.sh)部署扁平子集。各包的输入输出和引用关系见[文档导航](docs/README.md#模块索引)，工程约束见 [AGENTS.md](AGENTS.md)。
