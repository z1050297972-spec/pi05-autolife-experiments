# 文档导航与系统约定

从[仓库首页](../README.md)开始做离线自检。这里按实际任务列出需要准备的输入、验证方法和下一步。涉及设备的命令分别在采集工作站、推理工作站或 AutoLife 310 上执行，先确认命令所在机器。

## 按任务阅读

| 需要解决的问题 | 阅读顺序 | 可以核对的结果 |
| --- | --- | --- |
| 怎样让多批示范从相近姿态开始 | [Pika 起手采集](init_pose_capture.md) → [桌面标定与导出](policy/data_pipeline.md#桌面标定与逐帧离桌高度) | 批次绑定的模板版本、`pika_table_v1`、`meta/pi05_export_report.json` |
| 两路和三路怎样共用同一个任务 | [相机档案](embodiment/virtual_camera.md) → [20D 状态和动作](policy/policy_contract.md) → [数据整理](policy/data_pipeline.md) | 桌面状态与动作保持一致，图像特征和空相机数量随模式变化 |
| 数据能否用于训练 | [分阶段验收](robot_ops/verification.md) → [训练预检](policy/train.md) | 旁表一致性、单步闭合误差、块统计及预处理往返误差 |
| 怎样核对机器人起手和示范轨迹 | [位姿准备](robot_ops/robot_posture.md) → [录制轨迹回放](../robot_ops/verification/trajectory_replay/README.md) | 固定起手的可达性、执行误差和相对录制轨迹的偏差 |
| 怎样运行微调权重 | [设备连接](embodiment/device_connect.md) → [安全执行](robot_ops/robot_safety.md) → [双端推理](policy/inference.md) → [RTC](../policy/inference/RTC.md) | 服务契约、首帧状态分布、分块引导、限幅和发布结果 |
| 某一轮为什么没有运动 | [会话归档](policy/inference.md#会话归档) → [逐模块复盘](../robot_ops/verification/rollout_debug/README.md) | 对照模型预测、控制计划、安全判定、实际发布与后续反馈 |
| 怎样用 Pika 直接控制双臂 | [UMI 遥操](umi_teleop.md) → [开度映射](embodiment/gripper_mapping.md) | 模拟运行、只读预演、使能和停发检查 |

[实验笔记](record.ipynb)保留设备调研、推导和早期方案。复现实验时，以当前模块文档、配置和会话记录为准。

## 环境与入口

工作站使用 Python ≥ 3.10。`pyproject.toml` 提供项目元数据和 pytest 配置。运行命令前，按任务准备依赖和外部资源。

| 用途 | 所需环境或资源 |
| --- | --- |
| 几何、配置和离线测试 | NumPy、PyYAML、pytest。完整测试还覆盖 SciPy、OpenCV、httpx、aiohttp、数据及回放依赖，并需要 Bash、rsync 和本机回环套接字 |
| 导出与微调 | PyArrow、PyAV、PyTorch、与[训练入口](../policy/train/train_pi05.py)匹配的 LeRobot 环境及本地模型缓存。标定板检测需 `cv2.aruco.CharucoDetector` |
| 轨迹视频和复盘 | 数值回放可用 `--no-video`。视频渲染使用 C++17、Pillow、PyAV 与 Noto Sans CJK。长图和相应测试使用 `NotoSansCJK-Regular.ttc` 和 `NotoSansCJK-Bold.ttc`。Rerun 用于 `.rrd` 预览 |
| 上机 | 工作站有 SSH、rsync、curl 和已核验的模型。310 使用自身 Python、原厂 ROS 2、相机共享内存及同步清单内的代码。工作站 GPU 包留在工作站 |

`scripts/cli.py` 自动把仓库根目录和四个分类目录放入导入路径。`--list` 列出工具，`--self-check` 可跟在分类后。示例中的 `python` 指已激活环境的解释器。

```bash
python scripts/cli.py --list
python scripts/cli.py policy --self-check
python scripts/cli.py verification --preset default_3step
```

直接运行 `python -m` 或文档中的 Python 示例前，在仓库根目录设置短包导入路径。测试脚本自行注入路径，接受模块短名或完整测试路径。

```bash
export PYTHONPATH="$PWD:$PWD/core:$PWD/embodiment:$PWD/policy:$PWD/robot_ops"
export PYTHON_BIN="$(command -v python)"
bash scripts/run_tests.sh relative_pose policy_contract tests/architecture
```

## 一次动作怎样经过系统

1. **示范与状态**。Pika 端根据指尖标定得到左右手规范参考系 $E^*$，再投影到同一桌面系。两手各占 10 维。采集端和机器人端分别实测桌面，两份矩阵的父坐标系不同。
2. **导出和训练**。每手第 $t$ 帧的位姿为 $S_t$，单步动作是 $D_t=S_t^{-1}S_{t+1}$。从 $t$ 开始的第 $k$ 个块目标为 $D_t D_{t+1}\cdots D_{t+k}$，其中 $k$ 从 0 开始。夹爪列直接使用目标绝对开度。帧尾保持最终目标。
3. **推理和细分**。工作站接收图像与桌面状态，返回块锚定动作。310 在原始目标之间插入双臂同步子步。RTC 可以提前请求下一块，控制线程仍逐拍检查。`k_exec` 和 `rtc_offset` 以原始目标为单位，`source_ticks` 连接原始目标与控制拍。
4. **从指间目标到腕部**。设起点腕位为 $W_0$，腕到指间的外参为 $B(g)$。应用累计动作 $A_k$ 后，目标腕位为 $W_k = W_0 B(g_0) A_k B(g_k)^{-1}$。动态 E 使用观测和可执行目标各自的开度。固定外参时，式子化为 $W_0 B A_k B^{-1}$。净空和单步限幅仍须单独检查。
5. **归档**。按 `session_id` 找一次运行，按 `request_id` 或会话内的 `frame_seq` 找一次推理。将 `prediction`、`plan`、`control` 和后续读数对照。RTC 事件可能交错，成功发布也不能说明机械部件已到位。

## 容易混淆的输入

| 对象 | 在哪里使用 | 如何识别 |
| --- | --- | --- |
| Pika 起手模板 | 采集端判断何时开始录制 | `station_only`，绑定工位与模板版本 |
| Pika 桌面标定 | 导出原始定位数据 | `pika_table_v1`，提供 `T_world_from_table` |
| 机器人桌面标定 | 310 推理，或工作站离线回放 | `autolife_table_v1`，提供 `T_base_from_table` 或三个实测点。参见[默认 310 工位数据](../table_calib/autolife_table.json) |
| AutoLife 起手快照 | 工作站离线 IK 与回放 | 配套标定使用 [rollout_init_pose_new.json](../assets/autolife_310/rollout_init_pose_new.json)，无显式参数时核对[快照选择规则](robot_ops/robot_posture.md#怎样选择起手快照)。真机推理重新读取反馈 |
| 策略开度与电机角 | 20D 使用米，安全层内部使用行程比，控制器接收角度 | 标定覆盖 0°–360°，当前指令窗口为 10°–360°。见[换算表](embodiment/gripper_mapping.md#标定换算与执行目标) |

## 模块索引

分类目录不定义 Python 包。以下是 16 个模块的职责和代码入口，详细接口、单位及验证命令列在各模块文档中。

| 模块文档 | 主要输入 → 输出 | 源码 |
| --- | --- | --- |
| [se3_math](core/se3_math.md) | 数值、四元数、旋转矩阵、单调节点 → 校验、插值、位姿表示及误差 | [core/se3_math](../core/se3_math/) |
| [rigid_body](core/rigid_body.md) | 固连外参、连杆规格和角度 → 主体与工具位姿、串联正解、轴向回缩 | [core/rigid_body](../core/rigid_body/) |
| [relative_pose](core/relative_pose.md) | 位姿序列与限步条件 → 局部增量、块目标和同步子步 | [core/relative_pose](../core/relative_pose/) |
| [robot_kinematics](core/robot_kinematics.md) | URDF、STL 和机构参数 → 网格、正逆运动学、四连杆几何 | [core/robot_kinematics](../core/robot_kinematics/) |
| [spatial_calibration](core/spatial_calibration.md) | 球窝位姿样本与旋转对 → 平移标定、手眼旋转及残差 | [core/spatial_calibration](../core/spatial_calibration/) |
| [embodiment_specs](embodiment/embodiment_specs.md) | 设备、侧别、参考点与开度 → 外参、关节拓扑及物理边界 | [embodiment/embodiment_specs](../embodiment/embodiment_specs/) |
| [device_connect](embodiment/device_connect.md) | 串口、SSH、ROS 2 消息 → 采样、反馈和已校验的消息载荷 | [embodiment/device_connect](../embodiment/device_connect/) |
| [virtual_camera](embodiment/virtual_camera.md) | 相机档案、图像与姿态 → 统一视图和像素投影 | [embodiment/virtual_camera](../embodiment/virtual_camera/) |
| [gripper_mapping](embodiment/gripper_mapping.md) | 物理开度或电机角 → 标定开度、行程比与可执行目标 | [embodiment/gripper_mapping](../embodiment/gripper_mapping/) |
| [policy_contract](policy/policy_contract.md) | 双手位姿、开度和元数据 → 20D 编解码及契约校验 | [policy/policy_contract](../policy/policy_contract/) |
| [data_pipeline](policy/data_pipeline.md) | 录制流与标定 → 同步片段、三路或双腕 LeRobot 数据 | [policy/data_pipeline](../policy/data_pipeline/) |
| [train](policy/train.md) | 导出数据与预训练模型 → 预检、微调权重及部署元数据 | [policy/train](../policy/train/) |
| [inference](policy/inference.md) | 图像、反馈和权重 → 动作块、运行记录和会话索引 | [policy/inference](../policy/inference/) |
| [robot_safety](robot_ops/robot_safety.md) | 观测、动作和约束 → 控制计划、发布结果及保护原因 | [robot_ops/robot_safety](../robot_ops/robot_safety/) |
| [robot_posture](robot_ops/robot_posture.md) | 起手快照或手柄输入 → 离线位姿核验、设备探针及遥操 | [robot_ops/robot_posture](../robot_ops/robot_posture/) |
| [verification](robot_ops/verification.md) | 原始数据、导出数据或运行归档 → 审计、仿真与复盘 | [robot_ops/verification](../robot_ops/verification/) |

## 机载部署边界

[同步脚本](../scripts/sync_to_310.sh)把四个分类目录中的白名单文件映射到 310 的扁平目录，保留 `inference/rollouts/`。工作站服务、训练、离线验收、URDF 和标定求解器不随包部署。`--dry-run` 预览远端操作时仍会联系目标机。仅检查本机文件清单时使用新建临时目录。

```bash
stage="$(mktemp -d)"
bash scripts/sync_to_310.sh --local-dest "$stage"
```

默认主机清单包含 [table_calib/autolife_table.json](../table_calib/autolife_table.json)。打包和实际同步都按 `--host` 选择清单，其他主机不接收这份标定。发布前按 [AGENTS.md](../AGENTS.md) 运行功能测试和[六道架构检查](../tests/architecture/test_architecture_decoupling.py)。
