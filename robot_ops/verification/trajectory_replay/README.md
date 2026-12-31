# AutoLife 单条轨迹回放

[文档导航](../../../docs/README.md) · [离线验收](../../../docs/robot_ops/verification.md) · [模型会话复盘](../rollout_debug/README.md)

从桌面系 LeRobot v3 数据集中选一条，按帧回放录制动作。只运行工作站 CPU 上的 URDF 仿真和安全检查。无需训练统计、策略权重或 GPU，不连接真机。

## 使用

在仓库根目录运行 `python scripts/cli.py`，依次选 **4 真机安全与离线验算 → 3 单条轨迹回放（离线）**。也可用下面的短命令。输入数据集目录后，程序会核对 episode 总数，列出导出编号、帧数和录制来源。输入一个从 0 开始的编号即可回放，输入 `q` 返回。

```bash
python scripts/cli.py trajectory_replay
```

统一入口会在显示总菜单、`robot_ops` 菜单或启动回放前检查 Python 依赖。当前环境缺少 `pyarrow` 或视频所需的 `av` 时，会尝试用 `~/miniconda3/envs/lerobot/bin/python` 重新启动一次。可用 `PYTHON_BIN` 指定其他解释器路径。不会安装包或更改终端的 Conda 环境。

将 `DATASET` 设为含 `meta/info.json` 的 LeRobot 导出目录，`INIT` 为工作站上的起手 JSON，`TABLE` 为配套机器人标定。下例中的 71 是第 72 条，数据不足时请从清单选择有效编号。

```bash
python scripts/cli.py trajectory_replay --dataset "$DATASET" --list
python scripts/cli.py robot_ops trajectory_replay \
  --dataset "$DATASET" --episode 71 \
  --init-pose-json "$INIT" --table-calibration "$TABLE"
```

- `--init-pose-json` 指向双爪全开的固定起手文件。兼容标定上限和控制器可达的最大开度。没有对应的本机配置时使用仓库默认快照。起手不随选中的片段改变。
- `--table-calibration` 指向 AutoLife 的桌面标定。与起手内嵌变换或采集布局指纹冲突时拒绝回放。起手缺内嵌变换时标记 `unverified`。未提供标定时不绘制桌面，不计算相对于采集的绝对误差。
- `--adaptive-substeps` 启用双臂同步细分，默认读取标准推理配置并开启。用 `--no-adaptive-substeps` 对照原时序，每个原始目标只执行一拍。直接调用底层 `simulate` 时需显式传 `adaptive_substeps=True`。
- `--hz` 固定仿真和视频频率。省略时从推理配置的频率开始。开启细分后，若整段回放的关节三阶差分估算超过控制器加加速度限值，离线程序会降低频率重新细分、复算，直到达标、保护停止或达到频率下界。此复算仅用于离线轨迹，不能预测实机控制器的内部平滑行为。
- `--no-video` 只保存数值结果，不解码相机视频。渲染需要 C++17 编译器、Pillow、Noto Sans CJK 字体及支持 libx264 的 PyAV。
- `--out-dir` 指定新目录。默认写入 `artifacts/verification/trajectory_replay/ep编号_时间戳/`，不覆盖已有文件。

## 用仓库标定核对起手

以下示例仅适用于采集布局指纹匹配的瓶子交接数据。使用[默认 310 的桌面标定](../../../table_calib/autolife_table.json)时，务必同时传入[配套模型快照](../../../assets/autolife_310/rollout_init_pose_new.json)。在仓库根目录运行，输出目录由程序新建。

```bash
python scripts/cli.py trajectory_replay --dataset "$DATASET" --episode 71 --no-video \
  --init-pose-json assets/autolife_310/rollout_init_pose_new.json \
  --table-calibration table_calib/autolife_table.json
```

先在 `report.json` 看 `table_pairing`。`matched` 表示快照内嵌变换与指定标定相符，`unverified` 表示快照未附变换，`no_table` 表示未提供标定。仓库原默认 `rollout_init_pose.json` 的桌面变换与这份标定不同，程序会拒绝该组合。换用其他工位前先检查布局、标定和起手是否配套。

## 本机工位（可选）

本机可在 `~/.config/pi05_rollout/trajectory_replay.json` 中填写 `dataset`、`init_pose_json`、`table_calibration` 三个绝对路径，并可用 `output_root` 指定回放输出父目录。已有本机配置时，交互界面在数据集提示处按回车即可使用该目录，也可以直接运行 `python scripts/cli.py trajectory_replay --episode 71`。

只有选中配置对应的数据集时才会自动使用配套的起手、标定和输出目录。显式指定起手或标定任一参数时，程序会跳过本机的整组起手与标定，建议两项一起传入。生成视频后，若当前终端已连接 VS Code 且具备 `code` 命令，程序会尝试打开 MP4。原入口 `python robot_ops/verification/trajectory_replay` 使用相同参数。

## 轨迹含义

桌面系 `observation.state` 是录制的双手 E* 位姿和开度。`action` 是各手局部位姿增量及下一帧的绝对开度。N 帧有 N−1 次转移，最后一行为静止保持。调用 `policy_contract` 将实际转移按顺序组合成安全执行器需要的块内累计增量，最后一块只执行剩余步数。

| 输出 | 内容 |
| --- | --- |
| `replay.mp4` | 左侧为 AutoLife 仿真反馈，右侧为同步录制画面，下方为原始桌面系轨迹、高度和开度。 |
| `report.json` | 回放步数、保护原因、限幅和关节速度。`executed_vs_goal` 对照固定起手展开的理想目标，`executed_vs_recorded` 对照标定后录制的绝对位置。统计范围仅包含有仿真反馈的帧。 |
| `frames.csv` | 每个录制帧每手一行。录制坐标在桌面系，目标和反馈在基座系，`simulation_s` 是对应目标完成时的仿真时间。未完成的目标不补写反馈和完成时间。 |
| `trajectory.npz` | 原始 20D 状态、动作、左右 E* 目标和已完成端点的反馈。`source_ticks` 从 0 开始，将原始端点映射到控制拍。逐拍数组 `substep_joints_rad` 和 `substep_gap_m` 含起手，第二维为左、右手。 |
| `init_pose.json` 和可选的 `table_calibration.*` | 本次回放读取的固定起手及桌面标定副本。 |

正常完成返回 0。安全保护触发时报告为 `STOPPED` 并返回 2。视频保留停止时的机器人姿态，录制画面和轨迹继续显示，表格不补写停止后的反馈。仿真使用七轴机械臂运动学、四连杆夹爪和项目安全限制，不模拟真实受力、摩擦或物体接触。

[回放入口](__main__.py)从[机载配置](../../../config/robot_autolife_umi_ego.yaml)读取每块执行目标数、频率、细分开关和部分安全参数。[录制回放](simulation.py)使用固定 $E^*$ 和录制动作，未启用推理客户端的动态 E 或 RTC。需要核对这两项时请使用[会话复盘](../rollout_debug/README.md)。

10 Hz 时腕部单步平移上限 25 mm，旋转上限 6.5°，夹爪开度变化上限为标定行程的 0.15。转角还受腕部角速度上限约束，20 Hz 时为 4.5°。`safety_max_rot_deg` 记录本次有效转角上限。`wrist_clamped_steps` 和 `gripper_clamped_steps` 分别按步计数，同一步可能同时触发两项。`max_gripper_speed_ratio` 大于 1 表示需求超过模型连杆速度上限，即使轨迹完整回放也需复核。

细分时，夹爪开度还受模型限速约束，10 Hz 下每拍约 7.42 mm。视频逐拍显示仿真反馈，原始画面和曲线在对应端点切换。`executed_steps` 统计完整录制目标，`executed_substeps` 统计实际仿真拍数，`duration_s` 为运动时长。若中途停止，已执行的部分子步仍计入后两项。

`requested_hz` 和 `simulation_hz` 分别记录起始和最终仿真频率。`initial_joint_jerk_ratio` 与 `max_joint_jerk_ratio` 对应首次和末次估算。采样不足 4 帧时该值为空。显式固定频率时仍会报告超限，`COMPLETED` 仅表示走完轨迹。仅需慢放画面时请调整播放器速度。

## 离线验证

在仓库根目录运行。

```bash
bash scripts/run_tests.sh tests/robot_ops/verification/test_trajectory_replay.py tests/test_cli.py
```
