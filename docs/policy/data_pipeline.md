# 从 Pika 录制到 LeRobot v3.0 数据集

[文档导航](../README.md) · [data_pipeline 源码](../../policy/data_pipeline/) · [测试](../../tests/policy/data_pipeline/)

## 先确认手里的数据

| 现有输入 | 下一步 | 预期结果 |
| --- | --- | --- |
| Pika 原始任务目录或单条 episode | 检查同步、定位跳变、重复帧和裁剪结果 | `plan.json` 列出对齐与保留片段。原始编号可能对应多个导出编号 |
| 原始任务和同一工位的 Pika 标定 | 在转换向导指定 `--table-calibration`，确认输出目录、相机模式和任务文本 | LeRobot 数据、视频、桌面旁表和带标定指纹的部署元数据 |
| 已导出的三路 `umi_ego` | 用 `umi_strip` 生成双腕 `umi` 并验证 | 保留双腕视频、桌面状态、局部动作及帧映射，移除头摄并重算统计 |
| 已导出的两路或三路数据 | 运行[验收](../robot_ops/verification.md)和[训练预检](train.md) | 核对导出编号、桌面状态、动作闭合及模型输入输出形状 |

Pika 模板的回位检查见[起手采集](../init_pose_capture.md)。`capture_gate.py` 管理采集判定，`table_calibration.py` 求解桌面，`table_poses.py` 生成和检查高精度旁表。三者各用不同输入。

## 子包与单功能模块划分

### 1. `policy/data_pipeline/raw_sync/` —— 原始采集同步体检与对齐切段

| 模块 | 职责 |
| :--- | :--- |
| `raw_sync/models.py` | 复用 `embodiment_specs.pika` 原始通道常量与 `policy_contract.validate_state_mode`，定义 `FilterConfig`、`EpisodeFilterPlan` 等数据结构 |
| `raw_sync/timestamp_cadence.py` | 精确 `int64` 纳秒时间戳解析、有理数帧率步长边界计算与最近邻索引匹配 |
| `raw_sync/channel_loader.py` | 原始传感器通道发现、位姿流加载（复用 `spatial_calibration.load_pose_json_se3`）与夹爪物理米读取 |
| `raw_sync/sync_stats.py` | 单通道原始频率统计与跨通道对等同步时间差（peer delta）统计 |
| `raw_sync/pose_jump_detector.py` | 基于 `se3_math.geodesic_angle_deg_batch` 的高频 `SO(3)` 位姿跳变、冻结检测与欧拉角翻折审计 |
| `raw_sync/duplicate_frame_dp.py` | 全局最优 $O(N)$ 动态规划重复图像帧消解 |
| `raw_sync/segment_slicer.py` | 有效帧掩码连续切段、最短片段过滤与尾部静态裁剪 |
| `raw_sync/double_click_trim.py` | Pika 双爪尾部双击停止/退出脉冲检测与截止时间戳定位 |
| `raw_sync/episode_aligner.py` | 单集对齐体检总编排 `align_and_filter_episode`（支持严格对齐、因果 ZOH 单帧桥接与双击裁剪） |
| `raw_sync/filter_cli.py` | 命令行与交互入口共用 `filter_episodes`，由 `FilterBatch` 汇总并保存过滤计划 |

### 2. `policy/data_pipeline/pi05_export/` —— Pika 原始采集 → π0.5 LeRobot v3.0 转换

| 模块 | 职责 |
| :--- | :--- |
| `pi05_export/exporter.py` | 调用 `raw_sync.align_and_filter_episode` 获取对齐片段，组合 `embodiment_specs`、`spatial_calibration`、`virtual_camera`、`gripper_mapping` 与 `policy_contract` 导出 LeRobot v3.0 数据集（`export_dataset_to_pi05_lerobot`） |

导出和剥离共用 `staged_dataset`，先写到目标同一文件系统的临时目录，写完再替换。覆盖时需要同时容纳新旧两份数据。交互入口按用户的覆盖选择执行。直接调用 `export_dataset_to_pi05_lerobot` 保留原来的覆盖行为，可传 `overwrite=False` 拒绝覆盖。

### 3. `policy/data_pipeline/umi_strip/` —— 三路 `umi_ego` → 纯双腕 `umi` 无损剥离

| 模块 | 职责 |
| :--- | :--- |
| `umi_strip/parquet_io.py` | Parquet 表/列读写、原子落盘与页脚 `b"huggingface"`/`b"pandas"` 头摄清理 |
| `umi_strip/source_discovery.py` | `UmiEgoSource` 源数据集 `policy_contract` 契约 fail-fast 核验与分片路径扫描 |
| `umi_strip/chunk_stats.py` | 逐维精确 `float64` 桌面状态统计量与 50 步块锚定动作统计量重算 |
| `umi_strip/table_invariants.py` | 按手验证桌面状态右乘局部增量后与下一帧一致，同时校验开度时序与末帧保持 |
| `umi_strip/data_pass.py` | 只接受桌面系双手状态，逐值保留状态与动作，双腕视频零重编码硬链接或复制 |
| `umi_strip/meta_pass.py` | `meta/episodes/*.parquet`、`info.json`、`stats.json`、`pi05_chunk_anchored_stats.json` 与 `autolife_deploy_meta.json` 生成 |
| `umi_strip/strip_runner.py` | `strip_umi_ego_dataset_to_umi` 组织剥离、校验与写入 |
| `umi_strip/verify.py` | `verify_stripped_umi_dataset` 独立验收（基于 `policy_contract` 自包含核验 20D 块锚定契约与统计量，零 `train` 依赖） |
| `umi_strip/strip_cli.py` | CLI 参数解析与入口 `main()` |

### 4. 可交互终端启动器与数据探测器

| 模块 | 职责 |
| :--- | :--- |
| `dataset_inspector.py` | 自动识别单条 episode / 原始任务目录 / LeRobot v3 目录（`classify_path`, `inspect_raw_dataset`, `inspect_lerobot_v3_dataset`） |
| `launcher_state.py` | 输出根目录持久化与 `<output_root>/log.json` 原子追加记录 |
| `interactive_cli.py` | 串联原始数据体检、LeRobot v3.0 导出与 `umi_strip` 剥离的交互终端入口 |

## 常用命令行

在仓库根目录运行。`RAW` 是原始任务或 episode 目录，`PIKA_TABLE` 是该批次的 Pika 标定 JSON。只做同步体检时不需要桌面标定。

```bash
python policy/data_pipeline/raw_sync/filter_cli.py "$RAW" --output-plan ./plan.json
python scripts/cli.py data_pipeline --input "$RAW" --table-calibration "$PIKA_TABLE"
```

向导仍需交互确认。第一次导出建议使用空的新目录。导出后，从 `meta/pi05_export_report.json` 找原始片段与导出编号，从 `meta/tasks.parquet` 核对任务文本。`data/` 中的 `action` 是单步增量，`meta/pi05_chunk_anchored_stats.json` 则对应训练时的累计目标，两者不可互换。

`DATASET` 指向三路数据集根目录，`UMI_DATASET` 指向新的双腕目录。第一条命令执行剥离并验收，第二条仅复核已存在的两套数据。

```bash
python policy/data_pipeline/umi_strip/strip_cli.py \
  --src "$DATASET" --dst "$UMI_DATASET" --video-mode copy --verify
python policy/data_pipeline/umi_strip/strip_cli.py \
  --src "$DATASET" --dst "$UMI_DATASET" --verify-only
bash scripts/run_tests.sh data_pipeline
```

`--video-mode hardlink` 适合在同一文件系统复用视频，硬链接共享文件内容。复制模式保留独立副本。核对 `meta/table_poses.parquet` 后再看 `meta/autolife_deploy_meta.json` 中的状态格式、桌面轴向和标定指纹。

## 桌面标定与逐帧离桌高度

Pika Studio 负责采集。转换原生批次前必须提供本工位的 `pika_table_v1` 标定。`observation.state` 为两手在同一桌面系中的位姿和物理开度。导出器将同一次投影的高精度结果写入 `meta/table_poses.parquet`，按 `STATE_20D_NAMES` 顺序转为 `float32` 后须与训练列逐值一致。块统计与部署元数据绑定采集端标定指纹。局部动作、RGB 图像和三列索引保持原有含义。

### 1. 固定标定板

面对桌沿，选前沿固定点 O，向桌内为 +X，向左为 +Y，垂直桌面向上为 +Z。先关遥操作，确认基站和头部定位正常。固定横放的 7×5 ChArUco 板（DICT_5X5_100），标题在远端，标尺靠近人。让格区下边平行桌沿，纸张平整，避免反光。标定后可以拿走纸。

下面是一次实测布局。每次打印须按自己的尺复核，避免缩放两次。

| 测量 | 传给程序的值 |
| --- | --- |
| 100 mm 标尺实长 97 mm | 采帧格长 34 × 0.97 = 32.98 mm，码长 25 × 0.97 = 24.25 mm |
| 原点在桌左前角向右 60 cm | `--origin-from-left-mm 600`，用于记录工位 |
| 纸底边贴桌沿，格区近边的白边实测 3.05 cm | `--front-gap-mm 30.5`，直接量格区到桌前沿 |
| 纸宽 296 mm，左右白边各 32.5 mm，纸中心对准 O | `--center-left-mm 0`，格区中心在 O 左边为正，右边为负。另用实测格区宽度 296 − 32.5 × 2 = 231 mm 校核缩放 |
| 单层薄纸平铺，忽略纸厚 | `--surface-mm 0`，有垫板时填印刷面相对裸桌面的实测高度 |

此例格区中心在 O 向桌内 112.95 mm。程序用头摄原始彩色图、曝光时刻插值的头部定位和已有头摄内外参求 `T_world_from_table`，平移用米。手机照片只能核对摆放和刻度。

### 2. 采集独立标定会话

在已有的 Pika ROS 采集环境运行配套的 `ego_handeye_calib/capture_calib_data.py`。示例假定 Studio 已启动头部定位、D405 和鱼眼，Docker 已挂载工作区。此命令只采集同步帧，不会重算手眼和内参。

```bash
session="$HOME/pika_ros/output/table_calibration/session_$(date -u +%Y%m%dT%H%M%SZ)"
docker exec -it -e ROS_DOMAIN_ID=42 -w "$HOME/pika_ros/scripts/ego_handeye_calib" pika_humble \
  bash -lc 'source /opt/ros/humble/setup.bash && python3 -B capture_calib_data.py \
    --cols 7 --rows 5 --square-mm 32.98 --marker-mm 24.25 --min-corners 14 --output-dir "$1"' _ "$session"
```

从中间、左、右、稍高等位置朝向纸中心，保持整块格区可见。每个位置静置至少半秒，按回车采 1–3 帧，确认 D405 至少 14 个角点。最后按 `q` 退出。桌面标定需要至少四个不同机位，相机中心应相隔 5 cm 以上，建议移动约 10 cm，无须精确测量。近邻连拍合并为一组，最后一个独立机位单独验收。拟合时各机位等权，先平均旋转，再固定旋转并最小化各机位的角点重投影均方误差来求平移。独立验收机位不参与这两步。更换基站标定、定位器重新定位、板移动或更换相机安装后请新开会话。

### 3. 求解并指定批次

回到本仓库的 Python 环境，使用带 `cv2.aruco.CharucoDetector` 的 OpenCV。运行以下命令，`RAW` 设为待转换的原始数据路径。

```bash
python policy/data_pipeline/table_calibration.py "$session/samples.json" \
  --board-width-mm 231 --front-gap-mm 30.5 --center-left-mm 0 --origin-from-left-mm 600 --surface-mm 0 \
  --output "$session/table.json"
python scripts/cli.py data_pipeline --input "$RAW" --table-calibration "$session/table.json"
```

单帧角点重投影 RMS 上限 2 px。所有视角（含独立验收）相对拟合结果的原点偏差上限 10 mm，旋转偏差上限 2°，重投影 RMS 上限 8 px。这些检查衡量重复性。尺量、纸张平整度、头摄安装和基站系统偏差仍需现场核验。标定未通过时不会写入新标定，输出路径已有文件时拒绝覆盖。

- 菜单 `[6]` 可选择或清除本批次的标定文件，`[1]` 或 `[3]` 转换。Python 对应参数为 `export_dataset_to_pi05_lerobot(..., table_calibration=path)`。只给同一工位、同一定位坐标的数据指定该标定。切换批次会清除标定文件选择。程序无法从旧原生数据自动判断桌子是否移动。基站重标后重新标桌，使用新的起手模板和批次。
- 可追加 `--pika-pivot-reports left.json right.json`，或在 Python 传 `pika_pivot_reports=(left, right)`。两份[球窝标定报告](../core/spatial_calibration.md)须为 PASS，左右和参考点须与配置一致。只应用驱动输出到 E* 的残差，不能同时指定非零手动偏移。无报告、无手动偏移时使用驱动名义值。
- `meta/table_poses.parquet` 的 `index`、`episode_index`、`frame_index` 与 LeRobot 数据逐行对应。各手依次记录 XYZ、旋转矩阵前两列和夹爪开度，长度单位米。`left_z` 和 `right_z` 是双手 E* 到桌面的有符号高度。它们不保证是张开时实体指垫最低点的净空。起手高度按示范任务确定，没有固定 10 cm 要求。
- `meta/pi05_export_report.json` 的 `table_calibration` 保存矩阵、尺寸、相机指纹和质检。每个 `exported_segments` 条目包含 `table_start_20d` 和 `table_min_z_m`。三路剥离为双腕后保留该记录和轨迹。[桌面相对机器人基座的变换](inference.md#机器人桌面标定)需要另测，禁止把采集端矩阵直接用作机器人目标。
