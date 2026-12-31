# 工作站与 AutoLife 310 双端推理

[文档导航](../README.md) · [inference 源码](../../policy/inference/) · [RTC](../../policy/inference/RTC.md) · [复盘工具](../../robot_ops/verification/rollout_debug/README.md)

工作站服务读取微调权重，经 C2 二进制 HTTP 接口接收相机与状态，返回块锚定动作。310 读取本机标定和当次观测，按[安全执行逻辑](../robot_ops/robot_safety.md)规划、检查和发布。首次上机请从[完整流程](#真机实时推理完整操作流程)逐级验证。

## 入口与默认值

在工作站仓库根目录执行。下面三条只读命令不连接机器人。查看向导生成的实际命令时，另运行 `python scripts/cli.py rollout`，按 `g` 预览、`0` 退出。

```bash
python scripts/cli.py inference --inspect-configs
python scripts/cli.py inference --self-check
bash scripts/launch_real_rollout.sh --help
```

| 入口 | 实际读取与覆盖的参数 |
| --- | --- |
| `python scripts/cli.py rollout` | 进入[交互向导](../../policy/inference/interactive_cli.py)。优先读 `PI05_CHECKPOINT`，其次按目录修改时间查找含 `model.safetensors` 的 `artifacts/train/*/checkpoints/*/pretrained_model`。回退路径可能不存在，启动前按 `c` 核对 |
| `python scripts/cli.py server` | 在当前终端直接调用[启动脚本](../../scripts/launch_real_rollout.sh)的 `server` 子命令。默认 `0.0.0.0:18080`、`cuda:1`。使用 `--checkpoint` 或 `PI05_CHECKPOINT` 指定实际的模型目录 |
| 脚本 `dry`、`step`、`run` | 通过 SSH 启动 310。默认访问 `10.1.179.3:18080`，使用 `jpeg_q90`。`--workstation-ip` 指定 310 能访问的工作站地址，`--robot-host` 指定 SSH 目标 |
| 直接运行 Python 并加载两端 YAML | [工作站配置](../../config/workstation_pi05.yaml)为 `127.0.0.1:8080`、`cuda:0`、`bfloat16`、10 次去噪。[机载配置](../../config/robot_autolife_umi_ego.yaml)为 `http://127.0.0.1:8080`、`raw_rgb224`、`dry_run`、40 块、`k_exec=8`、10 Hz |
| 未加载 YAML 的 Python 客户端 | `--rtc`、`--dynamic-e`、`--adaptive-substeps` 和 `--virtual-camera` 均需显式启用。此方式也没有加载工位的安全阈值，上机前应使用受管配置 |

脚本传给 Python 的显式参数优先于 YAML。脚本的工作站检查点默认是 `artifacts/train/bottle_transfer_1227_72_pi05/checkpoints/008000/pretrained_model`，权重未随仓库发布。更换模型后，核对部署元数据、处理器统计和任务文本。工作站和 310 分别使用 `LOCAL_PYTHON` 与 `ROBOT_PYTHON`，这两个变量指向各自机器上的解释器。

## 机器人桌面标定

使用与采集端相同的桌沿原点 O 和正方向。机器人端需要的是桌面在 `Link_Zero_Point` 下的位姿。一个映射点可以对齐位置，单点无法确定三个轴。两手各自核对指尖中心的位置、姿态和开度，保持任务物体与桌面原点的布置一致。

其他工位可将实测结果存成机器人本机的 JSON 或 YAML，并用 `--table-calibration` 或 `rollout.table_calibration` 传入。下面是 YAML 字段模板。若使用 `.json` 扩展名，请按标准 JSON 格式保存。请把占位符替换为以米为单位的数字。三点都在机器人基座系中测量，分别为原点、从原点向桌内的点、从原点向左的点。

```yaml
schema: autolife_table_v1
base_link: Link_Zero_Point
translation_unit: m
axes: [into_table, left, up]
origin_m: [Ox, Oy, Oz]
x_point_m: [Xx, Xy, Xz]
y_point_m: [Yx, Yy, Yz]
```

也可用一个 4×4 的 `T_base_from_table` 代替三行点坐标。前三列为桌面三个单位轴在基座系中的方向，末列为原点和齐次分量。两种写法互斥。文件缺失、点位共线、法向朝下或误传 Pika 的 `T_world_from_table` 时拒绝启动。`table_height_m` 只服务安全围栏。移动机器人底座、桌子或改变桌面原点后需复核标定。

**默认工位文件**为 [table_calib/autolife_table.json](../../table_calib/autolife_table.json)。这是 2026 年 12 月 29 日测量的 `autolife-robot-310` 单一固定头摄视角标定。文件记录 `status=PASS` 和 `motion_authorized=false`。位置与朝向仍须现场交叉核验，尤其要检查底座、桌沿和头摄安装是否改变。

目标为 `ubuntu@10.1.244.50` 时，[同步脚本](../../scripts/sync_to_310.sh)将它作为必需文件，复制到部署根目录的同名路径。`--local-dest` 和 `--dry-run` 同样检查源文件。默认向导自动为 `dry`、`step` 和 `run` 指定该路径。若要用这份标定做录制轨迹回放，显式指定[配套起手快照](../../assets/autolife_310/rollout_init_pose_new.json)，详见[回放示例](../../robot_ops/verification/trajectory_replay/README.md#用仓库标定核对起手)。

向其他主机同步时，脚本不传这份标定。请在目标机准备自己的标定并指定路径。向导可从 `ROBOT_TABLE` 读取，换主机后重新检查第 6 项。使用 Bash 脚本直接启动时，需显式传 `--table-calibration "$ROBOT_TABLE"`，或在机载配置设置 `rollout.table_calibration`。脚本本身初始化该变量为空，单独导出环境变量不会自动传给客户端。

训练和部署元数据的 `table_fingerprint` 记录 Pika 标定来源。运行时保持机器人标定不变，按每次双腕反馈重新计算两手桌面状态。保留原有的初始状态分布检查，程序不会移动双臂去套用某段示范的第一帧。

## 动态指间 E

标准 310 配置的 `rollout.dynamic_e` 默认为 `true`，干跑、单步和闭环共用此设置。全闭时的固定外参 E* 是计算基准。客户端用实际开度计算观测中的指间中心，用限幅后的目标开度换算腕部指令，并检查指尖净空。`adaptive_substeps` 单独控制子步细分。

启动时核对适配器日志中的 `dynamic_e=True`，或检查 `session.jsonl` 首行的 `dynamic_e`。直接运行客户端且不加载配置时，需显式传 `--dynamic-e`。复现实验的固定 E 模式可在启动脚本末尾加 `-- --no-dynamic-e`。

## 实时分块推理

标准配置默认在 `dry` 和 `run` 开启 [RTC](../../policy/inference/RTC.md)，`step` 保持同步逐拍确认。用 `health` 查看服务端 `rtc_enabled`。第一块没有引导前缀，后续块通过 `rtc_applied=True` 和正的 `rtc_offset` 确认实际使用。客户端可传 `--no-rtc` 临时关闭。

## 双臂自适应细分

标准启动脚本和录制回放共用 `config/robot_autolife_umi_ego.yaml`，其中 `rollout.adaptive_substeps` 默认开启。客户端可用 `--no-adaptive-substeps` 关闭，启动脚本可在 `--` 后透传该选项。直接构造 `ClientConfig` 或不加载配置时，须显式设置 `adaptive_substeps=True` 或传 `--adaptive-substeps`。仅用于双臂桌面系 20D 策略，要求真实的 `robot_safety` 包。

每轮先选取 `k_exec` 个策略目标，再把过大的指尖动作和夹爪开合分成同步子步。每拍仍执行原安全检查。标准 10 Hz 下腕部单步上限为 25 mm 和 6.5°，夹爪按四连杆模型最陡开度区间保留 5% 速度余量，每拍约 7.42 mm，并受原行程限制。夹爪限值来自运动学模型，未测得电机真实负载响应。

插入子步会延长本轮用时。若预计末拍已超出锚点有效期，执行器在第一拍之前拒绝整块。同步和 [RTC](../../policy/inference/RTC.md) 使用同一规划器，真机端不会自行调低指令频率。`step_confirm` 逐个子步确认。`dry_run` 延续模拟开度，传给模型的状态仍来自原始观测。

在 `session.jsonl` 中，`source_ticks` 是本轮计划里原始目标对应的累计控制拍数，起点为 0。例如 `[0, 5, 8]` 代表两个目标分别在第 5、8 拍结束。实际执行、限幅、拒绝和发布拍数以 `safety_report` 为准。模型原始动作、训练数据和 C2 协议保持不变。

## 真机实时推理完整操作流程

### 1. 核对设备和文件

- 用[位姿准备工具](../robot_ops/robot_posture.md)检查起手可达性，再现场确认真实腕位、开度、桌高、净空和控制权。退出其他控制任务。有人看守实体急停，人员离开工作空间。
- 310 需运行原厂 ROS 2 控制节点，双腕和关节反馈、三路共享内存相机均可用。工作站能以 SSH 密钥登录 310。参考[设备连接检查](../embodiment/device_connect.md)。
- 将 `CHECKPOINT` 设为本机实际的 `pretrained_model` 或配套 EMA 模型目录，检查 `config.json`、`model.safetensors`、`autolife_deploy_meta.json` 与预处理、后处理统计。机载 `rollout.task` 应与训练数据的任务文本一致。
- 使用前一节的实测桌面文件。改动机器人、桌子、工位原点或相机安装后重新核验。`rollout.table_calibration` 随仓库提供的值为空。

### 2. 选用向导或命令行

**向导**。工作站开两个终端，都运行 `python scripts/cli.py rollout`，按 `c` 核对参数，再按 `g` 检查命令。两个终端的修改各自生效。终端 2 选 `1` 同步，终端 1 选 `2` 保持服务运行。终端 2 可用 `p` 检查权重、服务和可选 SSH 预检，然后分别选 `3` 干跑、`4` 单步、`5` 闭环。每一级通过后再进入下一级。

**命令行**。下文按默认 310 和可信局域网直连举例。`WS_IP` 请换为 310 可达的工作站地址。启动器用 `PI05_INFER_TOKEN` 或复用本机 `~/.config/pi05_rollout/token`，首次需要时生成令牌。两终端应使用同一令牌来源。客户端启动时脚本通过 SSH 写入 310 的 `.session_token`，加载 ROS 2 环境并切换到部署目录。不要把令牌写入命令记录或提交到仓库。

确认工位与文件匹配后，在工作站预览清单，确认部署目录和退役路径后再同步。两条都会连接设备。仅需离线验证时使用[本地打包](../README.md#机载部署边界)。

```bash
bash scripts/sync_to_310.sh --dry-run
bash scripts/launch_real_rollout.sh sync
```

终端 1 启动服务，按实际显卡和权重修改参数。也可使用 `bash scripts/launch_real_rollout.sh server` 加相同参数。

```bash
python scripts/cli.py server --checkpoint "$CHECKPOINT" --device cuda:0 --port 18080
```

若使用 SSH 反向隧道，在工作站另一个终端保持 `ssh -N -R 18080:127.0.0.1:18080 ubuntu@10.1.244.50` 运行，服务端增加 `--host 127.0.0.1`，下文 `WS_IP` 改为 `127.0.0.1`。向导对应的环境变量是 `PI05_HOST` 和 `WORKSTATION_IP`。所有端口需一致。

### 3. 在终端 2 验证服务和干跑

```bash
WS_IP="10.1.179.3"
ROBOT_TABLE="table_calib/autolife_table.json"
bash scripts/launch_real_rollout.sh health --port 18080
```

核对 `status=ok`、`ready=True`、`rtc_enabled`、`device`、`state_format` 和 `ckpt`。`health` 从工作站访问本机回环地址，310 到工作站的连通性需要用 `dry` 检查。

```bash
bash scripts/launch_real_rollout.sh dry \
  --workstation-ip "$WS_IP" --port 18080 --table-calibration "$ROBOT_TABLE"
```

`dry` 会读取真机观测，不发布运动。标准脚本运行 2 块，显式 `--no-rtc` 时运行 1 块。检查首帧分布、三路图像、`dynamic_e` 与 `rtc_applied`。在[会话归档](#会话归档)中确认发布计数为 0。第二块是否使用引导取决于预取是否成功。

### 4. 分开执行单步确认和实机闭环

**以下操作可驱动真机。** 仅在完成干跑并现场检查环境后进行。`step` 默认 3 个动作块、0.5 Hz。每个块可能包含多个原始目标，每个目标还可能展开为多个控制拍。示例先限制为 1 个块。

```bash
bash scripts/launch_real_rollout.sh step --steps 1 \
  --workstation-ip "$WS_IP" --port 18080 --table-calibration "$ROBOT_TABLE"
```

`step_confirm` 关闭 RTC，显式传 `--rtc` 会被拒绝。提示出现时，**回车或 `y` 允许当前拍**，`n` 拒绝，`q` 或 `e` 请求软件急停。批准后执行器再次检查反馈。脚本为人工确认设置 `anchor_max_age_s=60` 和 `heartbeat_interval_s=0`，只在此模式使用。脚本的 `step` 分支从 YAML 读取 `k_exec`，不会转发脚本层的 `--k-exec`。

现场确认动作方向、跟踪、夹爪、停发与保护均符合预期后，再运行闭环。`run` 默认 40 块、`k_exec=8`、10 Hz，启动前需人工确认。下例只请求 1 块。

```bash
bash scripts/launch_real_rollout.sh run --steps 1 \
  --workstation-ip "$WS_IP" --port 18080 --table-calibration "$ROBOT_TABLE"
```

`Ctrl-C` 请求客户端停止后续发布。原厂控制器可能仍在完成已接收的动作，遇到危险立即使用实体急停。客户端不会自动复位。`--steps` 计块，非正值代表持续运行。`--task`、`--no-virtual-camera`、`--no-adaptive-substeps` 等 Python 专用选项放在脚本参数的 `--` 之后。

## 拒绝启动或中途停机

| 现象 | 先检查 |
| --- | --- |
| 找不到模型或桌面文件 | 模型路径在工作站，桌面文件路径在 310。相对路径以机载部署目录为起点。确认默认主机标定已同步，其他主机使用自己的路径 |
| 首帧状态越界 | 标准 `strict_init_state=true`。核对标定方向、起手、开度和模型统计。`init_state_ood_limit=1.15` 是归一化阈值 |
| 三路图像过期或不同步 | 机载标准配置允许最大帧龄 250 ms、三路时间差 100 ms。核对相机生产者和共享内存 |
| 服务不可用、心跳超时或 HTTP 429 | 分开检查本机健康接口、310 到工作站的路径、令牌和 GPU 占用。429 表示并发推理受限 |
| RTC 不可用或前缀被丢弃 | 核对两端配置、模型契约、`rtc_discard` 和重叠段限幅。只运行首块无法验证前缀 |
| 跟踪停滞或净空检查失败 | 停止试验，核对控制器状态、障碍物和实际位姿。对照[安全报告](../robot_ops/robot_safety.md)和逐拍记录定位原因 |

## 会话归档

用同版工作站服务与机载代码运行上面的 `dry`、`step` 或 `run`。启动行打印 `session=<会话ID>`。退出后，启动脚本从 310 取回本次记录，在工作站生成 **`artifacts/rollouts/<会话ID>/index.html`**。打开页面，拖动采集帧滑块即可对照三路录像、原图和工作站实际解码的模型输入图。页面会列出缺失记录，点击“模型 NPZ”可取出该次张量。若有可用采集帧，还会生成[逐模块复盘](../../robot_ops/verification/rollout_debug/README.md)，可从首页进入逐拍查询、调试长图或逐轮坐标。

| 文件 | 内容 |
| --- | --- |
| `session.jsonl` | 按事件记录会话配置、采集、预测、规划、控制、耗时、急停与结束汇总 |
| `native/step_000001_{head,left_wrist,right_wrist}.png` | 同一次拍照的原生分辨率画面，在虚拟相机重映射和缩放前保留 |
| `frames/*.jpg` | 310 端的 224×224 输入预览，兼容原有复盘工具 |
| `model/*.png` | 工作站收到并解码的三路 224×224 RGB，包含传输编码的影响 |
| `model/step_000001.npz` | 预处理器返回的 batch、RTC 参数、反归一化前的策略输出、最终动作块 |
| `videos/{head,left_wrist,right_wrist}.mp4` | 工作站用 PyAV 离线生成的三路 H.264 录像，按机载采样时间播放 |
| `videos/*.mjpg`、`videos/timeline.jsonl` | 310 原始录像流、每次采样的单调时钟、各相机生产者时间戳、偏移、长度及错误 |
| `index.json` | 每次拍照对应的模型文件、录像秒数、执行与发布计数、缺失清单、`issues` 和可用的 `module_io.files` |
| `module-io/` | 逐拍查询页、逐轮 CSV、JSONL、标定摘要、调试长图和数据包。包含工位及运行数据，按私有资料保管 |

**按 `request_id` 或同一会话的 `frame_seq` 对齐**。RTC 会在上一块控制期间预取下一块，事件可能交错。`capture` 给出 `anchor_obs` 和完整 `state_f32`。`request` 或 `rtc_request` 表示尝试发起推理，即使超时也可查到帧号和 RTC 前缀。`prediction.chunk` 包含服务器返回的所有行。`rtc_offset` 表示已经消耗的原始行数，`plan.execution_chunk` 是交给安全层的控制序列，`source_ticks` 给出各原始目标对应的累计控制拍数。`control` 按 `step_index` 记录安全判定所用观测、映射目标、耦合限幅诊断、实际发布标志和载荷。影子模式用模拟反馈，实机发布成功也不能证明机械臂到位。`step.safety_report` 汇总该块。被丢弃的预取和失败请求可能没有 `step`，请同时看 `rtc_discard`、`estop`、`frame_error` 和 `session_end`。

在工作站进入会话目录后，选择实际存在且预测成功的 NPZ。以下示例读取第 1 帧。

```python
import numpy as np

with np.load("model/step_000001.npz", allow_pickle=False) as record:
    print(record.files)
    print(record["pre.observation.state"])  # 预处理器返回的状态
    print(record["policy_output"])         # 反归一化前，保留 batch 维
    print(record["chunk"])                 # 后处理返回的全部动作
```

**资源和回收**。默认每次推理存图，录像独立按 10 fps 采样。310 优先透传已有 JPEG，其他流由低优先级进程编码。图像和模型文件各自最多保留 4 个待写任务，过载时记录缺失，不等待空槽。机载 JSONL 或已入队的快照实际写入失败时仍按安全策略停止。独立录像错误通过 `session_end.video` 和复盘页列出。两端都会占用磁盘，310 端保留原件。640×480 三路原图每组约 2.8 MB，另计录像与模型数据。高频或持续运行前检查空间。

- 在客户端命令加 `--video-fps 5` 可降低录像负载，`--video-fps 0` 关闭录像。`--no-save-frames` 单独关闭 310 的推理快照。
- 在 `server` 加 `--no-save-model-io` 可关闭工作站输入图和张量记录。模拟引擎没有真实的 π0.5 预处理器，索引会标出未生成模型记录的帧。真实模型异常时，`failed_stage` 标识失败阶段，NPZ 仅保留已经产生的数据。
- 用 `--no-collect` 可暂缓回传。生成索引前给未落盘模型文件最多 3 秒额外时间。手动运行客户端、断线、文件晚到或回传失败后，只需执行下方 `collect`，无需再次运行机器人。若曾指定 `--robot-host` 或 `--log-dir`，取回时也传相同选项。自定义工作站目录时，在两个终端设置相同的 `PI05_LOCAL_ROLLOUT_DIR`。
- 默认 310 目录为 `inference/rollouts/<会话ID>/`。已有 `session.jsonl` 的自定义目录会在其下另建会话子目录，避免覆盖以前的快照。

```bash
bash scripts/launch_real_rollout.sh collect "$SESSION_ID"
```

如果原件已在本机，可以只[重新生成复盘](../../robot_ops/verification/rollout_debug/README.md)，无需连接 310。只保留了部分文件时，先看 `index.json` 的 `issues` 和 `missing_model_frames`。回传失败不会改变客户端退出码，必须单独确认归档成功。

## 源码与离线测试

- [配置加载](../../policy/inference/configs/loader.py)校验两端配置与桌面标定。[shared](../../policy/inference/shared/)定义 C2 消息和日志写入器。
- [workstation](../../policy/inference/workstation/)负责权重、处理器、GPU 推理、HTTP 服务、模型日志和基础索引，保留在工作站。
- [robot](../../policy/inference/robot/)负责相机、状态、心跳、滚动执行与遥测。与 `configs` 和 `shared` 一起扁平部署到 310 的 `inference/`。机载端不加载 PyTorch、LeRobot 或离线运动学包。

```bash
bash scripts/run_tests.sh inference tests/robot_ops/verification/test_rollout_debug.py tests/architecture
```
