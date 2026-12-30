# `inference`（[`policy/inference/`](../../policy/inference/)）

L2 工作站与 AutoLife 310 分块推理系统（工作站源码位于 `policy/inference/`，同步至 AutoLife 310 机载端映射为扁平目录 `<ROBOT_DIR>/inference/`）。推理超参数统一存放在仓库根目录 [`config/`](../../config/) 下（支持 `--config` 加载，CLI 显式参数优先）。

机载子集（`__init__.py`、`configs/`、`shared/`、`robot/`）零 `torch` / `lerobot` / `aiohttp` / `pickle` / `robot_kinematics` / `spatial_calibration` / `robot_posture` / `data_pipeline` / `train` 依赖，仅复用机载包 `se3_math`、`rigid_body`、`relative_pose`、`embodiment_specs`、`device_connect`、`virtual_camera`、`gripper_mapping`、`policy_contract` 与 `robot_safety`（`yaml` 与 `cv2` 仅在 I/O 边界函数内延迟导入）。

## 目录结构

```text
config/
├── workstation_pi05.yaml           # 本地工作站 GPU 推理超参（不随 310 同步）
└── robot_autolife_umi_ego.yaml     # AutoLife 310 滚动控制、首帧状态检查与安全围栏超参

policy/inference/                   # AutoLife 310 机载同步后为扁平目录 inference/
├── configs/
│   └── loader.py                   # 严格键名校验配置加载器（yaml 延迟导入）
├── shared/                         # 双端共享二进制通信协议 C2（零 ML / 零 pickle）
│   ├── frame_header.py             # C2 魔数、版本、相机/鉴权常量、ProtocolError 与二进制头读写
│   ├── log_writer.py               # 机载与工作站共用的有界后台写入器
│   ├── request_codec.py            # InferRequest 与请求帧编解码
│   ├── response_codec.py           # InferResponse、HealthResponse 与响应编解码
│   └── protocol.py                 # 统一门面导出全部 C2 协议符号
├── workstation/                    # 本地 RTX 3090 工作站服务端（依赖 torch/lerobot/aiohttp/train/policy_contract）
│   ├── checkpoint_validator.py     # 基座快照、相机特征映射、统计量提取与 20D 部署契约校验
│   ├── mock_engine.py              # EngineOutput、InferenceEngine 协议与纯 CPU MockPI05Engine
│   ├── pi05_engine.py              # PI05InferenceEngine（strict=True 权重加载与 GPU 推理）
│   ├── model_log.py                # 工作站解码输入和策略张量落盘
│   ├── rollout_report.py           # 归档核对、视频转码与离线复盘页生成
│   ├── http_app.py                 # InferenceServerApp（aiohttp 鉴权、单卡互斥锁与 429 背压）
│   └── server.py                   # 工作站 CLI 入口
├── robot/                          # AutoLife 310 机载客户端（标准库 HTTP + numpy；cv2 延迟导入）
│   ├── client_config.py            # ClientConfig / SessionSummary 与构造期边界校验
│   ├── camera_image.py             # 等比 letterbox 预处理与时间戳新鲜度/偏差计算
│   ├── shm_camera.py               # AutoLifeCameraRig / VirtualizingCameraRig 相机采集与虚拟相机重映射
│   ├── mock_camera.py              # MockCameraRig（确定性合成图与本地目录回放）
│   ├── state_encoder.py            # RobotObservation → 20D 状态编码（组装 policy_contract + embodiment_specs + gripper_mapping）
│   ├── ood_gates.py                # /health 契约、初始状态 OOD 与响应动作契约门禁
│   ├── heartbeat.py                # 后台 Wi-Fi /health 心跳看门狗
│   ├── safety_fallback.py          # 内存 dry-run 降级桩（永不驱真机）
│   ├── safety_adapter.py           # 对接 robot_safety SafeMotionExecutor 与标定适配器注册
│   ├── http_transport.py           # 标准库 HTTP C2 客户端传输封装
│   ├── rollout_loop.py             # 信号安装/恢复与 SyncInferenceClient 20 Hz 主循环
│   ├── telemetry_logger.py         # 分阶段 JSONL、输入预览和原图
│   ├── video_recorder.py           # 独立三路共享内存录像进程
│   └── client.py                   # 机载客户端 CLI 入口
├── interactive_cli.py              # 工作站离线双端配置对账、C2 协议压测与在线 /health 探测交互终端
└── rollouts/                       # 工作站软链至 ../../artifacts/rollouts；机载扁平 inference/rollouts/ 由 sync_to_310.sh 保护
```

## 机器人桌面标定

使用与采集端相同的桌沿原点 O 和正方向。机器人端需要的是桌面在 `Link_Zero_Point` 下的位姿。一个映射点可以对齐位置，单点无法确定三个轴。两手各自核对指尖中心的位置、姿态和开度，保持任务物体与桌面原点的布置一致。

将实测结果存成机器人本机的 JSON 或 YAML，并用 `--table-calibration` 或 `rollout.table_calibration` 传入。下面是字段模板。请把占位符替换为以米为单位的数字。三点都在机器人基座系中测量，分别为原点、从原点向桌内的点、从原点向左的点。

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

训练和部署元数据的 `table_fingerprint` 记录 Pika 标定来源。运行时保持机器人标定不变，按每次双腕反馈重新计算两手桌面状态。保留原有的初始状态分布检查，程序不会移动双臂去套用某段示范的第一帧。

## 双臂自适应细分

标准启动脚本和录制回放共用 `config/robot_autolife_umi_ego.yaml`，其中 `rollout.adaptive_substeps` 默认开启。客户端可用 `--no-adaptive-substeps` 关闭，启动脚本可在 `--` 后透传该选项。直接构造 `ClientConfig` 或不加载配置时，须显式设置 `adaptive_substeps=True` 或传 `--adaptive-substeps`。仅用于双臂桌面系 20D 策略，要求真实的 `robot_safety` 包。

每轮先选取 `k_exec` 个策略目标，再把过大的指尖动作和夹爪开合分成同步子步。每拍仍执行原安全检查。标准 10 Hz 下腕部单步上限为 25 mm 和 6.5°，夹爪按四连杆模型最陡开度区间保留 5% 速度余量，每拍约 7.42 mm，并受原行程限制。夹爪限值来自运动学模型，未测得电机真实负载响应。

插入子步会延长本轮用时。若预计末拍已超出锚点有效期，执行器在第一拍之前拒绝整块。同步和 [RTC](../../policy/inference/RTC.md) 使用同一规划器，真机端不会自行调低指令频率。`step_confirm` 逐个子步确认。`dry_run` 延续模拟开度，传给模型的状态仍来自原始观测。

在 `session.jsonl` 中，`source_ticks` 是本轮计划里原始目标对应的累计控制拍数，起点为 0。例如 `[0, 5, 8]` 代表两个目标分别在第 5、8 拍结束。实际执行、限幅、拒绝和发布拍数以 `safety_report` 为准。模型原始动作、训练数据和 C2 协议保持不变。

## 真机实时推理完整操作流程

真机实时推理采用**双机协同架构**：工作站 RTX 3090 负责运行 `server.py` 做 GPU 推理，AutoLife 310 工控机运行零 ML 依赖的 `inference/robot/client.py`，通过 C2 二进制 HTTP 协议循环拍照、编码 20D 桌面系状态、获取 50 步动作块，并交由 `robot_safety` 四重围栏与三道熔断以 10–20 Hz 滚动控制真机。

### 1. 上机前必检清单（缺一不可）

1. **网络与免密 SSH**：工作站可免密 SSH 登录 310（默认 `ubuntu@10.1.244.50`），且 310 可访问工作站推理端口（同 Wi-Fi 直连或 SSH `-R` 反向隧道）。可用 `python scripts/cli.py device_connect` 做三步连通预检。
2. **310 机载底层就绪**：AutoLife 310 已启动原厂 ROS 2 控制节点（发布 `/topic_arm_current_robot_eef_pose_0_310` 与关节状态）及三路共享内存（SHM）RGB 相机；机器人处于安全起手姿态、桌面与周边人员清空、有人看守急停。
3. **310 本机桌面标定文件就位**：已按上文「机器人桌面标定」测好 `autolife_table_v1`（保存在 310 本机路径，记为 `ROBOT_TABLE`）。当前 [`config/robot_autolife_umi_ego.yaml`](../../config/robot_autolife_umi_ego.yaml) 默认 `rollout.table_calibration: null`，未提供或误传 Pika 端 `table.json` 时客户端将拒绝启动。
4. **微调权重与任务指令对齐**：
   - 工作站待加载的检查点目录（如 `.../checkpoints/003000/pretrained_model`）内必须包含 `model.safetensors`、`autolife_deploy_meta.json` 与归一化统计量；
   - [`config/robot_autolife_umi_ego.yaml`](../../config/robot_autolife_umi_ego.yaml) 中的 `rollout.task` 必须与训练集 `meta/tasks.parquet` 中的英文任务指令逐字一致（或通过 `--task` 显式覆盖）。
5. **机载代码已同步**：工作站改过代码或 `config/` 后，先同步最小运行时到 310。

### 2. 方式零（最简）：直接用交互式 CLI 向导启动

无需手背参数名，直接打开两个终端进入同一个真机实时推理向导（底层自动调用 `scripts/launch_real_rollout.sh`，保留按键确认与 `Ctrl-C` 实时急停）：

```bash
# 终端 1 与终端 2 都运行下面这条命令（也可从 python scripts/cli.py -> 3 policy -> 3 双端推理与真机启动 -> 7 进入）
/home/shawn/miniconda3/envs/lerobot/bin/python scripts/cli.py rollout
```

- 先按 `c` 核对/修改微调权重路径、`310` 本机桌面标定文件路径、显卡和工作站 IP；可按 `p` 做上机前一键体检；
- **终端 1** 选 `2`：在当前终端常驻启动工作站 GPU 推理服务端；
- **终端 2** 依次选 `1`（同步代码）→ `3`（`dry` 干跑不动真机）→ `4`（`step` 单步回车确认）→ `5`（`run` 闭环安全控制，随时 `Ctrl-C` 急停）。

### 3. 方式一：命令行一键脚本启动（[`scripts/launch_real_rollout.sh`](../../scripts/launch_real_rollout.sh)）

脚本会自动复用 `~/.config/pi05_rollout/token` 生成/同步 Bearer Token（以 `umask 077` 写入 310 端 `.session_token`）、自动检查 `/health`，并在 310 端自动 `source` ROS 2 与 CycloneDDS（`RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, `ROS_DOMAIN_ID=0`, `ROBOT_ID=310`）环境。

#### 第 0 步：同步机载最小运行时到 AutoLife 310

```bash
bash scripts/sync_to_310.sh --dry-run   # 先核对白名单文件清单
bash scripts/launch_real_rollout.sh sync
```

#### 第 1 步（终端 1，工作站）：启动 GPU 推理服务

```bash
# 按实际权重路径、显卡、工作站端口启动（默认监听 0.0.0.0:18080，默认 cuda:1）
bash scripts/launch_real_rollout.sh server \
  --checkpoint /path/to/finetuned_pi05/pretrained_model \
  --device cuda:0 \
  --port 18080
```

> 可另开终端执行 `bash scripts/launch_real_rollout.sh health --port 18080` 确认返回 `[SERVER OK] status=ok ready=True` 且 `state_format` / `checkpoint` 符合预期。

#### 第 2 步（终端 2，工作站遥控 310）：按 Level 0 → 1 → 2 渐进上机

下面 `$ROBOT_TABLE` 填写 **AutoLife 310 机器本机上的标定文件路径**（如 `/home/ubuntu/table_calib/autolife_table.yaml`）；如工作站 IP 与脚本默认 `10.1.179.3` 不同，需显式传入 `--workstation-ip <工作站IP>`：

```bash
ROBOT_TABLE="/home/ubuntu/table_calib/autolife_table.yaml"
WS_IP="10.1.179.3"

# Level 0 (dry): 只拍照推理并校验 OOD/契约/日志，绝对不驱动真机（默认 1 个 chunk）
bash scripts/launch_real_rollout.sh dry \
  --workstation-ip "$WS_IP" --port 18080 \
  --table-calibration "$ROBOT_TABLE"

# Level 1 (step): 单步人工确认模式（默认 3 步、0.5 Hz，每步确认后才动真机）
bash scripts/launch_real_rollout.sh step \
  --workstation-ip "$WS_IP" --port 18080 \
  --table-calibration "$ROBOT_TABLE"

# Level 2 (run): 闭环安全实时推理（默认 40 个 chunk、每块执行 8 步、10 Hz；随时 Ctrl-C 急停）
bash scripts/launch_real_rollout.sh run \
  --workstation-ip "$WS_IP" --port 18080 \
  --table-calibration "$ROBOT_TABLE"
```

常见变体参数：
- **持续闭环直到手动 Ctrl-C**：在 `run` 后加 `--steps 0`。
- **调整闭环速度与重规划频率**：如 `--k-exec 8 --hz 10.0`（跑稳后可渐进提到 `--hz 15.0`）。
- **透传额外参数给 `client.py`**：放在 `--` 之后，例如旧版非虚拟相机权重加 `-- --no-virtual-camera`，覆盖任务提示词加 `-- --task "<英文指令>"`。
- **上机前顺带自动同步一次代码**：在 `dry` / `step` / `run` 后加 `--sync`。

### 4. 方式二：手动双终端启动（含 SSH 反向隧道方案）

如果工作站与 310 不方便直接开放局域网端口，可在工作站建立反向隧道（`ssh -N -R 8080:127.0.0.1:8080 ubuntu@10.1.244.50`），服务端与客户端均使用 `127.0.0.1:8080`；同 Wi-Fi 直连则把服务端 `--host` 改为 `0.0.0.0`、客户端 `--server-url` 改为 `http://<工作站IP>:8080`。

```bash
# 终端 1（工作站）
export PI05_INFER_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
echo "Token: $PI05_INFER_TOKEN"
HF_HUB_OFFLINE=1 /home/shawn/miniconda3/envs/lerobot/bin/python \
  policy/inference/workstation/server.py \
  --config config/workstation_pi05.yaml \
  --host 0.0.0.0 --port 8080 \
  --checkpoint /path/to/finetuned_pi05/pretrained_model
```

```bash
# 终端 2（SSH 登录到 AutoLife 310 后，在 /home/ubuntu/code/pi05_rollout 扁平目录下运行）
export PI05_INFER_TOKEN="<与工作站相同的 Token>"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=0 ROBOT_ID=310
# 依次将 --mode 从 dry_run 切到 step_confirm，最后切到 closed_loop_safe
/home/ubuntu/miniconda3/envs/robot_env/bin/python inference/robot/client.py \
  --config config/robot_autolife_umi_ego.yaml \
  --server-url http://<工作站IP>:8080 \
  --table-calibration /home/ubuntu/table_calib/autolife_table.yaml \
  --real-robot --mode dry_run --steps 1
```

### 5. 关键实时控制超参说明

| 参数 | 配置位置 | 默认值 | 含义与调优建议 |
| :--- | :--- | :--- | :--- |
| `num_inference_steps` | `workstation_pi05.yaml` | `10` | Flow Matching 去噪步数（RTX 3090 约 100–150 ms）；追求更低延迟可试 `6–8` |
| `k_exec` | `robot_autolife_umi_ego.yaml` | `8` | 每个 50 步动作块执行几步后重新拍照推理；交接精细段用 `6–8`，更连贯可用 `10–12` |
| `hz` | `robot_autolife_umi_ego.yaml` | `10.0` | 控制下发频率（相对 30 Hz 示教为 1/3 安全倍速）；稳定后可渐进提到 `15.0–20.0` |
| `post_chunk_settle_s` | `robot_autolife_umi_ego.yaml` | `0.45` | `closed_loop_safe` 每块结束后等底层伺服停稳的时间（秒），消除 ~350 ms 滞后导致的跨块回扯 |
| `image_encoding` | YAML / `launch_real_rollout.sh` | YAML `raw_rgb224` / 脚本 `jpeg_q90` | 局域网带宽充足用 `raw_rgb224`（无损 ~452 KB）；Wi-Fi 抖动时用 `jpeg_q90`（<60 KB） |
| `virtual_camera` | `robot_autolife_umi_ego.yaml` | `true` | 基于虚拟相机训练的权重保持 `true`；旧非虚拟相机权重用 `--no-virtual-camera` 关闭 |

### 6. 急停、常见拦截排查与日志复盘

- **随时紧急停止**：在客户端终端按 `Ctrl-C`（或发送 `SIGTERM`），`robot_safety` 会立即锁存急停并停止继续下发动作。
- **常见拒绝启动 / 中途停机原因**：
  - *缺桌面标定或标定格式错*：确认 `--table-calibration` 指向 **310 本机**的 `autolife_table_v1`（非 Pika `pika_table_v1`），且三点不共线、桌面法向朝上。
  - *首帧状态 OOD 拦截*：`strict_init_state: true` 时若初始手姿偏离训练分位数超过 `init_state_ood_limit: 1.15` 会拒绝启动；先核对机器人相对桌面的起手摆放姿态。
  - *相机帧超龄 / 不同步*：检查 310 端 SHM 相机节点是否正常运行（要求帧龄 ≤ `250 ms`、三路时间差 ≤ `100 ms`）。
  - *`/health` 心跳超时或 `429`*：排查 Wi-Fi 波动、工作站 GPU 是否被其他进程占满，或将 `--image-encoding` 切换为 `jpeg_q90`。
  - *追踪卡滞熔断（Tracking Stall）*：检查机械臂是否碰限位/外物阻挡，或原厂底层控制模式是否使能。

### 7. 获取一次 rollout 的完整记录

更新机载代码后，用新版工作站服务和标准配置运行上面的 `dry`、`step` 或 `run`。启动行打印 `session=<会话ID>`。退出后，启动脚本从 310 取回本次记录，在工作站生成 **`artifacts/rollouts/<会话ID>/index.html`**。打开页面，拖动采集帧滑块即可对照三路录像、原图和工作站实际解码的模型输入图。页面会列出缺失记录，点击“模型 NPZ”可取出该次张量。

| 文件 | 内容 |
| --- | --- |
| `session.jsonl` | 按事件记录会话配置、采集、预测、规划、控制、耗时、急停与结束汇总 |
| `native/step_000001_{head,left_wrist,right_wrist}.png` | 同一次拍照的原生分辨率画面，在虚拟相机重映射和缩放前保留 |
| `frames/*.jpg` | 310 端的 224×224 输入预览，兼容原有复盘工具 |
| `model/*.png` | 工作站收到并解码的三路 224×224 RGB，包含传输编码的影响 |
| `model/step_000001.npz` | 预处理器返回的 batch、RTC 参数、反归一化前的策略输出、最终动作块 |
| `videos/{head,left_wrist,right_wrist}.mp4` | 工作站用 PyAV 离线生成的三路 H.264 录像，按机载采样时间播放 |
| `videos/*.mjpg`、`videos/timeline.jsonl` | 310 原始录像流、每次采样的单调时钟、各相机生产者时间戳、偏移、长度及错误 |
| `index.json` | 每次拍照对应的模型文件、录像秒数、执行与发布计数、缺失文件清单 |

**按 `request_id` 或同一会话的 `frame_seq` 对齐**。RTC 会在上一块控制期间预取下一块，事件可能交错。`capture` 给出 `anchor_obs` 和完整 `state_f32`。`request` 或 `rtc_request` 表示尝试发起推理，即使超时也可查到帧号和 RTC 前缀。`prediction.chunk` 包含服务器返回的所有行。`rtc_offset` 表示已经消耗的原始行数，`plan.execution_chunk` 是交给安全层的控制序列，`source_ticks` 给出各原始目标对应的累计控制拍数。`control` 按 `step_index` 记录安全判定所用观测、映射目标、耦合限幅诊断、实际发布标志和载荷。影子模式用模拟反馈，实机发布成功也不能证明机械臂到位。`step.safety_report` 汇总该块。被丢弃的预取和失败请求可能没有 `step`，请同时看 `rtc_discard`、`estop`、`frame_error` 和 `session_end`。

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

---

## 离线联调与单元测试

```bash
# 1. 工作站离线交互联调与配置/通信自检（可通过统一工具箱 policy 分类入口直达）
/home/shawn/miniconda3/envs/lerobot/bin/python scripts/cli.py policy
/home/shawn/miniconda3/envs/lerobot/bin/python scripts/cli.py inference --self-check

# 2. 回归单元测试
bash scripts/run_tests.sh inference
```
