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
│   ├── request_codec.py            # InferRequest 与请求帧编解码
│   ├── response_codec.py           # InferResponse、HealthResponse 与响应编解码
│   └── protocol.py                 # 统一门面导出全部 C2 协议符号
├── workstation/                    # 本地 RTX 3090 工作站服务端（依赖 torch/lerobot/aiohttp/train/policy_contract）
│   ├── checkpoint_validator.py     # 基座快照、相机特征映射、统计量提取与 20D 部署契约校验
│   ├── mock_engine.py              # EngineOutput、InferenceEngine 协议与纯 CPU MockPI05Engine
│   ├── pi05_engine.py              # PI05InferenceEngine（strict=True 权重加载与 GPU 推理）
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
│   ├── telemetry_logger.py         # JSONL 轨迹/耗时遥测与可选 RGB 帧留存日志器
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

## 快速命令

`ROBOT_TABLE` 应指向客户端所在机器的实测文件。用工作站启动脚本时，`bash scripts/launch_real_rollout.sh dry --table-calibration "$ROBOT_TABLE"` 中的路径在 310 端读取。

```bash
# 0. 工作站离线交互联调与配置/通信自检（可通过统一工具箱 policy 分类入口直达）
/home/shawn/miniconda3/envs/lerobot/bin/python scripts/cli.py policy
/home/shawn/miniconda3/envs/lerobot/bin/python scripts/cli.py inference --self-check

# 1. 机载最小运行时同步（12 类白名单模块 + 退役路径定点清理 + 部署清单核验）
bash scripts/sync_to_310.sh --dry-run
bash scripts/sync_to_310.sh

# 2. 工作站启动 GPU 推理服务
export PI05_INFER_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
HF_HUB_OFFLINE=1 /home/shawn/miniconda3/envs/lerobot/bin/python \
  policy/inference/workstation/server.py \
  --config config/workstation_pi05.yaml \
  --token "$PI05_INFER_TOKEN" \
  --checkpoint /path/to/finetuned_pi05/pretrained_model

# 3. AutoLife 310 启动机器人客户端（310 机载保持扁平路径；先 dry_run，再 step_confirm / closed_loop_safe）
/usr/bin/python3 inference/robot/client.py \
  --config config/robot_autolife_umi_ego.yaml \
  --token "$PI05_INFER_TOKEN" \
  --table-calibration "$ROBOT_TABLE" \
  --real-robot --mode dry_run --steps 5

# 4. 回归单元测试
bash scripts/run_tests.sh inference
```
