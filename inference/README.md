# Inference：工作站与 AutoLife 310 分块推理架构及超参数配置

本目录按**部署位置与单功能原子模块**拆分；推理超参数独立沉淀在 [`configs/`](configs/) 的 YAML 文件中（支持 `--config` 加载，CLI 显式参数优先）。机载子集（`configs/` 机载项、`shared/`、`robot/`）零 `torch` / `lerobot` / `aiohttp` / `pickle` / `common` / `stage_1..5` 依赖，统一复用 `se3_math`、`rigid_body.autolife_extrinsics`、`relative_pose` 与 `robot_safety`。

```text
inference/
├── configs/                        # 推理超参数文件与零 ML 加载器（CLI 参数 > YAML > 默认）
│   ├── loader.py                   # 严格键名校验（拼写错误直接报错拒启）
│   ├── workstation_pi05.yaml       # 本地工作站 GPU 推理超参
│   └── robot_autolife_umi_ego.yaml # AutoLife 310 滚动控制、预置姿态与安全围栏超参
├── shared/                         # 双端共享二进制通信协议 C2（零 torch/lerobot/aiohttp/pickle）
│   ├── frame_header.py             # C2 魔数、版本、相机/鉴权常量、ProtocolError 与二进制头读写
│   ├── request_codec.py            # InferRequest 与无 pickle 请求帧编解码
│   ├── response_codec.py           # InferResponse、HealthResponse、错误负载与响应编解码
│   └── protocol.py                 # 统一门面重导出上述全部 C2 协议符号
├── workstation/                    # 仅运行在本地 RTX 3090 工作站（依赖 torch/lerobot/aiohttp）
│   ├── checkpoint_validator.py     # 默认基座快照、相机特征映射、统计量提取与方案 A 契约校验
│   ├── mock_engine.py              # EngineOutput、InferenceEngine 协议与纯 CPU MockPI05Engine
│   ├── pi05_engine.py              # PI05InferenceEngine（strict=True 权重加载与 GPU 推理）
│   ├── http_app.py                 # InferenceServerApp（aiohttp 鉴权、单卡互斥锁与 429 背压）
│   └── server.py                   # 薄 CLI 入口与核心符号重导出
├── robot/                          # 仅运行在 AutoLife 310 机器人端（标准库 HTTP + numpy + cv2）
│   ├── client_config.py            # ClientConfig / SessionSummary 与构造期边界校验
│   ├── camera_image.py             # 纯图像等比 letterbox 预处理与时间戳新鲜度/偏差计算
│   ├── shm_camera.py               # AutoLifeCameraRig（SDK / void-cog / legacy SHM 相机采集）
│   ├── mock_camera.py              # MockCameraRig（确定性合成图与本地目录回放）
│   ├── state_encoder.py            # 观测 → 20D/16D/32D 状态编码与分位数 OOD 诊断
│   ├── ood_gates.py                # /health 契约、初始状态 OOD 与每帧响应动作契约门禁
│   ├── pre_pose.py                 # 20D 就绪姿态反解（P0-01 严格阈值）、安全预置与位姿推演
│   ├── heartbeat.py                # 后台 Wi-Fi /health 心跳看门狗
│   ├── safety_fallback.py          # 无外部安全包时的内存 dry-run 降级桩（永不驱真机）
│   ├── safety_adapter.py           # 对接 robot_safety C1 SafeMotionExecutor 与标定适配器注册
│   ├── http_transport.py           # 零 aiohttp 标准库 HTTP C2 客户端传输封装
│   ├── rollout_loop.py             # 无锁链式信号安装/恢复与 SyncInferenceClient 20 Hz 主循环
│   ├── telemetry_logger.py         # 严格 JSONL 轨迹/耗时遥测与可选 RGB 帧留存日志器
│   └── client.py                   # 薄 CLI 入口与核心客户端符号导出
├── tests/                          # 自动化联调与安全回归套件
│   └── test_inference_comm.py
└── rollouts/                       # Rollout 遥测日志与留存图像（受 sync_to_310.sh 保护）
```

## 快速命令

### 1. 机载 5 模块最小同步（`se3_math` + `rigid_body` 3 文件 + `relative_pose` + `robot_safety` + `inference` 机载子集）
```bash
cd "/home/shawn/Desktop/pi0.5微调实验记录"
bash scripts/sync_to_310.sh --dry-run
bash scripts/sync_to_310.sh
```

### 2. 本地工作站启动 GPU 推理服务（RTX 3090）
```bash
export PI05_INFER_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
HF_HUB_OFFLINE=1 /home/shawn/miniconda3/envs/lerobot/bin/python \
  inference/workstation/server.py \
  --config inference/configs/workstation_pi05.yaml \
  --token "$PI05_INFER_TOKEN" \
  --checkpoint /path/to/finetuned_pi05/pretrained_model
```

### 3. AutoLife 310 启动机器人客户端（Level 0 → Level 2）
```bash
/usr/bin/python3 inference/robot/client.py \
  --config inference/configs/robot_autolife_umi_ego.yaml \
  --token "$PI05_INFER_TOKEN" \
  --real-robot --mode dry_run --steps 5
```

### 4. 运行自动化测试
```bash
/home/shawn/miniconda3/envs/lerobot/bin/python -m pytest -W ignore robot_safety/tests inference/tests
```
