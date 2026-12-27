# `inference`

L2 工作站与 AutoLife 310 分块推理系统。推理超参数统一存放在仓库根目录 [`config/`](../config/) 下（支持 `--config` 加载，CLI 显式参数优先）。

机载子集（`__init__.py`、`configs/`、`shared/`、`robot/`）零 `torch` / `lerobot` / `aiohttp` / `pickle` / `robot_kinematics` / `spatial_calibration` / `robot_posture` / `data_pipeline` / `train` 依赖，仅复用机载包 `se3_math`、`rigid_body`、`relative_pose`、`embodiment_specs`、`device_connect`、`virtual_camera`、`gripper_mapping`、`policy_contract` 与 `robot_safety`（`yaml` 与 `cv2` 仅在 I/O 边界函数内延迟导入）。

## 目录结构

```text
config/
├── workstation_pi05.yaml           # 本地工作站 GPU 推理超参（不随 310 同步）
└── robot_autolife_umi_ego.yaml     # AutoLife 310 滚动控制、首帧状态检查与安全围栏超参

inference/
├── configs/
│   └── loader.py                   # 严格键名校验配置加载器（yaml 延迟导入）
├── shared/                         # 双端共享二进制通信协议 C2（零 ML / 零 pickle）
│   ├── frame_header.py             # C2 魔数、版本、相机/鉴权常量、ProtocolError 与二进制头读写
│   ├── request_codec.py            # InferRequest 与请求帧编解码
│   ├── response_codec.py           # InferResponse、HealthResponse 与响应编解码
│   └── protocol.py                 # 统一门面导出全部 C2 协议符号
├── workstation/                    # 本地 RTX 3090 工作站服务端（依赖 torch/lerobot/aiohttp/train/policy_contract）
│   ├── checkpoint_validator.py     # 基座快照、相机特征映射、统计量提取与方案 A 契约校验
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
└── rollouts/                       # 机载运行时日志目录（sync_to_310.sh 白名单保护不误删）
```

## 快速命令

```bash
# 1. 机载最小运行时同步（12 类白名单模块 + 退役路径定点清理 + 部署清单核验）
bash scripts/sync_to_310.sh --dry-run
bash scripts/sync_to_310.sh

# 2. 工作站启动 GPU 推理服务
export PI05_INFER_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
HF_HUB_OFFLINE=1 /home/shawn/miniconda3/envs/lerobot/bin/python \
  inference/workstation/server.py \
  --config config/workstation_pi05.yaml \
  --token "$PI05_INFER_TOKEN" \
  --checkpoint /path/to/finetuned_pi05/pretrained_model

# 3. AutoLife 310 启动机器人客户端（先 dry_run，再 step_confirm / closed_loop_safe）
/usr/bin/python3 inference/robot/client.py \
  --config config/robot_autolife_umi_ego.yaml \
  --token "$PI05_INFER_TOKEN" \
  --real-robot --mode dry_run --steps 5

# 4. 回归单元测试
PYTHONPATH=. bash scripts/run_tests.sh inference
```
