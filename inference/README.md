# Inference：工作站与 AutoLife 310 分块推理架构及超参数配置

本目录按**部署位置与职责**严格拆分为 5 个独立模块，不再混放；推理超参数独立沉淀在 [`configs/`](configs/) 的 YAML 文件中（支持 `--config` 加载，且任意 CLI 参数均可临时覆盖）。

```text
inference/
├── configs/                        # 推理超参数文件与零 ML 加载器（CLI 参数 > YAML > 代码默认）
│   ├── loader.py                   # 严格键名校验（拼写错误直接报错拒启）
│   ├── workstation_pi05.yaml       # 本地工作站 GPU 推理超参（去噪步数/精度/权重路径/背压）
│   └── robot_autolife_umi_ego.yaml # AutoLife 310 机器人滚动控制、预置姿态与安全围栏超参
├── shared/                         # 双端共享二进制通信协议 C2（零 torch/lerobot/pickle）
│   └── protocol.py
├── workstation/                    # 仅运行在本地 RTX 3090 工作站（依赖 torch/lerobot/aiohttp，无需拷到 310）
│   ├── engine.py                   # PI05 GPU 推理引擎、Mock 引擎、相机特征映射与权重/契约校验
│   └── server.py                   # aiohttp HTTP 服务端（鉴权/单卡互斥/429 背压）与 CLI 入口
├── robot/                          # 仅运行在 AutoLife 310 机器人端（纯 httpx/numpy/cv2，零 ML 依赖）
│   ├── client.py                   # CLI 参数解析、依赖装配与入口
│   ├── client_config.py            # ClientConfig / SessionSummary 数据类与构造期边界校验
│   ├── rollout.py                  # SyncInferenceClient 同步滚动推理主循环、急停与无锁信号处理
│   ├── gates.py                    # 纯判定门禁（/health 契约、t=0 OOD 分布、每帧响应契约）
│   ├── heartbeat.py                # 后台 Wi-Fi /health 心跳看门狗守护线程
│   ├── pre_pose.py                 # 20D 预置姿态反解、Stage 5 限幅平滑移入与 dry_run 位姿推演
│   ├── state_encoding.py           # RobotObservation → 20D/16D/32D 状态编码与分位数 OOD 评估
│   ├── stage5_adapter.py           # Stage 5 C1 契约加载、执行器工厂与已标定适配器注册
│   ├── stage5_fallback.py          # Stage 5 内存版 dry_run 回退桩（仅开发测试，永不驱真机）
│   ├── camera_image.py             # 纯图像等比 letterbox 补黑边、颜色转换与时间戳新鲜度/偏差校验
│   ├── camera_capture.py           # 三路 SHM 硬件相机采集封装（SDK / void-cog / legacy）与 Mock 相机
│   └── logger.py                   # 严格 JSONL 遥测与可选 RGB 帧留存记录器
├── tests/                          # 自动化联调与安全回归套件
│   └── test_inference_comm.py
└── rollouts/                       # Rollout 遥测日志与留存图像
```

---

## 一、推理阶段有哪些需要调的超参数？

### 1. 工作站模型侧（[`configs/workstation_pi05.yaml`](configs/workstation_pi05.yaml)）
| 参数 | 默认值 | 作用与调参建议 |
| :--- | :--- | :--- |
| `model.num_inference_steps` | `10` | **最核心模型推理超参**（Flow Matching 去噪步数，`1..100`）。`10` 是 π0.5 精度-速度甜点（RTX 3090 `~100–150 ms`）；追求更低延迟可试 `6~8`，更平滑可试 `12~15` |
| `model.dtype` | `bfloat16` | RTX 3090 必选 `bfloat16`（反归一化前代码自动转 `float32`，零精度损失） |
| `model.checkpoint` | `pi05_base` 缓存 | 微调完成后改为 `<output_dir>/checkpoints/<step>/pretrained_model`（启动时 `strict=True` 强校验 `model.safetensors`） |
| `server.max_wait_ms` | `0.0` | GPU 忙时直接返回 `429` 防队头积压 |

### 2. 机器人滚动控制与安全侧（[`configs/robot_autolife_umi_ego.yaml`](configs/robot_autolife_umi_ego.yaml)）
| 参数 | 默认值 | 作用与调参建议 |
| :--- | :--- | :--- |
| `rollout.k_exec` | `10` | **最核心闭环超参**：每个 50 步 chunk 执行前 `k_exec` 步后再重拍推理。空中交接对准偏紧时可调小到 `6~8` 加密视觉纠偏；动作偏碎可调大到 `12~15` |
| `rollout.hz` | `10.0` | **执行倍速超参**：相对 `30 Hz` 演示为 `1/3` 慢速安全首飞；跑稳后可渐进提到 `15~20 Hz` |
| `rollout.task` | 48 集统一英文指令 | 必须与训练集 `meta/tasks.parquet` 一字不差 |
| `connection.image_encoding` | `raw_rgb224` | 无损 `~452 KB` 首选；Wi-Fi 抖动时切 `jpeg_q90`（`<60 KB`） |
| `pre_pose.pre_pose` | `umi_ego_ready` | 启动前经 Stage 5 限幅张爪（`1.0`）并平滑移入 48 集演示起点分布（距瓶身 `>12 cm` 净空） |
| `pre_pose.strict_init_state` | `true` | `t=0` 状态超出微调权重 `[q01, q99]` 阈值（`1.15`）直接拒启 |
| `safety.ws_min_m` / `table_height_m` | `[0.06, -0.60, 0.45]` / `null` | `X_min=0.06` 严守原厂 `0.05` 底线并释放双手交接空间；**实机前请填入实测桌面高度 `table_height_m`** 同步护住指尖 |
| `safety.command_timeout_s` / `anchor_max_age_s` | `4.0` / `5.0` | 留足 Wi-Fi RTT + GPU 推理余量；`step_confirm` 人工慢速确认时可在命令行临时加 `--anchor-max-age-s 15` |

---

## 二、两地启动与 310 精准同步命令

### 1. 仅将机器人端必要模块同步到 AutoLife 310（绝不拷贝 `workstation/` 与 `rollouts/`）

> **重要提醒**：机载客户端与 Stage 5 依赖顶层纯 `numpy` 公共库 `common/`（几何变换、AutoLife 310 URDF 运动学与契约常量），同步时**务必将顶层 `common/` 一并 `rsync` 到 `/home/ubuntu/code/pi05_rollout/common/`**，否则 310 启动会报 `ModuleNotFoundError: No module named 'common'`。

```bash
# 在本地工作站执行，同步 shared/ + robot/ + configs/（仅 robot 配置）+ common/ + stage_5/ 到 310 实际部署目录
rsync -avz --exclude='__pycache__/' --exclude='*.pyc' \
  --exclude='workstation/' --exclude='rollouts/' --exclude='tests/' \
  --exclude='configs/workstation_pi05.yaml' \
  "/home/shawn/Desktop/pi0.5微调实验记录/inference/" \
  ubuntu@10.1.244.50:/home/ubuntu/code/pi05_rollout/inference/

rsync -avz --exclude='__pycache__/' --exclude='*.pyc' --exclude='.pytest_cache/' \
  "/home/shawn/Desktop/pi0.5微调实验记录/common/" \
  ubuntu@10.1.244.50:/home/ubuntu/code/pi05_rollout/common/

rsync -avz --exclude='__pycache__/' --exclude='*.pyc' --exclude='.pytest_cache/' \
  --exclude='*.rrd' --exclude='dataset_2_rrd/' --exclude='*.ipynb' \
  "/home/shawn/Desktop/pi0.5微调实验记录/stage_5/" \
  ubuntu@10.1.244.50:/home/ubuntu/code/pi05_rollout/stage_5/
```

### 2. 本地工作站启动 GPU 推理服务（RTX 3090）
```bash
export PI05_INFER_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(24))')"
echo "Token: $PI05_INFER_TOKEN"

# 启动推理服务（通过 --config 加载工作站超参，--checkpoint 指定微调权重）
HF_HUB_OFFLINE=1 /home/shawn/miniconda3/envs/lerobot/bin/python \
  "/home/shawn/Desktop/pi0.5微调实验记录/inference/workstation/server.py" \
  --config "/home/shawn/Desktop/pi0.5微调实验记录/inference/configs/workstation_pi05.yaml" \
  --token "$PI05_INFER_TOKEN" \
  --checkpoint /path/to/finetuned_pi05/pretrained_model

# （可选）若走 SSH 反向隧道：
ssh -N -R 8080:127.0.0.1:8080 ubuntu@10.1.244.50
```

### 3. AutoLife 310 启动机器人客户端（渐进式 Level 0 → Level 2）
```bash
source /opt/ros/jazzy/setup.bash
cd /home/ubuntu/code/pi05_rollout

# Level 0：影子模式（零运动，核对日志、letterbox 留存图与 t=0 分布检查）
/usr/bin/python3 inference/robot/client.py \
  --config inference/configs/robot_autolife_umi_ego.yaml \
  --token "$PI05_INFER_TOKEN" \
  --real-robot --mode dry_run --steps 5

# Level 1：单步人工确认（按需临时覆盖 --anchor-max-age-s 15 留足确认时间）
/usr/bin/python3 inference/robot/client.py \
  --config inference/configs/robot_autolife_umi_ego.yaml \
  --token "$PI05_INFER_TOKEN" \
  --real-robot --mode step_confirm --anchor-max-age-s 15 --steps 3

# Level 2：安全闭环执行（支持临时覆盖任意超参，如 --k-exec 8 --hz 12）
/usr/bin/python3 inference/robot/client.py \
  --config inference/configs/robot_autolife_umi_ego.yaml \
  --token "$PI05_INFER_TOKEN" \
  --real-robot --mode closed_loop_safe --table-height-m 0.78
```

---

## 三、运行全套自动化测试
```bash
cd "/home/shawn/Desktop/pi0.5微调实验记录"
/home/shawn/miniconda3/envs/lerobot/bin/python -m unittest -v inference/tests/test_inference_comm.py
```
