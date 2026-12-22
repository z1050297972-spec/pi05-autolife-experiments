# Train：方案 A π0.5 微调训练包装脚本（LeRobot 0.6.2）

本目录提供与 Stage 3/4/5 契约严格对齐的 π0.5 微调训练入口 [`train_pi05_scheme_a.py`](train_pi05_scheme_a.py)，不改动上游 `lerobot` 源码。

## 模块结构

| 路径 | 职责 |
| :--- | :--- |
| [`train_pi05_scheme_a.py`](train_pi05_scheme_a.py) | CLI 入口（最顶部设置 `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` 离线保护、解析包装参数、调度 `--dry-run-check` 或带钩子的 `lerobot_train`，并重导出 `scheme_a` 核心符号） |
| [`scheme_a/__init__.py`](scheme_a/__init__.py) | 方案 A 训练核心包公共 API 导出 |
| [`scheme_a/metadata.py`](scheme_a/metadata.py) | fail-fast 加载并校验 `info.json`、`autolife_deploy_meta.json`、`pi05_chunk_anchored_stats.json`（含域适应统计量同步扩张） |
| [`scheme_a/dataset.py`](scheme_a/dataset.py) | `SchemeAChunkAnchoredDataset`：读窗时实时 SE(3) 单步增量 → 块锚定连乘、块锚定统计量注入与可选域适应增广 |
| [`scheme_a/lerobot_patch.py`](scheme_a/lerobot_patch.py) | `TrainPipelineConfig` 契约校验、32D 预训练 `input_features` 重置、权重防静默失败校验与多卡错峰加载、checkpoint 元数据落盘及 `lerobot_train` 作用域钩子 |
| [`scheme_a/dry_run.py`](scheme_a/dry_run.py) | `run_dry_run_check`：零 GPU 端到端预检（元数据、连乘一致性、尾帧保持与 20D pre/post processor 往返） |
| [`domain_adapt_aug.py`](domain_adapt_aug.py) | AutoLife 310 光学视场角对齐、黑爪/腕摄指尖中和、光照与相机系 SE(3) 状态域随机化（支持 `v1` / `v2_vis_servo` 与 `umi_ego` / `umi` 双模式） |
| [`scripts/`](scripts/) | 双卡 RTX 3090 公共超参（`common_hparams.sh`）与各实验启动脚本 |
| [`tests/test_train_pi05_scheme_a.py`](tests/test_train_pi05_scheme_a.py) | 自动化单元测试（元数据 fail-fast、配置拦截、SE(3) 连乘、checkpoint 落盘、钩子生命周期与纯 UMI 域适应不变性） |

---

## 为什么必须用此包装脚本而不是直接跑 `lerobot-train`？

1. **实时 $SE(3)$ 块锚定连乘**：导出器 `pika_to_lerobot_pi05.py` 在 Parquet 中存的是单步增量 $\Delta T(t \to t+1)$，而真机 `stage_5` 的 `canonical_e_star_20d` 解码的是 50 步块锚定增量 $\Delta T(t_0 \to t_0+k+1)$。包装脚本在 `__getitem__` 实时调用 `common.action.compose_step_deltas_to_chunk_anchored` 连乘（末帧 `I_4` 补帧自动原地保持）。
2. **块锚定分位数统计量注入**：自动把 `meta/pi05_chunk_anchored_stats.json` 注入 `dataset.meta.stats["action"]`（与 `observation.state`），避免直接用硬盘单步 `stats.json` 把 50 步增量错误缩放。
3. **预训练 `pi05_base` 32D → 20D 特征自动适配 + 强制防呆**：自动清空 `pi05_base` 陈旧的 32D `input_features`、拒绝 `use_relative_actions=true`、校验 `chunk_size` / `empty_cameras`、默认开启离线模式绕开本机 `socks://` 代理，并把 `autolife_deploy_meta.json` 与 `scheme_a_training_meta.json` 自动写入保存的 `pretrained_model/`（及 `pretrained_model_ema/`）。

---

## 使用步骤

### 1. 开训前零 GPU 端到端预检（强烈建议每次新数据集先跑 5 秒）
```bash
/home/shawn/miniconda3/envs/lerobot/bin/python \
  "/home/shawn/Desktop/pi0.5微调实验记录/train/train_pi05_scheme_a.py" \
  --dry-run-check \
  --dataset-root /home/shawn/pika_datasets/<你的正式任务>_lerobot_pi05
```

### 2. 启动工作站 RTX 3090 离线微调（`umi_ego` 三路相机，`bfloat16`）
> **显存提示（RTX 3090 24 GiB）**：全量更新 `pi05_base`（权重+梯度+AdamW 动量 `~28.2 GiB`）会超过单张 24 GiB 3090 显存，单卡微调请使用 `--policy.train_expert_only=true`（或双卡分布式 / LoRA / 8-bit AdamW），并使用 `--policy.path=...`（draccus 要求 `path` 或显式 `type=pi05`）。
```bash
/home/shawn/miniconda3/envs/lerobot/bin/python \
  "/home/shawn/Desktop/pi0.5微调实验记录/train/train_pi05_scheme_a.py" \
  --dataset.repo_id=local/<你的正式任务> \
  --dataset.root=/home/shawn/pika_datasets/<你的正式任务>_lerobot_pi05 \
  --policy.path=/home/shawn/.cache/huggingface/hub/models--lerobot--pi05_base/snapshots/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0 \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --policy.gradient_checkpointing=true \
  --policy.train_expert_only=true \
  --policy.use_relative_actions=false \
  --policy.push_to_hub=false \
  --policy.chunk_size=50 \
  --policy.n_action_steps=50 \
  --policy.empty_cameras=0 \
  --batch_size=4 \
  --steps=10000 \
  --save_freq=2000 \
  --output_dir="/home/shawn/Desktop/pi0.5微调实验记录/train/outputs/<实验名>"
```

> 若做 **纯 UMI 消融**（无头摄），将 `--policy.empty_cameras=1` 并指向 `mode="umi"` 导出的数据集即可。

### 3. 运行自动化单测
```bash
cd "/home/shawn/Desktop/pi0.5微调实验记录" && \
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
  /home/shawn/miniconda3/envs/lerobot/bin/python -m pytest -W ignore -v train
```

---

## 微调后上线前必做 Re-Check 清单（#9 + #10）
1. 核对微调产出的 `<ckpt>/pretrained_model/config.json`：`observation.state=[20]`、`action=[20]`、`use_relative_actions=false`、`chunk_size=50`；
2. 核对 `<ckpt>/pretrained_model/autolife_deploy_meta.json` 与推理配置 `inference/configs/robot_autolife_umi_ego.yaml` 中的 `state_format` 一致（`umi_ego` → `canonical_c_e_star_20d`，`umi` → `canonical_inter_hand_e_star_20d`）；
3. 将更新后的 `inference/{__init__.py,shared,robot,configs}` 与 `stage_5/` 同步到 AutoLife 310 机器人端（不拷贝 `inference/workstation/`），先跑 Level 0 (`dry_run`) → Level 1 (`step_confirm`) 再进 Level 2。
