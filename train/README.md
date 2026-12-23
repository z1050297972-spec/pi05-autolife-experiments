# Train：方案 A π0.5 微调与跨本体域适应包（LeRobot 0.6.2）

本目录提供与 20D 双臂相对位姿契约（`se3_math` / `relative_pose`）严格对齐的 π0.5 微调入口 [`train_pi05_scheme_a.py`](train_pi05_scheme_a.py)，不改动上游 `lerobot` 源码。

## 模块结构

| 路径 | 职责 |
| :--- | :--- |
| [`train_pi05_scheme_a.py`](train_pi05_scheme_a.py) | CLI 入口（最顶部设置 `HF_HUB_OFFLINE`/`TRANSFORMERS_OFFLINE` 离线保护、解析包装参数、调度 `--dry-run-check` 或带钩子的 `lerobot_train`，并重导出 `scheme_a` 与 `domain_adapt` 核心符号） |
| [`scheme_a/__init__.py`](scheme_a/__init__.py) | 方案 A 训练核心包公共 API 导出 |
| [`scheme_a/metadata.py`](scheme_a/metadata.py) | fail-fast 加载并校验 `info.json`、`autolife_deploy_meta.json`、`pi05_chunk_anchored_stats.json`（含域适应统计量同步扩张） |
| [`scheme_a/dataset.py`](scheme_a/dataset.py) | `SchemeAChunkAnchoredDataset`：读窗时实时 SE(3) 50 步块锚定连乘（复用 `relative_pose.chunk_composition`）、统计量注入与可选域适应增广 |
| [`scheme_a/feature_reset.py`](scheme_a/feature_reset.py) | `reset_stale_pretrained_input_features_if_needed`：32D 预训练 `input_features` 重置为 20D 双臂特征 |
| [`scheme_a/pretrained_loader.py`](scheme_a/pretrained_loader.py) | 预训练权重防静默失败严格校验与 DDP 多卡错峰加载钩子 |
| [`scheme_a/checkpoint_meta.py`](scheme_a/checkpoint_meta.py) | `save_scheme_a_checkpoint_metadata`：checkpoint 与 `pretrained_model_ema` 双目录部署元数据落盘 |
| [`scheme_a/lerobot_patch.py`](scheme_a/lerobot_patch.py) | `TrainPipelineConfig` 契约校验与 `patch_lerobot_train_for_scheme_a` 作用域上下文管理器 |
| [`scheme_a/dry_run.py`](scheme_a/dry_run.py) | `run_dry_run_check` 与独立 4×4 齐次矩阵参考实现 `_independent_se3_chain_reference`：零 GPU 端到端预检 |
| [`domain_adapt/__init__.py`](domain_adapt/__init__.py) | 跨本体域适应单功能算子包公共 API 导出 |
| [`domain_adapt/config.py`](domain_adapt/config.py) | `AutolifeDomainAdaptConfig`、模式/概率校验、预设（`v1` / `v2_vis_servo`）与 CLI/字典解析 |
| [`domain_adapt/camera_fov_warp.py`](domain_adapt/camera_fov_warp.py) | 头摄与双腕等效 FOV 缩放、随机平移与滚转仿射变换 |
| [`domain_adapt/gripper_appearance.py`](domain_adapt/gripper_appearance.py) | 头摄黑爪→AutoLife 白爪重着色与腕摄底角黑指尖中和 |
| [`domain_adapt/photometric.py`](domain_adapt/photometric.py) | 亮度/对比度/饱和度/RGB 通道增益与高斯模糊光度扰动 |
| [`domain_adapt/se3_state_aug.py`](domain_adapt/se3_state_aug.py) | 头摄虚拟外参 `SE(3)` 微扰、20D `observation.state` 同步变换与统计量边界扩张（`umi_ego` / `umi` 双模式） |
| [`domain_adapt/pipeline.py`](domain_adapt/pipeline.py) | `apply_autolife_domain_adapt_sample`：组合全部单功能算子的域适应主变换入口 |
| [`scripts/`](scripts/) | 双卡 RTX 3090 公共超参（`common_hparams.sh`）与各实验启动脚本 |
| [`tests/test_train_pi05_scheme_a.py`](tests/test_train_pi05_scheme_a.py) | 方案 A 单元测试（元数据 fail-fast、配置拦截、解析真值与左臂 X 翻转变异检出、双目录落盘、钩子生命周期与真数据集预检） |
| [`tests/test_domain_adapt.py`](tests/test_domain_adapt.py) | `train/domain_adapt/` 各单功能算子独立单元测试（配置校验、FOV 仿射、夹爪重着色、光度与高斯模糊、SE(3) 状态不变性与 RNG 可复现性） |

---

## 为什么必须用此包装脚本而不是直接跑 `lerobot-train`？

1. **实时 $SE(3)$ 块锚定连乘**：导出器 `pika_to_lerobot_pi05.py` 在 Parquet 中存的是单步增量 $\Delta T(t \to t+1)$，而真机解码的是 50 步块锚定增量 $\Delta T(t_0 \to t_0+k+1)$。包装脚本在 `__getitem__` 实时调用 `relative_pose.chunk_composition.compose_step_deltas_to_chunk_anchored` 连乘（末帧 `I_4` 补帧自动原地保持）。
2. **块锚定分位数统计量注入**：自动把 `meta/pi05_chunk_anchored_stats.json` 注入 `dataset.meta.stats["action"]`（与 `observation.state`），避免直接用硬盘单步 `stats.json` 把 50 步增量错误缩放。
3. **预训练 `pi05_base` 32D → 20D 特征自动适配 + 强制防呆**：自动清空 `pi05_base` 陈旧的 32D `input_features`、拒绝 `use_relative_actions=true`、校验 `chunk_size` / `empty_cameras`、默认开启离线模式绕开本机 `socks://` 代理，并把 `autolife_deploy_meta.json` 与 `scheme_a_training_meta.json` 自动写入保存的 `pretrained_model/` 与 `pretrained_model_ema/`。

---

## 使用步骤

### 1. 开训前零 GPU 端到端预检
```bash
/home/shawn/miniconda3/envs/lerobot/bin/python \
  "/home/shawn/Desktop/pi0.5微调实验记录/train/train_pi05_scheme_a.py" \
  --dry-run-check \
  --dataset-root /home/shawn/pika_datasets/<你的正式任务>_lerobot_pi05
```

### 2. 启动工作站 RTX 3090 离线微调（`umi_ego` 三路相机，`bfloat16`）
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
  /home/shawn/miniconda3/envs/lerobot/bin/python -m pytest -W ignore -v train/tests
```
