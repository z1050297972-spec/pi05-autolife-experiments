# `train`

L2 方案 A π0.5 微调包装与跨本体域适应包（仅单向依赖 `se3_math`、`relative_pose`、`gripper_mapping` 与 `policy_contract`；不改动上游 `lerobot` 源码，工作站离线运行）。

## 模块结构

| 路径 | 职责 |
| :--- | :--- |
| `train_pi05_scheme_a.py` | CLI 入口（顶部设置 `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` 离线保护、解析包装参数、调度 `--dry-run-check` 或带钩子的 `lerobot_train`） |
| `scheme_a/metadata.py` | 基于 `policy_contract` 与 `se3_math.validators` fail-fast 校验 `info.json`、`autolife_deploy_meta.json`、`pi05_chunk_anchored_stats.json` |
| `scheme_a/dataset.py` | `SchemeAChunkAnchoredDataset`：读窗时实时 50 步块锚定 $SE(3)$ 连乘（调用 `policy_contract.compose_step_deltas_to_chunk_anchored`）、统计量注入与可选域适应增广 |
| `scheme_a/feature_reset.py` | `reset_stale_pretrained_input_features_if_needed`：32D 预训练 `input_features` 重置为 20D 双臂特征 |
| `scheme_a/pretrained_loader.py` | 预训练权重防静默失败严格校验与 DDP 多卡错峰加载钩子 |
| `scheme_a/checkpoint_meta.py` | `save_scheme_a_checkpoint_metadata`：`pretrained_model/` 与 `pretrained_model_ema/` 双目录部署元数据落盘 |
| `scheme_a/lerobot_patch.py` | `TrainPipelineConfig` 契约校验与 `patch_lerobot_train_for_scheme_a` 上下文管理器 |
| `scheme_a/dry_run.py` | `run_dry_run_check`：独立 $4\times 4$ 齐次矩阵参考核验与零 GPU 端到端预检 |
| `scheme_a/expert_fast_forward.py` | `train_expert_only` 路径调用 LeRobot 的 `embed_prefix`，在冻结前缀上复用 KV 缓存 |
| `domain_adapt/config.py` | `AutolifeDomainAdaptConfig`、预设（`v1` / `v2_vis_servo` / `v3_virtual_cam`）与参数校验 |
| `domain_adapt/camera_fov_warp.py` | 头摄与双腕等效 FOV 缩放、随机平移与滚转仿射变换 |
| `domain_adapt/photometric.py` | 亮度/对比度/饱和度/RGB 通道增益与高斯模糊光度扰动 |
| `domain_adapt/se3_state_aug.py` | 头摄虚拟外参 `SE(3)` 微扰、20D `observation.state` 同步变换与统计量边界扩张（`umi_ego` / `umi` 双模式） |
| `domain_adapt/pipeline.py` | `apply_autolife_domain_adapt_sample` 域适应总入口 |
| `interactive_cli.py` | Scheme A 数据集契约扫描、域适应三档预设对比、零 GPU 预检与微调命令生成交互终端 |

`scripts/train/common_hparams.sh` 统一设置训练脚本的默认峰值学习率 `2.5e-5`、衰减终值 `2.5e-6` 和每卡 `4` 个数据加载进程。启动时可用 `OPTIMIZER_LR`、`SCHEDULER_DECAY_LR` 和 `NUM_WORKERS` 覆盖。加 `DRY_PRINT_CMD=1` 可打印实际命令。

## 常用命令与验证

```bash
# 1. 启动微调准备交互向导（或 --self-check 离线契约自检）
/home/shawn/miniconda3/envs/lerobot/bin/python train/interactive_cli.py

# 2. 开训前零 GPU 端到端预检
/home/shawn/miniconda3/envs/lerobot/bin/python train/train_pi05_scheme_a.py \
  --dry-run-check \
  --dataset-root /home/shawn/pika_datasets/<任务>_lerobot_pi05

# 2. 运行训练与域适应单测
PYTHONPATH=. bash scripts/run_tests.sh train
```
