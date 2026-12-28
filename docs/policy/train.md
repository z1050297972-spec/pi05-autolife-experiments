# `train`（[`policy/train/`](../../policy/train/)）

L2 π0.5 20D 块锚定微调包装与跨本体域适应包（位于 `policy/train/`，仅单向依赖 `se3_math`、`relative_pose`、`gripper_mapping` 与 `policy_contract`；不改动上游 `lerobot` 源码，工作站离线运行）。

训练仅接收 `canonical_table_e_star_20d`。预检核对 `autolife_deploy_meta.json` 的桌面轴向、标定指纹及 `pi05_chunk_anchored_stats.json` 的状态格式和指纹。启用位置增广时，两手 XYZ 都可以变化。训练产物的 `pi05_training_meta.json` 与部署元数据携带相同的桌面约定。请从原始示范重新导出并训练，旧权重不能靠修改元数据迁移。

## 模块结构

| 路径 | 职责 |
| :--- | :--- |
| `train_pi05.py` | CLI 入口（顶部设置 `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` 离线保护、解析包装参数、调度 `--dry-run-check` 或带钩子的 `lerobot_train`） |
| `chunk_anchored/metadata.py` | 基于 `policy_contract` 与 `se3_math.validators` fail-fast 校验 `info.json`、`autolife_deploy_meta.json`、`pi05_chunk_anchored_stats.json` |
| `chunk_anchored/dataset.py` | `ChunkAnchoredDataset`：读窗时实时 50 步块锚定 $SE(3)$ 连乘（调用 `policy_contract.compose_step_deltas_to_chunk_anchored`）、统计量注入与可选域适应增广 |
| `chunk_anchored/feature_reset.py` | `reset_stale_pretrained_input_features_if_needed`：32D 预训练 `input_features` 重置为 20D 双臂特征 |
| `chunk_anchored/pretrained_loader.py` | 预训练权重防静默失败严格校验与 DDP 多卡错峰加载钩子 |
| `chunk_anchored/checkpoint_meta.py` | `save_chunk_anchored_checkpoint_metadata`：`pretrained_model/` 与 `pretrained_model_ema/` 双目录部署元数据落盘 |
| `chunk_anchored/lerobot_patch.py` | `TrainPipelineConfig` 契约校验与 `patch_lerobot_train_for_chunk_anchored` 上下文管理器 |
| `chunk_anchored/dry_run.py` | `run_dry_run_check`：独立 $4\times 4$ 齐次矩阵参考核验与零 GPU 端到端预检 |
| `chunk_anchored/expert_fast_forward.py` | `train_expert_only` 路径调用 LeRobot 的 `embed_prefix`，在冻结前缀上复用 KV 缓存 |
| `domain_adapt/config.py` | `AutolifeDomainAdaptConfig`、预设（`v1` / `v2_vis_servo` / `v3_virtual_cam`）与参数校验 |
| `domain_adapt/camera_fov_warp.py` | 头摄与双腕等效 FOV 缩放、随机平移与滚转仿射变换 |
| `domain_adapt/photometric.py` | 亮度/对比度/饱和度/RGB 通道增益与高斯模糊光度扰动 |
| `domain_adapt/se3_state_aug.py` | 仅对可变位置和夹爪开度加噪，保留旋转、参考位姿和原始统计量 |
| `domain_adapt/pipeline.py` | `apply_autolife_domain_adapt_sample` 域适应总入口 |
| `interactive_cli.py` | 20D 块锚定数据集契约扫描、域适应三档预设对比、零 GPU 预检与微调命令生成交互终端 |

## 常用命令与验证

```bash
# 1. 启动微调准备交互向导（可通过统一工具箱 policy 分类入口，或直接运行脚本 / --self-check）
/home/shawn/miniconda3/envs/lerobot/bin/python scripts/cli.py policy
/home/shawn/miniconda3/envs/lerobot/bin/python scripts/cli.py train --self-check
/home/shawn/miniconda3/envs/lerobot/bin/python policy/train/interactive_cli.py

# 2. 开训前零 GPU 端到端预检
/home/shawn/miniconda3/envs/lerobot/bin/python policy/train/train_pi05.py \
  --dry-run-check \
  --dataset-root /home/shawn/pika_datasets/<任务>_lerobot_pi05

# 3. 运行训练与域适应单测
bash scripts/run_tests.sh train
```
