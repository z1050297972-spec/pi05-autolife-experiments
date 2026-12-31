# π0.5 块锚定微调与训练预检

[文档导航](../README.md) · [train 源码](../../policy/train/) · [测试](../../tests/policy/train/)

训练入口在工作站为 LeRobot 加载本地数据，按读窗顺序将单步动作连乘为[20D 块锚定目标](policy_contract.md)，并使用块统计进行归一化。当前只接受 `canonical_table_e_star_20d`。旧格式请从原始示范[重新导出](data_pipeline.md)，再训练相应权重。

## 预检一个数据集

将 `DATASET` 设为包含 `meta/`、`data/`、`videos/` 的根目录。先核对 `meta/info.json`、`meta/autolife_deploy_meta.json`、`meta/pi05_chunk_anchored_stats.json`，再检查样本、块尾补齐和处理器往返。

```bash
python scripts/cli.py train --self-check
python scripts/cli.py train --show-presets
python policy/train/train_pi05.py --dry-run-check --dataset-root "$DATASET"
```

`--self-check` 使用合成元数据。`--dry-run-check` 在 CPU 上读取指定的数据集和本地处理器，不启动训练。若模型目录不在默认缓存，可加 `--pretrained-path "$BASE_MODEL"`。没有默认快照且未指定路径时会从配置构造处理器，仍需可用的分词器资源。

- 报告应为 `status=PASS`，`policy_input_state_shape` 与 `policy_output_action_shape` 都是 `[20]`。核对 `mode`、`chunk_size`、`num_episodes`、`num_frames` 和 `pretrained_processor_source`。
- `samples` 中检查累计动作误差、末尾保持和旋转正交性。`unnormalize_max_abs_err` 大于 `1e-4` 会使预处理往返检查失败。抽样预检不能代替逐集的[状态与动作验收](../robot_ops/verification.md)。

## 生成训练命令

```bash
python scripts/cli.py train
python policy/train/train_pi05.py --wrapper-help
```

交互工具可扫描数据集、比较增广预设并生成命令。开始训练前按[配置校验逻辑](../../policy/train/chunk_anchored/lerobot_patch.py)逐项核对。

| 参数 | 要求 |
| --- | --- |
| `policy.type`、`dataset.streaming` | 使用 `pi05` 和本地可索引数据集，关闭流式读取 |
| `policy.use_relative_actions` | 设为 `false`。动作已是局部相对变换，再做相对化会破坏累计目标 |
| `policy.chunk_size` | 与块统计一致，标准导出为 50。向导将 `n_action_steps` 设为相同值 |
| `policy.empty_cameras` | `umi_ego` 为 0，`umi` 为 1 |
| `--autolife-domain-adapt`、`--autolife-da-preset` | 按导出时的相机处理选择预设，核对 `v1`、`v2_vis_servo`、`v3_virtual_cam` 的视场和光度差异 |

## 检查训练产物

每次保存检查点时，包装器向已存在的 `pretrained_model/` 和 `pretrained_model_ema/` 目录写入 `autolife_deploy_meta.json` 与 `pi05_training_meta.json`。只有生成了 EMA 模型才会有对应目录。核对桌面轴向、采集标定指纹、输入输出维数和归一化统计。将要部署的具体模型目录传给[工作站推理服务](inference.md#真机实时推理完整操作流程)。

## 模块结构

| 路径 | 职责 |
| :--- | :--- |
| `train_pi05.py` | CLI 入口（顶部设置 `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` 离线保护、解析包装参数、调度 `--dry-run-check` 或带钩子的 `lerobot_train`） |
| `chunk_anchored/metadata.py` | 基于 `policy_contract` 与 `se3_math.validators` fail-fast 校验 `info.json`、`autolife_deploy_meta.json`、`pi05_chunk_anchored_stats.json` |
| `chunk_anchored/dataset.py` | `ChunkAnchoredDataset`：读窗时实时 50 步块锚定 $SE(3)$ 连乘（调用 `policy_contract.compose_step_deltas_to_chunk_anchored`）、统计量注入与可选域适应增广 |
| `chunk_anchored/feature_reset.py` | `reset_stale_pretrained_input_features_if_needed`：32D 预训练 `input_features` 重置为 20D 双臂特征 |
| `chunk_anchored/pretrained_loader.py` | 预训练权重防静默失败严格校验与 DDP 多卡错峰加载钩子 |
| `chunk_anchored/checkpoint_meta.py` | `save_chunk_anchored_checkpoint_metadata`：`pretrained_model/` 与 `pretrained_model_ema/` 中已有目录的部署元数据落盘 |
| `chunk_anchored/lerobot_patch.py` | `TrainPipelineConfig` 契约校验与 `patch_lerobot_train_for_chunk_anchored` 上下文管理器 |
| `chunk_anchored/dry_run.py` | `run_dry_run_check`：独立 $4\times 4$ 齐次矩阵参考核验与零 GPU 端到端预检 |
| `chunk_anchored/expert_fast_forward.py` | `train_expert_only` 路径调用 LeRobot 的 `embed_prefix`，在冻结前缀上复用 KV 缓存 |
| `domain_adapt/config.py` | `AutolifeDomainAdaptConfig`、预设（`v1` / `v2_vis_servo` / `v3_virtual_cam`）与参数校验 |
| `domain_adapt/camera_fov_warp.py` | 头摄与双腕等效 FOV 缩放、随机平移与滚转仿射变换 |
| `domain_adapt/photometric.py` | 亮度/对比度/饱和度/RGB 通道增益与高斯模糊光度扰动 |
| `domain_adapt/se3_state_aug.py` | 仅对可变位置和夹爪开度加噪，保留旋转、参考位姿和原始统计量 |
| `domain_adapt/pipeline.py` | `apply_autolife_domain_adapt_sample` 域适应总入口 |
| `interactive_cli.py` | 20D 块锚定数据集契约扫描、域适应三档预设对比、零 GPU 预检与微调命令生成交互终端 |

## 回归测试

```bash
bash scripts/run_tests.sh train policy_contract
```
