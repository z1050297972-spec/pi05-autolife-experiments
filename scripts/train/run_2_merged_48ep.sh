#!/usr/bin/env bash
# ==============================================================================
# 实验 2：数据集 2（全量版 batch2 + batch3 + recovered_12ep，48 集 / 26,446 帧）
# 可独立运行：bash scripts/train/run_2_merged_48ep.sh
# ==============================================================================
set -euo pipefail  # 遇错即停、禁止未定义变量、管道任一环节失败即返回非零

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # 解析当前脚本所在绝对目录，便于定位公共配置
source "$SCRIPT_DIR/common_hparams.sh"  # 加载公共超参数与 launch_pi05_train 启动函数

# 本实验专属数据与步数超参数（全局 batch=16，1 epoch ≈ 1,653 steps）
export DATASET_REPO_ID="local/3camera_merged_48ep"  # 全量版 48 集数据集标识
export DATASET_ROOT="/home/shawn/pika_datasets/3camera_merged_lerobot_pi05"  # 本地 LeRobot V3 数据集目录

export STEPS="${STEPS:-6000}"                                      # ≈ 3.63 epochs（约 5.3 小时）
export SCHEDULER_WARMUP_STEPS="${SCHEDULER_WARMUP_STEPS:-300}"     # 5% 线性预热
export SCHEDULER_DECAY_STEPS="${SCHEDULER_DECAY_STEPS:-6000}"      # 与总步数一致的余弦退火
export SAVE_FREQ="${SAVE_FREQ:-1000}"                              # 每 1k 步存盘（1k/2k/3k/4k/5k/6k）
export OUTPUT_DIR="${OUTPUT_DIR:-$OUT_ROOT/pi05_merged_48ep_bs16_6k}"  # 实验 2 checkpoint 与日志输出目录

launch_pi05_train  # 调用公共函数启动实验 2 双卡微调训练
