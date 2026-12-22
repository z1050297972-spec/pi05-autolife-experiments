#!/usr/bin/env bash
# ==============================================================================
# 实验 4（Round 2 强视觉伺服版）：严格仅用 30 集纯净数据集，从 pi05_base 全新微调
# 针对实机 182944 复盘发现的三大根因定向优化：
#   1) 实测腕摄真实放大率 ~2.1x -> wrist_scale_range=(0.38, 0.52)，彻底杜绝 15cm 提前闭爪；
#   2) 从 pi05_base 干净起步（不继承 Model 1 的 5k 步开环 state 记忆）+ 100% SE(3) 平移
#      + 1.5cm 独立臂扰动 + 30% state_xyz dropout + 0.03 夹爪噪声，强迫策略全靠三目视觉伺服；
#   3) 配合 AutoLife 310 height_z=-0.38m（头摄 +45cm、抓放高度均落回桌面 +6cm）一举打通抓/交/放。
# 可独立运行：bash /home/shawn/Desktop/pi0.5微调实验记录/train/scripts/run_4_b3_rec_30ep_v2_vis_servo.sh
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 从原始离线 pi05_base 干净微调（仅使用 30 集纯净数据，无 Model 1 开环记忆残留）
export BASE_MODEL="${BASE_MODEL:-/home/shawn/.cache/huggingface/hub/models--lerobot--pi05_base/snapshots/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0}"
source "$SCRIPT_DIR/common_hparams.sh"

export DATASET_REPO_ID="local/3camera_batch3_recovered_30ep"
export DATASET_ROOT="/home/shawn/pika_datasets/3camera_batch3_recovered_30ep_lerobot_pi05"

export WRAPPER_EXTRA_ARGS="${WRAPPER_EXTRA_ARGS:---autolife-domain-adapt --autolife-da-preset v2_vis_servo}"

# 双卡 3090 全局 bs=16（1 epoch ≈ 883 步，3000 步 ≈ 3.4 epochs，全程约 2.6 小时）
export STEPS="${STEPS:-3000}"
export OPTIMIZER_LR="${OPTIMIZER_LR:-3.0e-5}"
export SCHEDULER_WARMUP_STEPS="${SCHEDULER_WARMUP_STEPS:-200}"
export SCHEDULER_DECAY_STEPS="${SCHEDULER_DECAY_STEPS:-3000}"
export SCHEDULER_DECAY_LR="${SCHEDULER_DECAY_LR:-3.0e-6}"
export LOG_FREQ="${LOG_FREQ:-50}"
export SAVE_FREQ="${SAVE_FREQ:-500}"
export OUTPUT_DIR="${OUTPUT_DIR:-$OUT_ROOT/pi05_b3_rec_30ep_v2_vis_servo_3k}"

launch_pi05_train
