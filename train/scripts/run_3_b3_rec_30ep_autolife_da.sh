#!/usr/bin/env bash
# ==============================================================================
# 实验 3：仅使用 30 集纯净数据集 + AutoLife 310 光学视场角对齐 & 跨本体域适应微调
# 从 30 集模型 Model 1 (005000) 热启动，专门弥合 Pika D405 -> AutoLife 310 的：
#   1) 头部相机 1.54x / 腕部相机 1.63x 焦距视场角差异与 ~20° 腕部滚转角；
#   2) 黑色 Pika 爪 vs 白色 AutoLife 310 爪 & 腕摄无爪尖背景差异；
#   3) 桌面深度 Z_C (0.766m vs 0.608m) 与颈部俯仰角的相机系 SE(3) 刚体域随机化。
# 可独立运行：bash /home/shawn/Desktop/pi0.5微调实验记录/train/scripts/run_3_b3_rec_30ep_autolife_da.sh
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 严格仅使用 30 集纯净数据集与 30 集 Model 1 基座（必须在 source common_hparams.sh 之前设好 BASE_MODEL）
export BASE_MODEL="${BASE_MODEL:-/home/shawn/Desktop/pi0.5微调实验记录/train/outputs/pi05_b3_rec_30ep_bs16_5k/checkpoints/005000/pretrained_model}"
source "$SCRIPT_DIR/common_hparams.sh"

export DATASET_REPO_ID="local/3camera_batch3_recovered_30ep"
export DATASET_ROOT="/home/shawn/pika_datasets/3camera_batch3_recovered_30ep_lerobot_pi05"

# 开启 AutoLife 310 光学 FOV 对齐 + 跨本体域随机化
export WRAPPER_EXTRA_ARGS="${WRAPPER_EXTRA_ARGS:---autolife-domain-adapt}"

# 热启动微调超参数（双卡 3090 全局 bs=16，每 500 步约 26 分钟，2500 步约 2.2 小时）
export STEPS="${STEPS:-2500}"
export OPTIMIZER_LR="${OPTIMIZER_LR:-2.5e-5}"
export SCHEDULER_WARMUP_STEPS="${SCHEDULER_WARMUP_STEPS:-150}"
export SCHEDULER_DECAY_STEPS="${SCHEDULER_DECAY_STEPS:-2500}"
export SCHEDULER_DECAY_LR="${SCHEDULER_DECAY_LR:-2.5e-6}"
export LOG_FREQ="${LOG_FREQ:-50}"
export SAVE_FREQ="${SAVE_FREQ:-500}"
export OUTPUT_DIR="${OUTPUT_DIR:-$OUT_ROOT/pi05_b3_rec_30ep_autolife_da_2500}"

launch_pi05_train
