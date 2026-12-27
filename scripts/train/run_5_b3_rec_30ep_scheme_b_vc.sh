#!/usr/bin/env bash
# ==============================================================================
# 实验 5（方案 B 无头双爪互锚 20D + 离线虚拟相机 & 头摄重力调平 30 集纯净微调）
# 核心对齐：
#   1) 数据集采用 canonical_inter_hand_e_star_20d（彻底消除旧数据人头低/晃动/-16°歪头的 3D 污染）；
#   2) 左右腕摄离线经 virtual_camera.VirtualCameraRig 对齐至掌心虚拟相机 C_wrist* (fx*=673.17)；
#   3) 头摄离线经逐帧 pika_h 重力系纯旋转去畸变归零 Roll，并按 fx*=410.0 对齐真机安全蹲姿像素尺度 (~866 px/m)；
#   4) 训练启用 v3_virtual_cam 域适应（无二次大倍率裁剪，保留轻度几何抖动、光度增广与 1cm 伺服微噪）。
# 可独立运行：bash scripts/train/run_5_b3_rec_30ep_scheme_b_vc.sh
# ==============================================================================
set -euo pipefail
unset PYTHONPATH

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "$SCRIPT_DIR/common_hparams.sh"

export DATASET_REPO_ID="local/3camera_b3_rec_30ep_scheme_b_vc"
export DATASET_ROOT="${DATASET_ROOT:-/home/shawn/pika_datasets/3camera_b3_rec_30ep_scheme_b_vc_lerobot_pi05}"

export WRAPPER_EXTRA_ARGS="${WRAPPER_EXTRA_ARGS:---autolife-domain-adapt --autolife-da-preset v3_virtual_cam}"

# 双卡 RTX 3090 全局 bs=16（启用无损前缀 KV-Cache no_grad + SDPA + Ampere TF32 极速前向）
export STEPS="${STEPS:-3000}"
export SCHEDULER_WARMUP_STEPS="${SCHEDULER_WARMUP_STEPS:-200}"
export SCHEDULER_DECAY_STEPS="${SCHEDULER_DECAY_STEPS:-3000}"
export SAVE_FREQ="${SAVE_FREQ:-500}"
export OUTPUT_DIR="${OUTPUT_DIR:-$OUT_ROOT/pi05_b3_rec_30ep_scheme_b_vc_3k}"

launch_pi05_train
