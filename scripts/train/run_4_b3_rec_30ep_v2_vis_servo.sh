#!/usr/bin/env bash
# ==============================================================================
# 实验 4（Round 2 强视觉伺服版）：严格仅用 30 集纯净数据集，从 pi05_base 全新微调
# 针对实机 182944 复盘发现的三大根因定向优化：
#   1) 实测腕摄真实放大率 ~2.1x -> wrist_scale_range=(0.38, 0.52)，彻底杜绝 15cm 提前闭爪；
#   2) 从 pi05_base 干净起步（不继承 Model 1 的 5k 步开环 state 记忆）+ 100% SE(3) 平移
#      + 1.5cm 独立臂扰动 + 30% state_xyz dropout + 0.03 夹爪开合度噪声，强迫策略全靠三目视觉伺服；
#   3) 配合 AutoLife 310 height_z=-0.38m（头摄 +45cm、抓放高度均落回桌面 +6cm）一举打通抓/交/放。
# 可独立运行：bash scripts/train/run_4_b3_rec_30ep_v2_vis_servo.sh
# ==============================================================================
set -euo pipefail  # 遇错即停、未定义变量报错、管道任一环节失败即退出

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # 解析当前脚本所在绝对目录

# 从原始离线 pi05_base 干净微调（仅使用 30 集纯净数据，无 Model 1 开环记忆残留）
# 默认使用本地 HuggingFace 缓存快照，支持环境变量覆盖
source "$SCRIPT_DIR/common_hparams.sh"  # 加载公共超参数与训练启动函数 launch_pi05_train

export DATASET_REPO_ID="local/3camera_batch3_recovered_30ep"  # 指定 30 集纯净数据集逻辑 ID
export DATASET_ROOT="/home/shawn/pika_datasets/3camera_batch3_recovered_30ep_lerobot_pi05"  # 指定 LeRobot π0.5 格式数据集根目录

# 默认开启 AutoLife 域适应并选用 Round 2 强视觉伺服预设 v2_vis_servo，支持外部覆盖
export WRAPPER_EXTRA_ARGS="${WRAPPER_EXTRA_ARGS:---autolife-domain-adapt --autolife-da-preset v2_vis_servo}"

# 双卡 3090 全局 bs=16（1 epoch ≈ 883 步，3000 步 ≈ 3.4 epochs，全程约 2.6 小时）
export STEPS="${STEPS:-3000}"  # 总训练步数（默认 3000 步 ≈ 3.4 epochs）
export SCHEDULER_WARMUP_STEPS="${SCHEDULER_WARMUP_STEPS:-200}"  # 学习率线性预热步数（默认 200 步）
export SCHEDULER_DECAY_STEPS="${SCHEDULER_DECAY_STEPS:-3000}"  # 余弦衰减周期步数（与总步数一致）
export SAVE_FREQ="${SAVE_FREQ:-500}"  # 检查点保存间隔步数
export OUTPUT_DIR="${OUTPUT_DIR:-$OUT_ROOT/pi05_b3_rec_30ep_v2_vis_servo_3k}"  # 训练输出目录（基于 common_hparams.sh 的 OUT_ROOT）

launch_pi05_train  # 调用公共入口启动双卡 π0.5 训练
