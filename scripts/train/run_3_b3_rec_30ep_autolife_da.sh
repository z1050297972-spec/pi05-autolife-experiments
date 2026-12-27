#!/usr/bin/env bash
# ==============================================================================
# 实验 3：仅使用 30 集纯净数据集 + AutoLife 310 光学视场角对齐 & 跨本体域适应微调
# 从 30 集模型 Model 1 (005000) 热启动，专门弥合 Pika D405 -> AutoLife 310 的：
#   1) 头部相机 1.54x / 腕部相机 1.63x 焦距视场角差异与 ~20° 腕部滚转角；
#   2) 通过亮度、对比度、饱和度与 RGB 通道增益扰动适应光照和白平衡差异；
#   3) 桌面深度 Z_C (0.766m vs 0.608m) 与颈部俯仰角的相机系 SE(3) 刚体域随机化。
# 可独立运行：bash scripts/train/run_3_b3_rec_30ep_autolife_da.sh
# ==============================================================================
set -euo pipefail  # 遇错即停、未定义变量报错、管道任一环节失败即退出

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # 解析当前脚本所在绝对目录

# 严格仅使用 30 集纯净数据集与 30 集 Model 1 基座（必须在 source common_hparams.sh 之前设好 BASE_MODEL）
# 默认回退至 Model 1 第 5000 步 pretrained_model 检查点，支持环境变量覆盖
export BASE_MODEL="${BASE_MODEL:-$(cd "$SCRIPT_DIR/../.." && pwd)/artifacts/train/pi05_b3_rec_30ep_bs16_5k/checkpoints/005000/pretrained_model}"
source "$SCRIPT_DIR/common_hparams.sh"  # 加载公共超参数与训练启动函数 launch_pi05_train

export DATASET_REPO_ID="local/3camera_batch3_recovered_30ep"  # 指定 30 集纯净数据集逻辑 ID
export DATASET_ROOT="/home/shawn/pika_datasets/3camera_batch3_recovered_30ep_lerobot_pi05"  # 指定 LeRobot π0.5 格式数据集根目录

# 开启 AutoLife 310 光学 FOV 对齐 + 跨本体域随机化
export WRAPPER_EXTRA_ARGS="${WRAPPER_EXTRA_ARGS:---autolife-domain-adapt}"  # 默认向包装脚本传递 AutoLife 域适应开关

# 热启动微调超参数（双卡 3090 全局 bs=16，每 500 步约 26 分钟，2500 步约 2.2 小时）
export STEPS="${STEPS:-2500}"  # 总训练步数（默认 2500 步）
export SCHEDULER_WARMUP_STEPS="${SCHEDULER_WARMUP_STEPS:-150}"  # 学习率线性预热步数（默认 150 步）
export SCHEDULER_DECAY_STEPS="${SCHEDULER_DECAY_STEPS:-2500}"  # 余弦衰减周期步数（与总步数一致）
export SAVE_FREQ="${SAVE_FREQ:-500}"  # 检查点保存间隔步数
export OUTPUT_DIR="${OUTPUT_DIR:-$OUT_ROOT/pi05_b3_rec_30ep_autolife_da_2500}"  # 训练输出目录（基于 common_hparams.sh 的 OUT_ROOT）

launch_pi05_train  # 调用公共入口启动双卡 π0.5 训练
