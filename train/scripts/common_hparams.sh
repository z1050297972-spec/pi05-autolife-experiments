#!/usr/bin/env bash
# ==============================================================================
# 方案 A π0.5 微调：公共训练超参数与双卡 3090 启动函数
# 所有核心超参数均在此显式声明（支持外部环境变量覆盖），改参无需翻命令。
# ==============================================================================

# 1. 路径与环境
export TRAIN_DIR="/home/shawn/Desktop/pi0.5微调实验记录/train"
export OUT_ROOT="${OUT_ROOT:-$TRAIN_DIR/outputs}"
export TORCHRUN="${TORCHRUN:-/home/shawn/miniconda3/envs/lerobot/bin/torchrun}"
export TRAIN_SCRIPT="${TRAIN_SCRIPT:-$TRAIN_DIR/train_pi05_scheme_a.py}"
export BASE_MODEL="${BASE_MODEL:-/home/shawn/.cache/huggingface/hub/models--lerobot--pi05_base/snapshots/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0}"

# 2. 硬件与多卡加速参数（实测双 RTX 3090 24GB 最优稳态配置：peak ~16.5 GiB / 卡）
export NUM_GPUS="${NUM_GPUS:-2}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"
export DDP_GRADIENT_AS_BUCKET_VIEW="${DDP_GRADIENT_AS_BUCKET_VIEW:-true}"

# 3. 模型与动作块超参数
export POLICY_DTYPE="${POLICY_DTYPE:-bfloat16}"
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-true}"   # 3090 24GB 必须开启（关闭会 OOM）
export TRAIN_EXPERT_ONLY="${TRAIN_EXPERT_ONLY:-true}"             # 冻结 VLM，全参微调 693M Action Expert
export CHUNK_SIZE="${CHUNK_SIZE:-50}"
export N_ACTION_STEPS="${N_ACTION_STEPS:-50}"
export EMPTY_CAMERAS="${EMPTY_CAMERAS:-0}"                        # umi_ego 三路相机固定为 0

# 4. 批次与随机种子超参数
export BATCH_SIZE_PER_GPU="${BATCH_SIZE_PER_GPU:-8}"              # 每卡 8 × 2 卡 = 全局有效 batch_size 16
export NUM_WORKERS="${NUM_WORKERS:-4}"                            # 每卡 4 个 CPU 解码进程
export SEED="${SEED:-1000}"

# 5. 优化器与学习率调度超参数（显式传入，不依赖黑盒默认）
export OPTIMIZER_LR="${OPTIMIZER_LR:-2.5e-5}"                     # 峰值学习率
export OPTIMIZER_WEIGHT_DECAY="${OPTIMIZER_WEIGHT_DECAY:-0.01}"
export OPTIMIZER_GRAD_CLIP_NORM="${OPTIMIZER_GRAD_CLIP_NORM:-1.0}"
export OPTIMIZER_EPS="${OPTIMIZER_EPS:-1e-8}"
export OPTIMIZER_BETAS="${OPTIMIZER_BETAS:-[0.9, 0.95]}"
export SCHEDULER_DECAY_LR="${SCHEDULER_DECAY_LR:-2.5e-6}"         # 余弦退火终点学习率（峰值 1/10）

# 公共启动函数：由各独立实验脚本设置任务变量后调用
launch_pi05_train() {
  : "${DATASET_REPO_ID:?Missing DATASET_REPO_ID}"
  : "${DATASET_ROOT:?Missing DATASET_ROOT}"
  : "${STEPS:?Missing STEPS}"
  : "${SCHEDULER_WARMUP_STEPS:?Missing SCHEDULER_WARMUP_STEPS}"
  : "${SCHEDULER_DECAY_STEPS:?Missing SCHEDULER_DECAY_STEPS}"
  : "${LOG_FREQ:?Missing LOG_FREQ}"
  : "${SAVE_FREQ:?Missing SAVE_FREQ}"
  : "${OUTPUT_DIR:?Missing OUTPUT_DIR}"

  mkdir -p "$(dirname "$OUTPUT_DIR")"

  local cmd=(
    "$TORCHRUN" --standalone --nproc_per_node="$NUM_GPUS" "$TRAIN_SCRIPT"
  )
  if [[ -n "${WRAPPER_EXTRA_ARGS:-}" ]]; then
    # shellcheck disable=SC2206
    local extra_arr=($WRAPPER_EXTRA_ARGS)
    cmd+=("${extra_arr[@]}")
  fi
  cmd+=(
    --dataset.repo_id="$DATASET_REPO_ID"
    --dataset.root="$DATASET_ROOT"
    --policy.type=pi05
    --policy.pretrained_path="$BASE_MODEL"
    --policy.device=cuda
    --policy.dtype="$POLICY_DTYPE"
    --policy.gradient_checkpointing="$GRADIENT_CHECKPOINTING"
    --policy.train_expert_only="$TRAIN_EXPERT_ONLY"
    --policy.use_relative_actions=false
    --policy.push_to_hub=false
    --policy.chunk_size="$CHUNK_SIZE"
    --policy.n_action_steps="$N_ACTION_STEPS"
    --policy.empty_cameras="$EMPTY_CAMERAS"
    --policy.optimizer_lr="$OPTIMIZER_LR"
    --policy.optimizer_weight_decay="$OPTIMIZER_WEIGHT_DECAY"
    --policy.optimizer_grad_clip_norm="$OPTIMIZER_GRAD_CLIP_NORM"
    --policy.optimizer_eps="$OPTIMIZER_EPS"
    --policy.optimizer_betas="$OPTIMIZER_BETAS"
    --policy.scheduler_warmup_steps="$SCHEDULER_WARMUP_STEPS"
    --policy.scheduler_decay_steps="$SCHEDULER_DECAY_STEPS"
    --policy.scheduler_decay_lr="$SCHEDULER_DECAY_LR"
    --accelerator.ddp.gradient_as_bucket_view="$DDP_GRADIENT_AS_BUCKET_VIEW"
    --seed="$SEED"
    --batch_size="$BATCH_SIZE_PER_GPU"
    --num_workers="$NUM_WORKERS"
    --steps="$STEPS"
    --log_freq="$LOG_FREQ"
    --save_freq="$SAVE_FREQ"
    --output_dir="$OUTPUT_DIR"
  )

  if [[ "${DRY_PRINT_CMD:-0}" == "1" ]]; then
    printf '%q ' "${cmd[@]}"
    echo
    return 0
  fi

  "${cmd[@]}"
}
