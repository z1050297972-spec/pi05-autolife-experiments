#!/usr/bin/env bash
# ==============================================================================
# 方案 A π0.5 微调：公共训练超参数与双卡 3090 启动函数
# 所有核心超参数均在此显式声明（支持外部环境变量覆盖），改参无需翻命令。
# ==============================================================================

# 1. 路径与环境
EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export TRAIN_DIR="$EXP_ROOT/train"
export OUT_ROOT="${OUT_ROOT:-$EXP_ROOT/artifacts/train}"
export TORCHRUN="${TORCHRUN:-/home/shawn/miniconda3/envs/lerobot/bin/torchrun}"  # lerobot conda 环境中的 torchrun 路径
export TRAIN_SCRIPT="${TRAIN_SCRIPT:-$TRAIN_DIR/train_pi05_scheme_a.py}"  # 方案 A 主训练入口脚本路径
export BASE_MODEL="${BASE_MODEL:-/home/shawn/.cache/huggingface/hub/models--lerobot--pi05_base/snapshots/22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0}"  # 本地 pi05_base 预训练快照目录

# 2. 硬件与多卡加速参数（实测双 RTX 3090 24GB 最优稳态配置：peak ~16.5 GiB / 卡）
export NUM_GPUS="${NUM_GPUS:-2}"  # 本机单机多卡训练使用的 GPU 数量，默认双卡
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"  # 每个训练进程的 OpenMP CPU 线程上限，防线程争抢
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"  # 启用可扩展显存段缓解 24GB 显存碎片
export DDP_GRADIENT_AS_BUCKET_VIEW="${DDP_GRADIENT_AS_BUCKET_VIEW:-true}"  # 梯度直接引用 DDP 通信桶降低显存拷贝

# 3. 模型与动作块超参数
export POLICY_DTYPE="${POLICY_DTYPE:-bfloat16}"  # 策略计算精度，3090 使用 bf16 兼顾稳定性与吞吐
export GRADIENT_CHECKPOINTING="${GRADIENT_CHECKPOINTING:-true}"   # 3090 24GB 必须开启（关闭会 OOM）
export TRAIN_EXPERT_ONLY="${TRAIN_EXPERT_ONLY:-true}"             # 冻结 VLM，全参微调 693M Action Expert
export CHUNK_SIZE="${CHUNK_SIZE:-50}"  # 模型单次预测的动作块步长（50 步，需与数据统计量一致）
export N_ACTION_STEPS="${N_ACTION_STEPS:-50}"  # 推理与策略配置对齐的动作执行步数（50 步）
export EMPTY_CAMERAS="${EMPTY_CAMERAS:-0}"                        # umi_ego 三路相机固定为 0

# 4. 批次与随机种子超参数
export BATCH_SIZE_PER_GPU="${BATCH_SIZE_PER_GPU:-8}"              # 每卡 8 × 2 卡 = 全局有效 batch_size 16
export NUM_WORKERS="${NUM_WORKERS:-4}"                            # 每卡 4 个 CPU 解码进程
export LOG_FREQ="${LOG_FREQ:-50}"
export SEED="${SEED:-1000}"  # 训练全局随机种子，保证实验可复现

# 5. 优化器与学习率调度超参数（显式传入，不依赖黑盒默认）
export OPTIMIZER_LR="${OPTIMIZER_LR:-2.5e-5}"                     # 峰值学习率
export OPTIMIZER_WEIGHT_DECAY="${OPTIMIZER_WEIGHT_DECAY:-0.01}"  # AdamW 权重衰减系数
export OPTIMIZER_GRAD_CLIP_NORM="${OPTIMIZER_GRAD_CLIP_NORM:-1.0}"  # 全局梯度 L2 范数裁剪阈值
export OPTIMIZER_EPS="${OPTIMIZER_EPS:-1e-8}"  # AdamW 分母数值稳定项 epsilon
export OPTIMIZER_BETAS="${OPTIMIZER_BETAS:-[0.9, 0.95]}"  # AdamW 一阶与二阶动量衰减系数
export SCHEDULER_DECAY_LR="${SCHEDULER_DECAY_LR:-2.5e-6}"         # 余弦退火终点学习率（峰值 1/10）

# 公共启动函数：由各独立实验脚本设置任务变量后调用
launch_pi05_train() {  # 定义双卡 π0.5 训练命令拼装与启动函数
  : "${DATASET_REPO_ID:?Missing DATASET_REPO_ID}"  # 必选校验：数据集 repo_id 标识
  : "${DATASET_ROOT:?Missing DATASET_ROOT}"  # 必选校验：本地数据集根目录路径
  : "${STEPS:?Missing STEPS}"  # 必选校验：总训练优化步数
  : "${SCHEDULER_WARMUP_STEPS:?Missing SCHEDULER_WARMUP_STEPS}"  # 必选校验：线性预热步数
  : "${SCHEDULER_DECAY_STEPS:?Missing SCHEDULER_DECAY_STEPS}"  # 必选校验：余弦退火总衰减步数
  : "${LOG_FREQ:?Missing LOG_FREQ}"  # 必选校验：日志打印间隔步数
  : "${SAVE_FREQ:?Missing SAVE_FREQ}"  # 必选校验：checkpoint 存盘间隔步数
  : "${OUTPUT_DIR:?Missing OUTPUT_DIR}"  # 必选校验：当前实验输出目录

  mkdir -p "$(dirname "$OUTPUT_DIR")"  # 提前创建父目录，避免训练启动时因上层目录缺失失败

  local cmd=(  # 初始化 torchrun 单机多卡启动命令数组
    "$TORCHRUN" --standalone --nproc_per_node="$NUM_GPUS" "$TRAIN_SCRIPT"  # 以单机 standalone 模式拉起多卡训练脚本
  )  # 结束基础启动命令数组
  if [[ -n "${WRAPPER_EXTRA_ARGS:-}" ]]; then  # 存在外部附加包装器参数时按空白拆词并入命令
    # 允许通过 WRAPPER_EXTRA_ARGS 传入以空格分隔的多个 CLI 标志（如域适应参数）
    # shellcheck disable=SC2206
    local extra_arr=($WRAPPER_EXTRA_ARGS)  # 将附加参数字符串分词为 bash 数组
    cmd+=("${extra_arr[@]}")  # 把额外参数追加在训练脚本路径之后
  fi  # 结束附加参数判断
  cmd+=(  # 追加方案 A 训练与超参数 CLI 标志
    --dataset.repo_id="$DATASET_REPO_ID"  # 指定 LeRobot 数据集标识
    --dataset.root="$DATASET_ROOT"  # 指定本地导出的 LeRobot V3 数据集目录
    --policy.type=pi05  # 固定策略类型为 pi05
    --policy.pretrained_path="$BASE_MODEL"  # 指定本地基础预训练模型快照路径
    --policy.device=cuda  # 指定策略运行在 CUDA 设备上
    --policy.dtype="$POLICY_DTYPE"  # 传入策略混合精度 dtype（默认 bfloat16）
    --policy.gradient_checkpointing="$GRADIENT_CHECKPOINTING"  # 控制梯度检查点开关以节省显存
    --policy.train_expert_only="$TRAIN_EXPERT_ONLY"  # 控制是否仅微调 Action Expert 参数
    --policy.use_relative_actions=false  # 强制关闭原生相对动作化，防二次相对化破坏 SE(3) 目标
    --policy.push_to_hub=false  # 禁止训练结束自动上传权重到 Hugging Face Hub
    --policy.chunk_size="$CHUNK_SIZE"  # 传入动作块长度（需与统计量契约一致）
    --policy.n_action_steps="$N_ACTION_STEPS"  # 传入策略执行动作步数
    --policy.empty_cameras="$EMPTY_CAMERAS"  # 传入占位空相机数量（umi_ego 固定 0）
    --policy.optimizer_lr="$OPTIMIZER_LR"  # 显式传入优化器峰值学习率
    --policy.optimizer_weight_decay="$OPTIMIZER_WEIGHT_DECAY"  # 显式传入 AdamW 权重衰减系数
    --policy.optimizer_grad_clip_norm="$OPTIMIZER_GRAD_CLIP_NORM"  # 显式传入梯度范数裁剪上限
    --policy.optimizer_eps="$OPTIMIZER_EPS"  # 显式传入 AdamW epsilon 数值稳定项
    --policy.optimizer_betas="$OPTIMIZER_BETAS"  # 显式传入 AdamW 动量 beta1/beta2
    --policy.scheduler_warmup_steps="$SCHEDULER_WARMUP_STEPS"  # 显式传入学习率预热步数
    --policy.scheduler_decay_steps="$SCHEDULER_DECAY_STEPS"  # 显式传入学习率余弦衰减步数
    --policy.scheduler_decay_lr="$SCHEDULER_DECAY_LR"  # 显式传入退火终点学习率
    --accelerator.ddp.gradient_as_bucket_view="$DDP_GRADIENT_AS_BUCKET_VIEW"  # 透传 DDP bucket view 显存优化开关
    --seed="$SEED"  # 传入全局随机种子
    --batch_size="$BATCH_SIZE_PER_GPU"  # 传入单卡 micro batch size
    --num_workers="$NUM_WORKERS"  # 传入单卡 DataLoader CPU 解码进程数
    --steps="$STEPS"  # 传入总训练步数
    --log_freq="$LOG_FREQ"  # 传入日志输出频率（步）
    --save_freq="$SAVE_FREQ"  # 传入 checkpoint 保存频率（步）
    --output_dir="$OUTPUT_DIR"  # 传入实验输出目录
  )  # 结束全部训练参数追加

  if [[ "${DRY_PRINT_CMD:-0}" == "1" ]]; then  # 干跑模式仅打印转义后的完整命令不启动训练
    printf '%q ' "${cmd[@]}"  # 以 shell 安全转义格式逐项输出命令
    echo  # 补充末尾换行符
    return 0  # 干跑打印完成后正常退出函数
  fi  # 结束干跑分支

  "${cmd[@]}"  # 正式执行多卡训练命令
}  # 结束 launch_pi05_train 函数定义
