#!/usr/bin/env bash
# ==============================================================================
# 串行调度入口：依次执行 实验 1（30 集纯净版）-> 实验 2（48 集全量版）
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_ROOT="/home/shawn/Desktop/pi0.5微调实验记录/train/outputs"
mkdir -p "$OUT_ROOT"

QUEUE_LOG="$OUT_ROOT/run_queue.log"
log() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$QUEUE_LOG"
}

log "=== 启动 1 -> 2 串行微调队列 ==="

log "[1/2] 开始执行 run_1_b3_rec_30ep.sh（日志：$OUT_ROOT/run1_b3_rec_30ep.log）"
bash "$SCRIPT_DIR/run_1_b3_rec_30ep.sh" >"$OUT_ROOT/run1_b3_rec_30ep.log" 2>&1
log "[1/2] 实验 1（30 集纯净版）训练完成！"

sleep 10

log "[2/2] 开始执行 run_2_merged_48ep.sh（日志：$OUT_ROOT/run2_merged_48ep.log）"
bash "$SCRIPT_DIR/run_2_merged_48ep.sh" >"$OUT_ROOT/run2_merged_48ep.log" 2>&1
log "[2/2] 实验 2（48 集全量版）训练完成！"

log "=== 全部串行训练任务已完成 ==="
