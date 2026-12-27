#!/usr/bin/env bash
# ==============================================================================
# 串行调度入口：依次执行 实验 1（30 集纯净版）-> 实验 2（48 集全量版）
# ==============================================================================
set -euo pipefail  # 遇错即停、未定义变量报错、管道任一环节失败即退出

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"  # 解析当前脚本所在绝对目录
OUT_ROOT="${OUT_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)/artifacts/train}"
mkdir -p "$OUT_ROOT"  # 确保输出目录存在

QUEUE_LOG="$OUT_ROOT/run_queue.log"  # 串行队列主调度日志路径
log() {  # 定义带时间戳的日志函数（同时输出终端并追加写入队列日志）
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$QUEUE_LOG"  # 拼装当前时间并双写日志
}  # 结束日志函数定义

log "=== 启动 1 -> 2 串行微调队列 ==="  # 记录队列启动标记

log "[1/2] 开始执行 run_1_b3_rec_30ep.sh（日志：$OUT_ROOT/run1_b3_rec_30ep.log）"  # 记录实验 1 启动与日志文件
bash "$SCRIPT_DIR/run_1_b3_rec_30ep.sh" >"$OUT_ROOT/run1_b3_rec_30ep.log" 2>&1  # 执行实验 1 并合并重定向 stdout/stderr
log "[1/2] 实验 1（30 集纯净版）训练完成！"  # 记录实验 1 完成

sleep 10  # 间隔 10 秒等待显存与子进程完全释放

log "[2/2] 开始执行 run_2_merged_48ep.sh（日志：$OUT_ROOT/run2_merged_48ep.log）"  # 记录实验 2 启动与日志文件
bash "$SCRIPT_DIR/run_2_merged_48ep.sh" >"$OUT_ROOT/run2_merged_48ep.log" 2>&1  # 执行实验 2 并合并重定向 stdout/stderr
log "[2/2] 实验 2（48 集全量版）训练完成！"  # 记录实验 2 完成

log "=== 全部串行训练任务已完成 ==="  # 记录串行队列全部结束
