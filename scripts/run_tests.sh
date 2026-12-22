#!/usr/bin/env bash
# 统一实验仓库自动化测试入口（默认跑全套单测，支持传子目录或 pytest 参数）。
# 示例：
#   bash scripts/run_tests.sh
#   bash scripts/run_tests.sh stage_1 stage_5 inference
#   bash scripts/run_tests.sh -v stage_5
set -euo pipefail

EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/shawn/miniconda3/envs/lerobot/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "ERROR: Python executable not found: $PYTHON_BIN" >&2
  exit 1
fi

cd "$EXP_ROOT"
exec env \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" \
  PYTHONDONTWRITEBYTECODE=1 \
  "$PYTHON_BIN" -m pytest -W ignore "$@"
