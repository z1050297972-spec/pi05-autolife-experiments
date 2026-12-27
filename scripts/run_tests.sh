#!/usr/bin/env bash
# 统一实验仓库自动化测试入口（默认跑全套单测，支持传子目录或 pytest 参数）。
# 示例：
#   bash scripts/run_tests.sh
#   bash scripts/run_tests.sh se3_math robot_safety inference
#   bash scripts/run_tests.sh -v verification
# 开启严格模式：遇错即停、未定义变量报错、管道任一环节失败即传递退出码。
set -euo pipefail

EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # 解析脚本所在上级目录作为实验仓库根目录
PYTHON_BIN="${PYTHON_BIN:-/home/shawn/miniconda3/envs/lerobot/bin/python}"  # 默认使用 lerobot conda 环境 Python，允许环境变量覆盖

if [[ ! -x "$PYTHON_BIN" ]]; then  # 校验 Python 解释器存在且具备可执行权限
  echo "ERROR: Python executable not found: $PYTHON_BIN" >&2  # 输出解释器缺失错误到标准错误流
  exit 1  # 解释器不可用时以非零退出码中止
fi

cd "$EXP_ROOT"  # 切换工作目录到实验仓库根目录以保证 pytest 相对路径正确
# 使用 exec 替换当前进程并构造隔离环境：按需置空 CUDA_VISIBLE_DEVICES、禁用 pyc 字节码缓存，并以 -W ignore 透传参数运行 pytest。
exec env \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" \
  PYTHONDONTWRITEBYTECODE=1 \
  "$PYTHON_BIN" -m pytest -p tests -W ignore "$@"
