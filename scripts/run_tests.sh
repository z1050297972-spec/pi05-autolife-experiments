#!/usr/bin/env bash
# 统一实验仓库自动化测试入口（默认跑全套单测，支持传子目录或 pytest 参数）。
# 示例：
#   bash scripts/run_tests.sh
#   bash scripts/run_tests.sh core se3_math robot_safety inference
#   bash scripts/run_tests.sh -v verification
# 开启严格模式：遇错即停、未定义变量报错、管道任一环节失败即传递退出码。
set -euo pipefail

EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # 解析脚本所在上级目录作为实验仓库根目录
REPO_PYTHONPATH="${EXP_ROOT}:${EXP_ROOT}/core:${EXP_ROOT}/embodiment:${EXP_ROOT}/policy:${EXP_ROOT}/robot_ops"
PYTHON_BIN="${PYTHON_BIN:-/home/shawn/miniconda3/envs/lerobot/bin/python}"  # 默认使用 lerobot conda 环境 Python，允许环境变量覆盖

if [[ ! -x "$PYTHON_BIN" ]]; then  # 校验 Python 解释器存在且具备可执行权限
  echo "ERROR: Python executable not found: $PYTHON_BIN" >&2  # 输出解释器缺失错误到标准错误流
  exit 1  # 解释器不可用时以非零退出码中止
fi

cd "$EXP_ROOT"  # 切换工作目录到实验仓库根目录以保证 pytest 相对路径正确
# 使用 exec 替换当前进程并构造隔离环境：固定 4 分类 PYTHONPATH、禁用外部 pytest 插件自动加载，
# 由 tests/__init__.py 在 pytest 解析完选项后将分类名/短模块名位置参数映射到 tests/ 对应目录。
exec env \
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" \
  PYTHONPATH="${REPO_PYTHONPATH}" \
  PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  PYTHONDONTWRITEBYTECODE=1 \
  "$PYTHON_BIN" -m pytest -p tests -W ignore "$@"
