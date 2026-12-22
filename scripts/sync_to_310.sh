#!/usr/bin/env bash
# AutoLife 310 机载一键安全同步脚本。
# 仅同步机载运行时必需的 3 部分（零 torch / 零 lerobot / 零工作站服务端 / 零测试与产物）：
#   1. common/
#   2. stage_5/       （排除 tests/、artifacts/、README.md）
#   3. inference/     （仅 __init__.py、configs/{__init__.py,loader.py,robot_autolife_umi_ego.yaml}、shared/、robot/）
set -euo pipefail

EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROBOT_HOST="${ROBOT_HOST:-ubuntu@10.1.244.50}"
ROBOT_DIR="${ROBOT_DIR:-/home/ubuntu/code/pi05_rollout}"
DRY_RUN=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Safely rsync onboard runtime modules (common/, stage_5/, inference/ robot subset)
to AutoLife 310 while strictly excluding workstation/, rollouts/, tests/, artifacts/,
and workstation YAML configs.

Options:
  -n, --dry-run      Preview file transfers without modifying the remote host
      --host HOST    Override target SSH host (default: ROBOT_HOST=${ROBOT_HOST})
      --dir DIR      Override remote root dir (default: ROBOT_DIR=${ROBOT_DIR})
  -h, --help         Show this help message and exit

Environment variables:
  ROBOT_HOST         Target SSH user@host (default: ubuntu@10.1.244.50)
  ROBOT_DIR          Target deployment dir (default: /home/ubuntu/code/pi05_rollout)

Examples:
  bash scripts/sync_to_310.sh --dry-run
  ROBOT_HOST=ubuntu@10.1.244.50 ROBOT_DIR=/home/ubuntu/code/pi05_rollout bash scripts/sync_to_310.sh
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -n|--dry-run)
      DRY_RUN=1
      shift
      ;;
    --host)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --host requires a value" >&2
        exit 2
      fi
      ROBOT_HOST="$2"
      shift 2
      ;;
    --dir)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --dir requires a value" >&2
        exit 2
      fi
      ROBOT_DIR="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

RSYNC_ARGS=(-avz --itemize-changes)
if [[ "$DRY_RUN" -eq 1 ]]; then
  RSYNC_ARGS+=(--dry-run)
fi

DEST_PREFIX="${ROBOT_HOST}:${ROBOT_DIR}"

echo "=== AutoLife 310 Onboard Safe Sync ==="
echo "Source : ${EXP_ROOT}"
echo "Target : ${DEST_PREFIX}"
echo "Mode   : $([[ "$DRY_RUN" -eq 1 ]] && echo "DRY-RUN (no remote changes)" || echo "LIVE SYNC")"
echo

if [[ "$DRY_RUN" -eq 0 ]]; then
  printf -v REMOTE_DIR_Q '%q' "$ROBOT_DIR"
  ssh "$ROBOT_HOST" "mkdir -p ${REMOTE_DIR_Q}/common ${REMOTE_DIR_Q}/stage_5 ${REMOTE_DIR_Q}/inference"
else
  echo "[dry-run] Skipping remote mkdir -p ${ROBOT_DIR}/{common,stage_5,inference}"
fi

echo "[1/3] Syncing common/ ..."
rsync "${RSYNC_ARGS[@]}" \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache/' \
  "${EXP_ROOT}/common/" \
  "${DEST_PREFIX}/common/"

echo
echo "[2/3] Syncing stage_5/ (excluding tests/, artifacts/, README.md) ..."
rsync "${RSYNC_ARGS[@]}" \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache/' \
  --exclude='tests/' \
  --exclude='artifacts/' \
  --exclude='README.md' \
  --exclude='*.rrd' \
  --exclude='*.ipynb' \
  "${EXP_ROOT}/stage_5/" \
  "${DEST_PREFIX}/stage_5/"

echo
echo "[3/3] Syncing inference/ (onboard subset only: __init__.py, robot config, shared/, robot/) ..."
rsync "${RSYNC_ARGS[@]}" \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache/' \
  --include='/__init__.py' \
  --include='/configs/' \
  --include='/configs/__init__.py' \
  --include='/configs/loader.py' \
  --include='/configs/robot_autolife_umi_ego.yaml' \
  --exclude='/configs/*' \
  --include='/shared/' \
  --include='/shared/**' \
  --include='/robot/' \
  --include='/robot/**' \
  --exclude='*' \
  "${EXP_ROOT}/inference/" \
  "${DEST_PREFIX}/inference/"

echo
echo "=== Sync complete ($([[ "$DRY_RUN" -eq 1 ]] && echo "dry-run" || echo "applied")) ==="
