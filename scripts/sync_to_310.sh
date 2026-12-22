#!/usr/bin/env bash
# AutoLife 310 机载一键安全同步脚本。
# 仅同步机载运行时必需的 3 部分（零 torch / 零 lerobot / 零工作站服务端 / 零测试与产物）：
#   1. common/
#   2. stage_5/       （排除 tests/、artifacts/、images/、dataset_2_rrd/、README.md）
#   3. inference/     （仅 __init__.py、configs/{__init__.py,loader.py,robot_autolife_umi_ego.yaml}、shared/、robot/）
# 同步后执行：
#   4. 显式白名单定点清理旧版扁平部署退役文件（绝不对根目录做宽泛 --delete，保护机载 inference/rollouts/ 日志）
#   5. 部署后清单校验（核验必需机载文件齐全且不存在 workstation/、tests/、*e2e_playback* 或残留退役项）
set -euo pipefail

EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ROBOT_HOST="${ROBOT_HOST:-ubuntu@10.1.244.50}"
ROBOT_DIR="${ROBOT_DIR:-/home/ubuntu/code/pi05_rollout}"
LOCAL_DEST=""
USE_LOCAL_DEST=0
DRY_RUN=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Safely rsync onboard runtime modules (common/, stage_5/, inference/ robot subset)
to AutoLife 310 while strictly excluding workstation/, rollouts/, tests/, artifacts/,
and workstation YAML configs, then clean whitelisted retired legacy files (preserving
inference/rollouts/) and verify the deployed onboard manifest.

Options:
  -n, --dry-run         Preview file transfers and legacy removals without modifying target
      --host HOST       Override target SSH host (default: ROBOT_HOST=${ROBOT_HOST})
      --dir DIR         Override remote root dir (default: ROBOT_DIR=${ROBOT_DIR})
      --local-dest DIR  Sync to a local staging directory (offline rehearsal, no SSH)
  -h, --help            Show this help message and exit

Environment variables:
  ROBOT_HOST            Target SSH user@host (default: ubuntu@10.1.244.50)
  ROBOT_DIR             Target deployment dir (default: /home/ubuntu/code/pi05_rollout)

Examples:
  bash scripts/sync_to_310.sh --dry-run
  ROBOT_HOST=ubuntu@10.1.244.50 ROBOT_DIR=/home/ubuntu/code/pi05_rollout bash scripts/sync_to_310.sh
  bash scripts/sync_to_310.sh --local-dest /tmp/test_310_sync
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -n|--dry-run)
      DRY_RUN=1
      shift
      ;;
    --host)
      if [[ $# -lt 2 ]] || [[ -z "${2//[[:space:]]/}" ]] || [[ "$2" == "/" ]]; then
        echo "ERROR: --host requires a non-empty valid host value (got '${2:-}')" >&2
        exit 2
      fi
      ROBOT_HOST="$2"
      shift 2
      ;;
    --dir)
      if [[ $# -lt 2 ]] || [[ -z "${2//[[:space:]]/}" ]] || [[ -z "${2//[\/[:space:]]/}" ]]; then
        echo "ERROR: --dir requires a non-empty, non-root directory path (got '${2:-}')" >&2
        exit 2
      fi
      ROBOT_DIR="$2"
      shift 2
      ;;
    --local-dest)
      USE_LOCAL_DEST=1
      if [[ $# -lt 2 ]] || [[ -z "${2//[[:space:]]/}" ]] || [[ -z "${2//[\/[:space:]]/}" ]]; then
        echo "ERROR: --local-dest requires a non-empty, non-root directory path (got '${2:-}')" >&2
        exit 2
      fi
      LOCAL_DEST="$2"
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

if [[ "$USE_LOCAL_DEST" -eq 1 ]]; then
  TARGET_DIR="$LOCAL_DEST"
  while [[ "$TARGET_DIR" == */ ]]; do
    TARGET_DIR="${TARGET_DIR%/}"
  done
  if [[ -z "${TARGET_DIR//[[:space:]]/}" || "$TARGET_DIR" == "/" ]]; then
    echo "ERROR: Refusing unsafe --local-dest='${LOCAL_DEST}'" >&2
    exit 2
  fi
  RESOLVED_EXP="$(cd "$EXP_ROOT" && pwd -P)"
  if [[ -d "$TARGET_DIR" ]]; then
    RESOLVED_LOCAL="$(cd "$TARGET_DIR" && pwd -P)"
    if [[ "$RESOLVED_LOCAL" == "$RESOLVED_EXP" ]]; then
      echo "ERROR: Refusing --local-dest equal to source workspace: ${RESOLVED_EXP}" >&2
      exit 2
    fi
  fi
  DEST_PREFIX="${TARGET_DIR}"
  TARGET_LABEL="${TARGET_DIR} (local staging)"
  RSYNC_ARGS=(-av --itemize-changes)
else
  TARGET_DIR="$ROBOT_DIR"
  while [[ "$TARGET_DIR" == */ ]]; do
    TARGET_DIR="${TARGET_DIR%/}"
  done
  if [[ -z "${ROBOT_HOST//[[:space:]]/}" || "$ROBOT_HOST" == "/" || -z "${TARGET_DIR//[[:space:]]/}" || "$TARGET_DIR" == "/" ]]; then
    echo "ERROR: Refusing unsafe target host='${ROBOT_HOST}' dir='${ROBOT_DIR}'" >&2
    exit 2
  fi
  DEST_PREFIX="${ROBOT_HOST}:${TARGET_DIR}"
  TARGET_LABEL="${DEST_PREFIX}"
  RSYNC_ARGS=(-avz --itemize-changes)
fi

if [[ "$DRY_RUN" -eq 1 ]]; then
  RSYNC_ARGS+=(--dry-run)
fi

run_on_target() {
  local script="$1"
  if [[ "$USE_LOCAL_DEST" -eq 1 ]]; then
    bash -s -- "$TARGET_DIR" "$DRY_RUN" <<< "$script"
  else
    local remote_dir_q
    printf -v remote_dir_q '%q' "$TARGET_DIR"
    ssh "$ROBOT_HOST" "bash -s -- ${remote_dir_q} ${DRY_RUN}" <<< "$script"
  fi
}

echo "=== AutoLife 310 Onboard Safe Sync ==="
echo "Source : ${EXP_ROOT}"
echo "Target : ${TARGET_LABEL}"
echo "Mode   : $([[ "$DRY_RUN" -eq 1 ]] && echo "DRY-RUN (no target changes)" || echo "LIVE SYNC")"
echo

if [[ "$DRY_RUN" -eq 0 ]]; then
  run_on_target '
    set -euo pipefail
    ROOT="$1"
    mkdir -p "${ROOT}/common" "${ROOT}/stage_5" "${ROOT}/inference"
  '
else
  echo "[dry-run] Skipping mkdir -p ${TARGET_DIR}/{common,stage_5,inference}"
fi

echo "[1/5] Syncing common/ ..."
rsync "${RSYNC_ARGS[@]}" \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache/' \
  "${EXP_ROOT}/common/" \
  "${DEST_PREFIX}/common/"

echo
echo "[2/5] Syncing stage_5/ (excluding tests/, artifacts/, images/, dataset_2_rrd/, README.md) ..."
rsync "${RSYNC_ARGS[@]}" \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache/' \
  --exclude='tests/' \
  --exclude='artifacts/' \
  --exclude='images/' \
  --exclude='dataset_2_rrd/' \
  --exclude='README.md' \
  --exclude='*.rrd' \
  --exclude='*.ipynb' \
  "${EXP_ROOT}/stage_5/" \
  "${DEST_PREFIX}/stage_5/"

echo
echo "[3/5] Syncing inference/ (onboard subset only: __init__.py, robot config, shared/, robot/) ..."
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

LEGACY_CLEANUP_SCRIPT='
set -euo pipefail
ROOT="$1"
DRY="$2"

LEGACY_PATHS=(
  "inference/client.py"
  "inference/protocol.py"
  "inference/camera_capture.py"
  "inference/stage5_adapter.py"
  "inference/logger.py"
  "inference/test_inference_comm.py"
  "inference/README.md"
  "inference/configs/workstation_pi05.yaml"
  "inference/robot/dry_run.py"
  "inference/robot/signals.py"
  "inference/workstation"
  "inference/tests"
  "stage_5/stage_1_to_5_e2e_playback.py"
  "stage_5/test_stage_1_to_5_e2e_playback.py"
  "stage_5/test_stage_5_safety.py"
  "stage_5/rollout_init_pose.json"
  "stage_5/stage_1_to_5_e2e_report.json"
  "stage_5/stage_5_dry_run_report.json"
  "stage_5/stage_1_to_5_e2e_verify.ipynb"
  "stage_5/stage_1_to_5_e2e_autolife.rrd"
  "stage_5/README.md"
  "stage_5/tests"
  "stage_5/artifacts"
  "stage_5/images"
  "stage_5/dataset_2_rrd"
)

found=0
for rel in "${LEGACY_PATHS[@]}"; do
  target="${ROOT}/${rel}"
  if [[ -e "$target" || -L "$target" ]]; then
    found=$((found + 1))
    if [[ "$DRY" -eq 1 ]]; then
      echo "  [dry-run] Would remove retired legacy path: ${rel}"
    else
      rm -rf -- "$target"
      echo "  [cleanup] Removed retired legacy path: ${rel}"
    fi
  fi
done

if [[ "$found" -eq 0 ]]; then
  echo "  [cleanup] No retired legacy files found (inference/rollouts/ untouched)."
elif [[ "$DRY" -eq 1 ]]; then
  echo "  [dry-run] ${found} retired legacy path(s) scheduled for removal (no deletions performed; inference/rollouts/ untouched)."
else
  echo "  [cleanup] Removed ${found} retired legacy path(s) (inference/rollouts/ untouched)."
fi
'

echo
echo "[4/5] Cleaning whitelisted retired legacy files (preserving inference/rollouts/) ..."
run_on_target "$LEGACY_CLEANUP_SCRIPT"

MANIFEST_VERIFY_SCRIPT='
set -euo pipefail
ROOT="$1"

REQUIRED_FILES=(
  "common/__init__.py"
  "common/action.py"
  "common/autolife.py"
  "common/contract.py"
  "common/geometry.py"
  "common/paths.py"
  "stage_5/__init__.py"
  "stage_5/dry_run_cli.py"
  "stage_5/gripper_mapper.py"
  "stage_5/ros2_bridge.py"
  "stage_5/safety_guard.py"
  "stage_5/safety_interface.py"
  "stage_5/safety_types.py"
  "inference/__init__.py"
  "inference/configs/__init__.py"
  "inference/configs/loader.py"
  "inference/configs/robot_autolife_umi_ego.yaml"
  "inference/shared/__init__.py"
  "inference/shared/protocol.py"
  "inference/robot/__init__.py"
  "inference/robot/camera_capture.py"
  "inference/robot/camera_image.py"
  "inference/robot/client.py"
  "inference/robot/client_config.py"
  "inference/robot/gates.py"
  "inference/robot/heartbeat.py"
  "inference/robot/logger.py"
  "inference/robot/pre_pose.py"
  "inference/robot/rollout.py"
  "inference/robot/stage5_adapter.py"
  "inference/robot/stage5_fallback.py"
  "inference/robot/state_encoding.py"
)

LEGACY_FORBIDDEN=(
  "inference/client.py"
  "inference/protocol.py"
  "inference/camera_capture.py"
  "inference/stage5_adapter.py"
  "inference/logger.py"
  "inference/test_inference_comm.py"
  "inference/README.md"
  "inference/configs/workstation_pi05.yaml"
  "inference/robot/dry_run.py"
  "inference/robot/signals.py"
  "inference/workstation"
  "inference/tests"
  "stage_5/stage_1_to_5_e2e_playback.py"
  "stage_5/test_stage_1_to_5_e2e_playback.py"
  "stage_5/test_stage_5_safety.py"
  "stage_5/rollout_init_pose.json"
  "stage_5/stage_1_to_5_e2e_report.json"
  "stage_5/stage_5_dry_run_report.json"
  "stage_5/stage_1_to_5_e2e_verify.ipynb"
  "stage_5/stage_1_to_5_e2e_autolife.rrd"
  "stage_5/README.md"
  "stage_5/tests"
  "stage_5/artifacts"
  "stage_5/images"
  "stage_5/dataset_2_rrd"
)

errors=0
for rel in "${REQUIRED_FILES[@]}"; do
  if [[ ! -f "${ROOT}/${rel}" ]]; then
    echo "  [FAIL] Missing required onboard file: ${rel}" >&2
    errors=$((errors + 1))
  fi
done

for rel in "${LEGACY_FORBIDDEN[@]}"; do
  if [[ -e "${ROOT}/${rel}" || -L "${ROOT}/${rel}" ]]; then
    echo "  [FAIL] Forbidden or retired legacy path still present: ${rel}" >&2
    errors=$((errors + 1))
  fi
done

while IFS= read -r bad_path; do
  [[ -z "$bad_path" ]] && continue
  echo "  [FAIL] Forbidden onboard artifact detected: ${bad_path#${ROOT}/}" >&2
  errors=$((errors + 1))
done < <(
  find "${ROOT}/common" "${ROOT}/stage_5" "${ROOT}/inference" \
    -path "${ROOT}/inference/rollouts" -prune -o \
    \( \( -type d \( -name workstation -o -name tests \) \) -o -name "*e2e_playback*" \) \
    -print
)

if [[ "$errors" -gt 0 ]]; then
  echo "  [verify] Post-sync onboard manifest check FAILED (${errors} issue(s))." >&2
  exit 1
fi

echo "  [verify] Post-sync onboard manifest check: PASS (${#REQUIRED_FILES[@]} required files verified, 0 forbidden/legacy paths)."
'

echo
echo "[5/5] Verifying deployed onboard manifest ..."
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "  [dry-run] Skipping post-sync target manifest check."
else
  run_on_target "$MANIFEST_VERIFY_SCRIPT"
fi

echo
echo "=== Sync complete ($([[ "$DRY_RUN" -eq 1 ]] && echo "dry-run" || echo "applied")) ==="
