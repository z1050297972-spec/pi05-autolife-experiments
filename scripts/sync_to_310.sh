#!/usr/bin/env bash
# AutoLife 310 机载一键安全同步脚本（5 模块最小机载运行时）。
# 仅同步机载运行时必需的 5 部分（零 torch / 零 lerobot / 零 aiohttp / 零工作站服务端 / 零测试与产物）：
#   1. se3_math/      （排除 tests/、README.md）
#   2. rigid_body/    （仅 __init__.py、rigid_attachment.py、autolife_extrinsics.py）
#   3. relative_pose/ （排除 tests/、README.md）
#   4. robot_safety/  （排除 tests/、README.md）
#   5. inference/     （仅 __init__.py、configs/{__init__.py,loader.py,robot_autolife_umi_ego.yaml}、shared/、robot/）
# 同步后执行：
#   6. 显式白名单定点清理旧版机载目录与退役文件（清理 common/、stage_5/ 与旧 inference/robot 合并文件，
#      绝不对根目录做宽泛 --delete，完整保护机载 inference/rollouts/ 日志）
#   7. 部署后清单校验（核验 5 模块必需机载文件齐全且不存在 workstation/、tests/、common/、stage_5/ 或残留退役项）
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

Safely rsync the 5 onboard runtime modules (se3_math/, rigid_body/ 3-file core,
relative_pose/, robot_safety/, inference/ onboard subset) to AutoLife 310 while
strictly excluding workstation/, rollouts/, tests/, README.md, and workstation YAML
configs, then clean whitelisted retired legacy paths (preserving inference/rollouts/)
and verify the deployed onboard manifest.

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

is_forbidden_root() {
  case "$1" in
    ""|"/"|/bin|/boot|/dev|/etc|/home|/lib|/lib64|/opt|/proc|/root|/run|/sbin|/srv|/sys|/tmp|/usr|/usr/bin|/usr/sbin|/usr/lib|/usr/lib64|/usr/local|/usr/local/bin|/usr/share|/var)
      return 0
      ;;
    *)
      return 1
      ;;
  esac
}

normalize_lexical_path() {
  local p="$1"
  local is_abs=0
  [[ "$p" == /* ]] && is_abs=1
  local IFS='/'
  local -a parts=()
  local -a stack=()
  read -ra parts <<< "$p"
  local seg
  for seg in "${parts[@]}"; do
    if [[ -z "$seg" || "$seg" == "." ]]; then
      continue
    elif [[ "$seg" == ".." ]]; then
      if [[ "${#stack[@]}" -gt 0 && "${stack[-1]}" != ".." ]]; then
        unset "stack[$((${#stack[@]} - 1))]"
      elif [[ "$is_abs" -eq 0 ]]; then
        stack+=("..")
      fi
    else
      stack+=("$seg")
    fi
  done
  local joined=""
  if [[ "${#stack[@]}" -gt 0 ]]; then
    local IFS='/'
    joined="${stack[*]}"
  fi
  if [[ "$is_abs" -eq 1 ]]; then
    printf '/%s\n' "$joined"
  else
    printf '%s\n' "${joined:-.}"
  fi
}

if [[ "$USE_LOCAL_DEST" -eq 1 ]]; then
  TARGET_DIR="$LOCAL_DEST"
  while [[ "$TARGET_DIR" == */ ]]; do
    TARGET_DIR="${TARGET_DIR%/}"
  done
  if [[ -z "${TARGET_DIR//[[:space:]]/}" || "$TARGET_DIR" == "/" ]]; then
    echo "ERROR: Refusing unsafe --local-dest='${LOCAL_DEST}'" >&2
    exit 2
  fi
  RESOLVED_EXP="$(readlink -f -- "$EXP_ROOT")"
  LEXICAL_LOCAL="$(normalize_lexical_path "$TARGET_DIR")"
  if is_forbidden_root "$LEXICAL_LOCAL"; then
    echo "ERROR: Refusing unsafe --local-dest='${LOCAL_DEST}' (lexical='${LEXICAL_LOCAL}')" >&2
    exit 2
  fi
  RESOLVED_LOCAL="$(readlink -f -- "$TARGET_DIR" 2>/dev/null || readlink -m -- "$TARGET_DIR" 2>/dev/null || true)"
  if is_forbidden_root "$RESOLVED_LOCAL"; then
    echo "ERROR: Refusing unsafe resolved --local-dest='${LOCAL_DEST}' -> '${RESOLVED_LOCAL}'" >&2
    exit 2
  fi
  if [[ "$RESOLVED_LOCAL" == "$RESOLVED_EXP" ]]; then
    echo "ERROR: Refusing --local-dest equal to source workspace: ${RESOLVED_EXP}" >&2
    exit 2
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
  NORM_REMOTE_DIR="$(normalize_lexical_path "$TARGET_DIR")"
  if is_forbidden_root "$NORM_REMOTE_DIR"; then
    echo "ERROR: Refusing unsafe target dir='${ROBOT_DIR}' (normalized='${NORM_REMOTE_DIR}')" >&2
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

echo "=== AutoLife 310 Onboard Safe Sync (5 Modules) ==="
echo "Source : ${EXP_ROOT}"
echo "Target : ${TARGET_LABEL}"
echo "Mode   : $([[ "$DRY_RUN" -eq 1 ]] && echo "DRY-RUN (no target changes)" || echo "LIVE SYNC")"
echo

PREFLIGHT_GUARD_SCRIPT='
set -euo pipefail
ROOT="$1"
DRY="$2"
REAL_ROOT="$(readlink -f -- "$ROOT" 2>/dev/null || readlink -m -- "$ROOT" 2>/dev/null || true)"
case "$REAL_ROOT" in
  ""|"/"|/bin|/boot|/dev|/etc|/home|/lib|/lib64|/opt|/proc|/root|/run|/sbin|/srv|/sys|/tmp|/usr|/usr/bin|/usr/sbin|/usr/lib|/usr/lib64|/usr/local|/usr/local/bin|/usr/share|/var)
    echo "ERROR: Refusing unsafe resolved target root: ${ROOT} -> ${REAL_ROOT}" >&2
    exit 2
    ;;
esac

MANAGED_SUBDIRS=(
  "se3_math"
  "rigid_body"
  "relative_pose"
  "robot_safety"
  "inference"
  "inference/configs"
  "inference/shared"
  "inference/robot"
)
for sub in "${MANAGED_SUBDIRS[@]}"; do
  p="${ROOT}/${sub}"
  if [[ -L "$p" ]]; then
    echo "ERROR: Refusing symlinked managed deployment directory: ${sub}" >&2
    exit 2
  fi
  if [[ -e "$p" ]]; then
    if [[ ! -d "$p" ]]; then
      echo "ERROR: Expected directory at managed deployment path, found non-directory: ${sub}" >&2
      exit 2
    fi
    rp="$(readlink -f -- "$p")"
    if [[ "$rp" != "${REAL_ROOT}/${sub}" ]]; then
      echo "ERROR: Managed deployment directory escapes target root: ${sub} -> ${rp}" >&2
      exit 2
    fi
  fi
done

if [[ "$DRY" -eq 0 ]]; then
  mkdir -p "${ROOT}/se3_math" "${ROOT}/rigid_body" "${ROOT}/relative_pose" "${ROOT}/robot_safety" "${ROOT}/inference"
else
  echo "[dry-run] Preflight containment check passed; skipping mkdir -p ${ROOT}/{se3_math,rigid_body,relative_pose,robot_safety,inference}"
fi
'
run_on_target "$PREFLIGHT_GUARD_SCRIPT"

echo "[1/7] Syncing se3_math/ (excluding tests/, README.md) ..."
rsync "${RSYNC_ARGS[@]}" \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache/' \
  --exclude='tests/' \
  --exclude='README.md' \
  "${EXP_ROOT}/se3_math/" \
  "${DEST_PREFIX}/se3_math/"

echo
echo "[2/7] Syncing rigid_body/ (onboard 3-file core only: __init__.py, rigid_attachment.py, autolife_extrinsics.py) ..."
rsync "${RSYNC_ARGS[@]}" \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache/' \
  --include='/__init__.py' \
  --include='/rigid_attachment.py' \
  --include='/autolife_extrinsics.py' \
  --exclude='*' \
  "${EXP_ROOT}/rigid_body/" \
  "${DEST_PREFIX}/rigid_body/"

echo
echo "[3/7] Syncing relative_pose/ (excluding tests/, README.md) ..."
rsync "${RSYNC_ARGS[@]}" \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache/' \
  --exclude='tests/' \
  --exclude='README.md' \
  "${EXP_ROOT}/relative_pose/" \
  "${DEST_PREFIX}/relative_pose/"

echo
echo "[4/7] Syncing robot_safety/ (excluding tests/, README.md) ..."
rsync "${RSYNC_ARGS[@]}" \
  --exclude='__pycache__/' \
  --exclude='*.pyc' \
  --exclude='.pytest_cache/' \
  --exclude='tests/' \
  --exclude='README.md' \
  "${EXP_ROOT}/robot_safety/" \
  "${DEST_PREFIX}/robot_safety/"

echo
echo "[5/7] Syncing inference/ (onboard subset only: __init__.py, robot config, shared/, robot/) ..."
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
REAL_ROOT="$(readlink -f -- "$ROOT" 2>/dev/null || readlink -m -- "$ROOT" 2>/dev/null || true)"
case "$REAL_ROOT" in
  ""|"/"|/bin|/boot|/dev|/etc|/home|/lib|/lib64|/opt|/proc|/root|/run|/sbin|/srv|/sys|/tmp|/usr|/usr/bin|/usr/sbin|/usr/lib|/usr/lib64|/usr/local|/usr/local/bin|/usr/share|/var)
    echo "ERROR: Refusing unsafe resolved target root: ${ROOT} -> ${REAL_ROOT}" >&2
    exit 2
    ;;
esac

LEGACY_PATHS=(
  "common"
  "stage_5"
  "inference/client.py"
  "inference/protocol.py"
  "inference/camera_capture.py"
  "inference/stage5_adapter.py"
  "inference/logger.py"
  "inference/test_inference_comm.py"
  "inference/README.md"
  "inference/configs/workstation_pi05.yaml"
  "inference/robot/camera_capture.py"
  "inference/robot/gates.py"
  "inference/robot/logger.py"
  "inference/robot/rollout.py"
  "inference/robot/stage5_adapter.py"
  "inference/robot/stage5_fallback.py"
  "inference/robot/state_encoding.py"
  "inference/robot/dry_run.py"
  "inference/robot/signals.py"
  "inference/workstation"
  "inference/tests"
  "robot_safety/README.md"
  "robot_safety/tests"
  "se3_math/README.md"
  "se3_math/tests"
  "relative_pose/README.md"
  "relative_pose/tests"
)

found=0
for rel in "${LEGACY_PATHS[@]}"; do
  cur="$ROOT"
  parent_rel="${rel%/*}"
  if [[ "$parent_rel" != "$rel" ]]; then
    IFS="/" read -ra segs <<< "$parent_rel"
    for seg in "${segs[@]}"; do
      cur="${cur}/${seg}"
      if [[ -L "$cur" ]]; then
        echo "ERROR: Refusing legacy cleanup through symlinked ancestor: ${cur}" >&2
        exit 2
      fi
      if [[ -e "$cur" ]]; then
        rcur="$(readlink -f -- "$cur")"
        if [[ "$rcur" != "${REAL_ROOT}/"* ]]; then
          echo "ERROR: Ancestor escapes target root during cleanup: ${cur} -> ${rcur}" >&2
          exit 2
        fi
      fi
    done
  fi
  target="${ROOT}/${rel}"
  if [[ -L "$target" ]]; then
    found=$((found + 1))
    if [[ "$DRY" -eq 1 ]]; then
      echo "  [dry-run] Would unlink retired legacy symlink: ${rel}"
    else
      rm -f -- "$target"
      echo "  [cleanup] Unlinked retired legacy symlink: ${rel}"
    fi
  elif [[ -e "$target" ]]; then
    rtarget="$(readlink -f -- "$target")"
    if [[ "$rtarget" != "${REAL_ROOT}/"* ]]; then
      echo "ERROR: Refusing cleanup outside target root: ${rel} -> ${rtarget}" >&2
      exit 2
    fi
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
echo "[6/7] Cleaning whitelisted retired legacy files (preserving inference/rollouts/) ..."
run_on_target "$LEGACY_CLEANUP_SCRIPT"

MANIFEST_VERIFY_SCRIPT='
set -euo pipefail
ROOT="$1"
REAL_ROOT="$(readlink -f -- "$ROOT" 2>/dev/null || readlink -m -- "$ROOT" 2>/dev/null || true)"
case "$REAL_ROOT" in
  ""|"/"|/bin|/boot|/dev|/etc|/home|/lib|/lib64|/opt|/proc|/root|/run|/sbin|/srv|/sys|/tmp|/usr|/usr/bin|/usr/sbin|/usr/lib|/usr/lib64|/usr/local|/usr/local/bin|/usr/share|/var)
    echo "ERROR: Refusing unsafe resolved target root: ${ROOT} -> ${REAL_ROOT}" >&2
    exit 2
    ;;
esac

for sub in se3_math rigid_body relative_pose robot_safety inference inference/configs inference/shared inference/robot; do
  if [[ -L "${ROOT}/${sub}" ]] || [[ "$(readlink -f -- "${ROOT}/${sub}")" != "${REAL_ROOT}/${sub}" ]]; then
    echo "  [FAIL] Managed deployment directory escaped target root: ${sub}" >&2
    exit 1
  fi
done

REQUIRED_FILES=(
  "se3_math/__init__.py"
  "se3_math/axis_angle.py"
  "se3_math/euler_rpy.py"
  "se3_math/quaternion.py"
  "se3_math/rot6d.py"
  "se3_math/rotation_matrix.py"
  "se3_math/se3_transform.py"
  "se3_math/validators.py"
  "rigid_body/__init__.py"
  "rigid_body/rigid_attachment.py"
  "rigid_body/autolife_extrinsics.py"
  "relative_pose/__init__.py"
  "relative_pose/autolife_action_rollout.py"
  "relative_pose/camera_relative_state.py"
  "relative_pose/canonical_frame.py"
  "relative_pose/chunk_composition.py"
  "relative_pose/contract_20d.py"
  "relative_pose/gripper_norm.py"
  "relative_pose/inter_hand_state.py"
  "relative_pose/local_action_delta.py"
  "robot_safety/__init__.py"
  "robot_safety/action_adapters.py"
  "robot_safety/dry_run_cli.py"
  "robot_safety/estop_signals.py"
  "robot_safety/gripper_mapper.py"
  "robot_safety/kinematic_fuses.py"
  "robot_safety/mock_backend.py"
  "robot_safety/payload_validators.py"
  "robot_safety/ros2_backend.py"
  "robot_safety/ros2_bridge.py"
  "robot_safety/ros2_parsers.py"
  "robot_safety/safe_executor.py"
  "robot_safety/safety_guard.py"
  "robot_safety/safety_types.py"
  "robot_safety/workspace_clamp.py"
  "inference/__init__.py"
  "inference/configs/__init__.py"
  "inference/configs/loader.py"
  "inference/configs/robot_autolife_umi_ego.yaml"
  "inference/shared/__init__.py"
  "inference/shared/frame_header.py"
  "inference/shared/request_codec.py"
  "inference/shared/response_codec.py"
  "inference/shared/protocol.py"
  "inference/robot/__init__.py"
  "inference/robot/camera_image.py"
  "inference/robot/client.py"
  "inference/robot/client_config.py"
  "inference/robot/heartbeat.py"
  "inference/robot/http_transport.py"
  "inference/robot/mock_camera.py"
  "inference/robot/ood_gates.py"
  "inference/robot/pre_pose.py"
  "inference/robot/rollout_loop.py"
  "inference/robot/safety_adapter.py"
  "inference/robot/safety_fallback.py"
  "inference/robot/shm_camera.py"
  "inference/robot/state_encoder.py"
  "inference/robot/telemetry_logger.py"
)

LEGACY_FORBIDDEN=(
  "common"
  "stage_5"
  "inference/client.py"
  "inference/protocol.py"
  "inference/camera_capture.py"
  "inference/stage5_adapter.py"
  "inference/logger.py"
  "inference/test_inference_comm.py"
  "inference/README.md"
  "inference/configs/workstation_pi05.yaml"
  "inference/robot/camera_capture.py"
  "inference/robot/gates.py"
  "inference/robot/logger.py"
  "inference/robot/rollout.py"
  "inference/robot/stage5_adapter.py"
  "inference/robot/stage5_fallback.py"
  "inference/robot/state_encoding.py"
  "inference/robot/dry_run.py"
  "inference/robot/signals.py"
  "inference/workstation"
  "inference/tests"
  "robot_safety/README.md"
  "robot_safety/tests"
  "se3_math/README.md"
  "se3_math/tests"
  "relative_pose/README.md"
  "relative_pose/tests"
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
  find "${ROOT}/se3_math" "${ROOT}/rigid_body" "${ROOT}/relative_pose" "${ROOT}/robot_safety" "${ROOT}/inference" \
    -path "${ROOT}/inference/rollouts" -prune -o \
    \( \( -type d \( -name workstation -o -name tests \) \) -o -name "README.md" -o -name "*e2e_playback*" \) \
    -print
)

# Verify rigid_body/ contains strictly the 3 onboard runtime Python files (no URDF/IK/offline modules)
while IFS= read -r rb_file; do
  [[ -z "$rb_file" ]] && continue
  base="$(basename "$rb_file")"
  case "$base" in
    __init__.py|rigid_attachment.py|autolife_extrinsics.py) ;;
    *)
      echo "  [FAIL] Unexpected non-onboard file in rigid_body/: ${rb_file#${ROOT}/}" >&2
      errors=$((errors + 1))
      ;;
  esac
done < <(find "${ROOT}/rigid_body" -type f ! -path "*/__pycache__/*" -print)

if [[ "$errors" -gt 0 ]]; then
  echo "  [verify] Post-sync onboard manifest check FAILED (${errors} issue(s))." >&2
  exit 1
fi

echo "  [verify] Post-sync onboard manifest check: PASS (${#REQUIRED_FILES[@]} required files verified, 0 forbidden/legacy paths)."
'

echo
echo "[7/7] Verifying deployed onboard manifest ..."
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "  [dry-run] Skipping post-sync target manifest check."
else
  run_on_target "$MANIFEST_VERIFY_SCRIPT"
fi

echo
echo "=== Sync complete ($([[ "$DRY_RUN" -eq 1 ]] && echo "dry-run" || echo "applied")) ==="
