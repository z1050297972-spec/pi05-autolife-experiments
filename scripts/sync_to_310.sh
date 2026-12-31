#!/usr/bin/env bash
# 机载同步、退役清理和部署校验共用显式清单，保留 inference/rollouts/。
set -euo pipefail

EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEFAULT_ROBOT_HOST="ubuntu@10.1.244.50"
ROBOT_HOST="${ROBOT_HOST:-$DEFAULT_ROBOT_HOST}"
ROBOT_DIR="${ROBOT_DIR:-/home/ubuntu/code/pi05_rollout}"
LOCAL_DEST=""
USE_LOCAL_DEST=0
DRY_RUN=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Sync the onboard runtime and YAML allowlist, remove retired paths, and
verify the deployment. Preserve inference/rollouts/ and exclude workstation files.
Only ${DEFAULT_ROBOT_HOST} receives the project table calibration.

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
    --dir|--local-dest)
      if [[ $# -lt 2 ]] || [[ -z "${2//[\/[:space:]]/}" ]]; then
        echo "ERROR: $1 requires a non-empty, non-root directory path (got '${2:-}')" >&2
        exit 2
      fi
      if [[ "$1" == --local-dest ]]; then
        USE_LOCAL_DEST=1
        LOCAL_DEST="$2"
      else
        ROBOT_DIR="$2"
      fi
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

TARGET_DIR="$ROBOT_DIR"
if [[ "$USE_LOCAL_DEST" -eq 1 ]]; then
  TARGET_DIR="$LOCAL_DEST"
fi
while [[ "$TARGET_DIR" == */ ]]; do
  TARGET_DIR="${TARGET_DIR%/}"
done
if [[ -z "${TARGET_DIR//[[:space:]]/}" || "$TARGET_DIR" == *[[:cntrl:]]* ]] || is_forbidden_root "$(realpath -ms -- "$TARGET_DIR")"; then
  echo "ERROR: Refusing unsafe target dir='$TARGET_DIR'" >&2
  exit 2
fi

RSYNC_ARGS=(-av --itemize-changes --from0 --files-from=-)
if [[ "$USE_LOCAL_DEST" -eq 1 ]]; then
  DEST_PREFIX="$TARGET_DIR"
  [[ "$DEST_PREFIX" == /* ]] || DEST_PREFIX="$PWD/$DEST_PREFIX"
  if [[ "$(readlink -m -- "$DEST_PREFIX")" == "$(readlink -f -- "$EXP_ROOT")" ]]; then
    echo "ERROR: Refusing --local-dest equal to the source workspace: $DEST_PREFIX" >&2
    exit 2
  fi
else
  if [[ -z "${ROBOT_HOST//[[:space:]]/}" || "$ROBOT_HOST" == "/" ]]; then
    echo "ERROR: Refusing unsafe target host='$ROBOT_HOST'" >&2
    exit 2
  fi
  DEST_PREFIX="${ROBOT_HOST}:${TARGET_DIR}"
  RSYNC_ARGS+=(-z -s)
fi
if [[ "$DRY_RUN" -eq 1 ]]; then
  RSYNC_ARGS+=(--dry-run)
fi

REQUIRED_FILES=(
  "config/virtual_camera.yaml"
  "config/gripper_mapping.yaml"
  "config/robot_posture.yaml"
  "config/robot_autolife_umi_ego.yaml"
  "se3_math/__init__.py"
  "se3_math/axis_angle.py"
  "se3_math/euler_rpy.py"
  "se3_math/optical_frames.py"
  "se3_math/piecewise_linear.py"
  "se3_math/quaternion.py"
  "se3_math/rot6d.py"
  "se3_math/rotation_matrix.py"
  "se3_math/se3_transform.py"
  "se3_math/validators.py"
  "rigid_body/__init__.py"
  "rigid_body/attachment.py"
  "rigid_body/serial_chain.py"
  "relative_pose/__init__.py"
  "relative_pose/chunk_composition.py"
  "relative_pose/frame_projection.py"
  "relative_pose/geodesic_subdivider.py"
  "relative_pose/pose_delta.py"
  "relative_pose/trajectory_rollout.py"
  "embodiment_specs/__init__.py"
  "embodiment_specs/types.py"
  "embodiment_specs/pika.py"
  "embodiment_specs/autolife.py"
  "policy_contract/__init__.py"
  "policy_contract/schema_20d.py"
  "policy_contract/codec_20d.py"
  "virtual_camera/__init__.py"
  "virtual_camera/config_loader.py"
  "virtual_camera/legacy_io.py"
  "virtual_camera/optical_frames.py"
  "virtual_camera/rig.py"
  "gripper_mapping/__init__.py"
  "gripper_mapping/config_loader.py"
  "gripper_mapping/mapper.py"
  "device_connect/__init__.py"
  "device_connect/autolife_ros2_protocol.py"
  "device_connect/onboard_gripper_agent.py"
  "device_connect/umi_stream.py"
  "robot_safety/__init__.py"
  "robot_safety/action_adapters.py"
  "robot_safety/dry_run_cli.py"
  "robot_safety/estop_signals.py"
  "robot_safety/kinematic_fuses.py"
  "robot_safety/mock_backend.py"
  "robot_safety/payload_validators.py"
  "robot_safety/ros2_backend.py"
  "robot_safety/ros2_bridge.py"
  "robot_safety/ros2_parsers.py"
  "robot_safety/safe_executor.py"
  "robot_safety/safety_guard.py"
  "robot_safety/safety_types.py"
  "robot_safety/substeps.py"
  "robot_safety/workspace_clamp.py"
  "robot_posture/__init__.py"
  "robot_posture/ar_overlay.py"
  "robot_posture/config_loader.py"
  "robot_posture/e_star_subdivider.py"
  "robot_posture/live_probe_cli.py"
  "robot_posture/ros2_prepare_cli.py"
  "robot_posture/umi_teleop/__init__.py"
  "robot_posture/umi_teleop/session.py"
  "robot_posture/umi_teleop/agent.py"
  "inference/__init__.py"
  "inference/configs/__init__.py"
  "inference/configs/loader.py"
  "inference/shared/__init__.py"
  "inference/shared/frame_header.py"
  "inference/shared/log_writer.py"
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
  "inference/robot/rollout_loop.py"
  "inference/robot/safety_adapter.py"
  "inference/robot/safety_fallback.py"
  "inference/robot/shm_camera.py"
  "inference/robot/state_encoder.py"
  "inference/robot/telemetry_logger.py"
  "inference/robot/video_recorder.py"
)
if [[ "$ROBOT_HOST" == "$DEFAULT_ROBOT_HOST" ]]; then
  REQUIRED_FILES+=("table_calib/autolife_table.json")
fi

LEGACY_PATHS=(
  "common"
  "stage_5"
  "embodiment_prep"
  "robot_kinematics"
  "spatial_calibration"
  "rigid_body/rigid_attachment.py"
  "rigid_body/autolife_extrinsics.py"
  "relative_pose/autolife_action_rollout.py"
  "relative_pose/camera_relative_state.py"
  "relative_pose/canonical_frame.py"
  "relative_pose/contract_20d.py"
  "relative_pose/gripper_norm.py"
  "relative_pose/initial_anchored_state.py"
  "relative_pose/inter_hand_state.py"
  "relative_pose/local_action_delta.py"
  "robot_safety/gripper_mapper.py"
  "robot_safety/interactive_cli.py"
  "robot_safety/README.md"
  "robot_safety/tests"
  "robot_posture/posture_solver.py"
  "robot_posture/urdf_posture.py"
  "robot_posture/rerun_preview.py"
  "robot_posture/rollout_init_pose.py"
  "virtual_camera/interactive_cli.py"
  "gripper_mapping/onboard_gripper_agent.py"
  "gripper_mapping/interactive_cli.py"
  "gripper_mapping/live_tester.py"
  "device_connect/autolife_ssh.py"
  "device_connect/autolife_snapshot.py"
  "device_connect/gripper_live_tester.py"
  "device_connect/interactive_cli.py"
  "device_connect/pika_link.py"
  "device_connect/pika_ros2_capture.py"
  "se3_math/README.md"
  "se3_math/tests"
  "relative_pose/README.md"
  "relative_pose/tests"
  "embodiment_specs/README.md"
  "embodiment_specs/tests"
  "policy_contract/README.md"
  "policy_contract/tests"
  "config/workstation_pi05.yaml"
  "inference/interactive_cli.py"
  "inference/client.py"
  "inference/protocol.py"
  "inference/camera_capture.py"
  "inference/stage5_adapter.py"
  "inference/logger.py"
  "inference/test_inference_comm.py"
  "inference/README.md"
  "inference/configs/workstation_pi05.yaml"
  "inference/configs/robot_autolife_umi_ego.yaml"
  "inference/robot/camera_capture.py"
  "inference/robot/gates.py"
  "inference/robot/logger.py"
  "inference/robot/pre_pose.py"
  "inference/robot/rollout.py"
  "inference/robot/stage5_adapter.py"
  "inference/robot/stage5_fallback.py"
  "inference/robot/state_encoding.py"
  "inference/robot/dry_run.py"
  "inference/robot/signals.py"
  "inference/workstation"
  "inference/tests"
)

resolve_source_path() {
  local rel="$1"
  local top="${rel%%/*}"
  case "$top" in
    config|table_calib)
      printf '%s/%s' "$EXP_ROOT" "$rel"
      ;;
    se3_math|rigid_body|relative_pose)
      printf '%s/core/%s' "$EXP_ROOT" "$rel"
      ;;
    embodiment_specs|virtual_camera|gripper_mapping|device_connect)
      printf '%s/embodiment/%s' "$EXP_ROOT" "$rel"
      ;;
    policy_contract|inference)
      printf '%s/policy/%s' "$EXP_ROOT" "$rel"
      ;;
    robot_safety|robot_posture)
      printf '%s/robot_ops/%s' "$EXP_ROOT" "$rel"
      ;;
    *)
      echo "ERROR: Unmapped onboard source prefix in REQUIRED_FILES: $rel" >&2
      return 1
      ;;
  esac
}

for cat_dir in config core embodiment policy robot_ops; do
  if [[ ! -d "$EXP_ROOT/$cat_dir" || -L "$EXP_ROOT/$cat_dir" ]]; then
    echo "ERROR: Missing or symlinked workstation category directory: $cat_dir" >&2
    exit 1
  fi
done

# 从同一份传输清单派生所有父目录，工作站源父目录与目标嵌套子目录均必须在写入前排除软链。
declare -A MANAGED_DIRS=()
declare -A SOURCE_PARENTS_CHECKED=()
for entry in "${REQUIRED_FILES[@]}"; do
  src_file="$(resolve_source_path "$entry")"
  if [[ ! -f "$src_file" || -L "$src_file" ]]; then
    echo "ERROR: Missing or symlinked onboard source: $entry ($src_file)" >&2
    exit 1
  fi
  src_parent="${src_file%/*}"
  while [[ "$src_parent" != "$EXP_ROOT" && "$src_parent" == "$EXP_ROOT/"* ]]; do
    if [[ -z "${SOURCE_PARENTS_CHECKED["$src_parent"]:-}" ]]; then
      if [[ ! -d "$src_parent" || -L "$src_parent" ]]; then
        echo "ERROR: Missing or symlinked onboard source parent directory: ${src_parent#"$EXP_ROOT/"}" >&2
        exit 1
      fi
      SOURCE_PARENTS_CHECKED["$src_parent"]=1
    fi
    src_parent="${src_parent%/*}"
  done
  rel="$entry"
  while [[ "$rel" == */* ]]; do
    rel="${rel%/*}"
    MANAGED_DIRS["$rel"]=1
  done
done

check_target() {
  local sub path path_slash="$ROOT/"
  # readlink -m 会折叠「普通文件/..」，只用于比较，实际读写必须保留原路径。
  if [[ -e "$ROOT" && ! -d "$ROOT" ]] || [[ "$path_slash" == */../* && ! -d "${path_slash%/../*}/.." ]]; then
    echo "ERROR: Invalid deployment directory: $ROOT" >&2
    exit 2
  fi
  REAL_ROOT="$(readlink -m -- "$ROOT" || true)"
  if is_forbidden_root "$REAL_ROOT"; then
    echo "ERROR: Refusing unsafe resolved target root: $ROOT -> $REAL_ROOT" >&2
    exit 2
  fi
  for sub in "${!MANAGED_DIRS[@]}"; do
    path="$ROOT/$sub"
    if [[ -L "$path" ]] || [[ -e "$path" && ( ! -d "$path" || "$(readlink -f -- "$path")" != "$REAL_ROOT/$sub" ) ]]; then
      echo "ERROR: Refusing unsafe managed deployment directory: $sub" >&2
      exit 2
    fi
  done
}

clean_retired_paths() {
  local rel target found=0
  for rel in "${LEGACY_PATHS[@]}"; do
    target="$ROOT/$rel"
    if [[ ! -e "$target" && ! -L "$target" ]]; then
      continue
    fi
    # 仅解除退役项自身的软链，不跟随父目录软链，也不对部署根执行 --delete。
    local parent="${target%/*}"
    if [[ "$(readlink -f -- "$parent")" != "$REAL_ROOT${parent#"$ROOT"}" ]]; then
      echo "ERROR: Refusing cleanup outside target root: $rel" >&2
      exit 2
    fi
    found=$((found + 1))
    if [[ "$DRY" -eq 1 ]]; then
      echo "  [dry-run] Would remove retired legacy path: $rel"
    elif [[ -L "$target" ]]; then
      rm -f -- "$target"
    else
      rm -rf -- "$target"
    fi
  done
  echo "  [cleanup] $found retired paths found (inference/rollouts/ untouched)."
}

verify_manifest() {
  local rel sub bad_path allowed
  local -a roots=()
  for rel in "${REQUIRED_FILES[@]}"; do
    if [[ ! -f "$ROOT/$rel" || -L "$ROOT/$rel" ]]; then
      echo "  [FAIL] Missing or symlinked onboard file: $rel" >&2
      exit 1
    fi
  done
  for rel in "${LEGACY_PATHS[@]}"; do
    if [[ -e "$ROOT/$rel" || -L "$ROOT/$rel" ]]; then
      echo "  [FAIL] Retired path still present: $rel" >&2
      exit 1
    fi
  done
  for sub in "${!MANAGED_DIRS[@]}"; do
    if [[ "$sub" != */* ]]; then
      roots+=("$ROOT/$sub")
    fi
  done
  bad_path="$(find "${roots[@]}" -path "$ROOT/inference/rollouts" -prune -o \
    \( \( -type d \( -name workstation -o -name tests -o -name artifacts \) \) -o \
    -name README.md -o -name '*e2e_playback*' -o -name rerun_preview.py -o \
    -name rollout_init_pose.py -o -name workstation_pi05.yaml \) -print -quit)"
  if [[ -n "$bad_path" ]]; then
    echo "  [FAIL] Forbidden onboard artifact detected: $bad_path" >&2
    exit 1
  fi
  while IFS= read -r -d '' bad_path; do
    for allowed in "${REQUIRED_FILES[@]}"; do
      if [[ "$bad_path" == "$ROOT/$allowed" ]]; then
        continue 2
      fi
    done
    echo "  [FAIL] Unexpected non-onboard file: $bad_path" >&2
    exit 1
  done < <(find "$ROOT/rigid_body" "$ROOT/relative_pose" -type f ! -path '*/__pycache__/*' -print0)
  echo "  [verify] Post-sync onboard manifest check: PASS (${#REQUIRED_FILES[@]} required files verified, 0 forbidden/legacy paths)."
}

target_phase() {
  local ROOT="$1" DRY="$2" phase="$3" REAL_ROOT
  check_target
  if [[ "$phase" == preflight ]]; then
    if [[ "$DRY" -eq 0 ]]; then
      mkdir -p -- "$ROOT"
    fi
  else
    clean_retired_paths
    if [[ "$DRY" -eq 0 ]]; then
      check_target
      verify_manifest
    fi
  fi
}

run_on_target() {
  if [[ "$USE_LOCAL_DEST" -eq 1 ]]; then
    target_phase "$DEST_PREFIX" "$DRY_RUN" "$1"
  else
    # 只把本脚本定义的清单和函数发送到目标端，路径作为独立参数传递。
    local remote_dir_q
    printf -v remote_dir_q '%q' "$TARGET_DIR"
    {
      echo 'set -euo pipefail'
      declare -p REQUIRED_FILES LEGACY_PATHS MANAGED_DIRS
      declare -f is_forbidden_root check_target clean_retired_paths verify_manifest target_phase
      echo 'target_phase "$@"'
    } | ssh "$ROBOT_HOST" "bash -s -- $remote_dir_q $DRY_RUN $1"
  fi
}

TMP_SRC=""
cleanup_tmp_src() {
  local rc=$?
  if [[ -n "$TMP_SRC" && -d "$TMP_SRC" ]]; then
    rm -rf -- "$TMP_SRC"
  fi
  return "$rc"
}
trap cleanup_tmp_src EXIT

echo "=== AutoLife 310 Onboard Safe Sync ($([[ "$DRY_RUN" -eq 1 ]] && echo DRY-RUN || echo LIVE)) ==="
echo "Source : $EXP_ROOT"
echo "Target : $DEST_PREFIX"
run_on_target preflight
TMP_SRC="$(mktemp -d)"
for sub in "${!MANAGED_DIRS[@]}"; do
  mkdir -p -- "$TMP_SRC/$sub"
done
for entry in "${REQUIRED_FILES[@]}"; do
  cp -p -- "$(resolve_source_path "$entry")" "$TMP_SRC/$entry"
done
printf '%s\0' "${REQUIRED_FILES[@]}" | rsync "${RSYNC_ARGS[@]}" -- "$TMP_SRC/" "$DEST_PREFIX/"
run_on_target finish
echo "=== Sync complete ($([[ "$DRY_RUN" -eq 1 ]] && echo dry-run || echo applied)) ==="
