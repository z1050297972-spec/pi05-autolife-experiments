#!/usr/bin/env bash
# AutoLife 310 ↔ 工作站 π0.5 真机推理一键启动脚本
#
# 常用流程（两个终端）：
#   终端 1（工作站 GPU 服务）：bash scripts/launch_real_rollout.sh server
#   终端 2（310 真机 rollout）：
#     bash scripts/launch_real_rollout.sh dry      # Level 0: 2 块 RTC 干跑（不动真机）
#     bash scripts/launch_real_rollout.sh step     # Level 1: 单步人工确认
#     bash scripts/launch_real_rollout.sh run      # Level 2: 闭环安全执行（Ctrl-C 随时停）
#
# 固定 Token：优先读 PI05_INFER_TOKEN 环境变量，否则自动复用 ~/.config/pi05_rollout/token（仅首次生成一次）。

set -euo pipefail

EXP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_PYTHON="${LOCAL_PYTHON:-/home/shawn/miniconda3/envs/lerobot/bin/python}"
ROBOT_PYTHON="${ROBOT_PYTHON:-/home/ubuntu/miniconda3/envs/robot_env/bin/python}"

#推理端口、checkpoint、显卡选择
WORKSTATION_IP="${WORKSTATION_IP:-10.1.179.3}"
HOST="${PI05_HOST:-0.0.0.0}"
PORT="${PI05_PORT:-18080}"
DEVICE="${PI05_DEVICE:-cuda:1}"
CHECKPOINT="${PI05_CHECKPOINT:-${EXP_ROOT}/artifacts/train/bottle_transfer_1227_72_pi05/checkpoints/008000/pretrained_model}"
WORKSTATION_CONFIG="${PI05_SERVER_CONFIG:-${EXP_ROOT}/config/workstation_pi05.yaml}"

ROBOT_HOST="${ROBOT_HOST:-ubuntu@10.1.244.50}"
ROBOT_DIR="${ROBOT_DIR:-/home/ubuntu/code/pi05_rollout}"
ROBOT_CONFIG="${PI05_ROBOT_CONFIG:-config/robot_autolife_umi_ego.yaml}"

IMAGE_ENCODING="${PI05_IMAGE_ENCODING:-jpeg_q90}"
STEPS=""
K_EXEC=""
HZ=""
LOG_DIR=""
LOCAL_LOG_ROOT="${PI05_LOCAL_ROLLOUT_DIR:-${EXP_ROOT}/artifacts/rollouts}"
COLLECT=1
ROBOT_TABLE=""
TOKEN_FILE="${PI05_TOKEN_FILE:-${HOME}/.config/pi05_rollout/token}"
TOKEN_OVERRIDE="${PI05_INFER_TOKEN:-}"
ASSUME_YES=0
DO_SYNC=0
EXTRA_ARGS=()

usage() {
  cat <<EOF
Usage: $(basename "$0") <command> [options] [-- extra_args...]

Commands:
  server    在工作站启动 π0.5 GPU 推理服务（默认 ${HOST}:${PORT}, ${DEVICE}）
  dry       在 310 运行 Level 0 dry_run（默认 2 块，--no-rtc 时 1 块，不下发动作）
  step      在 310 运行 Level 1 step_confirm（默认 --steps 3 --hz 0.5，交互确认）
  run       在 310 运行 Level 2 closed_loop_safe（默认 --steps 40 --k-exec 8 --hz 10.0）
  health    检查工作站推理服务 /health 状态
  sync      执行 scripts/sync_to_310.sh 同步最新机载代码
  collect ID 重新取回指定会话并生成 MP4、坐标图和逐模块复盘，不启动推理或机器人

Options:
  --checkpoint PATH       覆盖权重目录（默认 ${CHECKPOINT}）
  --device DEV            覆盖工作站 GPU（默认 ${DEVICE}）
  --port PORT             覆盖推理端口（默认 ${PORT}）
  --host HOST             覆盖服务端绑定地址（默认 ${HOST}）
  --workstation-ip IP     覆盖 310 访问的工作站 IP（默认 ${WORKSTATION_IP}）
  --robot-host USER@HOST  覆盖机器人 SSH 地址（默认 ${ROBOT_HOST}）
  --steps N               覆盖 chunk 步数（dry:2 / dry --no-rtc:1 / step:3 / run:40）
  --k-exec N              覆盖每 chunk 执行步数（run 默认 8）
  --rtc / --no-rtc        标准配置默认开启 RTC，--no-rtc 可关闭
                          仅支持双臂和 --k-exec 2..50，step_confirm 必须保持逐步确认
  --hz FLOAT              覆盖控制频率 Hz（step:0.5 / run:10.0）
  --image-encoding ENC    raw_rgb224 或 jpeg_q90（默认 ${IMAGE_ENCODING}）
  --table-calibration PATH  310 上实测的机器人桌面标定文件（省略则使用机器人配置）
  --log-dir DIR           指定 310 侧日志目录（默认自动带时间戳落盘）
  --video-fps N           三路独立录像帧率，默认 10，0 关闭
  --no-save-frames        不存 310 单次推理快照，不影响独立录像
  --no-save-model-io      server 不存工作站预处理和策略输出
  --no-collect            跳过运行结束后的日志回传与 MP4 编码
  --token STR             显式指定 Bearer Token（默认复用 ${TOKEN_FILE}）
  --sync                  执行客户端前先同步代码到 310
  -y, --yes               跳过 run 模式的真机安全确认提示
  -h, --help              显示此帮助信息

Examples:
  # 指定桌面系训练产生的权重和 310 上已测量的桌面文件
  bash scripts/launch_real_rollout.sh server --checkpoint "\$TABLE_CHECKPOINT"
  bash scripts/launch_real_rollout.sh dry --table-calibration "\$ROBOT_TABLE"
  bash scripts/launch_real_rollout.sh step --table-calibration "\$ROBOT_TABLE"
  bash scripts/launch_real_rollout.sh run --table-calibration "\$ROBOT_TABLE"
  # 临时使用同步推理
  bash scripts/launch_real_rollout.sh dry --no-rtc --table-calibration "\$ROBOT_TABLE"
EOF
}

if [[ $# -lt 1 ]]; then
  usage >&2
  exit 2
fi

case "$1" in
  -h|--help)
    usage
    exit 0
    ;;
  server|dry|step|run|health|sync)
    CMD="$1"
    shift
    ;;
  collect)
    CMD=collect
    SESSION_ID="${2:-}"
    if [[ ! "$SESSION_ID" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$ ]]; then
      echo "ERROR: collect 需要启动时打印的会话 ID" >&2
      exit 2
    fi
    shift 2
    ;;
  *)
    echo "ERROR: Unknown command '$1'" >&2
    usage >&2
    exit 2
    ;;
esac

while [[ $# -gt 0 ]]; do
  case "$1" in
    --checkpoint) CHECKPOINT="$2"; shift 2 ;;
    --device) DEVICE="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --workstation-ip) WORKSTATION_IP="$2"; shift 2 ;;
    --robot-host) ROBOT_HOST="$2"; shift 2 ;;
    --steps) STEPS="$2"; shift 2 ;;
    --k-exec) K_EXEC="$2"; shift 2 ;;
    --rtc|--no-rtc) EXTRA_ARGS+=("$1"); shift ;;
    --hz) HZ="$2"; shift 2 ;;
    --image-encoding) IMAGE_ENCODING="$2"; shift 2 ;;
    --table-calibration) ROBOT_TABLE="$2"; shift 2 ;;
    --log-dir) LOG_DIR="$2"; shift 2 ;;
    --video-fps) EXTRA_ARGS+=("$1" "$2"); shift 2 ;;
    --save-frames|--no-save-frames|--save-model-io|--no-save-model-io) EXTRA_ARGS+=("$1"); shift ;;
    --no-collect) COLLECT=0; shift ;;
    --token) TOKEN_OVERRIDE="$2"; shift 2 ;;
    --sync) DO_SYNC=1; shift ;;
    -y|--yes) ASSUME_YES=1; shift ;;
    -h|--help) usage; exit 0 ;;
    --) shift; EXTRA_ARGS+=("$@"); break ;;
    *) echo "ERROR: Unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

RTC_OVERRIDE=""
for arg in "${EXTRA_ARGS[@]}"; do
  case "${arg}" in
    --rtc|--no-rtc) RTC_OVERRIDE="$arg" ;;
  esac
done
DRY_STEPS=2
if [[ "$RTC_OVERRIDE" == --no-rtc ]]; then
  DRY_STEPS=1
elif [[ "$RTC_OVERRIDE" == --rtc && "${CMD}" != server && "${CMD}" != dry && "${CMD}" != run ]]; then
  echo "ERROR: --rtc 仅支持 server、dry 和 run，step_confirm 必须逐步人工确认。" >&2
  exit 2
fi

resolve_token() {
  if [[ -n "${TOKEN_OVERRIDE}" ]]; then
    printf '%s' "${TOKEN_OVERRIDE}"
    return 0
  fi
  mkdir -p "$(dirname "${TOKEN_FILE}")"
  if [[ ! -s "${TOKEN_FILE}" ]]; then
    "${LOCAL_PYTHON}" -c 'import secrets; print(secrets.token_urlsafe(24))' > "${TOKEN_FILE}"
    chmod 600 "${TOKEN_FILE}"
  fi
  tr -d '\r\n' < "${TOKEN_FILE}"
}

check_server_health() {
  local token="$1"
  local resp
  if ! resp="$(curl -sf --max-time 3 -H "Authorization: Bearer ${token}" "http://127.0.0.1:${PORT}/health")"; then
    echo "ERROR: 工作站推理服务未就绪或 Token 不匹配 (http://127.0.0.1:${PORT}/health)" >&2
    echo "请先在另一终端启动: bash scripts/launch_real_rollout.sh server --port ${PORT}" >&2
    return 1
  fi
  "${LOCAL_PYTHON}" -c '
import json, sys
d = json.loads(sys.argv[1])
print(
    "[SERVER OK]",
    "status=" + str(d.get("status")),
    "ready=" + str(d.get("ready")),
    "rtc_enabled=" + str(d.get("rtc_enabled")),
    "device=" + str(d.get("device")),
    "state_format=" + str(d.get("expected_state_format")),
    "ckpt=" + str(d.get("checkpoint")),
)
' "${resp}"
}

sync_token_to_robot() {
  local token="$1"
  printf '%s' "${token}" | ssh -o BatchMode=yes "${ROBOT_HOST}" \
    "umask 077 && mkdir -p '${ROBOT_DIR}' && cat > '${ROBOT_DIR}/.session_token'"
}

collect_rollout() {
  local session_id="$1" remote_dir="${LOG_DIR:-inference/rollouts/$1}" local_dir="${LOCAL_LOG_ROOT}/$1"
  local transport='ssh -o BatchMode=yes -o ConnectTimeout=10'
  [[ "$remote_dir" == /* ]] || remote_dir="${ROBOT_DIR}/${remote_dir}"
  if [[ -n "$LOG_DIR" ]] && rsync -s --list-only -e "$transport" -- "${ROBOT_HOST}:${remote_dir}/${session_id}/session.jsonl" >/dev/null 2>&1; then
    remote_dir="${remote_dir}/${session_id}"
  fi
  umask 077
  PYTHONPATH="${EXP_ROOT}/policy:${EXP_ROOT}/core:${EXP_ROOT}/embodiment:${EXP_ROOT}/robot_ops:${EXP_ROOT}" \
    "${LOCAL_PYTHON}" -m verification.rollout_debug "$local_dir" --session-id "$session_id" \
    --remote "${ROBOT_HOST}:${remote_dir}"
}

run_robot_client() {
  local mode="$1"
  local token="$2"
  local default_steps="$3"
  local steps_val="${STEPS:-${default_steps}}"
  local session_id rc=0
  printf -v session_id '%(%Y%m%d_%H%M%S)T_%s_%04x%04x' -1 "$mode" "$RANDOM" "$RANDOM"

  if [[ "${DO_SYNC}" -eq 1 ]]; then
    bash "${EXP_ROOT}/scripts/sync_to_310.sh" --host "${ROBOT_HOST}" --dir "${ROBOT_DIR}"
  fi

  check_server_health "${token}"
  sync_token_to_robot "${token}"

  local -a client_args=(
    --config "${ROBOT_CONFIG}"
    --session-id "$session_id"
    --log-dir "${LOG_DIR:-inference/rollouts/$session_id}"
    --server-url "http://${WORKSTATION_IP}:${PORT}"
    --image-encoding "${IMAGE_ENCODING}"
    --real-robot
    --mode "${mode}"
    --steps "${steps_val}"
  )

  if [[ "${mode}" == "step_confirm" ]]; then
    client_args+=(
      --hz "${HZ:-0.5}"
      --heartbeat-interval-s 0.0
      --anchor-max-age-s 60
    )
  elif [[ "${mode}" == "closed_loop_safe" ]]; then
    client_args+=(
      --k-exec "${K_EXEC:-8}"
      --hz "${HZ:-10.0}"
    )
  else
    [[ -n "${K_EXEC}" ]] && client_args+=(--k-exec "${K_EXEC}")
    [[ -n "${HZ}" ]] && client_args+=(--hz "${HZ}")
  fi

  if [[ -n "${ROBOT_TABLE}" ]]; then
    client_args+=(--table-calibration "${ROBOT_TABLE}")
  fi
  if [[ ${#EXTRA_ARGS[@]} -gt 0 ]]; then
    client_args+=("${EXTRA_ARGS[@]}")
  fi

  local remote_inner
  remote_inner='set -euo pipefail; set +u; for f in /opt/ros/*/setup.bash /home/ubuntu/ros2_ws/install/setup.bash; do [ -f "$f" ] && source "$f"; done; set -u; export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp ROS_DOMAIN_ID=0 ROBOT_ID=310; export CYCLONEDDS_URI="<CycloneDDS><Domain><General><NetworkInterfaceAddress>127.0.0.1</NetworkInterfaceAddress></General></Domain></CycloneDDS>"; cd "$1"; shift; export PI05_INFER_TOKEN="$(tr -d "\r\n" < .session_token)"; exec "$@"'
  local -a remote_argv=(bash -lc "${remote_inner}" _ "${ROBOT_DIR}" "${ROBOT_PYTHON}" inference/robot/client.py "${client_args[@]}")
  local remote_cmdline
  printf -v remote_cmdline '%q ' "${remote_argv[@]}"

  echo "[310 LAUNCH] host=${ROBOT_HOST} mode=${mode} server=http://${WORKSTATION_IP}:${PORT} steps=${steps_val} session=$session_id"
  local -a ssh_opts=(-o BatchMode=yes)
  if [[ -t 0 && -t 1 ]]; then
    ssh_opts=(-t "${ssh_opts[@]}")
  fi

  ssh "${ssh_opts[@]}" "${ROBOT_HOST}" "${remote_cmdline}" || rc=$?
  if [[ "$COLLECT" == 1 ]]; then
    if ! command -v rsync >/dev/null || ! collect_rollout "$session_id"; then
      echo "[LOG] 日志回传或生成失败，请保留 310 原件。可单独执行 collect $session_id" >&2
    fi
  fi
  return "$rc"
}

case "${CMD}" in
  collect)
    collect_rollout "$SESSION_ID"
    ;;
  sync)
    exec bash "${EXP_ROOT}/scripts/sync_to_310.sh" --host "${ROBOT_HOST}" --dir "${ROBOT_DIR}" "${EXTRA_ARGS[@]}"
    ;;
  health)
    TOKEN="$(resolve_token)"
    check_server_health "${TOKEN}"
    ;;
  server)
    if [[ ! -d "${CHECKPOINT}" ]]; then
      echo "ERROR: Checkpoint directory not found: ${CHECKPOINT}" >&2
      echo "请用 --checkpoint 指定已有的 pretrained_model 目录，或设置 PI05_CHECKPOINT。" >&2
      exit 1
    fi
    TOKEN="$(resolve_token)"
    echo "[SERVER START] host=${HOST} port=${PORT} device=${DEVICE} checkpoint=${CHECKPOINT}"
    exec env -u PYTHONPATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 \
      PI05_INFER_TOKEN="${TOKEN}" \
      "${LOCAL_PYTHON}" \
      "${EXP_ROOT}/policy/inference/workstation/server.py" \
      --config "${WORKSTATION_CONFIG}" \
      --model-log-dir "${LOCAL_LOG_ROOT}" \
      --host "${HOST}" \
      --port "${PORT}" \
      --device "${DEVICE}" \
      --checkpoint "${CHECKPOINT}" \
      "${EXTRA_ARGS[@]}"
    ;;
  dry)
    TOKEN="$(resolve_token)"
    run_robot_client "dry_run" "${TOKEN}" "${DRY_STEPS}"
    ;;
  step)
    TOKEN="$(resolve_token)"
    run_robot_client "step_confirm" "${TOKEN}" "3"
    ;;
  run)
    if [[ "${ASSUME_YES}" -ne 1 ]]; then
      echo "⚠️  即将以 closed_loop_safe 驱动 AutoLife 310 真机（steps=${STEPS:-40}, k_exec=${K_EXEC:-8}, hz=${HZ:-10.0}）。"
      echo "请确认：1) 机器人已复位且底盘与桌面间距安全；2) 周围清空且有人看守急停。"
      read -r -p "确认启动真机闭环推理？[y/N] " ans
      if [[ ! "${ans}" =~ ^[Yy]$ ]]; then
        echo "已取消。"
        exit 0
      fi
    fi
    TOKEN="$(resolve_token)"
    run_robot_client "closed_loop_safe" "${TOKEN}" "40"
    ;;
esac
