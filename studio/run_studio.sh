#!/usr/bin/env bash
set -euo pipefail

STUDIO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$STUDIO_DIR/.." && pwd)"
PY_BIN="${PI05_PYTHON_BIN:-/home/shawn/miniconda3/envs/lerobot/bin/python}"
PORT="${PI05_STUDIO_PORT:-8765}"

check_tauri_sys_deps() {
  local missing=()
  for lib in webkit2gtk-4.1 gtk+-3.0 libsoup-3.0 javascriptcoregtk-4.1 librsvg-2.0; do
    if ! pkg-config --exists "$lib" 2>/dev/null; then
      missing+=("$lib")
    fi
  done
  if [[ ${#missing[@]} -gt 0 ]]; then
    echo "缺少 Tauri Linux 系统依赖: ${missing[*]}" >&2
    echo "请先执行以下命令安装系统库后再构建 Tauri 桌面端：" >&2
    echo "  sudo apt update && sudo apt install -y libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev libssl-dev" >&2
    exit 1
  fi
}

case "${1:-web}" in
  web)
    if [[ ! -f "$STUDIO_DIR/frontend/dist/index.html" ]]; then
      echo "Building frontend..."
      (cd "$STUDIO_DIR/frontend" && npm run build)
    fi
    echo "Starting π0.5 AutoLife Studio on http://127.0.0.1:${PORT}"
    cd "$REPO_ROOT"
    unset PYTHONPATH
    exec env PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
      "$PY_BIN" -m studio.backend.server --host 127.0.0.1 --port "$PORT"
    ;;
  --tauri-dev)
    check_tauri_sys_deps
    cd "$STUDIO_DIR/src-tauri"
    exec cargo run
    ;;
  --tauri-build)
    check_tauri_sys_deps
    (cd "$STUDIO_DIR/frontend" && npm run build)
    cd "$STUDIO_DIR/src-tauri"
    exec cargo build --release
    ;;
  *)
    echo "Usage: bash studio/run_studio.sh [web|--tauri-dev|--tauri-build]" >&2
    exit 2
    ;;
esac
