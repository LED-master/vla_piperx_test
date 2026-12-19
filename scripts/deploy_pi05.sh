#!/usr/bin/env bash
# 一键启动集成 GUI（笔记本端）：必要时建立 SSH 隧道，然后打开 arm_gui.py。
# π0.5 默认不启动；进入 GUI 后确认现场安全，再勾选“π0.5 策略控制”。
# 取消勾选或退出 GUI 都不会失能、复位或自动回零。
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
if [ -f "${ROOT}/config/server.env" ]; then
  # 本机私有配置（含服务器地址，已加入 .gitignore）
  # shellcheck disable=SC1091
  source "${ROOT}/config/server.env"
fi
IP="${PIPER_SERVER_IP:-}"
SSH_USER="${PIPER_SERVER_USER:-root}"
SSH_KEY="${PIPER_SERVER_KEY:-}"
PORT="${PIPER_SERVER_PORT:-22}"
LOCAL_PORT=8080
REMOTE_PORT=8080

cd "$ROOT"

if pgrep -f "[d]eploy_pi05_client.py" >/dev/null; then
  echo "[错误] 旧的 deploy_pi05_client.py 仍在运行，请先在该终端 Ctrl+C 关闭。"
  exit 1
fi
if pgrep -f "[a]rm_gui.py" >/dev/null; then
  echo "[错误] arm_gui.py 已在运行，请先关闭旧 GUI，避免两路相机被重复占用。"
  exit 1
fi

if ! ss -ltn 2>/dev/null | grep -qE "[:.]${LOCAL_PORT}[[:space:]]"; then
  if [ -z "${IP}" ]; then
    echo "[错误] 尚未配置策略服务器。请先设置："
    echo "  export PIPER_SERVER_IP=<服务器IP>"
    echo "  export PIPER_SERVER_PORT=<SSH端口>"
    exit 1
  fi
  echo ">>> 打开 SSH 策略隧道 ${IP}:${PORT}（输入服务器密码后会自动转入后台）..."
  SSH_OPTS=()
  if [ -n "${SSH_KEY}" ]; then
    SSH_OPTS=(-i "${SSH_KEY}")
  fi
  ssh "${SSH_OPTS[@]}" -f -N -L "${LOCAL_PORT}:127.0.0.1:${REMOTE_PORT}" \
    "${SSH_USER}@${IP}" -p "${PORT}"
  sleep 1
fi
if ! ss -ltn 2>/dev/null | grep -qE "[:.]${LOCAL_PORT}[[:space:]]"; then
  echo "[错误] SSH 隧道没有建立成功，请检查服务器地址、端口和密码。"
  exit 1
fi

echo ">>> 策略隧道 OK：127.0.0.1:${LOCAL_PORT}"
echo ">>> GUI 中点击“π0.5 策略控制”后才会开始发动作"
exec /home/alaric/venv/bin/python src/arm_gui.py \
  --policy-host 127.0.0.1 --policy-port "${LOCAL_PORT}" "$@"
