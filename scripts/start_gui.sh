#!/usr/bin/env bash
# Piper X 监控 GUI 启动器：自动激活 CAN（需要时弹密码框），再打开界面
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$ROOT" || exit 1

if ! ip link show can0 2>/dev/null | grep -q 'state UP'; then
    echo "检测到 can0 未激活，尝试激活（会弹出密码框）..."
    if command -v pkexec >/dev/null 2>&1; then
        pkexec ip link set can0 up type can bitrate 1000000 || echo "[警告] CAN 激活失败"
    else
        echo "[警告] 未找到 pkexec，请手动运行：sudo ip link set can0 up type can bitrate 1000000"
    fi
fi

exec /home/alaric/venv/bin/python src/arm_gui.py
