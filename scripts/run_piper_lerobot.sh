#!/usr/bin/env bash
# =====================================================================
# Piper X (从臂) <- SO-101 leader (主臂)  遥操作 / 数据采集
#
# 映射依据官方 lerobot_robot_piper 的 config_piper.py：
#   joint_names   = joint_1 .. joint_6
#   joint_signs   = [-1, 1, 1, -1, 1, -1]
#   joint_aliases = shoulder_pan -> joint_1
#                   shoulder_lift -> joint_2
#                   elbow_flex   -> joint_3
#                   wrist_flex   -> joint_5
#                   wrist_roll   -> joint_6
#                   (joint_4 不映射：SO-101 手腕只有两轴)
#
# 一次性安装（在你要运行 LeRobot 的环境里）：
#   pip install "lerobot>=0.4.0" lerobot_robot_piper piper_sdk
#
# 用法：
#   bash run_piper_lerobot.sh teleop     # 先遥操作确认方向
#   bash run_piper_lerobot.sh record     # 确认后采集数据
# =====================================================================
set -euo pipefail

MODE="${1:-teleop}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

CAN_IFACE="can0"
LEADER_PORT="${LEADER_PORT:-/dev/ttyACM0}"   # SO-101 主臂串口，用 ls /dev/ttyACM* 确认
CAM_WRIST="${CAM_WRIST:-2}"                  # 左/腕部相机（Dabai DC1）
CAM_SIDE="${CAM_SIDE:-4}"                    # 右/侧方相机（Dabai DC1）
DATASET_REPO="${DATASET_REPO:-local/piper-demo}"
DATASET_ROOT="${DATASET_ROOT:-${ROOT}/data/datasets}"

CAMERAS="{\"wrist\":{\"type\":\"opencv\",\"index_or_path\":${CAM_WRIST},\"width\":640,\"height\":480,\"fps\":30,\"fourcc\":\"MJPG\"},\"side\":{\"type\":\"opencv\",\"index_or_path\":${CAM_SIDE},\"width\":640,\"height\":480,\"fps\":30,\"fourcc\":\"MJPG\"}}"

ROBOT_ARGS=(
  --robot.type=piper
  --robot.can_interface="${CAN_IFACE}"
  --robot.bitrate=1000000
  --robot.include_gripper=true
  --robot.use_degrees=false
  --robot.cameras="${CAMERAS}"
)

TELEOP_ARGS=(
  --teleop.type=so101_leader
  --teleop.port="${LEADER_PORT}"
  --teleop.use_degrees=false
)

case "${MODE}" in
  teleop)
    echo "遥操作：SO-101(leader) -> Piper X(follower)，Ctrl+C 退出"
    exec lerobot-teleoperate "${ROBOT_ARGS[@]}" "${TELEOP_ARGS[@]}" --display_data=true
    ;;
  record)
    echo "数据采集：输出到 ${DATASET_ROOT}/${DATASET_REPO}"
    exec lerobot-record \
      "${ROBOT_ARGS[@]}" \
      "${TELEOP_ARGS[@]}" \
      --dataset.repo_id="${DATASET_REPO}" \
      --dataset.root="${DATASET_ROOT}" \
      --dataset.single_task="pick and place task" \
      --dataset.num_episodes=10 \
      --dataset.episode_time_s=45 \
      --dataset.reset_time_s=10 \
      --dataset.video=true
    ;;
  *)
    echo "用法: bash run_piper_lerobot.sh [teleop|record]"
    exit 2
    ;;
esac
