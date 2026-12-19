#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
π0.5 真机数据采集：SO-101 主臂遥操作 Piper X，同步记录 state / action / 双相机图像。

每个 episode 保存为：
    data/datasets/pi05_raw/<task>/episode_0000/
        state.npy        (T, 7) float32  [J1..J6 rad, gripper mm]
        action.npy       (T, 7) float32  [J1..J6 rad, gripper mm] 发给 Piper 的目标
        timestamps.npy   (T,)   float64
        left.mp4  right.mp4
        meta.json

用法：
    sudo ip link set can0 up type can bitrate 1000000
    /home/alaric/venv/bin/python collect_pi05.py \
        --leader-port /dev/ttyACM0 --task "pick and place"

采集时终端按键：
    空格 / 回车  = 开始 / 停止当前 episode
    r            = Piper 回零位
    q            = 退出
"""

import argparse
import json
import math
import os
import select
import sys
import termios
import time
import tty

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from project_paths import CALIBRATION_FILE, RAW_DATASET_ROOT  # noqa: E402

_DIST = "/usr/lib/python3/dist-packages"
if os.path.isdir(_DIST) and _DIST not in sys.path:
    sys.path.insert(0, _DIST)

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from feetech_bus import FeetechBus  # noqa: E402
from piper_mapping import JOINT_SIGNS  # noqa: E402
from piper_x_check import connect_and_resolve, wait_feedback, wait_motion_done  # noqa: E402
from so101_to_piper import (  # noqa: E402
    GRIPPER_ID,
    HOME_POSE,
    SERVO_TO_JOINT,
    clamp,
    oriented_limits,
    percent_to_oriented_deg,
    raw_to_percent,
)


def open_camera(index, width=640, height=480, fps=30):
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def detect_arm_cameras():
    """按名称找 Dabai 相机，连读两帧确认。"""
    base = "/sys/class/video4linux"
    candidates = []
    if os.path.isdir(base):
        for entry in sorted(os.listdir(base)):
            if not entry.startswith("video"):
                continue
            try:
                name = open(os.path.join(base, entry, "name")).read().strip().lower()
            except OSError:
                continue
            if "dabai" in name or "dc1" in name:
                candidates.append(int(entry[len("video"):]))
    usable = []
    for idx in candidates:
        cap = open_camera(idx)
        if cap is None:
            continue
        ok1, _ = cap.read()
        ok2, _ = cap.read()
        cap.release()
        if ok1 and ok2:
            usable.append(idx)
            if len(usable) >= 2:
                break
    return usable


class EpisodeRecorder:
    def __init__(self, out_dir, task, fps, width, height, left_idx, right_idx):
        self.out_dir = out_dir
        self.task = task
        self.fps = fps
        self.width = width
        self.height = height
        self.left_idx = left_idx
        self.right_idx = right_idx
        self.recording = False
        self.episode_dir = None
        self.states = []
        self.actions = []
        self.timestamps = []
        self.writer_l = None
        self.writer_r = None
        self.episode_index = 0

    def _next_episode_dir(self):
        task_dir = os.path.join(self.out_dir, self.task.replace(" ", "_"))
        os.makedirs(task_dir, exist_ok=True)
        while True:
            d = os.path.join(task_dir, f"episode_{self.episode_index:04d}")
            if not os.path.exists(d):
                os.makedirs(d)
                return d
            self.episode_index += 1

    def start(self):
        if self.recording:
            return
        self.episode_dir = self._next_episode_dir()
        self.states, self.actions, self.timestamps = [], [], []
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer_l = cv2.VideoWriter(
            os.path.join(self.episode_dir, "left.mp4"), fourcc, self.fps, (self.width, self.height))
        self.writer_r = cv2.VideoWriter(
            os.path.join(self.episode_dir, "right.mp4"), fourcc, self.fps, (self.width, self.height))
        self.recording = True
        print(f"\n[开始采集] episode {self.episode_index}: {self.episode_dir}")

    def add(self, state, action, ts, frame_l, frame_r):
        if not self.recording:
            return
        self.states.append(state)
        self.actions.append(action)
        self.timestamps.append(ts)
        if frame_l is not None and self.writer_l is not None:
            self.writer_l.write(frame_l)
        if frame_r is not None and self.writer_r is not None:
            self.writer_r.write(frame_r)

    def stop(self):
        if not self.recording:
            return
        self.recording = False
        if self.writer_l is not None:
            self.writer_l.release()
        if self.writer_r is not None:
            self.writer_r.release()
        states = np.asarray(self.states, dtype=np.float32)
        actions = np.asarray(self.actions, dtype=np.float32)
        timestamps = np.asarray(self.timestamps, dtype=np.float64)
        np.save(os.path.join(self.episode_dir, "state.npy"), states)
        np.save(os.path.join(self.episode_dir, "action.npy"), actions)
        np.save(os.path.join(self.episode_dir, "timestamps.npy"), timestamps)
        meta = {
            "task": self.task,
            "fps": self.fps,
            "num_frames": len(self.states),
            "episode_index": self.episode_index,
            "state_names": ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper_mm"],
            "action_names": ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "joint_6", "gripper_mm"],
            "cameras": {"left": self.left_idx, "right": self.right_idx},
            "image_size": [self.height, self.width],
            "state_unit": "rad (joints), mm (gripper)",
        }
        with open(os.path.join(self.episode_dir, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print(f"[停止采集] 共 {len(self.states)} 帧，已保存到 {self.episode_dir}")
        self.episode_index += 1


def main() -> int:
    parser = argparse.ArgumentParser(description="π0.5 数据采集（SO-101 -> Piper X）")
    parser.add_argument("--leader-port", default="/dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--calib", default=str(CALIBRATION_FILE))
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--bitrate", type=int, default=1_000_000)
    parser.add_argument("--task", default="pick the orange lock and place it in the box")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--cam-left", type=int, default=None)
    parser.add_argument("--cam-right", type=int, default=None)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--out-dir", default=str(RAW_DATASET_ROOT))
    parser.add_argument("--no-gripper", action="store_true")
    args = parser.parse_args()

    if not os.path.exists(args.calib):
        print(f"[错误] 找不到标定文件 {args.calib}")
        return 3
    with open(args.calib, encoding="utf-8") as f:
        calib = json.load(f)["joints"]

    # 相机
    if args.cam_left is None or args.cam_right is None:
        auto = detect_arm_cameras()
        if args.cam_left is None:
            args.cam_left = auto[0] if len(auto) > 0 else 2
        if args.cam_right is None:
            args.cam_right = auto[1] if len(auto) > 1 else 4
        print(f"[摄像头] 自动识别: left={args.cam_left}, right={args.cam_right}")
    cap_l = open_camera(args.cam_left, args.width, args.height, args.fps)
    cap_r = open_camera(args.cam_right, args.width, args.height, args.fps)
    if cap_l is None or cap_r is None:
        print(f"[错误] 打不开相机 left={args.cam_left} right={args.cam_right}")
        return 3

    # 主臂
    bus = FeetechBus(args.leader_port, args.baud)
    print(f"SO-101 已打开：{args.leader_port}")

    # 从臂
    arm, sw = connect_and_resolve(args.channel, args.bitrate, None)
    wait_feedback(arm, 3.0)
    arm.set_motion_mode(arm.OPTIONS.MOTION_MODE.J)
    arm.enable()
    d = time.monotonic() + 3.0
    while time.monotonic() < d and not all(arm.get_joints_enable_status_list()):
        time.sleep(0.2)
    print(f"Piper X 已连接并已使能（固件 {sw}）")

    hw_min, hw_max = [], []
    for i in range(1, 7):
        lim = arm.get_joint_angle_vel_limits(i)
        hw_min.append(math.degrees(lim.msg.min_angle_limit))
        hw_max.append(math.degrees(lim.msg.max_angle_limit))
    omins, omaxs = oriented_limits(hw_min, hw_max, JOINT_SIGNS)

    effector = None
    gripper_max_m = 0.07
    if not args.no_gripper:
        try:
            effector = arm.init_effector(arm.OPTIONS.EFFECTOR.AGX_GRIPPER)
            p = effector.get_gripper_teaching_pendant_param(timeout=2.0)
            if p is not None and p.msg.max_range_config is not None:
                gripper_max_m = float(p.msg.max_range_config)
            print(f"夹爪已初始化，最大行程 {gripper_max_m * 1000:.0f} mm")
        except Exception as exc:  # noqa: BLE001
            print(f"[提示] 夹爪初始化失败：{exc}")

    recorder = EpisodeRecorder(
        args.out_dir, args.task, args.fps, args.width, args.height, args.cam_left, args.cam_right)
    interval = 1.0 / max(1, args.fps)

    print("\n" + "=" * 60)
    print("遥操作 + 采集")
    print("  空格/回车 = 开始/停止当前 episode")
    print("  r = Piper 回零位    q = 退出")
    print("=" * 60)

    old_tty = termios.tcgetattr(sys.stdin.fileno())
    tty.setcbreak(sys.stdin.fileno())
    try:
        while True:
            t0 = time.monotonic()

            # 键盘
            ready, _, _ = select.select([sys.stdin], [], [], 0)
            if ready:
                key = sys.stdin.read(1)
                if key in (" ", "\n", "\r"):
                    if recorder.recording:
                        recorder.stop()
                    else:
                        recorder.start()
                elif key == "r":
                    print("\n[回零位] ...")
                    arm.move_j(HOME_POSE)
                    wait_motion_done(arm, 10.0)
                elif key == "q":
                    break
                elif key == "\x03":  # Ctrl+C
                    break

            # 主臂 -> 目标
            raw = bus.read_positions(range(1, 7))
            pct = {sid: raw_to_percent(raw.get(sid), calib.get(str(sid))) for sid in range(1, 7)}
            ja = arm.get_joint_angles()
            if ja is None:
                time.sleep(interval)
                continue

            target_rad = []
            for idx in range(6):
                sid = next((s for s, j in SERVO_TO_JOINT.items() if j == idx), None)
                if sid is not None and pct.get(sid) is not None:
                    od = percent_to_oriented_deg(pct[sid], idx, omins, omaxs)
                    hd = od * JOINT_SIGNS[idx]
                else:
                    hd = math.degrees(ja.msg[idx])
                hd = clamp(hd, hw_min[idx], hw_max[idx])
                target_rad.append(math.radians(hd))
            arm.move_j(target_rad)

            gripper_target_mm = None
            if effector is not None and pct.get(GRIPPER_ID) is not None:
                p = clamp(pct[GRIPPER_ID], 0.0, 100.0)
                gripper_target_mm = gripper_max_m * 1000.0 * p / 100.0
                effector.move_gripper_m(gripper_target_mm / 1000.0)

            # 状态
            state = list(ja.msg)
            gripper_state_mm = 0.0
            if effector is not None:
                try:
                    gs = effector.get_gripper_status()
                    if gs is not None:
                        gripper_state_mm = float(gs.msg.value) * 1000.0
                except Exception:  # noqa: BLE001
                    pass
            state_vec = np.array(state + [gripper_state_mm], dtype=np.float32)
            action_vec = np.array(list(target_rad) + [
                gripper_target_mm if gripper_target_mm is not None else gripper_state_mm], dtype=np.float32)

            # 相机
            ok_l, frame_l = cap_l.read()
            ok_r, frame_r = cap_r.read()
            if not ok_l:
                frame_l = None
            if not ok_r:
                frame_r = None

            if recorder.recording:
                recorder.add(state_vec, action_vec, time.monotonic(), frame_l, frame_r)

            # 状态条
            rec = "REC" if recorder.recording else "IDLE"
            nframes = len(recorder.states) if recorder.recording else 0
            print(f"\r[{rec}] ep={recorder.episode_index} frames={nframes} "
                  f"J1={state[0]:+.2f} J2={state[1]:+.2f} J3={state[2]:+.2f} "
                  f"grip={gripper_state_mm:.1f}mm", end="", flush=True)

            elapsed = time.monotonic() - t0
            if elapsed < interval:
                time.sleep(interval - elapsed)
    finally:
        termios.tcsetattr(sys.stdin.fileno(), termios.LCDISC, old_tty)
        if recorder.recording:
            recorder.stop()
        cap_l.release()
        cap_r.release()
        bus.close()
        try:
            arm.move_j(HOME_POSE)
            wait_motion_done(arm, 10.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            arm.disconnect()
        except Exception:  # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
