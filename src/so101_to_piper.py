#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SO-101 主臂 -> Piper X 从臂 实时映射（基于官方 lerobot_robot_piper 的映射约定）。

映射（SO-101 舵机 ID -> Piper 关节）：
    ID1 shoulder_pan  -> joint_1
    ID2 shoulder_lift -> joint_2
    ID3 elbow_flex    -> joint_3
    ID4 wrist_flex    -> joint_4
    ID5 wrist_roll    -> joint_6
    ID6 gripper       -> 夹爪
    joint_5 无对应，保持从臂当前值
关节方向符号（joint_4 已按实测翻转）= [-1, 1, 1, 1, 1, -1]

前提：先标定主臂
    /home/alaric/venv/bin/python so101_calibrate.py --port /dev/ttyACM0

运行：
    sudo ip link set can0 up type can bitrate 1000000
    /home/alaric/venv/bin/python so101_to_piper.py --port /dev/ttyACM0
"""

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from feetech_bus import FeetechBus  # noqa: E402
from piper_mapping import JOINT_SIGNS  # noqa: E402
from piper_x_check import connect_and_resolve, wait_feedback, wait_motion_done  # noqa: E402
from project_paths import CALIBRATION_FILE  # noqa: E402

HOME_POSE = [0.0, 0.6, -1.0, 0.0, 0.0, 0.0]

# SO-101 舵机 ID -> Piper 关节下标（0 基）；ID6 是夹爪，单独处理
# 按需求把 wrist_flex(ID4) 调到 joint_4，joint_5 改为保持不动
SERVO_TO_JOINT = {1: 0, 2: 1, 3: 2, 4: 3, 5: 5}
GRIPPER_ID = 6


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def raw_to_percent(raw, calib_entry):
    if raw is None or calib_entry is None:
        return None
    if "center" in calib_entry:
        # 新格式：center + 解绕后的相对范围
        center = calib_entry.get("center")
        lo = calib_entry.get("min")
        hi = calib_entry.get("max")
        if center is None or lo is None or hi is None or hi <= lo:
            return None
        d = (raw - center) % 4096
        if d > 2048:
            d -= 4096
        pct = (d - lo) / (hi - lo) * 200.0 - 100.0
        return clamp(pct, -100.0, 100.0)
    # 旧格式（无绕圈处理）
    mn = calib_entry.get("min")
    mx = calib_entry.get("max")
    if mn is None or mx is None or mx <= mn:
        return None
    pct = (raw - mn) / (mx - mn) * 200.0 - 100.0
    return clamp(pct, -100.0, 100.0)


def oriented_limits(hw_min, hw_max, signs):
    omins, omaxs = [], []
    for lo, hi, s in zip(hw_min, hw_max, signs, strict=True):
        if s >= 0:
            omins.append(lo)
            omaxs.append(hi)
        else:
            omins.append(-hi)
            omaxs.append(-lo)
    return omins, omaxs


def percent_to_oriented_deg(p, idx, omins, omaxs):
    p = clamp(float(p), -100.0, 100.0)
    p01 = (p + 100.0) / 200.0
    if omaxs[idx] <= omins[idx]:
        return omins[idx]
    return omins[idx] + p01 * (omaxs[idx] - omins[idx])


def main() -> int:
    parser = argparse.ArgumentParser(description="SO-101 leader -> Piper X follower")
    parser.add_argument("--port", default="/dev/ttyACM0", help="SO-101 串口")
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--calib", default=str(CALIBRATION_FILE))
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--bitrate", type=int, default=1_000_000)
    parser.add_argument("--rate", type=float, default=30.0)
    parser.add_argument("--no-gripper", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="只打印映射，不发指令")
    parser.add_argument("--home-on-exit", action="store_true",
                        help="退出前显式回到 HOME_POSE；默认保持当前位置且不失能")
    args = parser.parse_args()

    if not os.path.exists(args.calib):
        print(f"[错误] 找不到标定文件 {args.calib}")
        print("请先运行： python so101_calibrate.py --port " + args.port)
        return 3
    with open(args.calib, encoding="utf-8") as f:
        calib = json.load(f)["joints"]

    bus = FeetechBus(args.port, args.baud)
    print(f"主臂已打开：{args.port}")

    arm = None
    effector = None
    hw_min = hw_max = omins = omaxs = None
    gripper_max_m = 0.07
    try:
        if not args.dry_run:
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

            if not args.no_gripper:
                try:
                    effector = arm.init_effector(arm.OPTIONS.EFFECTOR.AGX_GRIPPER)
                    p = effector.get_gripper_teaching_pendant_param(timeout=2.0)
                    if p is not None and p.msg.max_range_config is not None:
                        gripper_max_m = float(p.msg.max_range_config)
                    print(f"夹爪已初始化，最大行程 {gripper_max_m * 1000:.0f} mm")
                except Exception as exc:  # noqa: BLE001
                    print(f"[提示] 夹爪初始化失败：{exc}")
                    effector = None

        interval = 1.0 / max(1.0, args.rate)
        print("开始映射，Ctrl+C 停止...")
        while True:
            t0 = time.monotonic()
            raw = bus.read_positions(range(1, 7))

            pct = {sid: raw_to_percent(raw.get(sid), calib.get(str(sid))) for sid in range(1, 7)}

            if args.dry_run:
                text = "  ".join(
                    f"ID{sid}:{raw.get(sid)}->{'--' if pct[sid] is None else format(pct[sid], '+.1f')}%"
                    for sid in range(1, 7)
                )
                print("\r" + text.ljust(90), end="", flush=True)
            elif arm is not None:
                ja = arm.get_joint_angles()
                if ja is not None:
                    target_rad = []
                    for idx in range(6):
                        # 找这个 Piper 关节对应的舵机
                        sid = next((s for s, j in SERVO_TO_JOINT.items() if j == idx), None)
                        if sid is not None and pct.get(sid) is not None:
                            od = percent_to_oriented_deg(pct[sid], idx, omins, omaxs)
                            hd = od * JOINT_SIGNS[idx]
                        else:
                            hd = math.degrees(ja.msg[idx])  # 未映射的 joint_5 保持
                        hd = clamp(hd, hw_min[idx], hw_max[idx])
                        target_rad.append(math.radians(hd))
                    arm.move_j(target_rad)

                    if effector is not None and pct.get(GRIPPER_ID) is not None:
                        p = clamp(pct[GRIPPER_ID], 0.0, 100.0)
                        effector.move_gripper_m(gripper_max_m * p / 100.0)

            elapsed = time.monotonic() - t0
            if elapsed < interval:
                time.sleep(interval - elapsed)
    except KeyboardInterrupt:
        print("\n停止映射")
        if arm is not None and args.home_on_exit:
            try:
                print("已指定 --home-on-exit，正在回到 HOME_POSE...")
                arm.move_j(HOME_POSE)
                wait_motion_done(arm, 10.0)
            except Exception:  # noqa: BLE001
                pass
        elif arm is not None:
            print("保持当前使能位置（不失能、不回零）")
    finally:
        bus.close()
        if arm is not None:
            try:
                arm.disconnect()
            except Exception:  # noqa: BLE001
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
