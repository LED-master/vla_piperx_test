#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SO-101 主臂标定（带绕圈处理）。

做法：每个关节先推到一端作为起点，按回车后慢慢推到另一端，到位再按回车。
脚本会在移动过程中持续采样位置，自动解绕 0/4095 的环绕，记录真实行程。

用法：
    /home/alaric/venv/bin/python so101_calibrate.py --port /dev/ttyACM0
"""

import argparse
import json
import os
import select
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feetech_bus import FeetechBus  # noqa: E402
from project_paths import CALIBRATION_FILE  # noqa: E402

JOINT_LABELS = {
    1: "shoulder_pan（底座左右）",
    2: "shoulder_lift（肩部抬落）",
    3: "elbow_flex（肘部弯伸）",
    4: "wrist_flex（腕部俯仰）",
    5: "wrist_roll（腕部旋转）",
    6: "gripper（夹爪开合）",
}


def read_retry(bus, sid, retries=5):
    for _ in range(retries):
        v = bus.read_position(sid)
        if v is not None:
            return v
        time.sleep(0.03)
    return None


def collect_until_enter(bus, sid, interval=0.03):
    """持续采样，直到用户按回车。返回原始位置列表。"""
    samples = []
    while True:
        v = bus.read_position(sid)
        if v is not None:
            samples.append(v)
        ready, _, _ = select.select([sys.stdin], [], [], interval)
        if ready:
            sys.stdin.readline()
            break
    return samples


def unwrap_sequence(samples):
    """把 0~4095 的环绕序列解绕成连续值。"""
    if not samples:
        return []
    u = [samples[0]]
    for s in samples[1:]:
        prev = u[-1]
        d = (s - (prev % 4096)) % 4096
        if d > 2048:
            d -= 4096
        u.append(prev + d)
    return u


def signed_delta(raw, center_raw):
    d = (raw - center_raw) % 4096
    if d > 2048:
        d -= 4096
    return d


def main():
    parser = argparse.ArgumentParser(description="SO-101 主臂标定（带绕圈处理）")
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--out", default=str(CALIBRATION_FILE))
    args = parser.parse_args()

    bus = FeetechBus(args.port, args.baud)
    print("标定：每个关节先推到一端按回车，再慢慢推到另一端按回车。")
    print("移动过程中脚本会持续采样，绕圈也能正确处理。\n")

    calib = {"port": args.port, "baud": args.baud, "joints": {}}
    try:
        for sid in range(1, 7):
            label = JOINT_LABELS[sid]
            start = read_retry(bus, sid)
            print(f"--- ID {sid}: {label} ---")
            if start is None:
                print("  读不到该舵机，跳过\n")
                continue
            input("  先把它推到起点的一端，然后按回车... ")
            print("  请慢慢推到另一端，到位后按回车...")
            samples = collect_until_enter(bus, sid)
            if len(samples) < 5:
                print(f"  采样太少（{len(samples)}），跳过\n")
                continue
            u = unwrap_sequence(samples)
            umin, umax = min(u), max(u)
            center_u = (umin + umax) / 2.0
            center_raw = int(round(center_u)) % 4096
            deltas = [signed_delta(s, center_raw) for s in samples]
            dmin, dmax = min(deltas), max(deltas)
            rng = dmax - dmin
            if rng < 50:
                print(f"  行程太小（{rng}），请确认是否真的推到两端\n")
            calib["joints"][str(sid)] = {
                "center": center_raw,
                "min": dmin,
                "max": dmax,
                "range": rng,
            }
            print(f"  ID{sid}: center={center_raw} 范围={dmin}~{dmax}（{rng}）\n")
    finally:
        bus.close()

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(calib, f, ensure_ascii=False, indent=2)
    print(f"标定已保存：{args.out}")


if __name__ == "__main__":
    main()
