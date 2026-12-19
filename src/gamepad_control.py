#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
飞行摇杆（Thrustmaster / HOTAS）控制 Piper X 机械臂。

零第三方依赖，直接读取 Linux /dev/input/js* 的原始事件，支持多设备（HOTAS 的
摇杆与油门会分成两个 js 设备）。

运行前准备：
  1. 激活 CAN：sudo ip link set can0 up type can bitrate 1000000
  2. 机械臂退出「示教(拖拽)模式」（J5/J6 之间的示教按钮灯熄灭）。
  3. 插入摇杆，确认出现 /dev/input/js0（HOTAS 可能还有 js1）。
  4. 先跑校准，确认轴/按键编号，再回来改本文件顶部的映射：
       /home/alaric/venv/bin/python gamepad_control.py --calibrate
  5. 正式运行：
       /home/alaric/venv/bin/python gamepad_control.py

安全设计：
  - 默认必须按住「扳机」才允许运动，松开立即停止；
  - 电子急停键单独配置；
  - 失能需要连按两次确认，防止机械臂失力下坠；
  - 步长/刷新率有上限；退出时保持使能（悬停不坠落），Ctrl+C 随时退出。

注意：油门推杆是「绝对量」，推离中位机械臂会持续升降，这是 HOTAS 的常见用法；
如不习惯，可把升降改到 HAT（上/下离散步进），见顶部映射区说明。
"""

import argparse
from collections import deque
import glob
import os
import signal
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from piper_x_check import connect_and_resolve, wait_feedback, wait_motion_done  # noqa: E402


# ======================= 摇杆映射（用 --calibrate 确认后改这里） =======================
#
# 通道格式：(设备序号, "axis"/"button", 索引)
#   设备序号：运行时/校准时打印的 0、1、2…（HOTAS 的油门通常是设备 1）
#   索引：该设备上的轴/按键编号
#
# 常见 Thrustmaster 单摇杆（如 T.16000M / T.Flight）轴编号习惯：
#   0=摇杆X(左右)  1=摇杆Y(前后)  2=扭转  3=油门  4=HAT左右  5=HAT上下
# 按钮：0 通常是扳机。不同型号差异很大，务必先 --calibrate。

# ---- 笛卡尔模式运动轴 ----
CH_X = (0, "axis", 1)     # 轴1：前后 -> 机械臂前后(x)
CH_Y = (0, "axis", 0)     # 轴0：左右 -> 机械臂左右(y)
CH_Z = (0, "axis", 2)     # 轴2：上下 -> 机械臂升降(z)
CH_YAW = None             # 暂不使用转向
CH_ROLL = None            # 暂不使用横滚
CH_PITCH = None           # 暂不使用俯仰

# ---- 关节空间模式 ----
CH_JOINT_AXIS = (0, "axis", 0)   # 摇杆左右 -> 移动当前关节
BTN_JOINT_PREV = None             # 上一个关节（暂不使用）
BTN_JOINT_NEXT = None             # 下一个关节（暂不使用）

# ---- 夹爪 ----
BTN_GRIPPER_OPEN = (0, "button", 4)   # 打开夹爪
BTN_GRIPPER_CLOSE = (0, "button", 5)  # 闭合夹爪

# ---- 功能键 ----
BTN_DEADMAN = (0, "button", 0)   # 扳机：按住才允许运动
BTN_ENABLE = (0, "button", 1)    # 使能电机
BTN_DISABLE = (0, "button", 2)   # 失能（连按两次确认）
BTN_ESTOP = (0, "button", 9)     # 电子急停
BTN_MODE = (0, "button", 3)      # 切换 笛卡尔/关节 模式
BTN_RESET = (0, "button", 8)     # 仅在急停/故障时使用：恢复急停（会重新使能）
BTN_HOME = (0, "button", 6)      # 回零位：移动到安全位姿并保持使能

# ---- 安全零位（必须在各关节限位之内，留出余量） ----
# 各关节限位：J1±2.618 J2[0,3.142] J3[-2.967,0] J4±1.553 J5±1.553 J6±2.967
HOME_POSE = [0.0, 0.6, -1.0, 0.0, 0.0, 0.0]
# =====================================================================================


EV_BUTTON = 0x01
EV_AXIS = 0x02


class Joystick:
    """直接读取 Linux 游戏摇杆（/dev/input/js*）原始事件。"""

    def __init__(self, path: str):
        self.path = path
        self.fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
        self.axes = {}
        self.buttons = {}
        self.max_axis = -1
        self.max_button = -1
        self._drain()

    def _parse(self, data: bytes) -> None:
        for i in range(0, len(data) - 7, 8):
            _, value, etype, number = struct.unpack_from("<IhBB", data, i)
            etype &= 0x7F
            if etype == EV_BUTTON:
                self.buttons[number] = bool(value)
                self.max_button = max(self.max_button, number)
            elif etype == EV_AXIS:
                self.axes[number] = max(-1.0, min(1.0, value / 32767.0))
                self.max_axis = max(self.max_axis, number)

    def _drain(self) -> None:
        self.poll()

    def poll(self) -> None:
        while True:
            try:
                data = os.read(self.fd, 256)
            except (BlockingIOError, OSError):
                break
            if not data:
                break
            self._parse(data)

    def axis(self, index) -> float:
        if index is None:
            return 0.0
        return self.axes.get(index, 0.0)

    def button(self, index) -> bool:
        if index is None:
            return False
        return self.buttons.get(index, False)

    def close(self) -> None:
        try:
            os.close(self.fd)
        except OSError:
            pass


def find_joysticks(device_arg):
    all_paths = sorted(glob.glob("/dev/input/js*"))
    if not all_paths:
        raise RuntimeError(
            "未找到摇杆设备。请插入摇杆后确认存在 /dev/input/js*（ls /dev/input/js*）。"
        )
    if device_arg in (None, "", "auto"):
        return all_paths
    chosen = []
    for part in device_arg.split(","):
        part = part.strip()
        if not part:
            continue
        path = part if part.startswith("/") else f"/dev/input/js{part}"
        if path not in all_paths:
            raise RuntimeError(f"指定设备 {path} 不存在，可用设备：{all_paths}")
        chosen.append(path)
    return chosen


def deadzone(value: float, dz: float) -> float:
    if abs(value) < dz:
        return 0.0
    sign = 1.0 if value > 0 else -1.0
    return sign * (abs(value) - dz) / (1.0 - dz)


def smooth(state: dict, key, raw: float, alpha: float) -> float:
    """一阶低通滤波，消除摇杆抖动。alpha 越小越平滑。"""
    prev = state.get(key, raw)
    val = prev + alpha * (raw - prev)
    state[key] = val
    return val


def make_bar(value: float, width: int = 40) -> str:
    """把 [-1,1] 的值画成一条居中的进度条。"""
    width = max(11, width)
    half = width // 2
    pos = int(round((value + 1.0) / 2.0 * (width - 1)))
    pos = max(0, min(width - 1, pos))
    chars = ["-"] * width
    chars[half] = "|"
    if pos != half:
        chars[pos] = "#"
    return "[" + "".join(chars) + "]"


def sparkline(values, width: int = 40, vmin: float = -1.0, vmax: float = 1.0) -> str:
    """把一段数值序列画成一条迷你轨迹线。"""
    levels = " ▁▂▃▄▅▆▇█"
    span = max(vmax - vmin, 1e-6)
    out = []
    for v in values:
        idx = int((v - vmin) / span * (len(levels) - 1))
        idx = max(0, min(len(levels) - 1, idx))
        out.append(levels[idx])
    text = "".join(out)
    return text.rjust(width)[-width:]


def get_axis(joys, channel) -> float:
    if channel is None:
        return 0.0
    dev, kind, idx = channel
    if kind != "axis":
        return 0.0
    return joys[dev].axis(idx)


def get_button(joys, channel) -> bool:
    if channel is None:
        return False
    dev, kind, idx = channel
    if kind != "button":
        return False
    return joys[dev].button(idx)


def calibrate(device_arg) -> None:
    """打印每个摇杆设备的轴/按键实时值，用于确认编号。Ctrl+C 退出。"""
    paths = find_joysticks(device_arg)
    joys = [Joystick(p) for p in paths]
    print("发现的摇杆设备：")
    for i, joy in enumerate(joys):
        print(f"  设备{i}: {joy.path}  轴≈{joy.max_axis + 1} 个  按键≈{joy.max_button + 1} 个")
    print("\n逐个推摇杆/扭转/油门/HAT、按按键，看下面的实时进度条与轨迹。")
    print("把 (设备号, 类型, 编号) 抄到脚本顶部映射区；Ctrl+C 退出。")

    history = {}  # (dev, axis) -> deque
    bar_width = 36
    trace_width = 48
    try:
        while True:
            for joy in joys:
                joy.poll()
            lines = [f"{'=' * 80}", "  摇杆输出仪表盘（进度条=当前值，轨迹=最近变化）", f"{'=' * 80}"]
            for dev, joy in enumerate(joys):
                for i in range(joy.max_axis + 1):
                    v = joy.axis(i)
                    key = (dev, i)
                    history.setdefault(key, deque(maxlen=trace_width))
                    history[key].append(v)
                    bar = make_bar(v, bar_width)
                    trace = sparkline(history[key], trace_width)
                    lines.append(f"D{dev} 轴{i:<2} {bar} {v:+.2f}  {trace}")
                buttons = [i for i in range(joy.max_button + 1) if joy.button(i)]
                lines.append(f"D{dev} 按键按下: {buttons if buttons else '无'}")
            sys.stdout.write("\033[2J\033[H" + "\n".join(lines) + "\n")
            sys.stdout.flush()
            time.sleep(0.06)
    except KeyboardInterrupt:
        print("\n退出校准")
    finally:
        for joy in joys:
            joy.close()


def check_control_mode(arm) -> bool:
    arm.set_motion_mode(arm.OPTIONS.MOTION_MODE.P)
    time.sleep(0.5)
    status = arm.get_arm_status()
    ctrl = None if status is None else int(status.msg.ctrl_mode)
    print(f"当前控制模式: {ctrl} (0=待机 1=CAN指令 2=示教)")
    if ctrl == 2:
        print("[中止] 机械臂仍处于示教(拖拽)模式。请按灭 J5/J6 之间的示教按钮后再运行。")
        return False
    if ctrl not in (0, 1):
        print(f"[中止] 当前控制模式 {ctrl} 不支持 CAN 控制。")
        return False
    return True


def wait_enable(arm, timeout: float = 3.0, interval: float = 0.2) -> bool:
    """使能后等待低速反馈确认，避免读得太快误报。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if all(arm.get_joints_enable_status_list()):
            return True
        time.sleep(interval)
    return False


def ensure_within_limits(arm, margin: float = 0.05) -> None:
    """把越界的关节拉回限位内（最小修正，只动越界的关节）。"""
    ja = arm.get_joint_angles()
    if ja is None:
        return
    target = list(ja.msg)
    changed = False
    for i in range(1, arm.joint_nums + 1):
        lim = arm.get_joint_angle_vel_limits(i)
        if lim is None:
            continue
        lo, hi = lim.msg.min_angle_limit, lim.msg.max_angle_limit
        cur = target[i - 1]
        if cur < lo:
            target[i - 1] = lo + margin
            changed = True
            print(f"[归位] J{i} 低于下限：{cur:.3f} -> {target[i - 1]:.3f}")
        elif cur > hi:
            target[i - 1] = hi - margin
            changed = True
            print(f"[归位] J{i} 高于上限：{cur:.3f} -> {target[i - 1]:.3f}")
    if changed:
        print("[归位] 正在把越界关节拉回限位内，请留意机械臂动作...")
        arm.move_j(target)
        wait_motion_done(arm, timeout=10.0)
        time.sleep(0.3)
        st = arm.get_arm_status()
        print(f"[归位] 完成，arm_status={int(st.msg.arm_status) if st else '?'}（0=正常）")


def go_home(arm, home_pose) -> None:
    """移动到安全零位，并保持使能（不下坠）。"""
    print(f"[回零位] 正在移动到安全位姿 {[round(v, 3) for v in home_pose]}，请留意机械臂动作...")
    arm.move_j(list(home_pose))
    wait_motion_done(arm, timeout=15.0)
    print("[回零位] 已到达，保持使能悬停。")


def read_joint_limits(arm):
    """读取各关节限位 [(min,max), ...]，读取失败为 (None,None)。"""
    limits = []
    for i in range(1, arm.joint_nums + 1):
        lim = arm.get_joint_angle_vel_limits(i)
        if lim is not None:
            limits.append((lim.msg.min_angle_limit, lim.msg.max_angle_limit))
        else:
            limits.append((None, None))
    return limits


def recover_from_limit(arm, limits, margin: float = 0.08) -> bool:
    """把接近/到达限位的关节用 move_j 小幅拉回限位内，避免用 reset()（会掉）。"""
    ja = arm.get_joint_angles()
    if ja is None:
        return False
    target = list(ja.msg)
    changed = False
    for i, (lo, hi) in enumerate(limits):
        if lo is None or hi is None:
            continue
        cur = target[i]
        if cur > hi - margin:
            target[i] = hi - margin
            changed = True
            print(f"[恢复] J{i + 1} 到达上限，拉回 {target[i]:.3f}")
        elif cur < lo + margin:
            target[i] = lo + margin
            changed = True
            print(f"[恢复] J{i + 1} 到达下限，拉回 {target[i]:.3f}")
    if changed:
        arm.move_j(target)
        wait_motion_done(arm, timeout=8.0)
    return changed


def control_loop(arm, effector, joys, args) -> None:
    mode = args.mode
    selected_joint = 1
    prev_buttons = {}
    disable_armed = 0.0
    tick = 0
    last_state = None
    last_print_t = 0.0
    ema = {}
    last_target = None
    last_send_t = 0.0
    last_recover_t = 0.0
    last_limit_warn_t = 0.0

    def pressed(channel):
        if channel is None:
            return False
        dev, _, idx = channel
        cur = joys[dev].button(idx)
        key = (dev, idx)
        prev = prev_buttons.get(key, False)
        return cur and not prev

    print("\n" + "=" * 64)
    print(f"模式：{'笛卡尔' if mode == 'cartesian' else '关节空间'}")
    print("扳机=安全锁(按住才动)  键1=使能  键2=失能(连按两次)")
    print("键9=急停  键8=恢复急停  键6=回零位  键3=切换模式")
    if mode == "cartesian":
        print("  轴1=前后  轴0=左右  轴2=上下")
    else:
        print("  摇杆=移动当前关节")
    print("  键4=打开夹爪  键5=闭合夹爪")
    print("  Ctrl+C 或关闭终端都会自动回零位并保持使能")
    print("=" * 64)

    interval = 1.0 / max(1, args.rate)
    joint_limits = read_joint_limits(arm)
    try:
        while True:
            t0 = time.monotonic()
            for joy in joys:
                joy.poll()

            if pressed(BTN_ESTOP):
                arm.electronic_emergency_stop()
                print("\n[急停] 已触发电子急停（减速停）。")

            if pressed(BTN_RESET):
                st = arm.get_arm_status()
                code = None if st is None else int(st.msg.arm_status)
                if code == 1:
                    arm.reset()
                    time.sleep(0.3)
                    arm.enable()
                    if wait_enable(arm, timeout=2.0):
                        print("\n[恢复] 已从急停恢复，并重新使能（保持悬停）。")
                    else:
                        print("\n[恢复] 已从急停恢复，但重新使能未确认，请检查！")
                else:
                    print("\n[提示] 当前不在急停状态（arm_status=%s），无需恢复。" % code)

            if pressed(BTN_HOME):
                go_home(arm, HOME_POSE)

            if pressed(BTN_MODE):
                mode = "joint" if mode == "cartesian" else "cartesian"
                selected_joint = 1
                print(f"\n[模式] 切换到 {'笛卡尔' if mode == 'cartesian' else '关节空间'} 模式")

            if pressed(BTN_ENABLE):
                arm.enable()
                if wait_enable(arm, timeout=2.0):
                    print("\n[使能] 电机已使能")
                else:
                    print("\n[使能] 未完全成功：", arm.get_joints_enable_status_list())
            if pressed(BTN_DISABLE):
                now = time.monotonic()
                if disable_armed and now - disable_armed < 3.0:
                    arm.disable()
                    print("\n[失能] 电机已失能（机械臂将失力，请确保已支撑！）")
                    disable_armed = 0.0
                else:
                    disable_armed = now
                    print("\n[失能] 再次按失能键确认（3 秒内有效）")

            if effector is not None:
                if pressed(BTN_GRIPPER_OPEN):
                    effector.move_gripper_m(args.gripper_open)
                    print(f"\n[夹爪] 打开到 {args.gripper_open:.3f} m")
                if pressed(BTN_GRIPPER_CLOSE):
                    effector.move_gripper_m(0.0)
                    print("\n[夹爪] 闭合")

            if mode == "joint":
                if pressed(BTN_JOINT_PREV):
                    selected_joint = selected_joint - 1 if selected_joint > 1 else arm.joint_nums
                    print(f"\n[关节] 当前选择 J{selected_joint}")
                if pressed(BTN_JOINT_NEXT):
                    selected_joint = selected_joint + 1 if selected_joint < arm.joint_nums else 1
                    print(f"\n[关节] 当前选择 J{selected_joint}")

            deadman_ch = None if args.no_deadman else BTN_DEADMAN
            deadman_ok = (deadman_ch is None) or get_button(joys, deadman_ch)

            # 实时显示：只有你动了轴或按键时才会刷新，方便确认自己手柄的真实编号
            now = time.monotonic()
            snapshot = (
                tuple(round(joys[d].axis(i), 2) for d in range(len(joys)) for i in range(joys[d].max_axis + 1)),
                tuple(joys[d].button(i) for d in range(len(joys)) for i in range(joys[d].max_button + 1)),
            )
            if snapshot != last_state and now - last_print_t > 0.3:
                axes = "  ".join(
                    f"轴{d}:{i}={joys[d].axis(i):+.2f}"
                    for d in range(len(joys)) for i in range(joys[d].max_axis + 1)
                )
                btns = [
                    f"键{d}:{i}"
                    for d in range(len(joys)) for i in range(joys[d].max_button + 1)
                    if joys[d].button(i)
                ]
                lock = "关闭" if args.no_deadman else ("按住" if deadman_ok else "未按")
                print(f"   [手柄] {axes}  | 按下: {btns if btns else '无'}  | 安全锁: {lock}", flush=True)
                last_state = snapshot
                last_print_t = now

            if deadman_ok:
                dz = args.deadzone
                if mode == "cartesian":
                    # 先对摇杆原始值做低通滤波，再施加减速区，消除高频抖动
                    alpha = args.smooth
                    rx = smooth(ema, "x", get_axis(joys, CH_X), alpha)
                    ry = smooth(ema, "y", get_axis(joys, CH_Y), alpha)
                    rz = smooth(ema, "z", get_axis(joys, CH_Z), alpha)
                    sx = deadzone(rx, dz)
                    sy = deadzone(ry, dz)
                    st = deadzone(rz, dz)
                    dx = -sx * args.step_pos      # 前推摇杆 = 前进
                    dy = sy * args.step_pos       # 右推摇杆 = 右移
                    dz_axis = -st * args.step_pos # 上推轴2 = 上升

                    # 目标基于“上一次指令位置”累加，不直接用带噪声的位姿反馈，避免来回抖
                    if last_target is None:
                        pose = arm.get_flange_pose()
                        if pose is not None:
                            last_target = list(pose.msg)
                    if last_target is not None:
                        step = max(abs(dx), abs(dy), abs(dz_axis))
                        if step > args.min_step and now - last_send_t >= interval:
                            new_target = [
                                last_target[0] + dx,
                                last_target[1] + dy,
                                last_target[2] + dz_axis,
                                last_target[3],
                                last_target[4],
                                last_target[5],
                            ]
                            arm.move_p(new_target)
                            last_target = new_target
                            last_send_t = now
                else:
                    djoint = deadzone(get_axis(joys, CH_JOINT_AXIS), dz) * args.step_joint
                    if abs(djoint) > 1e-6:
                        ja = arm.get_joint_angles()
                        if ja is not None:
                            target = list(ja.msg)
                            target[selected_joint - 1] += djoint
                            arm.move_j(target)

            # 记录按键状态用于边沿检测
            prev_buttons = {
                (dev, idx): joys[dev].button(idx)
                for dev in range(len(joys))
                for idx in range(joys[dev].max_button + 1)
            }

            if tick % 5 == 0:
                st = arm.get_arm_status()
                code = None if st is None else int(st.msg.arm_status)
                # 运动规划/限位类错误：用 move_j 把到限位的关节拉回限位内（安全、不掉落）
                if code in (2, 3, 4, 9) and now - last_recover_t > 2.0:
                    last_recover_t = now
                    print(f"\n[自动恢复] 检测到运动异常 arm_status={code}（多为关节到极限），拉回限位内...")
                    try:
                        recover_from_limit(arm, joint_limits)
                    except Exception as exc:  # noqa: BLE001
                        print(f"[自动恢复] 失败：{exc}")
                # 近限位提醒
                ja = arm.get_joint_angles()
                if ja is not None and joint_limits and now - last_limit_warn_t > 1.5:
                    near = []
                    for i, (lo, hi) in enumerate(joint_limits):
                        if lo is None or hi is None:
                            continue
                        cur = ja.msg[i]
                        if cur < lo + 0.06 or cur > hi - 0.06:
                            near.append(f"J{i + 1}({cur:.2f})")
                    if near:
                        last_limit_warn_t = now
                        print(f"\n[限位提醒] {', '.join(near)} 接近/到达限位，请反方向移动摇杆", flush=True)

            tick += 1
            elapsed = time.monotonic() - t0
            if elapsed < interval:
                time.sleep(interval - elapsed)
    except KeyboardInterrupt:
        print("\n用户中断")
        if not args.no_home_on_exit:
            try:
                go_home(arm, HOME_POSE)
            except Exception as exc:  # noqa: BLE001
                print(f"[回零位] 失败：{exc}，请确认机械臂状态并手动处理。")


def main() -> int:
    parser = argparse.ArgumentParser(description="飞行摇杆控制 Piper X 机械臂")
    parser.add_argument("--channel", default="can0", help="CAN 通道名，默认 can0")
    parser.add_argument("--bitrate", type=int, default=1_000_000, help="波特率，默认 1000000")
    parser.add_argument("--firmware", default=None, help="固件档位，默认自动识别")
    parser.add_argument("--device", default="auto",
                        help="摇杆设备，如 js0 或 js0,js1（默认 auto=全部）")
    parser.add_argument("--calibrate", action="store_true", help="只显示摇杆轴/按键编号，不连机械臂")
    parser.add_argument("--mode", choices=["cartesian", "joint"], default="cartesian",
                        help="控制模式，默认 cartesian")
    parser.add_argument("--rate", type=int, default=15, help="指令刷新频率 Hz，默认 15")
    parser.add_argument("--step-pos", type=float, default=0.003,
                        help="笛卡尔平动步长 m/周期，默认 0.003")
    parser.add_argument("--step-att", type=float, default=0.03,
                        help="笛卡尔转动步长 rad/周期，默认 0.03")
    parser.add_argument("--step-joint", type=float, default=0.02,
                        help="关节步长 rad/周期，默认 0.02")
    parser.add_argument("--deadzone", type=float, default=0.2, help="摇杆死区，默认 0.2")
    parser.add_argument("--smooth", type=float, default=0.35,
                        help="摇杆低通滤波系数 0~1，越小越平滑，默认 0.35")
    parser.add_argument("--min-step", type=float, default=0.001,
                        help="最小位移阈值 m，低于此值不发指令，默认 0.001")
    parser.add_argument("--no-enable", action="store_true", help="不自动使能电机")
    parser.add_argument("--no-deadman", action="store_true", help="关闭安全锁（不按住扳机也能动，调试用）")
    parser.add_argument("--no-gripper", action="store_true", help="不初始化夹爪")
    parser.add_argument("--no-home-on-exit", action="store_true", help="退出时不自动回零位")
    parser.add_argument("--gripper-open", type=float, default=0.06,
                        help="夹爪打开宽度 m，默认 0.06")
    args = parser.parse_args()

    def _graceful_exit(signum, frame):
        raise KeyboardInterrupt

    # 关闭终端窗口会发 SIGHUP，挂起/被杀发 SIGTERM，都按“安全退出”处理
    signal.signal(signal.SIGTERM, _graceful_exit)
    signal.signal(signal.SIGHUP, _graceful_exit)

    if args.calibrate:
        try:
            calibrate(args.device)
        except RuntimeError as exc:
            print(f"[错误] {exc}")
            return 3
        return 0

    joys = []
    arm = None
    try:
        paths = find_joysticks(args.device)
        for i, p in enumerate(paths):
            joy = Joystick(p)
            joys.append(joy)
            print(f"摇杆设备{i}: {p}（轴 {joy.max_axis + 1} 个，按键 {joy.max_button + 1} 个）")

        print(f"连接 CAN：channel={args.channel}, bitrate={args.bitrate}")
        arm, software_version = connect_and_resolve(args.channel, args.bitrate, args.firmware)
        print(f"已连接，软件版本 {software_version}，关节数 {arm.joint_nums}")
        wait_feedback(arm, timeout=3.0)

        if not check_control_mode(arm):
            return 2

        if not args.no_enable:
            print("使能电机...")
            arm.enable()
            if wait_enable(arm):
                print("已使能，机械臂保持悬停。")
            else:
                print("使能未完全成功：", arm.get_joints_enable_status_list())
        else:
            print("[提示] 已跳过自动使能，请手动按使能键后再运动。")

        ensure_within_limits(arm)

        effector = None
        if not args.no_gripper:
            try:
                effector = arm.init_effector(arm.OPTIONS.EFFECTOR.AGX_GRIPPER)
                print("夹爪(AgxGripper)已初始化")
                gs = effector.get_gripper_status()
                if gs is not None:
                    print(f"  夹爪状态: value={gs.msg.value:.3f}, mode={gs.msg.mode}")
            except Exception as exc:  # noqa: BLE001
                print(f"[提示] 初始化夹爪失败（可能未安装夹爪）：{exc}")
                effector = None

        control_loop(arm, effector, joys, args)
        return 0
    except KeyboardInterrupt:
        print("\n退出")
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"\n[错误] {exc}")
        return 3
    finally:
        for joy in joys:
            joy.close()
        if arm is not None:
            try:
                arm.disconnect()
                print("已断开连接（保持使能状态）")
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    sys.exit(main())
