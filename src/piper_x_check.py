#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Piper X 机械臂健康自检脚本

功能：
  1. 通过 socketcan 连接机械臂，自动识别固件档位并重连；
  2. 读取并打印：固件信息、整臂状态、关节角度、法兰位姿、各关节驱动/电机状态；
  3. 做一次「小幅度单关节动作」并回读角度，验证机械臂是否正常运动；
  4. 输出一个简单的体检结论（正常 / 有告警）。

运行前准备（Linux）：
  1. 先激活 CAN 接口并设置 1 Mbps 波特率（需要 sudo）：
       sudo ip link set can0 up type can bitrate 1000000
     如果不是 can0，请用 --channel 指定。
  2. 用 venv 里的 Python 运行本脚本：
       /home/alaric/venv/bin/python piper_x_check.py

安全说明：
  - 动作测试默认只动「1 个关节」、小幅度（默认 0.1 rad，约 5.7°）、低速度（默认 20%）；
  - 测试前会要求你按回车确认才会使能电机并动作；
  - 测试结束后默认「保持使能（悬停不坠落）」，不会自动失能。
    确认机械臂已妥善支撑后再用 --disable-after 让其失能。

常用参数：
  --channel can0        CAN 通道名
  --bitrate 1000000     波特率
  --joint 1             动作测试用的关节编号（1~6，默认 1）
  --delta 0.1           动作幅度（弧度，默认 0.1）
  --speed 20            动作速度百分比（1~100，默认 20）
  --no-move             只做状态读取，跳过动作测试
  --yes                 跳过动作前的回车确认（自动确认）
  --disable-after       测试结束后失能电机（会导致机械臂失力，谨慎使用）
"""

import argparse
import sys
import time

from pyAgxArm import (
    AgxArmFactory,
    ArmModel,
    PiperFW,
    create_agx_arm_config,
    resolve_firmware_profile,
)


ARM_STATUS_TEXT = {
    0: "正常",
    1: "急停",
    2: "无解",
    3: "奇异点",
    4: "目标角度超限",
    5: "关节通信异常",
    6: "关节抱闸未释放",
    7: "发生碰撞",
    8: "拖拽示教超速",
    9: "关节状态异常",
    10: "其他异常",
    11: "示教记录中",
    12: "示教执行中",
    13: "示教暂停",
    14: "主控 NTC 过温",
    15: "泄放电阻 NTC 过温",
}

CTRL_MODE_TEXT = {
    0: "待机",
    1: "CAN 指令控制",
    2: "示教模式",
    3: "以太网控制",
    4: "Wi-Fi 控制",
    5: "遥控模式",
    6: "联动示教输入",
    7: "离线轨迹",
}


def build_config(channel: str, bitrate: int, firmware: str) -> dict:
    return create_agx_arm_config(
        robot=ArmModel.PIPER_X,
        firmeware_version=firmware,
        interface="socketcan",
        channel=channel,
        bitrate=bitrate,
    )


def connect_and_resolve(channel: str, bitrate: int, firmware_override: str):
    """连接，必要时自动识别固件档位并重连。返回 (robot, software_version)。"""
    # 首次连接必须先给一个具体档位；未指定时用 default，读完固件后再自动切换。
    fw = firmware_override if firmware_override is not None else PiperFW.DEFAULT
    robot = AgxArmFactory.create_arm(build_config(channel, bitrate, fw))
    robot.connect()

    software_version = None
    deadline = time.monotonic() + 10.0
    while software_version is None:
        info = robot.get_firmware(timeout=2.0)
        if info is not None:
            software_version = info.get("software_version")
            print("固件信息：")
            for key in (
                "hardware_version",
                "software_version",
                "node_type",
                "production_date",
                "motor_ratio_and_batch",
                "node_number",
            ):
                print(f"  {key:<22}: {info.get(key)}")
            break
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"等待固件信息超时（channel={channel}）。请确认 CAN 已激活、接线正确。"
            )
        print("等待机械臂连接...")
        time.sleep(1.0)

    if firmware_override is None:
        try:
            resolved = resolve_firmware_profile(ArmModel.PIPER_X, software_version)
        except (TypeError, ValueError) as exc:
            print(f"[提示] 固件档位解析失败（{exc}），按 default 档位继续。")
            resolved = PiperFW.DEFAULT
        if resolved != PiperFW.DEFAULT:
            print(f"识别到固件 {software_version} -> 使用档位 {resolved}，重新连接...")
            robot.disconnect()
            robot = AgxArmFactory.create_arm(build_config(channel, bitrate, resolved))
            robot.connect()

    return robot, software_version


def fmt_bool(value) -> str:
    return "是" if bool(value) else "否"


def read_status(robot) -> list:
    """读取并打印状态，返回告警信息列表。"""
    warnings = []

    print("\n" + "=" * 64)
    print("整臂状态")
    print("=" * 64)
    # 反馈是周期上报的，重连后可能需要几百毫秒才会到位，先等一下。
    if not wait_feedback(robot, timeout=3.0):
        warnings.append("未能在超时时间内收到状态/关节反馈")
    status = robot.get_arm_status()
    if status is None:
        print("  [告警] 未获取到整臂状态")
        warnings.append("整臂状态为空")
        return warnings

    msg = status.msg
    arm_code = getattr(msg, "arm_status", None)
    ctrl_code = getattr(msg, "ctrl_mode", None)
    motion_code = getattr(msg, "motion_status", None)

    print(f"  控制模式   : {ctrl_code} ({CTRL_MODE_TEXT.get(ctrl_code, '未知')})")
    print(f"  机械臂状态 : {arm_code} ({ARM_STATUS_TEXT.get(arm_code, '未知')})")
    print(
        f"  运动状态   : {motion_code} "
        f"({'已到达目标' if motion_code == 0 else '未到达目标'})"
    )

    if ctrl_code == 2:
        warnings.append("机械臂当前处于示教(拖拽)模式，CAN 动作指令不会被接受")
        print("  [提示] 当前是示教模式，发动作前需先通过机械臂示教按键或官方上位机退出。")

    if arm_code not in (0, 11, 12, 13):
        warnings.append(f"整臂状态异常: arm_status={arm_code} {ARM_STATUS_TEXT.get(arm_code, '')}")

    err = getattr(msg, "err_status", None)
    if err is not None:
        for i in range(1, robot.joint_nums + 1):
            angle_limit = getattr(err, f"joint_{i}_angle_limit", False)
            comm_err = getattr(err, f"communication_status_joint_{i}", False)
            if angle_limit:
                warnings.append(f"关节 {i} 角度超限")
            if comm_err:
                warnings.append(f"关节 {i} 通信异常")
        print(
            "  角度超限   : "
            + ", ".join(
                f"J{i}={fmt_bool(getattr(err, f'joint_{i}_angle_limit', False))}"
                for i in range(1, robot.joint_nums + 1)
            )
        )
        print(
            "  通信异常   : "
            + ", ".join(
                f"J{i}={fmt_bool(getattr(err, f'communication_status_joint_{i}', False))}"
                for i in range(1, robot.joint_nums + 1)
            )
        )

    print("\n" + "=" * 64)
    print("关节角度 (rad)")
    print("=" * 64)
    joint = robot.get_joint_angles()
    if joint is not None:
        print("  " + "  ".join(f"J{i}: {v:+.4f}" for i, v in enumerate(joint.msg, 1)))
        print(f"  (反馈频率 {joint.hz:.1f} Hz)")
    else:
        warnings.append("关节角度为空")

    print("\n" + "=" * 64)
    print("法兰位姿 [x, y, z(m), roll, pitch, yaw(rad)]")
    print("=" * 64)
    pose = robot.get_flange_pose()
    if pose is not None:
        x, y, z, roll, pitch, yaw = pose.msg
        print(f"  x={x:.4f}  y={y:.4f}  z={z:.4f}")
        print(f"  roll={roll:.4f}  pitch={pitch:.4f}  yaw={yaw:.4f}")
    else:
        warnings.append("法兰位姿为空")

    print("\n" + "=" * 64)
    print("各关节驱动/电机状态")
    print("=" * 64)
    header = (
        "  关节 | 电压(V) | 驱动温(°C) | 电机温(°C) | "
        "电流(A) | 速度(rad/s) | 低压 | 过流 | 过温 | 碰撞 | 堵转 | 已使能"
    )
    print(header)
    for i in range(1, robot.joint_nums + 1):
        ds = robot.get_driver_states(i)
        ms = robot.get_motor_states(i)
        if ds is None or ms is None:
            warnings.append(f"关节 {i} 驱动/电机状态为空")
            print(f"   J{i:<3} | 未获取到数据")
            continue
        foc = ds.msg.foc_status
        flags = [
            getattr(foc, "voltage_too_low", False),
            getattr(foc, "driver_overcurrent", False),
            getattr(foc, "driver_overheating", False) or getattr(foc, "motor_overheating", False),
            getattr(foc, "collision_status", False),
            getattr(foc, "stall_status", False),
            getattr(foc, "driver_enable_status", False),
        ]
        if flags[0]:
            warnings.append(f"关节 {i} 电压过低")
        if flags[1]:
            warnings.append(f"关节 {i} 驱动过流")
        if flags[2]:
            warnings.append(f"关节 {i} 过温")
        if flags[3]:
            warnings.append(f"关节 {i} 检测到碰撞")
        if flags[4]:
            warnings.append(f"关节 {i} 检测到堵转")
        print(
            f"   J{i:<3} | {ds.msg.vol:>7.1f} | {ds.msg.foc_temp:>10.0f} | "
            f"{ds.msg.motor_temp:>10.0f} | {ms.msg.current:>7.2f} | "
            f"{ms.msg.velocity:>11.3f} | {fmt_bool(flags[0]):<4} | "
            f"{fmt_bool(flags[1]):<4} | {fmt_bool(flags[2]):<4} | "
            f"{fmt_bool(flags[3]):<4} | {fmt_bool(flags[4]):<4} | {fmt_bool(flags[5]):<4}"
        )

    return warnings


def wait_feedback(robot, timeout: float = 3.0, poll_interval: float = 0.1) -> bool:
    """等待整臂状态与关节角度反馈到位。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if robot.get_arm_status() is not None and robot.get_joint_angles() is not None:
            return True
        time.sleep(poll_interval)
    return False


def wait_motion_done(robot, timeout: float = 8.0, poll_interval: float = 0.05) -> bool:
    """等待运动完成（motion_status == 0）。"""
    start = time.monotonic()
    while True:
        status = robot.get_arm_status()
        if status is not None and getattr(status.msg, "motion_status", None) == 0:
            return True
        if time.monotonic() - start > timeout:
            return False
        time.sleep(poll_interval)


def run_move_test(robot, joint_index: int, delta: float, speed: int) -> list:
    """做一次小幅度单关节动作并回读验证，返回告警列表。"""
    warnings = []
    print("\n" + "=" * 64)
    print(f"动作测试：关节 {joint_index} 小幅度转动 {delta:.3f} rad")
    print("=" * 64)

    if not (1 <= joint_index <= robot.joint_nums):
        raise ValueError(f"关节编号应在 1~{robot.joint_nums} 之间")

    # 动作前先切到 CAN 指令控制模式并确认；仍处于示教模式则中止，不强行动作。
    print("切换到 CAN 指令控制模式...")
    robot.set_motion_mode(robot.OPTIONS.MOTION_MODE.J)
    robot.set_speed_percent(speed)
    time.sleep(0.5)
    status = robot.get_arm_status()
    ctrl = None if status is None else int(status.msg.ctrl_mode)
    print(f"  当前控制模式: {ctrl} ({CTRL_MODE_TEXT.get(ctrl, '未知')})")
    if ctrl == 2:
        warnings.append("机械臂处于示教模式，动作测试已中止")
        print("  [中止动作] 机械臂当前是示教(拖拽)模式，CAN 动作指令不会被接受。")
        print("  请通过机械臂上的示教按键或官方上位机软件退出示教模式后，再运行本测试。")
        return warnings
    if ctrl not in (0, 1):
        warnings.append(f"控制模式异常({ctrl})，动作测试已中止")
        print(f"  [中止动作] 当前控制模式 {ctrl} 不支持 CAN 动作，请切换到 CAN 指令控制模式。")
        return warnings

    print("使能电机...")
    if not robot.enable():
        warnings.append("电机使能失败（部分关节未使能）")
        print("  [告警] 使能失败，当前使能状态：", robot.get_joints_enable_status_list())
    time.sleep(0.5)

    current = robot.get_joint_angles()
    if current is None:
        warnings.append("无法读取初始关节角度，动作测试取消")
        return warnings
    start_angles = list(current.msg)
    print(f"  初始角度: {['%.4f' % v for v in start_angles]}")

    target = list(start_angles)
    target[joint_index - 1] += delta
    print(f"  目标角度: {['%.4f' % v for v in target]}")

    robot.set_speed_percent(speed)
    robot.move_j(target)
    if not wait_motion_done(robot):
        warnings.append("动作未在超时时间内完成")
        print("  [告警] 等待运动完成超时")
    else:
        print("  已到达目标位置")

    after = robot.get_joint_angles()
    if after is not None:
        moved = after.msg[joint_index - 1] - start_angles[joint_index - 1]
        print(f"  关节 {joint_index} 实际变化: {moved:+.4f} rad (期望 {delta:+.4f} rad)")
        if abs(abs(moved) - abs(delta)) > max(0.02, abs(delta) * 0.3):
            warnings.append(
                f"关节 {joint_index} 动作幅度异常：期望 {delta:.4f}，实际 {moved:.4f}"
            )
    else:
        warnings.append("动作后无法读取关节角度")

    print("返回初始位置...")
    robot.move_j(start_angles)
    if not wait_motion_done(robot):
        warnings.append("返回初始位置超时")
        print("  [告警] 返回初始位置超时")
    else:
        print("  已回到初始位置")

    return warnings


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Piper X 机械臂健康自检（socketcan）"
    )
    parser.add_argument("--channel", default="can0", help="CAN 通道名，默认 can0")
    parser.add_argument("--bitrate", type=int, default=1_000_000, help="波特率，默认 1000000")
    parser.add_argument(
        "--firmware",
        default=None,
        help="固件档位（default/v183/v188/v189），默认自动识别",
    )
    parser.add_argument("--joint", type=int, default=1, help="动作测试关节编号 1~6，默认 1")
    parser.add_argument("--delta", type=float, default=0.1, help="动作幅度(rad)，默认 0.1")
    parser.add_argument("--speed", type=int, default=20, help="动作速度百分比 1~100，默认 20")
    parser.add_argument("--no-move", action="store_true", help="只读状态，跳过动作测试")
    parser.add_argument("--yes", action="store_true", help="跳过动作前的回车确认")
    parser.add_argument("--disable-after", action="store_true", help="测试结束后失能电机")
    args = parser.parse_args()

    delta = min(max(args.delta, 0.02), 0.3)
    speed = min(max(args.speed, 5), 100)
    if delta != args.delta or speed != args.speed:
        print(f"[提示] 已把动作参数限制到安全范围：delta={delta:.3f} rad, speed={speed}%")

    robot = None
    try:
        print(f"连接 CAN：channel={args.channel}, bitrate={args.bitrate}")
        robot, software_version = connect_and_resolve(args.channel, args.bitrate, args.firmware)
        print(f"已连接，软件版本 {software_version}，关节数 {robot.joint_nums}")

        warnings = read_status(robot)

        if not args.no_move:
            if not args.yes:
                input("\n即将使能电机并做小幅动作，确认安全后按回车继续（Ctrl+C 退出）...")
            warnings += run_move_test(robot, args.joint, delta, speed)
        else:
            print("\n[提示] 已通过 --no-move 跳过动作测试")

        if args.disable_after:
            print("\n失能电机...")
            robot.disable()
        else:
            print("\n[提示] 保持使能状态（悬停不坠落）。确认支撑安全后可重新运行并加 --disable-after。")

        print("\n" + "=" * 64)
        if warnings:
            print("体检结论：发现以下告警，请逐项核对")
            for w in warnings:
                print(f"  - {w}")
        else:
            print("体检结论：状态正常，未发现明显异常")
        print("=" * 64)
        return 1 if warnings else 0

    except KeyboardInterrupt:
        print("\n用户中断，正在断开连接...")
        return 130
    except TimeoutError as exc:
        print(f"\n[错误] {exc}")
        print("请先激活 CAN：sudo ip link set <channel> up type can bitrate 1000000")
        return 2
    except Exception as exc:  # noqa: BLE001
        print(f"\n[错误] 连接或通信失败：{exc}")
        print("请检查：CAN 是否激活、波特率是否 1M、通道名是否正确、机械臂是否上电。")
        return 3
    finally:
        if robot is not None:
            try:
                robot.disconnect()
                print("已断开连接")
            except Exception:  # noqa: BLE001
                pass


if __name__ == "__main__":
    sys.exit(main())
