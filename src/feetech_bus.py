#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
轻量 Feetech STS3215 总线读取（只用 pyserial，不需要 LeRobot / scservo_sdk）。

用法：
    python3 feetech_bus.py --port /dev/ttyACM0 --scan
    python3 feetech_bus.py --port /dev/ttyACM0 --watch

STS3215 默认：ID 1~6，波特率 1000000，Present_Position 地址 56（2 字节）。
"""

import argparse
import os
import sys
import time

_DIST = "/usr/lib/python3/dist-packages"
if os.path.isdir(_DIST) and _DIST not in sys.path:
    sys.path.insert(0, _DIST)

try:
    import serial
except Exception as exc:  # noqa: BLE001
    print(f"[错误] 缺少 pyserial：{exc}（sudo apt install python3-serial）")
    raise


INST_PING = 0x01
INST_READ = 0x02
ADDR_PRESENT_POSITION = 56  # 2 bytes, little endian


class FeetechBus:
    def __init__(self, port, baud=1_000_000, timeout=0.05):
        self.port = port
        self.ser = serial.Serial(port, baudrate=baud, timeout=timeout)

    def _checksum(self, data: bytes) -> int:
        return (~sum(data)) & 0xFF

    def _read_status(self, expected_id: int, timeout: float = 0.05):
        deadline = time.monotonic() + timeout
        buf = bytearray()
        while time.monotonic() < deadline:
            chunk = self.ser.read(1)
            if not chunk:
                continue
            buf += chunk
            # 找 0xFF 0xFF 头
            while len(buf) >= 2 and not (buf[0] == 0xFF and buf[1] == 0xFF):
                del buf[0]
            if len(buf) < 4:
                continue
            length = buf[3]
            if length < 2 or length > 250:
                del buf[0]
                continue
            if len(buf) < 4 + length:
                continue
            frame = bytes(buf[:4 + length])
            sid, ln, status = frame[2], frame[3], frame[4]
            params = frame[5:3 + length]
            csum = frame[3 + length]
            if sid != expected_id:
                del buf[0]
                continue
            if self._checksum(bytes([sid, ln, status]) + params) != csum:
                del buf[0]
                continue
            return status, params
        return None

    def _txrx(self, servo_id: int, instruction: int, params: list, timeout: float = 0.05):
        length = len(params) + 2
        body = bytes([servo_id, length, instruction] + params)
        packet = b"\xFF\xFF" + body + bytes([self._checksum(body)])
        self.ser.reset_input_buffer()
        self.ser.write(packet)
        return self._read_status(servo_id, timeout=timeout)

    def ping(self, servo_id: int):
        return self._txrx(servo_id, INST_PING, [])

    def read_position(self, servo_id: int):
        """返回 0~4095 的原始位置，失败返回 None。"""
        res = self._txrx(servo_id, INST_READ, [ADDR_PRESENT_POSITION, 2])
        if res is None:
            return None
        status, params = res
        if len(params) < 2:
            return None
        return params[0] | (params[1] << 8)

    def read_positions(self, ids):
        return {sid: self.read_position(sid) for sid in ids}

    def close(self):
        try:
            self.ser.close()
        except Exception:  # noqa: BLE001
            pass


def scan(port, baud):
    bus = FeetechBus(port, baud)
    found = []
    for sid in range(0, 21):
        if bus.ping(sid) is not None:
            pos = bus.read_position(sid)
            found.append(sid)
            print(f"  找到舵机 ID={sid}  位置={pos}")
    if not found:
        print("未找到任何舵机：检查 5V 电源、3 针接线、波特率")
    bus.close()


def watch(port, baud):
    bus = FeetechBus(port, baud)
    try:
        while True:
            vals = bus.read_positions(range(1, 7))
            text = "  ".join(f"{sid}:{'--' if v is None else v}" for sid, v in vals.items())
            print("\r" + text.ljust(80), end="", flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n退出")
    finally:
        bus.close()


def main():
    parser = argparse.ArgumentParser(description="Feetech STS3215 总线读取")
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--baud", type=int, default=1_000_000)
    parser.add_argument("--scan", action="store_true")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()

    if args.scan:
        scan(args.port, args.baud)
    elif args.watch:
        watch(args.port, args.baud)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
