#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最简单的摇杆监听：动一下、按一下，就打印对应的 轴/键 编号。Ctrl+C 退出。"""

import glob
import os
import struct
import time


def main():
    paths = sorted(glob.glob("/dev/input/js*"))
    if not paths:
        print("未找到摇杆设备。请插入摇杆后重试（ls /dev/input/js*）。")
        return 1

    fds = []
    print("监听的设备：")
    for i, p in enumerate(paths):
        fd = os.open(p, os.O_RDONLY | os.O_NONBLOCK)
        fds.append(fd)
        print(f"  设备{i}: {p}")
    print("\n现在逐个操作：主摇杆左右/前后、你用来上下的那个轴、扳机和其它按键。")
    print("下面会实时打印对应的编号。Ctrl+C 退出。\n")

    bufs = [b"" for _ in fds]
    try:
        while True:
            for dev, fd in enumerate(fds):
                try:
                    data = os.read(fd, 64)
                except (BlockingIOError, OSError):
                    data = b""
                if not data:
                    continue
                bufs[dev] += data
                while len(bufs[dev]) >= 8:
                    _, value, etype, number = struct.unpack_from("<IhBB", bufs[dev], 0)
                    bufs[dev] = bufs[dev][8:]
                    init = bool(etype & 0x80)
                    etype &= 0x7F
                    if etype == 1:  # 按键
                        if not init:
                            print(f"[设备{dev}] 键 {number:>2}  {'按下' if value else '松开'}", flush=True)
                    elif etype == 2:  # 轴
                        if not init and abs(value) > 80:
                            print(f"[设备{dev}] 轴 {number:>2}  = {value / 32767.0:+.2f}", flush=True)
            time.sleep(0.01)
    except KeyboardInterrupt:
        print("\n退出")
    finally:
        for fd in fds:
            try:
                os.close(fd)
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
