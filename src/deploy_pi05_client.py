#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
π0.5 部署客户端（在笔记本上运行，需要能访问 Piper X 的 CAN 和设备）。

流程：读两路相机 + Piper state -> 发给 GPU 服务器上的 serve_pi05.py -> 收到 7 维动作
      [J1..J6 rad, gripper mm] -> 限幅/限速后发 move_j / move_gripper_m。

用法：
    # 1) 先建立 SSH 隧道（另一个本地终端，保持运行）
    #    ssh -N -L 8080:127.0.0.1:8080 root@<服务器IP> -p <SSH端口>
    # 2) 先 dry-run 看模型输出是否合理（不动机械臂）
    python deploy_pi05_client.py --dry-run
    # 3) 真机执行
    python deploy_pi05_client.py --yes

参数：
    --max-joint-step  每周期关节目标最大变化（rad），默认 0.05
    --max-gripper-step 每周期夹爪最大变化（mm），默认 10
"""

import argparse
import os
import pickle
import socket
import struct
import sys
import threading
import time

sys.path.insert(0, "/usr/lib/python3/dist-packages")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np

from piper_x_check import connect_and_resolve, wait_feedback, wait_motion_done

HOME_POSE = [0.0, 0.6, -1.0, 0.0, 0.0, 0.0]


def recv_exact(sock, n):
    buf = b""
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def recv_msg(sock):
    hdr = recv_exact(sock, 4)
    if not hdr:
        raise ConnectionError("server closed connection")
    (n,) = struct.unpack(">I", hdr)
    data = recv_exact(sock, n)
    if data is None:
        raise ConnectionError("server closed connection")
    return pickle.loads(data)


def send_msg(sock, obj):
    data = pickle.dumps(obj)
    sock.sendall(struct.pack(">I", len(data)) + data)


def open_camera(idx, width=640, height=480, fps=30):
    cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(idx)
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except Exception:  # noqa: BLE001
        pass
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:  # noqa: BLE001
        pass
    return cap


def detect_cameras():
    base = "/sys/class/video4linux"
    cand = []
    if os.path.isdir(base):
        for entry in sorted(os.listdir(base)):
            if not entry.startswith("video"):
                continue
            try:
                name = open(os.path.join(base, entry, "name")).read().strip().lower()
            except OSError:
                continue
            if "dabai" in name or "dc1" in name:
                cand.append(int(entry[len("video"):]))
    usable = []
    for idx in cand:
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


class CameraReader(threading.Thread):
    """后台持续读相机，只保留最新一帧；读失败自动重开，避免推理耗时导致 V4L2 超时。"""

    def __init__(self, idx, width=640, height=480, fps=30):
        super().__init__(daemon=True)
        self.idx = idx
        self.width = width
        self.height = height
        self.fps = fps
        self.lock = threading.Lock()
        self.latest = None
        self.latest_t = 0.0
        self.stop = threading.Event()

    def _open(self):
        cap = cv2.VideoCapture(self.idx, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.idx)
        if not cap.isOpened():
            return None
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception:  # noqa: BLE001
            pass
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:  # noqa: BLE001
            pass
        if cap.get(cv2.CAP_PROP_FPS) < 24:
            cap.set(cv2.CAP_PROP_FPS, 15)
        return cap

    def run(self):
        cap = self._open()
        while not self.stop.is_set():
            if cap is None:
                time.sleep(0.5)
                cap = self._open()
                continue
            ok, frame = cap.read()
            if not ok:
                try:
                    cap.release()
                except Exception:  # noqa: BLE001
                    pass
                cap = None
                time.sleep(0.2)
                continue
            with self.lock:
                self.latest = frame.copy()  # BGR，encode JPEG 直接用
                self.latest_t = time.monotonic()
        if cap is not None:
            cap.release()

    def get(self, max_age=3.0):
        with self.lock:
            if self.latest is not None and time.monotonic() - self.latest_t < max_age:
                return self.latest.copy()
        return None


def main():
    parser = argparse.ArgumentParser(description="π0.5 部署客户端（笔记本）")
    parser.add_argument("--server", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--bitrate", type=int, default=1_000_000)
    parser.add_argument("--cam-left", type=int, default=None)
    parser.add_argument("--cam-right", type=int, default=None)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--task", default="pick the orange lock and place it in the box")
    parser.add_argument("--max-joint-step", type=float, default=0.05)
    parser.add_argument("--max-gripper-step", type=float, default=10.0)
    parser.add_argument("--jpeg-quality", type=int, default=80)
    parser.add_argument("--dry-run", action="store_true", help="只打印动作，不驱动机械臂")
    parser.add_argument("--yes", action="store_true", help="跳过回车确认")
    parser.add_argument("--home-on-exit", action="store_true",
                        help="退出前显式回到 HOME_POSE；默认保持当前位置且不失能")
    parser.add_argument("--no-gripper", action="store_true")
    args = parser.parse_args()

    # 1) 先连策略服务（不成功就不用连机械臂了）
    print(f"connecting policy server {args.server}:{args.port} ...")
    sock = socket.create_connection((args.server, args.port), timeout=10)
    sock.settimeout(30)
    print("policy server connected")

    # 2) 相机
    if args.cam_left is None or args.cam_right is None:
        auto = detect_cameras()
        if args.cam_left is None:
            args.cam_left = auto[0] if len(auto) > 0 else 2
        if args.cam_right is None:
            args.cam_right = auto[1] if len(auto) > 1 else 4
        print(f"[cameras] left={args.cam_left}, right={args.cam_right}")
    cam_l = CameraReader(args.cam_left)
    cam_r = CameraReader(args.cam_right)
    cam_l.start()
    cam_r.start()
    time.sleep(0.5)

    # 3) 机械臂
    arm, sw = connect_and_resolve(args.channel, args.bitrate, None)
    wait_feedback(arm, 3.0)
    arm.set_motion_mode(arm.OPTIONS.MOTION_MODE.J)
    arm.enable()
    d = time.monotonic() + 3.0
    while time.monotonic() < d and not all(arm.get_joints_enable_status_list()):
        time.sleep(0.2)
    print("Piper X connected, firmware:", sw, "enabled:", arm.get_joints_enable_status_list())

    lo, hi = [], []
    for i in range(1, 7):
        lim = arm.get_joint_angle_vel_limits(i)
        lo.append(lim.msg.min_angle_limit)
        hi.append(lim.msg.max_angle_limit)

    eff = None
    gripper_max_mm = 100.0
    if not args.no_gripper:
        try:
            eff = arm.init_effector(arm.OPTIONS.EFFECTOR.AGX_GRIPPER)
            p = eff.get_gripper_teaching_pendant_param(timeout=2.0)
            if p is not None and p.msg.max_range_config is not None:
                gripper_max_mm = float(p.msg.max_range_config) * 1000.0
            print(f"gripper initialized, max={gripper_max_mm:.0f}mm")
        except Exception as exc:  # noqa: BLE001
            print("[warn] gripper init failed:", exc)
            eff = None

    if not args.dry_run and not args.yes:
        input("确认周围安全（急停可用）后按回车开始执行策略... ")

    interval = 1.0 / max(1.0, args.fps)
    print("running. Ctrl+C 停止输出并保持当前位置（不失能、不回零）。")
    try:
        while True:
            t0 = time.monotonic()
            ja = arm.get_joint_angles()
            if ja is None:
                time.sleep(interval)
                continue

            grip_mm = 0.0
            if eff is not None:
                gs = eff.get_gripper_status()
                if gs is not None:
                    grip_mm = float(gs.msg.value) * 1000.0

            state = np.array(list(ja.msg) + [grip_mm], dtype=np.float32)
            bgr_l = cam_l.get()
            bgr_r = cam_r.get()
            if bgr_l is None or bgr_r is None:
                print(f"\r[camera] waiting for frame (left={bgr_l is not None}, right={bgr_r is not None})",
                      end="", flush=True)
                time.sleep(0.05)
                continue

            enc = [cv2.IMWRITE_JPEG_QUALITY, int(args.jpeg_quality)]
            jpg_l = cv2.imencode(".jpg", bgr_l, enc)[1].tobytes()
            jpg_r = cv2.imencode(".jpg", bgr_r, enc)[1].tobytes()
            t_req = time.monotonic()
            send_msg(sock, {"state": state, "left": jpg_l, "right": jpg_r, "task": args.task})
            resp = recv_msg(sock)
            rtt_ms = (time.monotonic() - t_req) * 1000.0
            action = np.asarray(resp["action"], dtype=np.float32).reshape(-1)
            if action.size < 7:
                print("\n[server] bad action shape:", action.shape)
                break

            if args.dry_run:
                print(f"\raction(cmd) J1..J6={np.round(action[:6],3)} grip={action[6]:.1f}mm "
                      f"| infer={resp.get('infer_s',0)*1000:.0f}ms rtt={rtt_ms:.0f}ms", end="", flush=True)
            else:
                cur = np.array(ja.msg, dtype=np.float32)
                cmd = []
                for i in range(6):
                    target = float(np.clip(action[i], lo[i], hi[i]))
                    delta = float(np.clip(target - cur[i], -args.max_joint_step, args.max_joint_step))
                    cmd.append(float(cur[i] + delta))
                arm.move_j(cmd)

                if eff is not None:
                    tg = float(np.clip(action[6], 0.0, gripper_max_mm))
                    dg = float(np.clip(tg - grip_mm, -args.max_gripper_step, args.max_gripper_step))
                    eff.move_gripper_m((grip_mm + dg) / 1000.0)

                if time.monotonic() - t0 > interval * 0.8:
                    pass
                print(f"\raction={np.round(action[:6],3)} grip={action[6]:.1f} "
                      f"lat={resp.get('infer_s',0)*1000:.0f}ms rtt={rtt_ms:.0f}ms", end="", flush=True)

            elapsed = time.monotonic() - t0
            if elapsed < interval:
                time.sleep(interval - elapsed)
    except KeyboardInterrupt:
        print("\nstopped by user")
    finally:
        if not args.dry_run and args.home_on_exit:
            try:
                print("\n[退出] 已指定 --home-on-exit，正在回到 HOME_POSE...")
                arm.move_j(HOME_POSE)
                wait_motion_done(arm, 10.0)
            except Exception:  # noqa: BLE001
                pass
        try:
            cam_l.stop.set()
            cam_r.stop.set()
            cam_l.join(timeout=1.0)
            cam_r.join(timeout=1.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            sock.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            arm.disconnect()
        except Exception:  # noqa: BLE001
            pass
        print("done（未发送失能/复位指令；机械臂保持使能悬停）")


if __name__ == "__main__":
    main()
