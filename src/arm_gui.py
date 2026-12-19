#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Piper X 机械臂监控 + SO-101 遥操作 + π0.5 数据采集 GUI。

功能：
  - 实时关节角度 / 夹爪信息 / 整臂状态
  - 使能 / 失能 / 急停 / 归零
  - 每个关节 +/- 微调（未开遥操作时使用）
  - 主臂遥操作开关：SO-101 -> Piper X 实时映射
- π0.5 策略控制开关：远程策略 -> Piper X；关闭只暂停动作，不失能、不回零
  - π0.5 动作采集：开始/停止 episode，保存 state/action/双相机 mp4
  - 两路摄像头实时显示

运行：
    sudo ip link set can0 up type can bitrate 1000000
    /home/alaric/venv/bin/python src/arm_gui.py

π0.5：
  - 先在本机建立到 GPU 策略服务的 SSH 隧道（127.0.0.1:8080）
  - 在界面勾选“π0.5 策略控制”后才会发动作
  - 取消勾选/退出 GUI 只停止发动作，不失能、不复位、不自动回零

采集输出：data/datasets/pi05_raw/<task>/episode_XXXX/
"""

import argparse
from collections import deque
import json
import math
import os
import pickle
import queue
import socket
import struct
import sys
import threading
import time

_DIST = "/usr/lib/python3/dist-packages"
if os.path.isdir(_DIST) and _DIST not in sys.path:
    sys.path.insert(0, _DIST)

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from project_paths import CALIBRATION_FILE, POLICY_LOG_DIR, RAW_DATASET_ROOT  # noqa: E402

import tkinter as tk
from tkinter import messagebox, ttk

try:
    from PIL import Image, ImageTk
    _HAS_PIL = True
except Exception:  # noqa: BLE001
    Image = ImageTk = None
    _HAS_PIL = False

try:
    import cv2
    HAS_CV2 = True
except Exception:  # noqa: BLE001
    cv2 = None
    HAS_CV2 = False

try:
    import numpy as np
except Exception:  # noqa: BLE001
    np = None

from piper_x_check import connect_and_resolve, wait_feedback  # noqa: E402
from piper_mapping import JOINT_SIGNS  # noqa: E402
from collect_pi05 import EpisodeRecorder  # noqa: E402
from feetech_bus import FeetechBus  # noqa: E402
from so101_to_piper import (  # noqa: E402
    GRIPPER_ID,
    HOME_POSE,
    SERVO_TO_JOINT,
    clamp,
    oriented_limits,
    percent_to_oriented_deg,
    raw_to_percent,
)

ARM_STATUS_TEXT = {
    0: "正常", 1: "急停", 2: "无解", 3: "奇异点", 4: "目标角度超限",
    5: "关节通信异常", 6: "抱闸未释放", 7: "碰撞", 8: "示教超速",
    9: "关节状态异常", 10: "其他异常", 11: "示教记录", 12: "示教执行",
    13: "示教暂停", 14: "主控过温", 15: "电阻过温",
}


def to_photo(img):
    if ImageTk is not None:
        return ImageTk.PhotoImage(img)
    import base64
    import io
    buf = io.BytesIO()
    img.save(buf, format="PPM")
    return tk.PhotoImage(data=base64.b64encode(buf.getvalue()).decode("ascii"))


def read_joint_limits(arm):
    limits = []
    for i in range(1, arm.joint_nums + 1):
        lim = arm.get_joint_angle_vel_limits(i)
        if lim is not None:
            limits.append((lim.msg.min_angle_limit, lim.msg.max_angle_limit))
        else:
            limits.append((None, None))
    return limits


def list_video_devices():
    devs = []
    base = "/sys/class/video4linux"
    if not os.path.isdir(base):
        return devs
    for entry in sorted(os.listdir(base)):
        if not entry.startswith("video"):
            continue
        try:
            name = open(os.path.join(base, entry, "name")).read().strip()
        except OSError:
            name = ""
        devs.append((int(entry[len("video"):]), name))
    return devs


def auto_detect_arm_cameras(count: int = 2):
    if not HAS_CV2:
        return []
    candidates = [idx for idx, name in list_video_devices()
                  if "dabai" in name.lower() or "dc1" in name.lower()]
    usable = []
    for idx in candidates:
        try:
            cap = cv2.VideoCapture(idx, cv2.CAP_V4L2)
            if not cap.isOpened():
                continue
            ok1, _ = cap.read()
            ok2, _ = cap.read()
            cap.release()
            if ok1 and ok2:
                usable.append(idx)
                if len(usable) >= count:
                    break
        except Exception:  # noqa: BLE001
            continue
    return usable


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.command_lock = threading.RLock()
        self.joints = None
        self.joints_t = 0.0
        self.gripper_mm = None
        self.gripper_t = 0.0
        self.arm_status = None
        self.action_rad = None
        self.action_gripper_mm = None
        self.frame_l = None
        self.frame_l_t = 0.0
        self.frame_r = None
        self.frame_r_t = 0.0
        self.teleop_enabled = False
        self.leader_pct = None
        self.teleop_error = None
        self.policy_enabled = False
        self.policy_generation = 0
        self.policy_status = "未开启"
        self.policy_error = None
        self.policy_rtt_ms = None
        self.policy_rate_hz = None


class RobotReader(threading.Thread):
    def __init__(self, robot, effector, data_queue, shared):
        super().__init__(daemon=True)
        self.robot = robot
        self.effector = effector
        self.data_queue = data_queue
        self.shared = shared
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            packet = {}
            try:
                ja = self.robot.get_joint_angles()
                packet["joints"] = list(ja.msg) if ja is not None else None
                st = self.robot.get_arm_status()
                if st is not None:
                    packet["arm_status"] = int(st.msg.arm_status)
                if self.effector is not None:
                    gs = self.effector.get_gripper_status()
                    if gs is not None:
                        packet["gripper"] = (gs.msg.value, gs.msg.mode, gs.msg.force)
                now = time.monotonic()
                with self.shared.lock:
                    if packet.get("joints") is not None:
                        self.shared.joints = packet["joints"]
                        self.shared.joints_t = now
                    if "arm_status" in packet:
                        self.shared.arm_status = packet["arm_status"]
                    if "gripper" in packet:
                        self.shared.gripper_mm = float(packet["gripper"][0]) * 1000.0
                        self.shared.gripper_t = now
            except Exception as exc:  # noqa: BLE001
                packet["error"] = repr(exc)
            try:
                self.data_queue.put_nowait(packet)
            except queue.Full:
                pass
            time.sleep(0.03)


class CameraThread(threading.Thread):
    def __init__(self, cam_id, name, frame_queue, shared, frame_key, width=460, height=320):
        super().__init__(daemon=True)
        self.cam_id = cam_id
        self.name = name
        self.frame_queue = frame_queue
        self.shared = shared
        self.frame_key = frame_key
        self.width = width
        self.height = height
        self.stop = threading.Event()

    def _open(self):
        cap = cv2.VideoCapture(self.cam_id, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.cam_id)
        if not cap.isOpened():
            return None
        # 优先 MJPG 压缩格式，减少两路相机的 USB 带宽占用
        try:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        except Exception:  # noqa: BLE001
            pass
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        if cap.get(cv2.CAP_PROP_FPS) < 24:
            cap.set(cv2.CAP_PROP_FPS, 15)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:  # noqa: BLE001
            pass
        return cap

    def run(self):
        if not HAS_CV2 or not _HAS_PIL:
            self.frame_queue.put(("placeholder", "缺少 OpenCV / Pillow"))
            return
        cap = self._open()
        if cap is None:
            self.frame_queue.put(("placeholder", f"{self.name} 无法打开 /dev/video{self.cam_id}"))
            return
        failures = 0
        while not self.stop.is_set():
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures >= 5:
                    break
                time.sleep(0.5)
                cap.release()
                cap = self._open()
                if cap is None:
                    break
                continue
            failures = 0
            now = time.monotonic()
            with self.shared.lock:
                setattr(self.shared, self.frame_key, frame.copy())
                setattr(self.shared, f"{self.frame_key}_t", now)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb).resize((self.width, self.height), Image.LANCZOS)
            try:
                self.frame_queue.put_nowait(("frame", img))
            except queue.Full:
                pass
        cap.release()
        self.frame_queue.put(("placeholder", f"{self.name} 视频流断开"))


def _recv_exact(sock, count):
    data = bytearray()
    while len(data) < count:
        chunk = sock.recv(count - len(data))
        if not chunk:
            return None
        data.extend(chunk)
    return bytes(data)


def _recv_message(sock):
    header = _recv_exact(sock, 4)
    if header is None:
        raise ConnectionError("策略服务已断开")
    (size,) = struct.unpack(">I", header)
    if size > 32 * 1024 * 1024:
        raise ConnectionError(f"策略服务返回数据过大：{size} bytes")
    payload = _recv_exact(sock, size)
    if payload is None:
        raise ConnectionError("策略服务在返回动作时断开")
    return pickle.loads(payload)


def _send_message(sock, obj):
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sock.sendall(struct.pack(">I", len(payload)) + payload)


class PolicyThread(threading.Thread):
    """远程 π0.5 闭环控制。

    服务端一次返回多步动作；本线程在本地按目标频率执行。prefetch_steps=0 时
    严格等当前块执行完再推理；大于 0 时在缓冲区剩余少量动作时后台预取下一段。
    当前端旧服务只返回单步时仍可兼容运行。

    关闭策略时只停止发送动作并断开策略连接，不会调用机械臂的
    disable()/reset()/move_j(HOME_POSE)，因此电机继续保持使能悬停。
    """

    def __init__(self, robot, effector, shared, joint_limits, gripper_max_m,
                 host="127.0.0.1", port=8080, task="pick the orange lock and place it in the box",
                 jpeg_quality=80, max_joint_step=0.05, max_gripper_step_mm=10.0,
                 max_data_age=1.0, socket_timeout=15.0, control_rate=30.0,
                 execution_steps=10, prefetch_steps=9):
        super().__init__(daemon=True)
        self.robot = robot
        self.effector = effector
        self.shared = shared
        self.joint_limits = joint_limits
        self.gripper_max_mm = float(gripper_max_m) * 1000.0
        self.host = host
        self.port = int(port)
        self.task = task
        self.jpeg_quality = int(clamp(float(jpeg_quality), 30.0, 95.0))
        self.max_joint_step = max(0.001, float(max_joint_step))
        self.max_gripper_step_mm = max(0.1, float(max_gripper_step_mm))
        self.max_data_age = max(0.2, float(max_data_age))
        self.socket_timeout = max(2.0, float(socket_timeout))
        self.control_rate = clamp(float(control_rate), 5.0, 60.0)
        self.control_period = 1.0 / self.control_rate
        self.execution_steps = int(clamp(float(execution_steps), 1.0, 100.0))
        self.prefetch_steps = int(clamp(
            float(prefetch_steps), 0.0, max(0.0, self.execution_steps - 1.0)))
        self.stop = threading.Event()
        self._sock = None
        self._sock_lock = threading.Lock()
        self._actions = deque()
        self._buffer_lock = threading.Lock()
        self._buffer_cv = threading.Condition(self._buffer_lock)
        self._request_event = threading.Event()
        self._request_inflight = False
        self._network_thread = None
        self._log_dir = str(POLICY_LOG_DIR)
        self._log_generation = None
        self._log_path = None

    def set_enabled(self, enabled):
        """由 GUI 线程调用；切换代次可让已经发出的迟到推理结果失效。"""
        enabled = bool(enabled)
        with self.shared.command_lock:
            self.shared.policy_generation += 1
            self.shared.policy_enabled = enabled
            self.shared.policy_rtt_ms = None
            self.shared.policy_rate_hz = None
            if enabled:
                self.shared.policy_error = None
                self.shared.policy_status = "正在连接策略服务..."
            else:
                self.shared.policy_error = None
                self.shared.policy_status = "已暂停（保持使能）"
        with self._buffer_cv:
            self._actions.clear()
            if enabled:
                self._request_event.set()
            else:
                self._request_event.clear()
            self._buffer_cv.notify_all()
        if not enabled:
            # 立即打断可能阻塞在 recv() 的请求；线程随后不会发送动作。
            self.close_connection()

    def close_connection(self):
        with self._sock_lock:
            sock = self._sock
            self._sock = None
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                sock.close()
            except OSError:
                pass

    def _get_socket(self, generation):
        with self._sock_lock:
            if self._sock is not None:
                return self._sock
        # 连接阶段不持有 socket 锁，保证用户取消勾选时 GUI 不会被 connect 卡住。
        sock = socket.create_connection(
            (self.host, self.port), timeout=min(self.socket_timeout, 3.0))
        sock.settimeout(self.socket_timeout)
        with self.shared.command_lock:
            current = (self.shared.policy_enabled
                       and self.shared.policy_generation == generation
                       and not self.stop.is_set())
            if not current:
                sock.close()
                return None
            with self._sock_lock:
                if self._sock is None:
                    self._sock = sock
                    return sock
                sock.close()
                return self._sock

    def _set_status(self, generation, text):
        with self.shared.lock:
            if (self.shared.policy_enabled
                    and self.shared.policy_generation == generation):
                self.shared.policy_status = text

    def _fail(self, generation, message):
        """停止策略输出但绝不失能、复位或回零。"""
        changed = False
        with self.shared.command_lock:
            if (self.shared.policy_generation == generation
                    and self.shared.policy_enabled):
                self.shared.policy_enabled = False
                self.shared.policy_generation += 1
                self.shared.policy_error = str(message)
                self.shared.policy_status = "已停止（保持使能）"
                self.shared.policy_rtt_ms = None
                self.shared.policy_rate_hz = None
                changed = True
        self.close_connection()
        with self._buffer_cv:
            self._actions.clear()
            self._buffer_cv.notify_all()
        if changed:
            # 终端也留一条完整错误，避免 GUI 状态栏截断后无法定位。
            print(f"[策略] 已停止输出（保持使能）：{message}", flush=True)
        return changed

    def _write_policy_log(self, generation, chunk_meta, action, commands,
                          current, gripper_cmd_mm, current_grip):
        """记录原始动作、实际下发、反馈和时延，便于复现抖动/为何够不到物体。"""
        try:
            if self._log_generation != generation:
                os.makedirs(self._log_dir, exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime())
                self._log_path = os.path.join(self._log_dir, f"policy_{stamp}.jsonl")
                self._log_generation = generation
                print(f"[策略] 本次动作日志：{self._log_path}", flush=True)
            record = {
                "wall_time": time.time(),
                "request_monotonic": chunk_meta["request_t"],
                "rtt_ms": chunk_meta["rtt_ms"],
                "action_age_ms": (time.monotonic() - chunk_meta["request_t"]) * 1000.0,
                "infer_ms": chunk_meta["infer_ms"],
                "action_raw": [float(x) for x in action[:7]],
                "action_cmd": [float(x) for x in commands],
                "gripper_cmd_mm": None if gripper_cmd_mm is None else float(gripper_cmd_mm),
                "state_feedback": [float(x) for x in current],
                "gripper_feedback_mm": None if current_grip is None else float(current_grip),
            }
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as exc:  # noqa: BLE001
            # 日志失败不能反过来中断机械臂当前控制。
            print(f"[策略] 日志写入失败（不影响控制）：{exc}", flush=True)

    def _still_current(self, generation):
        with self.shared.command_lock:
            return (self.shared.policy_enabled
                    and self.shared.policy_generation == generation
                    and not self.stop.is_set())

    def _build_observation(self, generation):
        now = time.monotonic()
        with self.shared.lock:
            joints = None if self.shared.joints is None else list(self.shared.joints)
            joints_t = self.shared.joints_t
            gripper_mm = self.shared.gripper_mm
            arm_status = self.shared.arm_status
            frame_l = None if self.shared.frame_l is None else self.shared.frame_l.copy()
            frame_r = None if self.shared.frame_r is None else self.shared.frame_r.copy()
            frame_l_t = self.shared.frame_l_t
            frame_r_t = self.shared.frame_r_t

        missing = []
        if joints is None or len(joints) != 6 or now - joints_t > self.max_data_age:
            missing.append("关节状态")
        if arm_status is None:
            missing.append("整臂状态")
        if frame_l is None or now - frame_l_t > self.max_data_age:
            missing.append("左相机")
        if frame_r is None or now - frame_r_t > self.max_data_age:
            missing.append("右相机")
        if missing:
            self._set_status(generation, "等待数据：" + "、".join(missing))
            return None
        if arm_status != 0:
            self._fail(generation, f"整臂状态异常({arm_status})，策略已停止")
            return None
        try:
            enc = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
            ok_l, buf_l = cv2.imencode(".jpg", frame_l, enc)
            ok_r, buf_r = cv2.imencode(".jpg", frame_r, enc)
            if not ok_l or not ok_r:
                raise RuntimeError("相机图像 JPEG 编码失败")
            return {
                "state": np.asarray(joints + [
                    gripper_mm if gripper_mm is not None else 0.0], dtype=np.float32),
                "left": buf_l.tobytes(),
                "right": buf_r.tobytes(),
                "task": self.task,
                "chunk_steps": self.execution_steps,
            }
        except Exception as exc:  # noqa: BLE001
            self._fail(generation, f"准备策略输入失败：{exc}")
            return None

    def _parse_actions(self, response):
        if "actions" in response:
            actions = np.asarray(response["actions"], dtype=np.float32)
            if actions.ndim == 1:
                actions = actions.reshape(1, -1)
            actions = actions.reshape(actions.shape[0], -1)[:, :7]
        else:
            actions = np.asarray(response["action"], dtype=np.float32).reshape(1, -1)[:, :7]
        if actions.ndim != 2 or actions.shape[0] < 1 or actions.shape[1] < 7:
            raise ValueError(f"动作块维度非法：{actions.shape}")
        actions = actions[:self.execution_steps]
        if not np.isfinite(actions).all():
            raise ValueError("动作块包含 NaN 或 Inf")
        return actions

    def _network_loop(self):
        """唯一网络线程：按需预取动作块，旧服务器单步响应也可兼容。"""
        while not self.stop.is_set():
            if not self._request_event.wait(0.05):
                continue
            self._request_event.clear()
            if not self._still_current(self.shared.policy_generation):
                continue
            with self.shared.command_lock:
                if not self.shared.policy_enabled:
                    continue
                generation = self.shared.policy_generation
            with self._buffer_cv:
                if self._request_inflight or len(self._actions) > self.prefetch_steps:
                    continue
                self._request_inflight = True

            try:
                obs = self._build_observation(generation)
                if obs is None:
                    continue
                sock = self._get_socket(generation)
                if sock is None:
                    continue
                self._set_status(
                    generation,
                    f"预取动作块（{self.execution_steps} 步）...")
                request_t = time.monotonic()
                _send_message(sock, obs)
                response = _recv_message(sock)
                rtt_ms = (time.monotonic() - request_t) * 1000.0
                if not self._still_current(generation):
                    continue
                actions = self._parse_actions(response)
                meta = {
                    "request_t": request_t,
                    "rtt_ms": rtt_ms,
                    "infer_ms": float(response.get("infer_s", 0.0)) * 1000.0,
                    "generation": generation,
                }
                with self._buffer_cv:
                    if self._still_current(generation):
                        for action in actions:
                            self._actions.append({
                                "action": action.copy(),
                                "meta": meta,
                                "generation": generation,
                            })
                    self._buffer_cv.notify_all()
            except (OSError, ConnectionError, EOFError, pickle.PickleError,
                    ValueError, KeyError, TypeError) as exc:
                self.close_connection()
                if self._still_current(generation):
                    if isinstance(exc, ConnectionRefusedError) or getattr(exc, "errno", None) == 111:
                        message = (
                            "策略服务连接失败：本机 8080 未监听。"
                            "请关闭 GUI 后运行 armpi，或另开终端建立 SSH 策略隧道")
                    else:
                        message = f"策略服务连接失败：{exc}"
                    self._fail(generation, message)
            except Exception as exc:  # noqa: BLE001
                self.close_connection()
                if self._still_current(generation):
                    self._fail(generation, f"策略服务响应异常：{exc}")
            finally:
                with self._buffer_cv:
                    self._request_inflight = False
                    self._buffer_cv.notify_all()

    def run(self):
        self._network_thread = threading.Thread(
            target=self._network_loop, name="pi05-policy-network", daemon=True)
        self._network_thread.start()
        active_generation = None
        next_deadline = 0.0
        last_exec_t = None
        rate_ema = None
        last_enable_check = 0.0

        while not self.stop.is_set():
            with self.shared.command_lock:
                enabled = self.shared.policy_enabled
                generation = self.shared.policy_generation
            if not enabled:
                if active_generation is not None:
                    with self._buffer_cv:
                        self._actions.clear()
                        self._request_event.clear()
                        self._buffer_cv.notify_all()
                    active_generation = None
                if self._sock is not None:
                    self.close_connection()
                time.sleep(0.02)
                continue

            now = time.monotonic()
            if generation != active_generation:
                with self._buffer_cv:
                    self._actions.clear()
                    self._request_event.clear()
                active_generation = generation
                next_deadline = now
                last_exec_t = None
                rate_ema = None
                last_enable_check = 0.0

            record = None
            with self._buffer_cv:
                if len(self._actions) <= self.prefetch_steps and not self._request_inflight:
                    self._request_event.set()
                if not self._actions:
                    self._set_status(
                        generation,
                        "等待下一段动作..." if self._request_inflight
                        else "正在请求动作块...")
                    self._buffer_cv.wait(0.01)
                    continue
                if now < next_deadline:
                    self._buffer_cv.wait(min(next_deadline - now, 0.02))
                    continue
                record = self._actions.popleft()
                if (self.prefetch_steps > 0
                        and len(self._actions) <= self.prefetch_steps
                        and not self._request_inflight):
                    self._request_event.set()

            if record["generation"] != generation or not self._still_current(generation):
                continue
            action = record["action"]
            chunk_meta = record["meta"]
            now = time.monotonic()
            with self.shared.lock:
                current = None if self.shared.joints is None else list(self.shared.joints)
                current_t = self.shared.joints_t
                current_grip = self.shared.gripper_mm
                current_status = self.shared.arm_status
            if (current is None or len(current) != 6
                    or now - current_t > self.max_data_age):
                self._set_status(generation, "等待最新关节反馈...")
                continue
            if current_status != 0:
                self._fail(generation, f"整臂状态异常({current_status})，策略已停止")
                continue
            if now - last_enable_check >= 0.2:
                try:
                    enabled_now = self.robot.get_joints_enable_status_list()
                    if not enabled_now or not all(enabled_now):
                        raise RuntimeError(f"关节未全部使能：{enabled_now}")
                    last_enable_check = now
                except Exception as exc:  # noqa: BLE001
                    self._fail(generation, f"使能状态检查失败：{exc}")
                    continue

            commands = []
            for i in range(6):
                target = float(action[i])
                lo, hi = self.joint_limits[i]
                if lo is not None:
                    target = max(float(lo), target)
                if hi is not None:
                    target = min(float(hi), target)
                delta = clamp(target - float(current[i]),
                              -self.max_joint_step, self.max_joint_step)
                commands.append(float(current[i]) + delta)

            gripper_cmd_mm = None
            if self.effector is not None:
                cur_grip = float(current_grip) if current_grip is not None else 0.0
                target_grip = clamp(float(action[6]), 0.0, self.gripper_max_mm)
                delta_grip = clamp(target_grip - cur_grip,
                                   -self.max_gripper_step_mm, self.max_gripper_step_mm)
                gripper_cmd_mm = clamp(cur_grip + delta_grip, 0.0, self.gripper_max_mm)

            try:
                with self.shared.command_lock:
                    if not (self.shared.policy_enabled
                            and self.shared.policy_generation == generation
                            and not self.stop.is_set()):
                        continue
                    self.robot.move_j(commands)
                    if self.effector is not None and gripper_cmd_mm is not None:
                        self.effector.move_gripper_m(gripper_cmd_mm / 1000.0)
                    self._write_policy_log(
                        generation, chunk_meta, action, commands,
                        current, gripper_cmd_mm, current_grip)
                    if last_exec_t is not None:
                        instant = 1.0 / max(time.monotonic() - last_exec_t, 1e-6)
                        rate_ema = instant if rate_ema is None else rate_ema * 0.9 + instant * 0.1
                    last_exec_t = time.monotonic()
                    with self.shared.lock:
                        self.shared.action_rad = list(commands)
                        if gripper_cmd_mm is not None:
                            self.shared.action_gripper_mm = gripper_cmd_mm
                        self.shared.policy_rtt_ms = chunk_meta["rtt_ms"]
                        self.shared.policy_rate_hz = rate_ema
                        self.shared.policy_status = "运行中"
                        self.shared.policy_error = None
                next_deadline = next_deadline + self.control_period
                if next_deadline < time.monotonic():
                    next_deadline = time.monotonic() + self.control_period
            except Exception as exc:  # noqa: BLE001
                self._fail(generation, f"发送策略动作失败：{exc}")

        self.close_connection()


class TeleopThread(threading.Thread):
    """SO-101 主臂 -> Piper X 从臂 遥操作。"""

    def __init__(self, bus, calib, arm, effector, shared, hw_min, hw_max, omins, omaxs, gripper_max_m):
        super().__init__(daemon=True)
        self.bus = bus
        self.calib = calib
        self.arm = arm
        self.effector = effector
        self.shared = shared
        self.hw_min = hw_min
        self.hw_max = hw_max
        self.omins = omins
        self.omaxs = omaxs
        self.gripper_max_m = gripper_max_m
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            with self.shared.command_lock:
                teleop_on = self.shared.teleop_enabled and not self.shared.policy_enabled
            if self.bus is None or not teleop_on:
                time.sleep(0.05)
                continue
            try:
                raw = self.bus.read_positions(range(1, 7))
                pct = {sid: raw_to_percent(raw.get(sid), self.calib.get(str(sid))) for sid in range(1, 7)}
                with self.shared.command_lock:
                    if not self.shared.teleop_enabled or self.shared.policy_enabled:
                        continue
                    with self.shared.lock:
                        status = self.shared.arm_status
                    if status != 0:
                        with self.shared.lock:
                            self.shared.teleop_error = f"整臂状态异常({status})，遥操作暂停"
                        time.sleep(0.05)
                        continue
                    ja = self.arm.get_joint_angles()
                    if ja is None:
                        time.sleep(0.03)
                        continue
                    target_rad = []
                    for idx in range(6):
                        sid = next((s for s, j in SERVO_TO_JOINT.items() if j == idx), None)
                        if sid is not None and pct.get(sid) is not None:
                            od = percent_to_oriented_deg(pct[sid], idx, self.omins, self.omaxs)
                            hd = od * JOINT_SIGNS[idx]
                        else:
                            hd = math.degrees(ja.msg[idx])
                        hd = clamp(hd, self.hw_min[idx], self.hw_max[idx])
                        target_rad.append(math.radians(hd))
                    self.arm.move_j(target_rad)

                    gripper_mm = None
                    if self.effector is not None and pct.get(GRIPPER_ID) is not None:
                        p = clamp(pct[GRIPPER_ID], 0.0, 100.0)
                        gripper_mm = self.gripper_max_m * 1000.0 * p / 100.0
                        self.effector.move_gripper_m(gripper_mm / 1000.0)
                    with self.shared.lock:
                        self.shared.action_rad = target_rad
                        self.shared.action_gripper_mm = gripper_mm
                        self.shared.leader_pct = pct
                        self.shared.teleop_error = None
            except Exception as exc:  # noqa: BLE001
                with self.shared.lock:
                    self.shared.teleop_error = repr(exc)
            time.sleep(0.033)


class RecorderThread(threading.Thread):
    """按固定帧率从 SharedState 采样并写入 EpisodeRecorder。"""

    def __init__(self, recorder, shared, fps):
        super().__init__(daemon=True)
        self.recorder = recorder
        self.shared = shared
        self.fps = fps
        self.want_record = threading.Event()
        self.stop = threading.Event()

    def toggle(self):
        if self.want_record.is_set():
            self.want_record.clear()
        else:
            self.want_record.set()

    def run(self):
        interval = 1.0 / max(1, self.fps)
        while not self.stop.is_set():
            t0 = time.monotonic()
            if self.want_record.is_set() and not self.recorder.recording:
                self.recorder.start()
            elif not self.want_record.is_set() and self.recorder.recording:
                self.recorder.stop()

            if self.recorder.recording:
                with self.shared.lock:
                    joints = list(self.shared.joints) if self.shared.joints is not None else None
                    gm = self.shared.gripper_mm
                    act = list(self.shared.action_rad) if self.shared.action_rad is not None else None
                    ag = self.shared.action_gripper_mm
                    fl = None if self.shared.frame_l is None else self.shared.frame_l.copy()
                    fr = None if self.shared.frame_r is None else self.shared.frame_r.copy()
                if joints is not None:
                    state = joints + [gm if gm is not None else 0.0]
                    action = (act if act is not None else joints) + [
                        ag if ag is not None else (gm if gm is not None else 0.0)]
                    w, h = self.recorder.width, self.recorder.height
                    if fl is not None and (fl.shape[1], fl.shape[0]) != (w, h):
                        fl = cv2.resize(fl, (w, h))
                    if fr is not None and (fr.shape[1], fr.shape[0]) != (w, h):
                        fr = cv2.resize(fr, (w, h))
                    self.recorder.add(
                        np.asarray(state, dtype=np.float32),
                        np.asarray(action, dtype=np.float32),
                        time.monotonic(), fl, fr)

            elapsed = time.monotonic() - t0
            if elapsed < interval:
                time.sleep(interval - elapsed)


class ArmGUI:
    def __init__(self, root, robot, effector, joint_limits, cam0, cam1,
                 shared, teleop_thread, policy_thread, recorder_thread, recorder,
                 gripper_max=0.07):
        self.root = root
        self.robot = robot
        self.effector = effector
        self.joint_limits = joint_limits
        self.shared = shared
        self.teleop_thread = teleop_thread
        self.policy_thread = policy_thread
        self.recorder_thread = recorder_thread
        self.recorder = recorder
        self.gripper_last_send = 0.0
        self.last_arm_status = None
        self.last_read_error = None

        self.data_queue = queue.Queue(maxsize=8)
        self.cam0_queue = queue.Queue(maxsize=2)
        self.cam1_queue = queue.Queue(maxsize=2)

        self.reader = RobotReader(robot, effector, self.data_queue, shared)
        self.cam0_thread = CameraThread(cam0, "左摄像头", self.cam0_queue, shared, "frame_l")
        self.cam1_thread = CameraThread(cam1, "右摄像头", self.cam1_queue, shared, "frame_r")

        self.joint_vars = []
        self.step_var = tk.DoubleVar(value=0.02)
        self.gripper_var = tk.StringVar(value="开度: -- mm | 模式: -- | 力: -- N")
        self.status_var = tk.StringVar(value="状态: 连接中...")
        self.firmware_var = tk.StringVar(value="固件: --")
        self.record_var = tk.StringVar(value="采集状态: 未开始")
        self.count_var = tk.StringVar(value="样本: 0")
        self.teleop_var = tk.BooleanVar(value=False)
        self.policy_var = tk.BooleanVar(value=False)

        self.photo0 = None
        self.photo1 = None
        self.gripper_max = gripper_max

        self._build_ui()
        self.reader.start()
        self.cam0_thread.start()
        self.cam1_thread.start()
        self.teleop_thread.start()
        self.policy_thread.start()
        self.recorder_thread.start()
        self.root.protocol("WM_DELETE_WINDOW", self._close_requested)
        self.root.after(50, self._update)

    # ---------------- UI ----------------
    def _build_ui(self):
        self.root.title("Piper X 监控 + SO-101 遥操作 + π0.5 控制/采集")
        self.root.geometry("1280x860")

        top = ttk.Frame(self.root, padding=8)
        top.pack(fill="x")
        for text, cmd in (("使能", self.cmd_enable), ("失能", self.cmd_disable),
                          ("急停", self.cmd_estop), ("恢复急停", self.cmd_recover_estop),
                          ("归零", self.cmd_home),
                          ("清错", self.cmd_clear_error)):
            ttk.Button(top, text=text, command=cmd, width=10).pack(side="left", padx=3)
        ttk.Separator(top, orient="vertical").pack(side="left", fill="y", padx=8)
        ttk.Label(top, textvariable=self.status_var).pack(side="left", padx=6)
        ttk.Label(top, textvariable=self.firmware_var).pack(side="left", padx=6)
        ttk.Checkbutton(top, text="主臂遥操作(SO-101)", variable=self.teleop_var,
                        command=self.toggle_teleop).pack(side="right", padx=6)
        ttk.Checkbutton(top, text="π0.5 策略控制", variable=self.policy_var,
                        command=self.toggle_policy).pack(side="right", padx=6)

        camrow = ttk.Frame(self.root, padding=6)
        camrow.pack(fill="both", expand=True)
        self.cam0_label = tk.Label(camrow, bg="black", fg="white", text="左摄像头", width=52, height=16)
        self.cam0_label.pack(side="left", fill="both", expand=True, padx=3)
        self.cam1_label = tk.Label(camrow, bg="black", fg="white", text="右摄像头", width=52, height=16)
        self.cam1_label.pack(side="left", fill="both", expand=True, padx=3)

        bottom = ttk.Frame(self.root, padding=8)
        bottom.pack(fill="x")

        # 角度微调
        adj = ttk.LabelFrame(bottom, text="关节角度微调（策略/遥操作关闭时可用）", padding=6)
        adj.pack(side="left", fill="both", expand=True, padx=3)
        ttk.Label(adj, text="步长(rad):").grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Spinbox(adj, from_=0.001, to=0.5, increment=0.005, width=8,
                    textvariable=self.step_var, format="%.3f").grid(row=0, column=2, columnspan=2, sticky="w")
        for i in range(6):
            var = tk.StringVar(value=f"J{i + 1}: --")
            self.joint_vars.append(var)
            ttk.Label(adj, textvariable=var, width=11, anchor="e").grid(row=i + 1, column=0, sticky="e", pady=2)
            ttk.Button(adj, text="−", width=3, command=lambda idx=i: self.cmd_nudge(idx, -1)).grid(
                row=i + 1, column=1, padx=2)
            ttk.Button(adj, text="＋", width=3, command=lambda idx=i: self.cmd_nudge(idx, +1)).grid(
                row=i + 1, column=2, padx=2)

        ttk.Separator(bottom, orient="vertical").pack(side="left", fill="y", padx=6)

        # 夹爪
        grip = ttk.LabelFrame(bottom, text="夹爪", padding=6)
        grip.pack(side="left", fill="both", expand=True, padx=3)
        ttk.Label(grip, textvariable=self.gripper_var, font=("", 11)).pack(anchor="w", pady=4)
        max_mm = int(round(self.gripper_max * 1000))
        self.gripper_slider_var = tk.DoubleVar(value=0.0)
        ttk.Label(grip, text=f"开度控制 (0 ~ {max_mm} mm)").pack(anchor="w")
        self.gripper_scale = ttk.Scale(grip, from_=0, to=max_mm, orient="horizontal", length=200,
                                       variable=self.gripper_slider_var, command=self.cmd_gripper_set)
        self.gripper_scale.pack(anchor="w", pady=2)
        self.gripper_scale.bind("<ButtonRelease-1>", self.cmd_gripper_release)
        gbtn = ttk.Frame(grip)
        gbtn.pack(anchor="w")
        ttk.Button(gbtn, text="打开", command=self.cmd_gripper_open, width=7).pack(side="left", padx=2)
        ttk.Button(gbtn, text="闭合", command=self.cmd_gripper_close, width=7).pack(side="left", padx=2)

        ttk.Separator(bottom, orient="vertical").pack(side="left", fill="y", padx=6)

        # π0.5 采集
        rec = ttk.LabelFrame(bottom, text="π0.5 数据采集", padding=6)
        rec.pack(side="left", fill="both", expand=True, padx=3)
        ttk.Label(rec, text="任务名:").grid(row=0, column=0, sticky="w")
        self.task_var = tk.StringVar(value="pick the orange lock and place it in the box")
        ttk.Entry(rec, textvariable=self.task_var, width=22).grid(row=0, column=1, sticky="w", pady=2)
        self.rec_button = ttk.Button(rec, text="开始采集", command=self.toggle_record, width=14)
        self.rec_button.grid(row=1, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Label(rec, textvariable=self.record_var).grid(row=2, column=0, columnspan=2, sticky="w")
        ttk.Label(rec, textvariable=self.count_var).grid(row=3, column=0, columnspan=2, sticky="w")
        ttk.Label(rec, text="保存 state(7) + action(7) + 双相机 mp4").grid(
            row=4, column=0, columnspan=2, sticky="w")

    # ---------------- 按键 ----------------
    def toggle_teleop(self):
        enabled = bool(self.teleop_var.get())
        if enabled and self.teleop_thread.bus is None:
            self.teleop_var.set(False)
            messagebox.showwarning(
                "遥操作不可用", "SO-101 主臂未连接，检查 /dev/ttyACM0 和标定文件。")
            return
        if enabled:
            self.policy_var.set(False)
            self.policy_thread.set_enabled(False)
            with self.shared.command_lock:
                self.shared.teleop_enabled = True
                self.shared.teleop_error = None
            self.status_var.set("状态: 主臂遥操作已开启")
        else:
            with self.shared.command_lock:
                self.shared.teleop_enabled = False
            self.status_var.set("状态: 主臂遥操作已关闭")

    def toggle_policy(self):
        enabled = bool(self.policy_var.get())
        if not enabled:
            self.policy_thread.set_enabled(False)
            with self.shared.command_lock:
                self.shared.teleop_enabled = False
            self.teleop_var.set(False)
            self.status_var.set("状态: π0.5 已暂停，机械臂保持使能")
            return

        # 一旦用户尝试切换，先暂停正在运行的遥操作；若后面校验/确认取消，
        # 保持全部远程控制关闭，比在弹窗期间继续运动更安全。
        with self.shared.command_lock:
            self.shared.teleop_enabled = False
        self.teleop_var.set(False)

        now = time.monotonic()
        with self.shared.lock:
            fl_ok = self.shared.frame_l is not None and now - self.shared.frame_l_t <= 1.0
            fr_ok = self.shared.frame_r is not None and now - self.shared.frame_r_t <= 1.0
            arm_status = self.shared.arm_status
        if not (fl_ok and fr_ok):
            self.policy_var.set(False)
            messagebox.showwarning("策略未开启", "至少一路相机没有新画面，请先检查摄像头。")
            return
        if arm_status != 0:
            self.policy_var.set(False)
            messagebox.showwarning(
                "策略未开启", f"当前整臂状态为 {arm_status}，请先处理异常，不能用策略带病运行。")
            return
        try:
            enable_status = self.robot.get_joints_enable_status_list()
        except Exception as exc:  # noqa: BLE001
            self.policy_var.set(False)
            messagebox.showerror("策略未开启", f"无法读取关节使能状态：{exc}")
            return
        if not enable_status or not all(enable_status):
            self.policy_var.set(False)
            messagebox.showwarning(
                "策略未开启", f"6 个关节未全部使能：{enable_status}\n请先点“使能”或“清错”。")
            return
        if not messagebox.askyesno(
                "确认开启 π0.5",
                "策略会立即开始向机械臂发送动作。\n"
                "请把手放在急停附近；取消勾选可随时暂停，\n"
                "暂停不会失能、不会回零，机械臂保持当前位置。\n\n"
                "确认开启？"):
            self.policy_var.set(False)
            return

        # 主臂和策略互斥；最终只允许一个线程取得发命令资格。
        with self.shared.command_lock:
            self.shared.teleop_enabled = False
            self.shared.teleop_error = None
        self.teleop_var.set(False)
        self.policy_thread.set_enabled(True)
        self.status_var.set("状态: 正在连接 π0.5 策略服务...")

    def _stop_all_motion_sources(self):
        """停止主臂/策略输出；不改电机的使能状态。"""
        with self.shared.command_lock:
            self.shared.teleop_enabled = False
            self.shared.policy_enabled = False
            self.shared.policy_generation += 1
            self.shared.policy_status = "已停止（保持使能）"
            self.shared.policy_error = None
            self.shared.policy_rtt_ms = None
            self.shared.policy_rate_hz = None
        self.teleop_var.set(False)
        self.policy_var.set(False)
        self.policy_thread.close_connection()

    def cmd_enable(self):
        self._stop_all_motion_sources()
        try:
            with self.shared.command_lock:
                self.robot.enable()
                time.sleep(0.6)
                lst = self.robot.get_joints_enable_status_list()
            if all(lst):
                self.status_var.set("状态: 已使能")
            else:
                bad = [f"J{i + 1}" for i, ok in enumerate(lst) if not ok]
                self.status_var.set(f"状态: 未使能 {','.join(bad)}（可点清错）")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("使能失败", repr(exc))

    def cmd_clear_error(self):
        self._stop_all_motion_sources()
        try:
            with self.shared.command_lock:
                ok = self.robot.clear_joint_error(255)
            self.status_var.set("状态: 已清除关节错误" if ok else "状态: 清错无应答")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("清错失败", repr(exc))

    def cmd_disable(self):
        self._stop_all_motion_sources()
        if not messagebox.askyesno("确认", "失能后机械臂会失力下坠，确定继续？"):
            return
        try:
            with self.shared.command_lock:
                self.robot.disable()
            self.status_var.set("状态: 已失能")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("失能失败", repr(exc))

    def cmd_estop(self):
        # 先在同一把锁里禁止两个控制线程继续发动作，再立即发送电子急停。
        with self.shared.command_lock:
            self.shared.teleop_enabled = False
            self.shared.policy_enabled = False
            self.shared.policy_generation += 1
            self.shared.policy_status = "已停止（保持使能）"
            self.shared.policy_rtt_ms = None
            self.shared.policy_rate_hz = None
            self.robot.electronic_emergency_stop()
        self.teleop_var.set(False)
        self.policy_var.set(False)
        self.policy_thread.close_connection()
        self.status_var.set("状态: 已急停（需人工确认现场安全后点“恢复急停”）")

    def cmd_recover_estop(self):
        """人工恢复电子急停。

        只在 arm_status=1 时执行；先停止所有远程动作源，确认现场支撑后发送
        SDK 的 reset() 恢复指令，再使能并把目标设为恢复瞬间的实测关节角。
        这是唯一允许调用 reset() 的用户主动操作，绝不会自动触发。
        """
        self._stop_all_motion_sources()

        def current_status():
            try:
                st = self.robot.get_arm_status()
                return None if st is None else int(st.msg.arm_status)
            except Exception:  # noqa: BLE001
                return None

        code = current_status()
        if code != 1:
            self.status_var.set(f"状态: 当前不是急停状态（arm_status={code}），无需恢复")
            return
        if not messagebox.askyesno(
                "确认恢复急停",
                "恢复会退出电子急停并重新使能机械臂。\n"
                "如果机械臂悬空，请先用手托住或放好支撑，\n"
                "并确认运动范围内没有人和障碍物。\n\n"
                "恢复后程序会立即把目标设为当前实测角度，尽量避免位置跳变。\n\n"
                "确认现场安全并继续？"):
            return
        try:
            with self.shared.command_lock:
                # 0x02：恢复急停；之后重新使能。
                self.robot.reset()
                time.sleep(0.35)
                self.robot.enable()
                time.sleep(0.35)
                ja = self.robot.get_joint_angles()
                if ja is None or len(ja.msg) != 6:
                    raise RuntimeError("恢复后未能读取 6 轴实测角度")
                hold = [float(v) for v in ja.msg]
                # 用当前实测位置作为保持目标，避免沿用急停前尚未完成的旧目标。
                self.robot.move_j(hold)
                enabled = list(self.robot.get_joints_enable_status_list())
                recovered_status = current_status()
            with self.shared.lock:
                self.shared.action_rad = hold
            if recovered_status == 0 and all(enabled):
                self.status_var.set("状态: 已恢复急停并保持当前位置")
            else:
                self.status_var.set(
                    f"状态: 恢复后仍需检查 arm_status={recovered_status}, enabled={enabled}")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("恢复急停失败", repr(exc))
            self.status_var.set(f"状态: 恢复急停失败：{exc}")

    def cmd_home(self):
        self._stop_all_motion_sources()
        if not messagebox.askyesno(
                "确认回到安全位",
                "机械臂将移动到预设安全位，而不是失能。\n"
                "请确认运动路径上没有障碍物。是否继续？"):
            return
        try:
            with self.shared.command_lock:
                self.robot.move_j(list(HOME_POSE))
            with self.shared.lock:
                self.shared.action_rad = list(HOME_POSE)
            self.status_var.set("状态: 正在回到预设安全位...")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("回安全位失败", repr(exc))

    def cmd_nudge(self, idx, sign):
        if self.shared.teleop_enabled or self.shared.policy_enabled:
            return
        try:
            with self.shared.command_lock:
                if self.shared.teleop_enabled or self.shared.policy_enabled:
                    return
                ja = self.robot.get_joint_angles()
                if ja is None:
                    return
                target = list(ja.msg)
                target[idx] += sign * self.step_var.get()
                lo, hi = self.joint_limits[idx]
                if lo is not None and target[idx] < lo:
                    target[idx] = lo
                if hi is not None and target[idx] > hi:
                    target[idx] = hi
                self.robot.move_j(target)
                with self.shared.lock:
                    self.shared.action_rad = list(target)
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("微调失败", repr(exc))

    def cmd_gripper_open(self):
        if self.effector is None or self.shared.teleop_enabled or self.shared.policy_enabled:
            return
        try:
            with self.shared.command_lock:
                if not self.shared.teleop_enabled and not self.shared.policy_enabled:
                    self.effector.move_gripper_m(self.gripper_max)
                    with self.shared.lock:
                        self.shared.action_gripper_mm = self.gripper_max * 1000.0
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("夹爪失败", repr(exc))

    def cmd_gripper_close(self):
        if self.effector is None or self.shared.teleop_enabled or self.shared.policy_enabled:
            return
        try:
            with self.shared.command_lock:
                if not self.shared.teleop_enabled and not self.shared.policy_enabled:
                    self.effector.move_gripper_m(0.0)
                    with self.shared.lock:
                        self.shared.action_gripper_mm = 0.0
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("夹爪失败", repr(exc))

    def cmd_gripper_set(self, value_mm):
        if self.effector is None or self.shared.teleop_enabled or self.shared.policy_enabled:
            return
        now = time.monotonic()
        if now - self.gripper_last_send < 0.15:
            return
        self.gripper_last_send = now
        try:
            with self.shared.command_lock:
                if self.shared.teleop_enabled or self.shared.policy_enabled:
                    return
                target_m = clamp(float(value_mm) / 1000.0, 0.0, self.gripper_max)
                self.effector.move_gripper_m(target_m)
                with self.shared.lock:
                    self.shared.action_gripper_mm = target_m * 1000.0
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("夹爪失败", repr(exc))

    def cmd_gripper_release(self, _event=None):
        self.gripper_last_send = 0.0
        self.cmd_gripper_set(self.gripper_slider_var.get())

    # ---------------- 采集 ----------------
    def toggle_record(self):
        if not self.recorder_thread.want_record.is_set():
            # 任务名变化时重建 recorder
            task = self.task_var.get().strip() or "task"
            if self.recorder.task != task:
                self.recorder.task = task
            self.recorder_thread.want_record.set()
            self.rec_button.config(text="停止采集")
            self.record_var.set("采集状态: 采集中...")
        else:
            self.recorder_thread.want_record.clear()
            self.rec_button.config(text="开始采集")
            self.record_var.set("采集状态: 已停止")

    # ---------------- 刷新 ----------------
    def _update(self):
        try:
            while True:
                packet = self.data_queue.get_nowait()
                if packet.get("joints") is not None:
                    for i, v in enumerate(packet["joints"]):
                        self.joint_vars[i].set(f"J{i + 1}: {v:+.4f}")
                if "arm_status" in packet:
                    self.last_arm_status = packet["arm_status"]
                if "gripper" in packet:
                    val, mode, force = packet["gripper"]
                    self.gripper_var.set(f"开度: {val * 1000:.1f} mm | 模式: {mode} | 力: {force:.2f} N")
                if "error" in packet:
                    self.last_read_error = str(packet["error"])
                else:
                    self.last_read_error = None
        except queue.Empty:
            pass

        self._refresh_status()
        with self.shared.lock:
            policy_on = self.shared.policy_enabled
        if bool(self.policy_var.get()) != policy_on:
            # 策略线程遇到通信/安全错误会自动停发动作并退出使能勾选状态。
            self.policy_var.set(policy_on)

        if self.recorder.recording:
            self.count_var.set(f"样本: {len(self.recorder.states)}  (episode {self.recorder.episode_index})")

        for q, label, attr in ((self.cam0_queue, self.cam0_label, "photo0"),
                               (self.cam1_queue, self.cam1_label, "photo1")):
            latest_frame = None
            latest_text = None
            try:
                while True:
                    kind, payload = q.get_nowait()
                    if kind == "frame":
                        latest_frame = payload
                    else:
                        latest_text = payload
            except queue.Empty:
                pass
            if latest_frame is not None:
                photo = to_photo(latest_frame)
                setattr(self, attr, photo)
                label.config(image=photo, text="")
            elif latest_text is not None:
                label.config(image="", text=latest_text)

        self.root.after(50, self._update)

    def _refresh_status(self):
        with self.shared.lock:
            arm_status = self.shared.arm_status
            policy_on = self.shared.policy_enabled
            policy_status = self.shared.policy_status
            policy_error = self.shared.policy_error
            policy_rtt = self.shared.policy_rtt_ms
            policy_rate = self.shared.policy_rate_hz
            teleop_on = self.shared.teleop_enabled
            teleop_error = self.shared.teleop_error

        if policy_on:
            if policy_status == "运行中" and policy_rtt is not None:
                rate_text = "--" if policy_rate is None else f"{policy_rate:.1f} Hz"
                text = (f"状态: π0.5 运行中 | {rate_text} | "
                        f"RTT {policy_rtt:.0f} ms | 取消勾选仅暂停")
            else:
                text = f"状态: {policy_status}"
        elif policy_error:
            text = f"策略已停止（保持使能）: {policy_error[:70]}"
        elif teleop_on:
            if teleop_error:
                text = f"遥操作错误: {teleop_error[:70]}"
            else:
                text = "状态: 主臂遥操作运行中"
        elif self.last_read_error:
            text = f"状态: 读取错误 {self.last_read_error[:60]}"
        elif arm_status is None:
            text = "状态: 等待机械臂反馈..."
        else:
            text = f"状态: {ARM_STATUS_TEXT.get(arm_status, arm_status)}"
        self.status_var.set(text)

    def _close_requested(self):
        with self.shared.lock:
            active = self.shared.policy_enabled or self.shared.teleop_enabled
        if active:
            # 弹窗期间不能再执行动作；若用户选择“否”，程序留在 GUI 但继续暂停。
            self._stop_all_motion_sources()
            if not messagebox.askyesno(
                    "安全退出",
                    "已停止主臂/策略输出。\n"
                    "退出不会失能、不会复位、不会自动回零；\n"
                    "机械臂会保持当前使能状态。\n\n"
                    "仍请确保机械臂有物理支撑，防止断电或 CAN 断线造成下坠。\n\n"
                    "确认退出？"):
                return
        self.root.destroy()

    def shutdown(self):
        with self.shared.command_lock:
            self.shared.teleop_enabled = False
            self.shared.policy_enabled = False
            self.shared.policy_generation += 1
            self.shared.policy_status = "已停止（保持使能）"
            self.shared.policy_rtt_ms = None
            self.shared.policy_rate_hz = None
        self.reader.stop.set()
        self.cam0_thread.stop.set()
        self.cam1_thread.stop.set()
        self.teleop_thread.stop.set()
        self.policy_thread.stop.set()
        self.policy_thread.close_connection()
        self.recorder_thread.want_record.clear()
        self.recorder_thread.stop.set()
        for thread in (self.reader, self.cam0_thread, self.cam1_thread,
                       self.teleop_thread, self.policy_thread, self.recorder_thread):
            if thread.is_alive():
                thread.join(timeout=1.5)


def main() -> int:
    parser = argparse.ArgumentParser(description="Piper X 监控 + 遥操作 + π0.5 控制/采集")
    parser.add_argument("--channel", default="can0")
    parser.add_argument("--bitrate", type=int, default=1_000_000)
    parser.add_argument("--firmware", default=None)
    parser.add_argument("--cam0", type=int, default=None)
    parser.add_argument("--cam1", type=int, default=None)
    parser.add_argument("--leader-port", default="/dev/ttyACM0")
    parser.add_argument("--leader-baud", type=int, default=1_000_000)
    parser.add_argument("--calib", default=str(CALIBRATION_FILE))
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--out-dir", default=str(RAW_DATASET_ROOT))
    parser.add_argument("--policy-host", default="127.0.0.1")
    parser.add_argument("--policy-port", type=int, default=8080)
    parser.add_argument("--policy-task", default="pick the orange lock and place it in the box")
    parser.add_argument("--jpeg-quality", type=int, default=80)
    parser.add_argument("--max-joint-step", type=float, default=0.05,
                        help="π0.5 单次动作关节最大变化 (rad)")
    parser.add_argument("--max-gripper-step", type=float, default=10.0,
                        help="π0.5 单次动作夹爪最大变化 (mm)")
    parser.add_argument("--max-data-age", type=float, default=1.0,
                        help="策略执行允许的相机/状态最大延迟 (秒)")
    parser.add_argument("--policy-timeout", type=float, default=15.0,
                        help="等待策略服务响应的超时 (秒)")
    parser.add_argument("--policy-rate", type=float, default=30.0,
                        help="本地执行动作块的控制频率 (Hz)")
    parser.add_argument("--policy-execution-steps", type=int, default=10,
                        help="每次取回并在本地执行的完整动作步数")
    parser.add_argument("--policy-prefetch-steps", type=int, default=9,
                        help="动作缓冲区剩余多少步时后台预取下一段；0 为严格串联")
    parser.add_argument("--no-gripper", action="store_true")
    args = parser.parse_args()

    if not HAS_CV2:
        print("[提示] 未检测到 OpenCV，摄像头区显示占位。")

    if args.cam0 is None or args.cam1 is None:
        auto = auto_detect_arm_cameras(2)
        if args.cam0 is None:
            args.cam0 = auto[0] if len(auto) > 0 else 2
        if args.cam1 is None:
            args.cam1 = auto[1] if len(auto) > 1 else 4
        print(f"[摄像头] 自动识别: cam0={args.cam0}, cam1={args.cam1}")

    robot = None
    sw = None
    last_err = None
    for attempt in range(1, 5):
        try:
            robot, sw = connect_and_resolve(args.channel, args.bitrate, args.firmware)
            wait_feedback(robot, timeout=3.0)
            break
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[重试 {attempt}/4] 连接失败：{exc}")
            if attempt < 4:
                time.sleep(1.5)
    if robot is None:
        print(f"[错误] 无法连接机械臂：{last_err}")
        return 3

    robot.set_motion_mode(robot.OPTIONS.MOTION_MODE.J)
    robot.enable()
    d = time.monotonic() + 3.0
    while time.monotonic() < d and not all(robot.get_joints_enable_status_list()):
        time.sleep(0.2)
    if not all(robot.get_joints_enable_status_list()):
        try:
            robot.clear_joint_error(255)
            time.sleep(0.3)
            robot.enable()
            time.sleep(0.6)
            print("已自动清除关节错误并重试使能")
        except Exception:  # noqa: BLE001
            pass

    effector = None
    gripper_max_m = 0.07
    if not args.no_gripper:
        try:
            effector = robot.init_effector(robot.OPTIONS.EFFECTOR.AGX_GRIPPER)
            p = effector.get_gripper_teaching_pendant_param(timeout=2.0)
            if p is not None and p.msg.max_range_config is not None:
                gripper_max_m = float(p.msg.max_range_config)
            print(f"夹爪已初始化，最大行程 {gripper_max_m * 1000:.0f} mm")
        except Exception as exc:  # noqa: BLE001
            print(f"[提示] 夹爪初始化失败：{exc}")

    limits = read_joint_limits(robot)
    hw_min = [math.degrees(lo) if lo is not None else -180.0 for lo, _ in limits]
    hw_max = [math.degrees(hi) if hi is not None else 180.0 for _, hi in limits]
    omins, omaxs = oriented_limits(hw_min, hw_max, JOINT_SIGNS)

    # SO-101 主臂（失败时遥操作开关不可用）
    bus = None
    calib = {}
    try:
        with open(args.calib, encoding="utf-8") as f:
            calib = json.load(f)["joints"]
        bus = FeetechBus(args.leader_port, args.leader_baud)
        print(f"SO-101 已打开：{args.leader_port}")
    except Exception as exc:  # noqa: BLE001
        print(f"[提示] SO-101 主臂不可用：{exc}")
        bus = None

    shared = SharedState()
    recorder = EpisodeRecorder(args.out_dir, args.policy_task,
                               args.fps, 640, 480, args.cam0, args.cam1)
    teleop_thread = TeleopThread(bus, calib, robot, effector, shared, hw_min, hw_max, omins, omaxs, gripper_max_m)
    policy_thread = PolicyThread(
        robot, effector, shared, limits, gripper_max_m,
        host=args.policy_host, port=args.policy_port, task=args.policy_task,
        jpeg_quality=args.jpeg_quality, max_joint_step=args.max_joint_step,
        max_gripper_step_mm=args.max_gripper_step, max_data_age=args.max_data_age,
        socket_timeout=args.policy_timeout, control_rate=args.policy_rate,
        execution_steps=args.policy_execution_steps,
        prefetch_steps=args.policy_prefetch_steps)
    recorder_thread = RecorderThread(recorder, shared, args.fps)

    root = tk.Tk()
    app = ArmGUI(root, robot, effector, limits, args.cam0, args.cam1,
                 shared, teleop_thread, policy_thread, recorder_thread, recorder,
                 gripper_max_m)
    app.firmware_var.set(f"固件: {sw}")
    try:
        root.mainloop()
    finally:
        app.shutdown()
        try:
            if recorder.recording:
                recorder.stop()
        except Exception:  # noqa: BLE001
            pass
        if bus is not None:
            bus.close()
        try:
            robot.disconnect()
        except Exception:  # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
