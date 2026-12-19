#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
π0.5 策略服务端（在 GPU 服务器上运行，加载训练好的 LeRobot pi05 checkpoint）。

用法（服务器）：
    python serve_pi05.py --checkpoint /root/gpufree-data/outputs/pi05_piper/checkpoints/003000/pretrained_model \
        --dataset-root /root/gpufree-data/datasets/piperx_pi05 --port 8080
    python serve_pi05.py ... --selftest      # 只跑一次推理检查，不监听

客户端通过 TCP 发送 pickle 字典：
    {"state": np.float32(7), "left": JPEG bytes, "right": JPEG bytes, "task": str}
    （也兼容直接传 HWC RGB uint8；GUI 客户端用 JPEG 以降低 SSH 隧道延迟）
服务端返回：
    {"actions": np.float32(N,7), "action": np.float32(7+)}

默认配置为预测 20 步、只返回/执行前 10 步，然后下一次推理重新规划。
这两个 horizon 可用命令行参数调整。
"""

import argparse
import pickle
import socket
import struct
import sys
import time

import numpy as np
import cv2
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi05 import PI05Policy


def recv_exact(conn, n):
    buf = b""
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf += chunk
    return buf


def recv_msg(conn):
    hdr = recv_exact(conn, 4)
    if not hdr:
        return None
    (n,) = struct.unpack(">I", hdr)
    data = recv_exact(conn, n)
    if data is None:
        return None
    return pickle.loads(data)


def send_msg(conn, obj):
    data = pickle.dumps(obj)
    conn.sendall(struct.pack(">I", len(data)) + data)


def to_template_image(arr, tmpl):
    """把 HWC RGB uint8 的实时图像转换成与 dataset[0] 模板相同的 dtype/shape/量纲。"""
    arr = np.asarray(arr)
    if isinstance(tmpl, torch.Tensor):
        if tmpl.ndim == 3 and tmpl.shape[0] == 3:
            x = torch.from_numpy(arr).permute(2, 0, 1)
        else:
            x = torch.from_numpy(arr)
        if tmpl.is_floating_point():
            x = x.to(torch.float32)
            if float(tmpl.max()) <= 1.0001:
                x = x / 255.0
            return x.to(tmpl.dtype)
        return x.to(tmpl.dtype)
    arr2 = np.asarray(arr)
    if tmpl.ndim == 3 and tmpl.shape[0] == 3:
        arr2 = np.transpose(arr2, (2, 0, 1))
    if np.issubdtype(tmpl.dtype, np.floating):
        arr2 = arr2.astype(np.float32)
        if float(np.max(tmpl)) <= 1.0001:
            arr2 = arr2 / 255.0
    return arr2.astype(tmpl.dtype)


def build_frame(template, obs):
    frame = dict(template)
    state_np = np.asarray(obs["state"], dtype=np.float32)
    st = template.get("observation.state")
    if isinstance(st, torch.Tensor):
        frame["observation.state"] = torch.from_numpy(state_np).to(st.dtype).reshape(st.shape)
    else:
        frame["observation.state"] = state_np.reshape(np.asarray(st).shape) if st is not None else state_np
    for key in ("left", "right"):
        tk = f"observation.images.{key}"
        if tk in template and key in obs:
            img = obs[key]
            if isinstance(img, (bytes, bytearray)):
                buf = np.frombuffer(img, dtype=np.uint8)
                bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if bgr is None:
                    raise ValueError("JPEG 图像解码失败")
                img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            frame[tk] = to_template_image(img, template[tk])
    frame["task"] = str(obs.get("task", ""))
    return frame


def extract_action(a):
    if isinstance(a, dict):
        a = a.get("action", next(iter(a.values())))
    if isinstance(a, torch.Tensor):
        a = a.detach().cpu().float().numpy()
    return np.asarray(a, dtype=np.float32).reshape(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="/root/gpufree-data/outputs/pi05_piper/checkpoints/003000/pretrained_model")
    parser.add_argument("--dataset-root", default="/root/gpufree-data/datasets/piperx_pi05")
    parser.add_argument("--dataset-repo", default="local/piperx_pi05")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--prediction-steps", type=int, default=20,
                        help="每次模型预测的动作 horizon")
    parser.add_argument("--execution-steps", type=int, default=10,
                        help="每次取回并执行的动作步数，必须不大于 prediction-steps")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if not (1 <= args.execution_steps <= args.prediction_steps <= 100):
        parser.error("要求 1 <= execution_steps <= prediction_steps <= 100")

    device = torch.device(args.device)
    print("loading policy from", args.checkpoint, flush=True)
    policy = PI05Policy.from_pretrained(args.checkpoint).to(device).eval()
    # 只改变推理时的 action horizon，不修改模型权重。
    policy.config.chunk_size = args.prediction_steps
    policy.config.n_action_steps = args.execution_steps
    print(
        f"action horizon: predict={policy.config.chunk_size}, "
        f"execute={policy.config.n_action_steps}",
        flush=True,
    )
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        args.checkpoint,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    print("loading dataset template...", flush=True)
    ds = LeRobotDataset(repo_id=args.dataset_repo, root=args.dataset_root)
    template = ds[0]
    print("template keys:", [(k, (tuple(v.shape) if hasattr(v, "shape") else type(v).__name__),
                             (str(v.dtype) if hasattr(v, "dtype") else "")) for k, v in template.items()], flush=True)

    def infer_chunk(obs):
        requested = int(obs.get("chunk_steps", policy.config.n_action_steps))
        requested = max(1, min(requested, int(policy.config.n_action_steps)))
        policy.reset()
        frame = build_frame(template, obs)
        batch = preprocess(frame)
        actions = []
        for _ in range(requested):
            with torch.inference_mode():
                act = policy.select_action(batch)
            actions.append(extract_action(postprocess(act))[:7])
        return np.stack(actions, axis=0).astype(np.float32)

    # 自检：用数据集里的第一帧跑一次
    test_obs = {
        "state": template["observation.state"].cpu().numpy(),
        "left": None, "right": None, "task": template.get("task", ""),
    }
    for wi in range(3):
        t0 = time.monotonic()
        frame0 = preprocess(template)
        with torch.inference_mode():
            act0 = policy.select_action(frame0)
        act0 = extract_action(postprocess(act0))
        print(f"warmup {wi + 1}/3: {time.monotonic() - t0:.2f}s "
              f"action shape={act0.shape} first 7={np.round(act0[:7], 4)}", flush=True)
    if args.selftest:
        return

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(1)
    print(f"policy server listening on {args.host}:{args.port}", flush=True)

    while True:
        conn, addr = srv.accept()
        print("client connected:", addr, flush=True)
        policy.reset()
        try:
            while True:
                obs = recv_msg(conn)
                if obs is None:
                    break
                t0 = time.monotonic()
                # 如果客户端没带图，用 template 的图代替（用于 --selftest/人工测试）
                if obs.get("left") is None:
                    obs["left"] = (template["observation.images.left"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                if obs.get("right") is None:
                    obs["right"] = (template["observation.images.right"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                actions = infer_chunk(obs)
                send_msg(conn, {
                    "actions": actions,
                    "action": actions[0],
                    "infer_s": time.monotonic() - t0,
                })
        except (ConnectionError, BrokenPipeError, OSError) as exc:
            print("client disconnected:", exc, flush=True)
        finally:
            conn.close()


if __name__ == "__main__":
    main()
