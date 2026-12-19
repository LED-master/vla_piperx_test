#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 collect_pi05.py 产出的 raw episode 转成 LeRobot 数据集（供 π0.5 / OpenPI 训练用）。

每个 raw episode 转成 LeRobot 的帧特征：
    observation.state          float32 (7,)  J1..J6(rad) + gripper(mm)
    action                     float32 (7,)  J1..J6(rad) + gripper(mm)
    observation.images.left    video   (H,W,3)
    observation.images.right   video   (H,W,3)

用法（需要安装 lerobot）：
    python export_lerobot_pi05.py \
        --raw-dir data/datasets/pi05_raw/pick_the_orange_lock_and_place_it_in_the_box \
        --repo-id local/piperx_pi05 \
        --root data/datasets/piperx_pi05

OpenPI 的 pi05 训练配置里把 observation.images.left/right 映射到模型期望的图像 key 即可。
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_DIST = "/usr/lib/python3/dist-packages"
if os.path.isdir(_DIST) and _DIST not in sys.path:
    sys.path.insert(0, _DIST)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from project_paths import LEROBOT_DATASET_ROOT, RAW_DATASET_ROOT  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="raw episodes -> LeRobot dataset")
    parser.add_argument("--raw-dir", default=str(
        RAW_DATASET_ROOT / "pick_the_orange_lock_and_place_it_in_the_box"))
    parser.add_argument("--repo-id", default="local/piperx_pi05")
    parser.add_argument("--root", default=str(LEROBOT_DATASET_ROOT))
    parser.add_argument("--fps", type=int, default=30)
    args = parser.parse_args()

    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except Exception as exc:  # noqa: BLE001
        print(f"[错误] 无法导入 LeRobotDataset：{exc}")
        print("请先安装 lerobot（例如 pip install lerobot）后再运行本导出脚本。")
        print("raw 数据已经保存在", args.raw_dir, "，安装后可随时转换。")
        return 3

    episodes = sorted(glob.glob(os.path.join(args.raw_dir, "episode_*")))
    if not episodes:
        print(f"[错误] {args.raw_dir} 下没有 episode_* 目录")
        return 2

    first_meta = json.load(open(os.path.join(episodes[0], "meta.json"), encoding="utf-8"))
    height, width = first_meta["image_size"]
    state_names = first_meta["state_names"]
    action_names = first_meta["action_names"]

    features = {
        "observation.state": {
            "dtype": "float32", "shape": (len(state_names),), "names": state_names,
        },
        "action": {
            "dtype": "float32", "shape": (len(action_names),), "names": action_names,
        },
        "observation.images.left": {
            "dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channel"],
        },
        "observation.images.right": {
            "dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channel"],
        },
    }

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id, fps=args.fps, root=args.root,
        features=features, use_videos=True,
    )

    for ep_dir in episodes:
        meta = json.load(open(os.path.join(ep_dir, "meta.json"), encoding="utf-8"))
        states = np.load(os.path.join(ep_dir, "state.npy"))
        actions = np.load(os.path.join(ep_dir, "action.npy"))
        cap_l = cv2.VideoCapture(os.path.join(ep_dir, "left.mp4"))
        cap_r = cv2.VideoCapture(os.path.join(ep_dir, "right.mp4"))
        n = len(states)
        for t in range(n):
            ok_l, fl = cap_l.read()
            ok_r, fr = cap_r.read()
            if not ok_l or not ok_r:
                break
            frame = {
                "observation.state": states[t].astype(np.float32),
                "action": actions[t].astype(np.float32),
                "observation.images.left": cv2.cvtColor(fl, cv2.COLOR_BGR2RGB),
                "observation.images.right": cv2.cvtColor(fr, cv2.COLOR_BGR2RGB),
                "task": meta.get("task", ""),
            }
            dataset.add_frame(frame)
        cap_l.release()
        cap_r.release()
        dataset.save_episode()
        print(f"已转换 {ep_dir}")

    if hasattr(dataset, "finalize"):
        dataset.finalize()
    print(f"完成：LeRobot 数据集保存在 {args.root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
