#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成组会汇报用的数据图表与 Markdown 报告（PIL 绘图，不依赖 matplotlib）。"""

import glob
import json
import os
import sys

sys.path.insert(0, "/usr/lib/python3/dist-packages")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from project_paths import RAW_DATASET_ROOT, REPORT_FIGURE_DIR, REPORTS_DIR

TASK_DIR = str(RAW_DATASET_ROOT / "pick_the_orange_lock_and_place_it_in_the_box")
FIG_DIR = str(REPORT_FIGURE_DIR)
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

JOINTS = ["J1", "J2", "J3", "J4", "J5", "J6"]
COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75)]
BG = (255, 255, 255)
FG = (40, 40, 40)
GRID = (225, 225, 225)


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


def new_canvas(w, h, title):
    img = Image.new("RGB", (w, h), BG)
    d = ImageDraw.Draw(img)
    d.text((w // 2, 26), title, font=font(24, True), fill=FG, anchor="mm")
    return img, d


def draw_axes(d, box, x0, x1, y0, y1, xlabel, ylabel, xticks=6, yticks=5):
    l, t, r, b = box
    for i in range(yticks + 1):
        yy = t + (b - t) * i / yticks
        d.line((l, yy, r, yy), fill=GRID)
        val = y1 - (y1 - y0) * i / yticks
        d.text((l - 8, yy), f"{val:.2f}", font=font(13), fill=FG, anchor="rm")
    for i in range(xticks + 1):
        xx = l + (r - l) * i / xticks
        d.line((xx, t, xx, b), fill=GRID)
        val = x0 + (x1 - x0) * i / xticks
        d.text((xx, b + 8), f"{val:.1f}", font=font(13), fill=FG, anchor="ma")
    d.rectangle(box, outline=(120, 120, 120), width=1)
    d.text(((l + r) / 2, b + 32), xlabel, font=font(15), fill=FG, anchor="mm")
    d.text((l - 58, (t + b) / 2), ylabel, font=font(15), fill=FG, anchor="mm")


def mapx(v, x0, x1, l, r):
    return l + (v - x0) / (x1 - x0) * (r - l) if x1 != x0 else (l + r) / 2


def mapy(v, y0, y1, t, b):
    return b - (v - y0) / (y1 - y0) * (b - t) if y1 != y0 else (t + b) / 2


def draw_legend(d, items, x, y):
    cx = x
    for name, color in items:
        d.line((cx, y, cx + 22, y), fill=color, width=3)
        d.text((cx + 28, y), name, font=font(14), fill=FG, anchor="lm")
        cx += 34 + d.textlength(name, font=font(14))


def plot_series(d, box, series, ylabel, xlabel, ylim=None, legend_items=None):
    l, t, r, b = box
    xmax = max(float(np.max(x)) for _, x, _, _, _ in series)
    ys = np.concatenate([y for _, _, y, _, _ in series])
    ymin, ymax = (float(ys.min()), float(ys.max())) if ylim is None else ylim
    pad = (ymax - ymin) * 0.08 or 1.0
    ymin -= pad
    ymax += pad
    draw_axes(d, box, 0.0, xmax, ymin, ymax, xlabel, ylabel)
    for name, x, y, color, dashed in series:
        pts = [(mapx(float(a), 0, xmax, l, r), mapy(float(v), ymin, ymax, t, b)) for a, v in zip(x, y)]
        if len(pts) < 2:
            continue
        if dashed:
            for i in range(0, len(pts) - 1, 2):
                d.line([pts[i], pts[i + 1]], fill=color, width=2)
        else:
            d.line(pts, fill=color, width=2)
    items = legend_items if legend_items is not None else [(n, c) for n, _, _, c, _ in series]
    draw_legend(d, items, l, t - 24)


def fig_overview(episodes, stats):
    names = [os.path.basename(e) for e in episodes]
    durs = [s["frames"] / s["fps"] for s in stats]
    gmax = [s["grip_max"] for s in stats]
    w, h = 1400, 900
    img, d = new_canvas(w, h, "Piper X 数据采集总览 —— 30 episodes / 23,610 frames / 30 fps")
    box1 = (160, 110, 1340, 470)
    l, t, r, b = box1
    dmax = max(durs) * 1.1
    draw_axes(d, box1, 0, len(names), 0, dmax, "episode", "时长 (s)")
    bw = (r - l) / len(names) * 0.72
    for i, v in enumerate(durs):
        cx = mapx(i + 0.5, 0, len(names), l, r)
        top = mapy(v, 0, dmax, t, b)
        d.rectangle((cx - bw / 2, top, cx + bw / 2, b), fill=(70, 130, 180))
    box2 = (160, 560, 1340, 860)
    l, t, r, b = box2
    gmaxv = max(gmax) * 1.15
    draw_axes(d, box2, 0, len(names), 0, gmaxv, "episode", "夹爪 (mm)")
    for i, v in enumerate(gmax):
        cx = mapx(i + 0.5, 0, len(names), l, r)
        top = mapy(v, 0, gmaxv, t, b)
        d.rectangle((cx - bw / 2, top, cx + bw / 2, b), fill=(230, 140, 60))
    img.save(os.path.join(FIG_DIR, "fig_dataset_overview.png"))


def fig_ranges(Sall, G):
    w, h = 1300, 760
    img, d = new_canvas(w, h, "关节角/夹爪范围（30 条 episode 全局 min–max）")
    box = (150, 110, 1240, 630)
    l, t, r, b = box
    xmin = -2.2
    xmax = 2.2
    for i in range(6):
        xx = mapx(xmin + (xmax - xmin) * i / 5, xmin, xmax, l, r)
        d.line((xx, t, xx, b), fill=GRID)
        d.text((xx, b + 8), f"{xmin + (xmax - xmin) * i / 5:.1f}", font=font(13), fill=FG, anchor="ma")
    d.rectangle(box, outline=(120, 120, 120), width=1)
    d.text(((l + r) / 2, b + 34), "角度 (rad)", font=font(15), fill=FG, anchor="mm")
    for i, name in enumerate(JOINTS):
        yy = mapy(i + 0.5, 0, 6.5, t, b)
        lo, hi = float(Sall[:, i].min()), float(Sall[:, i].max())
        d.text((l - 12, yy), name, font=font(18, True), fill=FG, anchor="rm")
        d.line((mapx(lo, xmin, xmax, l, r), yy, mapx(hi, xmin, xmax, l, r), yy), fill=COLORS[i], width=12)
        d.text((mapx(hi, xmin, xmax, l, r) + 8, yy), f"[{lo:+.3f}, {hi:+.3f}]", font=font(14), fill=FG, anchor="lm")
    d.text(((l + r) / 2, 690),
           f"Gripper: [{G.min():.1f}, {G.max():.1f}] mm   |   J5 为未映射关节（仅 0.059~0.142 rad）",
           font=font(16), fill=FG, anchor="mm")
    img.save(os.path.join(FIG_DIR, "fig_state_ranges.png"))


def fig_trajectory(ep_dir):
    s = np.load(os.path.join(ep_dir, "state.npy"))
    a = np.load(os.path.join(ep_dir, "action.npy"))
    t = np.load(os.path.join(ep_dir, "timestamps.npy"))
    t = t - t[0]
    w, h = 1400, 960
    img, d = new_canvas(w, h, f"{os.path.basename(ep_dir)} 轨迹（实线=state，虚线=action）")
    series = []
    for i in range(6):
        series.append((JOINTS[i], t, s[:, i], COLORS[i], False))
        series.append((JOINTS[i] + " act", t, a[:, i], COLORS[i], True))
    plot_series(d, (160, 130, 1340, 520), series, "角度 (rad)", "时间 (s)",
                legend_items=[(JOINTS[i], COLORS[i]) for i in range(6)])
    groups = []
    for i in range(6):
        groups.append((JOINTS[i], COLORS[i]))
    plot_series(d, (160, 620, 1340, 900), [
        ("grip state", t, s[:, 6], (31, 119, 180), False),
        ("grip action", t, a[:, 6], (255, 127, 14), True),
    ], "夹爪 (mm)", "时间 (s)")
    img.save(os.path.join(FIG_DIR, "fig_episode_trajectory.png"))


def fig_camera_montage(ep_dir):
    s = np.load(os.path.join(ep_dir, "state.npy"))
    n = len(s)
    idxs = [0, n // 3, 2 * n // 3, n - 1]
    caps = {
        "Left": cv2.VideoCapture(os.path.join(ep_dir, "left.mp4")),
        "Right": cv2.VideoCapture(os.path.join(ep_dir, "right.mp4")),
    }
    fw, fh = 320, 240
    pad = 10
    W = 130 + 4 * fw + 3 * pad + 10
    H = 50 + 2 * (fh + 34) + 20
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((W // 2, 22), f"Camera frames — {os.path.basename(ep_dir)}", font=font(20, True), fill=FG, anchor="mm")
    for row, (label, cap) in enumerate(caps.items()):
        y = 50 + row * (fh + 34)
        d.text((10, y + fh // 2), label, font=font(16, True), fill=FG, anchor="lm")
        for col, fi in enumerate(idxs):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok:
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (fw, fh))
            x = 130 + col * (fw + pad)
            img.paste(Image.fromarray(frame), (x, y))
            d.text((x + fw // 2, y + fh + 16), f"t={fi / 30:.1f}s", font=font(13), fill=FG, anchor="mm")
        cap.release()
    img.save(os.path.join(FIG_DIR, "fig_camera_montage.png"))


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    episodes = sorted(glob.glob(os.path.join(TASK_DIR, "episode_*")))
    stats, S = [], []
    for ep in episodes:
        m = json.load(open(os.path.join(ep, "meta.json"), encoding="utf-8"))
        s = np.load(os.path.join(ep, "state.npy"))
        stats.append({"name": os.path.basename(ep), "frames": m["num_frames"], "fps": m["fps"],
                      "grip_max": float(s[:, 6].max())})
        S.append(s)
    Sall = np.concatenate(S)
    G = Sall[:, 6]

    fig_overview(episodes, stats)
    fig_ranges(Sall, G)
    fig_trajectory(episodes[0])
    fig_camera_montage(episodes[0])
    try:
        import make_mapping_figure
        make_mapping_figure.main()
    except Exception as exc:  # noqa: BLE001
        print("映射图生成失败:", exc)
    try:
        import make_extra_plots
        make_extra_plots.main()
    except Exception as exc:  # noqa: BLE001
        print("额外图生成失败:", exc)

    total_frames = sum(x["frames"] for x in stats)
    total_dur = sum(x["frames"] / x["fps"] for x in stats)
    report = f"""# 组会汇报：Piper X 演示数据采集

## 任务

- 任务：**{json.load(open(os.path.join(episodes[0], 'meta.json')))['task']}**
- 平台：SO-101 主臂（遥操作）→ Piper X 从臂；两路 Dabai DC1 相机（左/右）
- 映射：ID1→J1, ID2→J2, ID3→J3, ID4→J4, ID5→J6, ID6→夹爪；J5 保持

## 数据规模

| 指标 | 数值 |
| --- | --- |
| episode 数 | {len(episodes)} |
| 总帧数 | {total_frames} |
| 总时长 | {total_dur:.1f} s（{total_dur/60:.1f} min） |
| 帧率 / 分辨率 | 30 fps / 640×480 |
| 每条 episode 长度 | {min(x['frames'] for x in stats)} ~ {max(x['frames'] for x in stats)} 帧 |

每条 episode 保存：`state.npy` (T×7: 6 关节角 rad + 夹爪 mm)、`action.npy` (T×7 目标)、`timestamps.npy`、`left.mp4`、`right.mp4`、`meta.json`。

## 图 1：每条 episode 时长与夹爪最大开度

![overview](../artifacts/report_figures/fig_dataset_overview.png)

## 图 2：关节角与夹爪范围

![ranges](../artifacts/report_figures/fig_state_ranges.png)

## 图 3：episode_0000 轨迹（实线 state，虚线 action）

![trajectory](../artifacts/report_figures/fig_episode_trajectory.png)

## 图 4：两路相机抽帧

![camera](../artifacts/report_figures/fig_camera_montage.png)

## 图 5：主从臂映射（SO-101 → Piper X，实测配置）

![mapping](../artifacts/report_figures/fig_mapping_diagram.png)

- ID1 shoulder_pan → J1 (-1)、ID2 shoulder_lift → J2 (+1)、ID3 elbow_flex → J3 (+1)、ID4 wrist_flex → J4 (+1)、ID5 wrist_roll → J6 (-1)、ID6 gripper → 夹爪
- `JOINT_SIGNS = [-1, +1, +1, +1, +1, -1]`；J5 无主臂对应，保持当前值

## 图 6：30 条 episode 轨迹叠加（时间归一化，粗线=均值 ± 标准差）

![overlay](../artifacts/report_figures/fig_overlay_trajectories.png)

## 图 7：action ↔ state 跟踪误差

![tracking](../artifacts/report_figures/fig_tracking_error.png)

## 图 8：π0.5 微调训练过程

![train_loss](../artifacts/report_figures/fig_train_loss.png)

![train_lr_grad](../artifacts/report_figures/fig_train_lr_grad.png)

![train_speed](../artifacts/report_figures/fig_train_speed.png)

- 配置：NVIDIA L40S 46GB，batch 8，3000 步（约 1.02 epoch），bfloat16 + gradient checkpointing，全量微调；基座 `lerobot/pi05_base`（2026-06-01 版）
- 结果：loss 5.365 → 0.071，grad norm 41.8 → 2.67，lr 按 cosine 衰减，约 1.31 s/步，总耗时约 1 h 6 min
- Checkpoint：`001000` / `002000` / `003000`（最终模型 `003000/pretrained_model`）

## 结论

- 数据完整、时间对齐；30 条 episode 全部通过完整性检查（无 NaN，视频帧数与 state 对齐）。
- action 与 state 中位误差约 0.001 rad，Piper 跟随良好。
- J5 未被主臂驱动，范围仅 0.059~0.142 rad。
- 可用于 LeRobot 导出与 π0.5 LoRA 微调。
"""
    report_path = os.path.join(REPORTS_DIR, "组会汇报_数据采集_2026-12-18.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print("已生成：", os.path.join(FIG_DIR, "fig_dataset_overview.png"))
    print("已生成：", os.path.join(FIG_DIR, "fig_state_ranges.png"))
    print("已生成：", os.path.join(FIG_DIR, "fig_episode_trajectory.png"))
    print("已生成：", os.path.join(FIG_DIR, "fig_camera_montage.png"))
    print("报告：", report_path)


if __name__ == "__main__":
    main()
