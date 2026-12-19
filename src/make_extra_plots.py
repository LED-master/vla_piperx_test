#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""额外可视化：轨迹叠加一致性、action-state 跟踪误差。"""

import glob
import os
import sys

sys.path.insert(0, "/usr/lib/python3/dist-packages")
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from project_paths import RAW_DATASET_ROOT, REPORT_FIGURE_DIR

TASK_DIR = str(RAW_DATASET_ROOT / "pick_the_orange_lock_and_place_it_in_the_box")
FIG_DIR = str(REPORT_FIGURE_DIR)
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
BG = (255, 255, 255)
FG = (40, 40, 40)
GRID = (228, 228, 228)
COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75)]


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


def resample(y, n=101):
    x = np.linspace(0, 1, len(y))
    return np.interp(np.linspace(0, 1, n), x, y)


def draw_overlay(episodes):
    names = ["J1", "J2", "J3", "J4", "J5", "J6", "夹爪(mm)"]
    S = [np.load(os.path.join(e, "state.npy")) for e in episodes]
    norm = [np.stack([resample(s[:, i]) for s in S]) for i in range(7)]  # 7 × (30, 101)

    W, H = 1480, 880
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((W // 2, 32), "30 条 episode 轨迹叠加（时间归一化 0~100%，细线=单条，粗线=均值±标准差）",
           font=font(22, True), fill=FG, anchor="mm")

    cw, ch = 350, 340
    for k in range(7):
        row, col = divmod(k, 4)
        x0 = 60 + col * cw
        y0 = 80 + row * 390
        l, t, r, b = x0, y0 + 30, x0 + 285, y0 + ch - 30
        arr = norm[k]
        ymin, ymax = float(arr.min()), float(arr.max())
        pad = (ymax - ymin) * 0.08 or 1.0
        ymin -= pad
        ymax += pad
        # grid + y labels
        for i in range(4):
            yy = t + (b - t) * i / 3
            d.line((l, yy, r, yy), fill=GRID)
            d.text((l - 6, yy), f"{ymax - (ymax - ymin) * i / 3:.3f}", font=font(11), fill=FG, anchor="rm")
        d.rectangle((l, t, r, b), outline=(140, 140, 140))
        d.text((x0 + 40, y0 + 6), names[k], font=font(16, True), fill=COLORS[k] if k < 6 else (80, 80, 80), anchor="lm")
        for xi, lab in ((0, "0%"), (0.5, "50%"), (1.0, "100%")):
            xx = l + (r - l) * xi
            d.text((xx, b + 14), lab, font=font(11), fill=FG, anchor="mm")
        # individual
        for row_arr in arr:
            pts = [(l + (r - l) * j / 100, b - (row_arr[j] - ymin) / (ymax - ymin) * (b - t)) for j in range(101)]
            d.line(pts, fill=(205, 212, 220), width=1)
        mean = arr.mean(0)
        std = arr.std(0)
        # std band
        top = [(l + (r - l) * j / 100, b - (mean[j] + std[j] - ymin) / (ymax - ymin) * (b - t)) for j in range(101)]
        bot = [(l + (r - l) * j / 100, b - (mean[j] - std[j] - ymin) / (ymax - ymin) * (b - t)) for j in range(101)][::-1]
        d.polygon(top + bot, fill=(225, 236, 246))
        mean_pts = [(l + (r - l) * j / 100, b - (mean[j] - ymin) / (ymax - ymin) * (b - t)) for j in range(101)]
        d.line(mean_pts, fill=COLORS[k] if k < 6 else (80, 80, 80), width=3)

    # 第 8 格放说明
    x0 = 60 + 3 * cw
    y0 = 80 + 390
    lines = ["说明：", "· 每条细线 = 一条 episode", "· 粗线 = 30 条均值", "· 浅色带 = ±1 标准差",
             "· 横轴为归一化时间", "· 可看出哪段轨迹最一致/最分散"]
    for i, t in enumerate(lines):
        d.text((x0, y0 + 80 + i * 30), t, font=font(14), fill=FG, anchor="lm")
    out = os.path.join(FIG_DIR, "fig_overlay_trajectories.png")
    img.save(out)
    print("已生成：", out)


def draw_tracking_error(episodes):
    W, H = 1420, 760
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((W // 2, 32), "action ↔ state 跟踪误差", font=font(24, True), fill=FG, anchor="mm")

    s0 = np.load(os.path.join(episodes[0], "state.npy"))
    a0 = np.load(os.path.join(episodes[0], "action.npy"))
    t = np.arange(len(s0)) / 30.0
    err0 = np.abs(a0[:, :6] - s0[:, :6])

    # 左：episode_0000 各关节误差随时间
    l, top, r, b = 140, 110, 700, 650
    d.rectangle((l, top, r, b), outline=(140, 140, 140))
    ymax = max(float(err0.max()), 1e-4) * 1.1
    for i in range(5):
        yy = top + (b - top) * i / 4
        d.line((l, yy, r, yy), fill=GRID)
        d.text((l - 8, yy), f"{ymax * (1 - i / 4):.4f}", font=font(12), fill=FG, anchor="rm")
    d.text(((l + r) / 2, b + 34), "时间 (s) — episode_0000", font=font(14), fill=FG, anchor="mm")
    d.text((55, (top + b) / 2), "误差 (rad)", font=font(14), fill=FG, anchor="mm")
    for i in range(6):
        pts = [(l + (r - l) * tt / t[-1], b - err0[int(tt * 30), i] / ymax * (b - top)) for tt in t]
        d.line(pts, fill=COLORS[i], width=2)
        d.line((l + i * 90, top - 24, l + i * 90 + 18, top - 24), fill=COLORS[i], width=3)
        d.text((l + i * 90 + 22, top - 24), f"J{i + 1}", font=font(13), fill=FG, anchor="lm")

    # 右上：30 条均值 per joint
    l2, t2, r2, b2 = 780, 110, 1360, 360
    mean_err = np.mean([np.mean(np.abs(np.load(os.path.join(e, "action.npy"))[:, :6]
                                         - np.load(os.path.join(e, "state.npy"))[:, :6]), axis=0)
                        for e in episodes], axis=0)
    ymax2 = max(float(mean_err.max()), 1e-4) * 1.25
    d.rectangle((l2, t2, r2, b2), outline=(140, 140, 140))
    d.text((l2 + 4, t2 - 22), "30 条平均误差（rad）", font=font(16, True), fill=FG, anchor="lm")
    for i in range(3):
        yy = t2 + (b2 - t2) * i / 2
        d.text((l2 - 8, yy), f"{ymax2 * (1 - i / 2):.4f}", font=font(12), fill=FG, anchor="rm")
    for i, v in enumerate(mean_err):
        cx = l2 + (r2 - l2) * (i + 0.5) / 6
        h = v / ymax2 * (b2 - t2)
        d.rectangle((cx - 25, b2 - h, cx + 25, b2), fill=COLORS[i])
        d.text((cx, b2 + 16), f"J{i + 1}", font=font(13), fill=FG, anchor="mm")
        d.text((cx, b2 - h - 12), f"{v:.4f}", font=font(11), fill=FG, anchor="mm")

    # 右下：夹爪误差直方图
    l3, t3, r3, b3 = 780, 430, 1360, 650
    gerr = np.concatenate([np.abs(np.load(os.path.join(e, "action.npy"))[:, 6]
                                   - np.load(os.path.join(e, "state.npy"))[:, 6]) for e in episodes])
    hist, edges = np.histogram(gerr, bins=np.linspace(0, min(30, max(5, gerr.max())), 26))
    d.rectangle((l3, t3, r3, b3), outline=(140, 140, 140))
    d.text((l3 + 4, t3 - 22),
           f"夹爪误差分布（中位 {np.median(gerr):.2f} mm，均值 {gerr.mean():.2f} mm，最大 {gerr.max():.1f} mm）",
           font=font(14, True), fill=FG, anchor="lm")
    hmax = hist.max() or 1
    for i, v in enumerate(hist):
        x0 = l3 + (r3 - l3) * i / len(hist)
        x1 = l3 + (r3 - l3) * (i + 1) / len(hist)
        h = v / hmax * (b3 - t3)
        d.rectangle((x0 + 1, b3 - h, x1 - 1, b3), fill=(255, 127, 14))
    d.text(((l3 + r3) / 2, b3 + 20), "|action−state| (mm)", font=font(13), fill=FG, anchor="mm")
    out = os.path.join(FIG_DIR, "fig_tracking_error.png")
    img.save(out)
    print("已生成：", out)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    episodes = sorted(glob.glob(os.path.join(TASK_DIR, "episode_*")))
    draw_overlay(episodes)
    draw_tracking_error(episodes)


if __name__ == "__main__":
    main()
