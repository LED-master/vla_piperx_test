#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""解析 LeRobot 训练日志 + nvidia-smi CSV，生成训练过程可视化图。"""

import argparse
import os
import re
import sys

sys.path.insert(0, "/usr/lib/python3/dist-packages")
from PIL import Image, ImageDraw, ImageFont
from project_paths import REPORT_FIGURE_DIR

FIG_DIR = str(REPORT_FIGURE_DIR)
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
BG = (255, 255, 255)
FG = (40, 40, 40)
GRID = (228, 228, 228)
COLORS = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40)]


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


NUM = r"([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)"


def parse_log(path):
    rows = []
    tqdm_rows = []
    tqdm_re = re.compile(r"(\d+)/(\d+)\s*\[[^\]]*?,\s*([0-9.]+)\s*s/(?:it|step)")
    with open(path, errors="ignore") as f:
        for line in f:
            if "loss:" in line and "step:" in line:
                m = re.search(r"step:\s*([0-9.]+)([KMB]?)", line)
                if not m:
                    continue
                mult = {"K": 1e3, "M": 1e6, "B": 1e9}.get(m.group(2), 1)
                row = {"step": int(float(m.group(1)) * mult)}
                for k in ("loss", "grdn", "lr", "updt_s", "data_s"):
                    mm = re.search(rf"{k}:\s*{NUM}", line)
                    if mm:
                        row[k] = float(mm.group(1))
                ms = re.search(r"smpl:\s*([0-9.]+)([KMB]?)", line)
                if ms:
                    row["smpl"] = float(ms.group(1)) * {"K": 1e3, "M": 1e6, "B": 1e9}.get(ms.group(2), 1)
                row["raw"] = line.strip()
                rows.append(row)
            else:
                mt = tqdm_re.search(line)
                if mt:
                    tqdm_rows.append((int(mt.group(1)), float(mt.group(3))))
    # 日志里的 step 在 >=1000 时会被缩写成 1K/2K/3K（同一步重复），
    # 这里按日志间隔（通常是 log_freq）还原真实步数。
    if len(rows) >= 2:
        freq = rows[1]["step"] - rows[0]["step"]
        if freq > 0:
            base = rows[0]["step"]
            for i, r in enumerate(rows):
                r["step"] = base + i * freq
    # 去重（同一步保留最后一条）
    dedup = {}
    for r in rows:
        dedup[r["step"]] = r
    return [dedup[k] for k in sorted(dedup)], tqdm_rows


def parse_gpu_csv(path):
    out = []
    with open(path, errors="ignore") as f:
        for line in f:
            if "MiB" not in line and "%" not in line:
                continue
            parts = [p.strip() for p in line.split(",")]
            vals = {}
            for p in parts:
                for key, pat in (("mem_used", r"([0-9.]+)\s*MiB"), ("mem_total", r"([0-9.]+)\s*MiB"),
                                 ("util", r"([0-9.]+)\s*%"), ("power", r"([0-9.]+)\s*W"),
                                 ("temp", r"^([0-9.]+)$")):
                    m = re.search(pat, p)
                    if m and key not in vals:
                        vals[key] = float(m.group(1))
            if vals:
                out.append(vals)
    return out


def draw_axes(d, box, xmin, xmax, ymin, ymax, xlabel, ylabel):
    l, t, r, b = box
    for i in range(5):
        yy = t + (b - t) * i / 4
        d.line((l, yy, r, yy), fill=GRID)
        d.text((l - 8, yy), f"{ymax - (ymax - ymin) * i / 4:.4g}", font=font(12), fill=FG, anchor="rm")
    for i in range(6):
        xx = l + (r - l) * i / 5
        d.line((xx, t, xx, b), fill=GRID)
        d.text((xx, b + 16), f"{xmin + (xmax - xmin) * i / 5:.0f}", font=font(12), fill=FG, anchor="ma")
    d.rectangle(box, outline=(140, 140, 140))
    d.text(((l + r) / 2, b + 40), xlabel, font=font(14), fill=FG, anchor="mm")
    d.text((l - 70, (t + b) / 2), ylabel, font=font(14), fill=FG, anchor="mm")


def line_panel(d, box, xs, ys, color, title, xlabel, ylabel):
    l, t, r, b = box
    xmin, xmax = min(xs), max(xs)
    if xmax == xmin:
        xmax = xmin + 1
    ymin, ymax = min(ys), max(ys)
    pad = (ymax - ymin) * 0.1 or max(abs(ymax) * 0.1, 1e-6)
    ymin -= pad
    ymax += pad
    d.text((l, t - 12), title, font=font(16, True), fill=FG, anchor="lm")
    draw_axes(d, box, xmin, xmax, ymin, ymax, xlabel, ylabel)
    pts = [(l + (x - xmin) / (xmax - xmin) * (r - l),
            b - (y - ymin) / (ymax - ymin) * (b - t)) for x, y in zip(xs, ys)]
    if len(pts) >= 2:
        d.line(pts, fill=color, width=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--gpu-csv", default=None)
    args = parser.parse_args()
    os.makedirs(FIG_DIR, exist_ok=True)

    rows, tqdm_rows = parse_log(args.log)
    print(f"parsed {len(rows)} log rows, {len(tqdm_rows)} tqdm lines")
    steps = [r["step"] for r in rows]

    def has(k):
        return all(k in r for r in rows) and len(rows) >= 2

    # loss
    if rows and has("loss"):
        img = Image.new("RGB", (1200, 520), BG)
        d = ImageDraw.Draw(img)
        d.text((600, 28), "π0.5 训练 Loss", font=font(24, True), fill=FG, anchor="mm")
        line_panel(d, (130, 90, 1150, 440), steps, [r["loss"] for r in rows], COLORS[0],
                   f"最终 loss = {rows[-1]['loss']:.4f}", "step", "loss")
        img.save(os.path.join(FIG_DIR, "fig_train_loss.png"))
        print("生成 fig_train_loss.png")

    # lr + grad norm
    img = Image.new("RGB", (1220, 560), BG)
    d = ImageDraw.Draw(img)
    d.text((610, 28), "π0.5 训练过程：学习率 / 梯度范数", font=font(24, True), fill=FG, anchor="mm")
    if has("lr"):
        line_panel(d, (140, 100, 580, 470), steps, [r["lr"] for r in rows], COLORS[1], "学习率 lr", "step", "lr")
    if has("grdn"):
        line_panel(d, (680, 100, 1160, 470), steps, [r["grdn"] for r in rows], COLORS[2], "梯度范数 grdn", "step", "grdn")
    img.save(os.path.join(FIG_DIR, "fig_train_lr_grad.png"))
    print("生成 fig_train_lr_grad.png")

    # step time
    if has("updt_s") or has("data_s"):
        img = Image.new("RGB", (1200, 520), BG)
        d = ImageDraw.Draw(img)
        d.text((600, 28), "π0.5 训练速度（秒/步）", font=font(24, True), fill=FG, anchor="mm")
        if has("updt_s"):
            line_panel(d, (140, 100, 1150, 440), steps, [r["updt_s"] for r in rows], COLORS[0],
                       f"更新耗时 updt_s（中位 {sorted(r['updt_s'] for r in rows)[len(rows)//2]:.3f}s）", "step", "s/step")
        elif has("data_s"):
            line_panel(d, (140, 100, 1150, 440), steps, [r["data_s"] for r in rows], COLORS[0],
                       "数据加载耗时 data_s", "step", "s/step")
        img.save(os.path.join(FIG_DIR, "fig_train_speed.png"))
        print("生成 fig_train_speed.png")

    # GPU
    if args.gpu_csv and os.path.exists(args.gpu_csv):
        g = parse_gpu_csv(args.gpu_csv)
        if g:
            img = Image.new("RGB", (1200, 900), BG)
            d = ImageDraw.Draw(img)
            d.text((600, 28), "训练期间 GPU 占用（nvidia-smi 采样）", font=font(24, True), fill=FG, anchor="mm")
            idx = list(range(len(g)))
            line_panel(d, (140, 100, 1150, 330), idx, [x.get("mem_used", 0) for x in g], COLORS[0],
                       "显存占用 (MiB)", "sample", "MiB")
            line_panel(d, (140, 420, 1150, 650), idx, [x.get("util", 0) for x in g], COLORS[2],
                       "GPU 利用率 (%)", "sample", "%")
            line_panel(d, (140, 740, 1150, 960) if False else (140, 760, 1150, 940), idx,
                       [x.get("power", 0) for x in g], COLORS[3], "功耗 (W)", "sample", "W")
            img.save(os.path.join(FIG_DIR, "fig_train_gpu.png"))
            print("生成 fig_train_gpu.png")


if __name__ == "__main__":
    main()
