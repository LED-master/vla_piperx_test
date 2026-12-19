#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成主从臂映射示意图（SO-101 -> Piper X）。"""

import os
import sys

sys.path.insert(0, "/usr/lib/python3/dist-packages")
from PIL import Image, ImageDraw, ImageFont
from project_paths import REPORT_FIGURE_DIR

FIG_DIR = str(REPORT_FIGURE_DIR)
FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"

BG = (255, 255, 255)
FG = (40, 40, 40)


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


def box(d, x, y, w, h, text, fill, outline, text_fill=(255, 255, 255), size=16, bold=False, dashed=False):
    if dashed:
        # 手动画虚线边框
        dash = 8
        for i in range(0, w, dash * 2):
            d.line((x + i, y, min(x + i + dash, x + w), y), fill=outline, width=2)
            d.line((x + i, y + h, min(x + i + dash, x + w), y + h), fill=outline, width=2)
        for i in range(0, h, dash * 2):
            d.line((x, y + i, x, min(y + i + dash, y + h)), fill=outline, width=2)
            d.line((x + w, y + i, x + w, min(y + i + dash, y + h)), fill=outline, width=2)
        d.rectangle((x + 1, y + 1, x + w - 1, y + h - 1), fill=fill)
    else:
        d.rounded_rectangle((x, y, x + w, y + h), radius=10, fill=fill, outline=outline, width=2)
    d.text((x + w / 2, y + h / 2), text, font=font(size, bold), fill=text_fill, anchor="mm")


def arrow(d, x0, y0, x1, y1, color=(80, 80, 80), width=3):
    d.line((x0, y0, x1, y1), fill=color, width=width)
    # 箭头头部
    import math
    ang = math.atan2(y1 - y0, x1 - x0)
    for da in (math.radians(25), -math.radians(25)):
        d.line((x1, y1, x1 - 16 * math.cos(ang + da), y1 - 16 * math.sin(ang + da)), fill=color, width=width)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    W, H = 1420, 900
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((W // 2, 36), "SO-101 主臂 → Piper X 从臂 映射（实测配置）",
           font=font(28, True), fill=FG, anchor="mm")

    d.text((320, 96), "SO-101 主臂（STS3215 舵机 ID）", font=font(18, True), fill=FG, anchor="mm")
    d.text((1080, 96), "Piper X 从臂（关节）", font=font(18, True), fill=FG, anchor="mm")

    left = [
        ("ID1  shoulder_pan", "肩/底座左右"),
        ("ID2  shoulder_lift", "肩部抬落"),
        ("ID3  elbow_flex", "肘部弯伸"),
        ("ID4  wrist_flex", "腕部俯仰"),
        ("ID5  wrist_roll", "腕部旋转"),
        ("ID6  gripper", "夹爪开合"),
    ]
    right = [
        ("J1 (joint_1)", -1),
        ("J2 (joint_2)", 1),
        ("J3 (joint_3)", 1),
        ("J4 (joint_4)", 1),
        ("J6 (joint_6)", -1),
        ("夹爪 gripper", None),
    ]

    y0, dy, bh, bw = 140, 90, 56, 380
    lx, rx = 120, 920
    for i, (name, cn) in enumerate(left):
        y = y0 + i * dy
        box(d, lx, y, bw, bh, f"{name}  ·  {cn}", (46, 110, 170), (30, 80, 130), size=17)

    for i, (name, sign) in enumerate(right):
        y = y0 + i * dy
        txt = name if sign is None else f"{name}"
        box(d, rx, y, 380, bh, txt, (210, 120, 40), (170, 90, 20), size=18, bold=True)
        # 箭头
        arrow(d, lx + bw + 8, y + bh / 2, rx - 8, y + bh / 2, color=(90, 90, 90), width=3)
        if sign is not None:
            d.text(((lx + bw + rx) / 2, y + bh / 2 - 18), f"sign {'+1' if sign > 0 else '−1'}",
                   font=font(15, True), fill=(180, 40, 40) if sign < 0 else (30, 120, 60), anchor="mm")
        else:
            d.text(((lx + bw + rx) / 2, y + bh / 2 - 18), "0~100% → mm",
                   font=font(15, True), fill=(90, 90, 90), anchor="mm")

    # J5 无对应
    y5 = y0 + 6 * dy
    box(d, rx, y5, 380, bh, "J5 (joint_5)  ·  无主臂对应，保持当前值",
        (238, 238, 238), (150, 150, 150), text_fill=(80, 80, 80), size=16, dashed=True)

    # 底部说明
    d.line((80, 740, W - 80, 740), fill=(200, 200, 200), width=1)
    notes = [
        "JOINT_SIGNS = [-1, +1, +1, +1, +1, −1]   （官方默认 joint_4 = −1，实测方向反了，已翻正为 +1）",
        "ID4 wrist_flex：官方默认映射到 J5；按实测调整到 J4，因此 J5 无主臂驱动、保持当前值",
        "链路：舵机原始值 0~4095 → 标定解绕 → 百分比 −100~100 → 定向角度 → ×sign → 限幅 → move_j (rad)",
    ]
    for i, t in enumerate(notes):
        d.text((80, 770 + i * 34), t, font=font(16), fill=FG, anchor="lm")

    out = os.path.join(FIG_DIR, "fig_mapping_diagram.png")
    img.save(out)
    print("已生成：", out)


if __name__ == "__main__":
    main()
