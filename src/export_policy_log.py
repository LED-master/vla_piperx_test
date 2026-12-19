#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 arm_gui.py 记录的策略运行 JSONL 导出为 CSV/NPZ，并绘制轨迹诊断图。"""

import argparse
import csv
import glob
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, "/usr/lib/python3/dist-packages")

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from project_paths import POLICY_EXPORT_DIR, POLICY_LOG_DIR, PROJECT_ROOT

FONT_REG = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
FONT_BOLD = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
BG = (255, 255, 255)
FG = (35, 35, 35)
GRID = (225, 225, 225)
CMD_COLOR = (30, 110, 190)
FB_COLOR = (230, 120, 25)
RED = (205, 50, 50)
GREEN = (35, 145, 75)
JOINT_COLORS = [
    (31, 119, 180), (255, 127, 14), (44, 160, 44),
    (214, 39, 40), (148, 103, 189), (140, 86, 75),
]


def font(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT_REG, size)


def load_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: JSON 格式错误：{exc}") from exc
    if not rows:
        raise ValueError(f"{path} 中没有策略动作记录")
    return rows


def quantiles(values):
    arr = np.asarray(values, dtype=float)
    qs = np.quantile(arr, [0.0, 0.5, 0.95, 1.0]) if arr.size else [0, 0, 0, 0]
    return {"min": float(qs[0]), "median": float(qs[1]), "p95": float(qs[2]), "max": float(qs[3])}


def export_csv(path, rows, elapsed, interval_ms):
    header = [
        "sample", "elapsed_s", "wall_time_iso", "rtt_ms", "action_age_ms",
        "infer_ms", "interval_ms",
        *[f"state_j{i}_rad" for i in range(1, 7)], "state_gripper_mm",
        *[f"action_raw_j{i}_rad" for i in range(1, 7)], "action_raw_gripper_mm",
        *[f"action_cmd_j{i}_rad" for i in range(1, 7)], "action_cmd_gripper_mm",
    ]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i, r in enumerate(rows):
            state = r["state_feedback"][:6] + [r["gripper_feedback_mm"]]
            raw = r["action_raw"][:7]
            cmd = r["action_cmd"][:6] + [r["gripper_cmd_mm"]]
            iso = datetime.fromtimestamp(r["wall_time"]).astimezone().isoformat(timespec="milliseconds")
            writer.writerow([
                i, f"{elapsed[i]:.6f}", iso, f"{r['rtt_ms']:.3f}",
                f"{r.get('action_age_ms', 0):.3f}", f"{r.get('infer_ms', 0):.3f}",
                f"{interval_ms[i]:.3f}",
                *[f"{x:.8f}" for x in state],
                *[f"{x:.8f}" for x in raw],
                *[f"{x:.8f}" for x in cmd],
            ])


def draw_axes(draw, box, xmin, xmax, ymin, ymax, xlabel, ylabel):
    left, top, right, bottom = box
    for i in range(5):
        yy = top + (bottom - top) * i / 4
        draw.line((left, yy, right, yy), fill=GRID)
        value = ymax - (ymax - ymin) * i / 4
        draw.text((left - 8, yy), f"{value:.3f}", font=font(11), fill=FG, anchor="rm")
    for i in range(6):
        xx = left + (right - left) * i / 5
        draw.line((xx, top, xx, bottom), fill=GRID)
        value = xmin + (xmax - xmin) * i / 5
        draw.text((xx, bottom + 14), f"{value:.1f}", font=font(11), fill=FG, anchor="ma")
    draw.rectangle(box, outline=(125, 125, 125))
    draw.text(((left + right) / 2, bottom + 34), xlabel, font=font(12), fill=FG, anchor="mm")
    draw.text((left - 58, (top + bottom) / 2), ylabel, font=font(12), fill=FG, anchor="mm")


def map_points(box, xs, ys, xmin, xmax, ymin, ymax):
    left, top, right, bottom = box
    if xmax <= xmin:
        xmax = xmin + 1.0
    if ymax <= ymin:
        ymax = ymin + 1.0
    return [
        (left + (x - xmin) / (xmax - xmin) * (right - left),
         bottom - (y - ymin) / (ymax - ymin) * (bottom - top))
        for x, y in zip(xs, ys)
    ]


def series_panel(draw, box, x, series, title, xlabel, ylabel, reference=None, ymax_override=None):
    left, top, right, bottom = box
    xmin, xmax = float(np.min(x)), float(np.max(x))
    values = np.concatenate([np.asarray(y, dtype=float) for _, y, _, _ in series])
    ymin, ymax = float(np.min(values)), float(np.max(values))
    pad = (ymax - ymin) * 0.1 or max(abs(ymax) * 0.1, 1e-3)
    ymin -= pad
    ymax += pad
    if ymax_override is not None:
        ymax = max(ymax, float(ymax_override))
    draw.text((left, top - 14), title, font=font(15, True), fill=FG, anchor="lm")
    draw_axes(draw, box, xmin, xmax, ymin, ymax, xlabel, ylabel)
    if reference is not None:
        ref_y = reference["value"]
        draw.line(map_points(box, [xmin, xmax], [ref_y, ref_y], xmin, xmax, ymin, ymax),
                  fill=(120, 120, 120), width=1)
        draw.text((right - 4, top + 4), reference["label"], font=font(11), fill=(90, 90, 90), anchor="ra")
    for label, ys, color, dashed in series:
        pts = map_points(box, x, ys, xmin, xmax, ymin, ymax)
        if dashed:
            for j in range(0, len(pts) - 1, 8):
                draw.line(pts[j:min(j + 4, len(pts))], fill=color, width=2)
        elif len(pts) >= 2:
            draw.line(pts, fill=color, width=2)


def plot_diagnostics(path, rows, elapsed, interval_ms, summary):
    width, height = 1600, 1500
    image = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(image)
    draw.text(
        (width / 2, 25),
        f"π0.5 真机策略轨迹 — {summary['sample_count']} 点 / {summary['duration_s']:.1f} s / "
        f"{summary['effective_rate_hz']:.2f} Hz",
        font=font(23, True), fill=FG, anchor="mm")
    draw.text(
        (width / 2, 54),
        f"RTT 中位 {summary['rtt_ms']['median']:.1f} ms，P95 {summary['rtt_ms']['p95']:.1f} ms；"
        f"推理中位 {summary['infer_ms']['median']:.1f} ms",
        font=font(14), fill=(80, 80, 80), anchor="mm")

    state = np.asarray(
        [r["state_feedback"][:6] + [r["gripper_feedback_mm"]] for r in rows],
        dtype=float)
    command = np.asarray([r["action_cmd"][:6] + [r["gripper_cmd_mm"]] for r in rows], dtype=float)

    positions = [(82, 108, 780, 305), (880, 108, 1560, 305),
                 (82, 425, 780, 622), (880, 425, 1560, 622),
                 (82, 742, 780, 939), (880, 742, 1560, 939)]
    for i, box in enumerate(positions):
        series = [
            ("下发目标", command[:, i], CMD_COLOR, False),
            ("实测反馈", state[:, i], FB_COLOR, True),
        ]
        title = f"J{i + 1}（rad）   目标/反馈 MAE={summary['mae_per_joint_rad'][i]:.4f}"
        series_panel(draw, box, elapsed, series, title, "elapsed (s)", "rad")
        lx, ty = box[0] + 5, box[1] + 5
        draw.line((lx, ty + 8, lx + 28, ty + 8), fill=CMD_COLOR, width=2)
        draw.text((lx + 34, ty + 8), "目标", font=font(11), fill=FG, anchor="lm")
        draw.line((lx + 90, ty + 8, lx + 118, ty + 8), fill=FB_COLOR, width=2)
        draw.text((lx + 124, ty + 8), "反馈", font=font(11), fill=FG, anchor="lm")

    grip_box = (82, 1070, 635, 1425)
    series_panel(
        draw, grip_box, elapsed,
        [("夹爪命令", command[:, 6], CMD_COLOR, False),
         ("夹爪反馈", state[:, 6], FB_COLOR, True)],
        "夹爪目标与实测（mm）", "elapsed (s)", "mm")

    rtt_box = (735, 1070, 1110, 1425)
    series_panel(
        draw, rtt_box, elapsed,
        [("网络 RTT", [r["rtt_ms"] for r in rows], RED, False),
         ("服务器推理", [r.get("infer_ms", 0.0) for r in rows], GREEN, False)],
        "时延组成（ms）", "elapsed (s)", "ms")

    dt_box = (1210, 1070, 1560, 1425)
    series_panel(
        draw, dt_box, elapsed,
        [("采样间隔", interval_ms, RED, False)],
        "实际控制间隔（ms）", "elapsed (s)", "ms",
        reference={"value": 1000.0 / 30.0, "label": "30 Hz = 33.3 ms"})
    image.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", default=None, help="JSONL 路径；省略时自动取最新一份")
    parser.add_argument("--out-dir", default=str(POLICY_EXPORT_DIR))
    args = parser.parse_args()

    log_path = args.log
    if log_path is None:
        candidates = glob.glob(os.path.join(POLICY_LOG_DIR, "policy_*.jsonl"))
        if not candidates:
            raise SystemExit("没有找到 policy_logs/policy_*.jsonl")
        log_path = max(candidates, key=os.path.getmtime)
    log_path = os.path.abspath(log_path)
    rows = load_rows(log_path)
    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(log_path))[0]

    t = np.asarray([r["request_monotonic"] for r in rows], dtype=float)
    elapsed = t - t[0]
    interval_ms = np.zeros(len(t), dtype=float)
    interval_ms[1:] = np.diff(t) * 1000.0
    state = np.asarray([r["state_feedback"][:6] + [r["gripper_feedback_mm"]] for r in rows], dtype=float)
    raw = np.asarray([r["action_raw"][:7] for r in rows], dtype=float)
    command = np.asarray([r["action_cmd"][:6] + [r["gripper_cmd_mm"]] for r in rows], dtype=float)
    rtt = np.asarray([r["rtt_ms"] for r in rows], dtype=float)
    infer = np.asarray([r.get("infer_ms", 0.0) for r in rows], dtype=float)
    duration = float(elapsed[-1]) if len(elapsed) > 1 else 0.0
    try:
        source_label = str(os.path.relpath(log_path, PROJECT_ROOT))
    except ValueError:
        source_label = log_path
    summary = {
        "source": source_label,
        "sample_count": len(rows),
        "duration_s": duration,
        "effective_rate_hz": (len(rows) - 1) / duration if duration > 0 else 0.0,
        "rtt_ms": quantiles(rtt),
        "infer_ms": quantiles(infer),
        "interval_ms": quantiles(interval_ms[1:]),
        "mae_per_joint_rad": [float(np.mean(np.abs(command[:, i] - state[:, i]))) for i in range(6)],
        "state_min": [float(x) for x in np.min(state, axis=0)],
        "state_max": [float(x) for x in np.max(state, axis=0)],
        "command_min": [float(x) for x in np.min(command, axis=0)],
        "command_max": [float(x) for x in np.max(command, axis=0)],
    }

    csv_path = os.path.join(args.out_dir, f"{stem}.csv")
    npz_path = os.path.join(args.out_dir, f"{stem}.npz")
    png_path = os.path.join(args.out_dir, f"{stem}_trajectory.png")
    json_path = os.path.join(args.out_dir, f"{stem}_summary.json")
    export_csv(csv_path, rows, elapsed, interval_ms)
    np.savez_compressed(
        npz_path, elapsed_s=elapsed, state=state, action_raw=raw, action_cmd=command,
        rtt_ms=rtt, infer_ms=infer, interval_ms=interval_ms)
    plot_diagnostics(png_path, rows, elapsed, interval_ms, summary)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("source:", log_path)
    print("CSV:", csv_path)
    print("NPZ:", npz_path)
    print("PNG:", png_path)
    print("summary:", json_path)


if __name__ == "__main__":
    main()
