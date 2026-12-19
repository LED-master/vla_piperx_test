#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Piper X <- SO-101 的关节映射（基于官方 lerobot_robot_piper/config_piper.py，按实际需要微调）。

JOINT_SIGNS 基于官方默认微调；wrist_flex 调到 joint_4，且 joint_4 方向已按实测翻转：
    joint_signs = [-1, 1, 1, 1, 1, -1]
    shoulder_pan  -> joint_1
    shoulder_lift -> joint_2
    elbow_flex    -> joint_3
    wrist_flex    -> joint_4
    wrist_roll    -> joint_6
    joint_5 不映射（保持从臂当前值）

单独运行会打印映射表便于核对。
"""

JOINT_NAMES = [f"joint_{i + 1}" for i in range(6)]
JOINT_SIGNS = [-1, 1, 1, 1, 1, -1]
JOINT_ALIASES = {
    "shoulder_pan": "joint_1",
    "shoulder_lift": "joint_2",
    "elbow_flex": "joint_3",
    "wrist_flex": "joint_4",
    "wrist_roll": "joint_6",
}


def map_action(action: dict, current: dict | None = None) -> dict:
    """把 SO-101 leader 的 action 映射为 Piper 6 个关节的目标（同单位，通常为百分比）。

    action  例：{"shoulder_pan.pos": 12.0, ..., "gripper.pos": 40.0}
    current 从臂当前观测，用于 joint_5 这类没有主臂对应的关节保持不动。
    返回：{"joint_1.pos": ..., ..., "joint_6.pos": ..., "gripper.pos": ...}
    """
    current = current or {}
    out = {}

    # 1) 有别名的主臂关节 -> Piper 关节
    for alias, target in JOINT_ALIASES.items():
        alias_key = f"{alias}.pos"
        if alias_key in action:
            out[f"{target}.pos"] = float(action[alias_key])

    # 2) 没有主臂对应的关节（joint_5）保持当前值
    for name in JOINT_NAMES:
        key = f"{name}.pos"
        if key not in out:
            out[key] = float(current.get(key, 0.0))

    # 3) 夹爪单独透传（0~100 百分比或 mm，取决于两侧配置）
    if "gripper.pos" in action:
        out["gripper.pos"] = float(action["gripper.pos"])

    return out


def apply_signs(piper_values: list[float]) -> list[float]:
    """按官方 joint_signs 对 6 个关节逐个翻转方向。"""
    return [v * s for v, s in zip(piper_values, JOINT_SIGNS, strict=True)]


def describe() -> str:
    lines = ["SO-101 关节        ->  Piper X 关节 (符号)", "-" * 46]
    for alias, target in JOINT_ALIASES.items():
        idx = JOINT_NAMES.index(target)
        lines.append(f"{alias:<18} ->  {target}  (sign={JOINT_SIGNS[idx]:+d})")
    idx5 = JOINT_NAMES.index("joint_5")
    lines.append(f"{'(无对应)':<18} ->  joint_5  (sign={JOINT_SIGNS[idx5]:+d}, 保持不动)")
    lines.append(f"{'gripper':<18} ->  gripper.pos  (0~100%)")
    return "\n".join(lines)


if __name__ == "__main__":
    print(describe())
