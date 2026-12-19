#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""项目的统一路径定义，避免脚本依赖当前终端目录。"""

from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
CONFIG_DIR = PROJECT_ROOT / "config"
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

CALIBRATION_FILE = CONFIG_DIR / "so101_calib.json"
RAW_DATASET_ROOT = DATA_DIR / "datasets" / "pi05_raw"
LEROBOT_DATASET_ROOT = DATA_DIR / "datasets" / "piperx_pi05"
POLICY_LOG_DIR = ARTIFACTS_DIR / "policy_logs"
POLICY_EXPORT_DIR = ARTIFACTS_DIR / "policy_exports"
REPORT_FIGURE_DIR = ARTIFACTS_DIR / "report_figures"
REPORTS_DIR = PROJECT_ROOT / "docs"
TRAINING_DIR = ARTIFACTS_DIR / "training"
