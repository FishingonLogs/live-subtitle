"""App 資料夾。可用環境變數 LIVESUB_HOME 整個改到別處（測試、可攜版）。"""

from __future__ import annotations

import os
from pathlib import Path

APP = "live-subtitle"


def _home() -> Path | None:
    v = os.environ.get("LIVESUB_HOME")
    return Path(v) if v else None


def config_dir() -> Path:
    h = _home()
    if h:
        return h
    from platformdirs import user_config_dir

    # 不漫遊：等級與硬體綁定，網域漫遊設定檔會把 A 機的等級帶到 B 機
    return Path(user_config_dir(APP, appauthor=False, roaming=False))


def data_dir() -> Path:
    h = _home()
    if h:
        return h
    from platformdirs import user_data_dir

    return Path(user_data_dir(APP, appauthor=False))


def bundle_dir() -> Path | None:
    """免安裝版資料夾（啟動器設定 LIVESUB_BUNDLE_DIR）；一般安裝為 None。"""
    v = os.environ.get("LIVESUB_BUNDLE_DIR")
    return Path(v) if v else None


def bundle_models_dir() -> Path | None:
    b = bundle_dir()
    return b / "models" if b else None


def models_dir() -> Path:
    return data_dir() / "models"


def cache_dir() -> Path:
    return data_dir() / "cache"


def config_file() -> Path:
    return config_dir() / "config.toml"
