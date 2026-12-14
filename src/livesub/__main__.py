"""python -m livesub [--source file.wav] [--profile NAME] [--config PATH] [--start]"""

from __future__ import annotations

import argparse
import faulthandler
import logging
import os
import sys
from pathlib import Path


_crash_file = None  # faulthandler 需要檔案物件一直開著
_instance_lock = None  # 單一實例的鎖要活到程式結束

ALREADY_RUNNING = ("即時字幕已經在執行中（可能正在第一次設定）。"
                   "請看工作列上的視窗，或螢幕右下角系統匣的圖示。")


def acquire_instance_lock():
    """取得單一實例鎖。回傳 (lock, running)：另一個即時字幕在執行時 running 為 True；
    其他錯誤（權限等）不擋啟動，lock 為 None 且 running 為 False。"""
    from PySide6.QtCore import QLockFile

    from . import paths

    d = paths.config_dir()
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logging.getLogger("livesub").warning("單一實例鎖無法建立（%s），不檢查重複啟動", e)
        return None, False
    lock = QLockFile(str(d / "livesub.lock"))
    lock.setStaleLockTime(0)  # 持有者還活著就永遠有效，不因為第一次設定耗時而被判定過期
    if lock.tryLock(0):
        return lock, False
    if lock.error() == QLockFile.LockError.LockFailedError:
        return None, True
    logging.getLogger("livesub").warning("單一實例鎖無法建立（%s），不檢查重複啟動", lock.error())
    return None, False


OPENCC_FAILED = "繁體轉換字典載入失敗，字幕可能顯示簡體字，請按「匯出診斷資料」回報。"


def needs_setup(settings, cli_profile: str | None = None) -> bool:
    """免安裝版第一次開啟（或模型不齊）時要先跑設定；一般安裝不處理。"""
    from . import models, paths, profiles

    if paths.bundle_dir() is None:
        return False
    if not (paths.config_dir() / "setup.json").exists():
        return True
    try:
        p = profiles.resolve(settings.runtime, cli_profile)
    except KeyError:
        return False  # 命令列給錯等級：交給 main 回報
    if p.extra == "cuda":
        return True  # 免安裝版不支援 NVIDIA 等級（舊設定殘留）：重跑設定改選可用的等級
    keys = [p.asr_model, "mt-zh-en", "mt-en-zh"] + ([p.partial_model] if p.partial_model else [])
    return any(not models.is_downloaded(k) for k in keys)


def _setup_logging(verbose: bool) -> None:
    from . import paths

    log_dir = paths.data_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers: list[logging.Handler] = [logging.FileHandler(log_dir / "livesub.log", encoding="utf-8")]
    if sys.stderr is not None:  # pythonw 沒有 stderr
        handlers.append(logging.StreamHandler())
    global _crash_file
    _crash_file = open(log_dir / "crash.log", "a", encoding="utf-8")
    faulthandler.enable(file=_crash_file)
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO, handlers=handlers,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    # pythonw 沒有 stderr：未接住的例外一律寫進 log，否則會無聲消失
    import threading

    def hook(exc_type, exc, tb):
        logging.getLogger("livesub").critical("未處理的例外", exc_info=(exc_type, exc, tb))

    sys.excepthook = hook
    threading.excepthook = lambda a: hook(a.exc_type, a.exc_value, a.exc_traceback)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # 執行期不連網，模型都在本機
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

    ap = argparse.ArgumentParser(prog="livesub", description="即時語音字幕與中英翻譯")
    ap.add_argument("--source", help="用 WAV 檔代替麥克風（示範／測試）")
    ap.add_argument("--profile", help="強制使用某個硬體等級（例如 cpu-high）")
    ap.add_argument("--config", type=Path, help="設定檔路徑")
    ap.add_argument("--start", action="store_true", help="啟動後立即開始收音")
    ap.add_argument("--screenshot", type=Path, help="（測試用）N 秒後截取字幕所在螢幕")
    ap.add_argument("--screenshot-after", type=float, default=8.0)
    ap.add_argument("--quit-after", type=float, help="（測試用）N 秒後自動結束")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    _setup_logging(args.verbose)
    from PySide6.QtWidgets import QApplication, QMessageBox

    global _instance_lock
    if not (args.source or args.quit_after or args.screenshot):  # 測試／示範不取鎖，避免自動化卡在對話框
        _instance_lock, running = acquire_instance_lock()
        if running:
            logging.getLogger("livesub").info("已有另一個即時字幕在執行，結束")
            qapp = QApplication.instance() or QApplication(sys.argv[:1])
            QMessageBox.information(None, "即時字幕", ALREADY_RUNNING)
            return 0
    try:
        return _run(args)
    finally:
        if _instance_lock is not None:
            _instance_lock.unlock()


def _run(args) -> int:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from . import config, profiles
    from .ui.app import LiveSubApp

    settings = config.load(args.config)
    qapp = None
    if needs_setup(settings, args.profile):
        from .ui.firstrun import run_first_run

        qapp = QApplication(sys.argv[:1])
        qapp.setApplicationName("即時字幕")
        qapp.setQuitOnLastWindowClosed(False)
        if not run_first_run():
            return 0  # 使用者取消：不是錯誤，避免啟動器誤報「啟動失敗」
        settings = config.load(args.config)
    try:
        profile = profiles.resolve(settings.runtime, args.profile)
    except KeyError as e:  # 只會是命令列給錯（設定檔的錯名稱已在載入時改回自動偵測）
        logging.getLogger("livesub").error("%s", e)
        if sys.stderr is not None:
            print(e, file=sys.stderr)
        return 2

    notice = profiles.migration_notice(settings, args.profile)
    if notice:
        logging.getLogger("livesub").info("%s", notice)
    from .core import textproc

    if textproc._opencc("s2twp") is None:
        logging.getLogger("livesub").error("OpenCC 簡轉繁字典載入失敗")
        notice = f"{notice}\n{OPENCC_FAILED}" if notice else OPENCC_FAILED
    logging.getLogger("livesub").info("啟動：等級 %s（%s），ASR %s，設定 %s", profile.name, profile.label,
                                      profile.asr_model, args.config or "預設")
    if qapp is None:
        qapp = QApplication(sys.argv[:1])
        qapp.setApplicationName("即時字幕")
        qapp.setQuitOnLastWindowClosed(False)
    app = LiveSubApp(qapp, settings, profile, args.config, args.source, notice=notice,
                     on_notice_shown=lambda: profiles.mark_migration_notice_shown(args.config))
    app.show()
    if args.start or args.source:
        QTimer.singleShot(300, app.start)
    if args.screenshot:
        def shot():
            scr = app.overlay.screen() or qapp.primaryScreen()
            scr.grabWindow(0).save(str(args.screenshot))
            logging.getLogger("livesub").info("截圖：%s", args.screenshot)
        QTimer.singleShot(int(args.screenshot_after * 1000), shot)
    if args.quit_after:
        QTimer.singleShot(int(args.quit_after * 1000), qapp.quit)
    return qapp.exec()


if __name__ == "__main__":
    raise SystemExit(main())
