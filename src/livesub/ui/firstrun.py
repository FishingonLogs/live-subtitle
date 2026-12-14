"""第一次開啟：在子程序裡跑 livesub.setup_cli（下載模型、校正、寫設定），即時顯示輸出。"""

from __future__ import annotations

import codecs
import re
import subprocess
import sys
import threading
import time

from PySide6.QtCore import QProcess, QProcessEnvironment, Signal
from PySide6.QtWidgets import (QDialog, QFileDialog, QHBoxLayout, QLabel, QPlainTextEdit, QProgressBar,
                               QPushButton, QVBoxLayout, QWidget)

from .. import models, paths

INTRO = "第一次開啟要下載模型（約 1 GB）並測試這台電腦的速度，大約需要 5–15 分鐘，請保持網路連線。"
FAILED = ("設定沒有完成（錯誤碼 {code}）。可以先按「重試」；若一直失敗，按「用最保守模式重試」（字幕會比較慢）。"
          "學校或公司網路擋下載時，可按「匯入模型包」選擇另外下載的模型包 zip。")
DONE = "設定完成！"
WARN_PREFIX = "提醒："
_LINE_SPLIT = re.compile(r"\r\n|\r|\n")


def default_command() -> list[str]:
    return [sys.executable, "-m", "livesub.setup_cli", "--no-shortcut"]


def conservative_command() -> list[str]:
    return default_command() + ["--conservative"]


def kill_tree(proc: QProcess) -> None:
    """結束子程序與它底下的所有程序（setup 會再開 PowerShell 等孫程序）。"""
    if proc.state() == QProcess.ProcessState.NotRunning:
        return
    pid = proc.processId()
    if sys.platform == "win32" and pid:
        try:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(pid)], capture_output=True, timeout=10,
                           creationflags=0x08000000)
        except (OSError, subprocess.SubprocessError):
            pass
    proc.kill()
    proc.waitForFinished(3000)


class FirstRunDialog(QDialog):
    _importProgress = Signal(str)
    _importDone = Signal(object, object)

    def __init__(self, parent: QWidget | None = None, command: list[str] | None = None,
                 conservative: list[str] | None = None):
        super().__init__(parent)
        self.setWindowTitle("即時字幕－第一次設定")
        self.resize(640, 420)
        self._command = command or default_command()
        self._conservative = conservative or conservative_command()
        self._cmd = self._command
        self._succeeded = False
        self._import_cancel = threading.Event()
        self._proc: QProcess | None = None
        self._buf = ""
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._log = None
        self._started = False
        self._cancelling = False
        self._warnings: list[str] = []

        self._intro = QLabel(INTRO)
        self._intro.setWordWrap(True)
        self._text = QPlainTextEdit()
        self._text.setReadOnly(True)
        self._bar = QProgressBar()
        self._bar.setRange(0, 0)
        self.finish_button = QPushButton("開始使用")
        self.finish_button.setDefault(True)
        self.finish_button.hide()
        self.retry_button = QPushButton("重試")
        self.conservative_button = QPushButton("用最保守模式重試")
        self.import_button = QPushButton("匯入模型包…")
        self.export_button = QPushButton("匯出診斷資料")
        self.cancel_button = QPushButton("取消")
        self._set_actions(False)
        self.finish_button.clicked.connect(self.accept)
        self.retry_button.clicked.connect(lambda: self.start(self._command))
        self.conservative_button.clicked.connect(lambda: self.start(self._conservative))
        self.import_button.clicked.connect(self._import)
        self.export_button.clicked.connect(self._export)
        self.cancel_button.clicked.connect(self.reject)
        self._importProgress.connect(self._emit)
        self._importDone.connect(self._import_done)

        row = QHBoxLayout()
        row.addStretch(1)
        for b in (self.finish_button, self.retry_button, self.conservative_button, self.import_button,
                  self.export_button, self.cancel_button):
            row.addWidget(b)
        lay = QVBoxLayout(self)
        for w in (self._intro, self._text, self._bar):
            lay.addWidget(w)
        lay.addLayout(row)

    def _set_actions(self, enabled: bool) -> None:
        for b in (self.retry_button, self.conservative_button, self.import_button):
            b.setEnabled(enabled)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if not self._started:
            self.start()

    def _open_log(self, cmd: list[str]) -> None:
        if self._log:
            self._log.close()
            self._log = None
        try:
            log_path = paths.data_dir() / "setup.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log = open(log_path, "a", encoding="utf-8")
            self._log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd[1:])} ===\n")
            self._log.flush()
        except OSError:
            self._log = None

    def start(self, cmd: list[str] | None = None, clear: bool = True) -> None:
        self._started = True
        self._cmd = cmd or self._command
        self._set_actions(False)
        self._bar.setRange(0, 0)
        if clear:
            self._text.clear()
        self._buf = ""
        self._warnings = []
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")
        self._open_log(self._cmd)

        old = self._proc
        if old is not None:
            for sig in (old.readyReadStandardOutput, old.finished, old.errorOccurred):
                sig.disconnect()
            kill_tree(old)
            old.deleteLater()

        env = QProcessEnvironment.systemEnvironment()
        env.remove("HF_HUB_OFFLINE")
        env.insert("PYTHONIOENCODING", "utf-8")
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        env.insert("HF_HUB_DISABLE_XET", "1")  # xet 下載器不吃 Windows 憑證庫，SSL 檢查的網路會失敗
        proc = QProcess(self)
        proc.setProcessEnvironment(env)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        proc.readyReadStandardOutput.connect(self._read)
        proc.finished.connect(self._finished)
        proc.errorOccurred.connect(self._error)
        self._proc = proc
        proc.start(self._cmd[0], self._cmd[1:])

    def _emit(self, line: str) -> None:
        self._text.appendPlainText(line)
        if self._log:
            try:
                self._log.write(line + "\n")
                self._log.flush()
            except OSError:
                self._log = None

    def _feed(self, text: str) -> None:
        *lines, self._buf = _LINE_SPLIT.split(self._buf + text)
        for ln in lines:
            if ln.strip():
                if ln.startswith(WARN_PREFIX):
                    self._warnings.append(ln[len(WARN_PREFIX):])
                self._emit(ln)

    def _read(self) -> None:
        self._feed(self._decoder.decode(bytes(self._proc.readAllStandardOutput())))

    def _flush(self) -> None:
        self._feed(self._decoder.decode(b"", final=True) + "\n")
        self._buf = ""

    def _fail(self, code: str) -> None:
        self._bar.setRange(0, 1)
        self._bar.setValue(0)
        self._emit(FAILED.format(code=code))
        self._set_actions(True)

    def _finished(self, code: int, status) -> None:
        if self._cancelling:
            return
        self._read()
        self._flush()
        if self._log:
            self._log.write(f"=== 結束碼 {code} ===\n")
            self._log.flush()
        if code == 0 and status == QProcess.ExitStatus.NormalExit:
            self._bar.setRange(0, 1)
            self._bar.setValue(1)
            self._succeeded = True
            self._emit(DONE)
            for w in self._warnings:
                self._emit(w)
            self.retry_button.hide()
            self.conservative_button.hide()
            self.import_button.hide()
            self.finish_button.show()
            self.finish_button.setFocus()
        else:
            self._fail(f"{code}（0x{code & 0xFFFFFFFF:08X}）")

    def _error(self, err) -> None:
        if err == QProcess.ProcessError.FailedToStart and not self._cancelling:
            self._emit(f"無法啟動設定程式：{self._proc.errorString()}")
            self._fail("無法啟動")

    def _pick_zip(self) -> str:
        path, _ = QFileDialog.getOpenFileName(self, "選擇模型包", "", "模型包 (*.zip)")
        return path

    def _import(self) -> None:
        path = self._pick_zip()
        if not path:
            return
        self._set_actions(False)
        self._bar.setRange(0, 0)
        self._emit(f"匯入模型包：{path}")

        def run() -> None:
            try:
                keys, err = models.import_pack(path, progress=self._importProgress.emit,
                                               cancel=self._import_cancel), None
            except Exception as e:
                keys, err = [], e
            self._importDone.emit(keys, err)

        threading.Thread(target=run, daemon=True, name="import-models").start()

    def _import_done(self, keys, err) -> None:
        if self._cancelling:
            return
        if err is not None:
            self._emit(f"匯入失敗：{type(err).__name__}: {err}")
        elif not keys:
            self._emit("這個檔案裡沒有可用的模型，請確認選的是下載頁面上的「模型包」zip。")
        else:
            self._emit("已匯入模型：" + "、".join(keys) + "。接著重新執行設定。")
            self.start(self._command, clear=False)
            return
        self._bar.setRange(0, 1)
        self._bar.setValue(0)
        self._set_actions(True)

    def _export(self) -> None:
        from .diagexport import EXPORTED, export_async

        self.export_button.setEnabled(False)

        def done(out, err) -> None:
            self.export_button.setEnabled(True)
            if err is not None:
                self._emit(f"匯出診斷資料失敗：{type(err).__name__}: {err}")
                return
            self._emit(EXPORTED.format(path=out))
            from .. import diagnostics

            diagnostics.reveal(out)

        export_async(self, done)

    def reject(self) -> None:
        if self._succeeded:  # 設定已成功：取消／關窗視同「開始使用」
            self.accept()
            return
        self._cancelling = True
        self._import_cancel.set()
        if self._proc is not None:
            kill_tree(self._proc)
        if self._log:
            self._log.close()
            self._log = None
        super().reject()

    def done(self, r: int) -> None:
        if self._log:
            self._log.close()
            self._log = None
        super().done(r)


def run_first_run(parent: QWidget | None = None) -> bool:
    return FirstRunDialog(parent).exec() == QDialog.DialogCode.Accepted
