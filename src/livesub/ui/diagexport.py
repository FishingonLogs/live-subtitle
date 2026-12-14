"""診斷匯出放到背景執行緒（掃描硬體與 PowerShell 可能要好幾秒），完成後回到主執行緒通知。"""

from __future__ import annotations

import threading

from PySide6.QtCore import QObject, Signal

from .. import diagnostics

EXPORTED = "已匯出：{path}。診斷資料不含字幕內容，使用者名稱已遮蔽。"


class _Bridge(QObject):
    done = Signal(object, object)

    def __init__(self, parent, on_done):
        super().__init__(parent)
        self._on_done = on_done
        self.done.connect(self._finish)

    def _finish(self, out, err) -> None:
        try:
            self._on_done(out, err)
        finally:
            self.deleteLater()


def export_async(owner: QObject, on_done) -> None:
    """on_done(path, error) 在主執行緒呼叫；成功時 error 為 None。

    橋接物件掛在 QApplication 上，對話框先被關掉也不會讓背景結果無處可去；
    owner 已被刪除時不呼叫 on_done（它會碰到 UI），但成功匯出的檔案仍照常 reveal。
    """
    from PySide6.QtWidgets import QApplication
    from shiboken6 import isValid

    def finish(out, err) -> None:
        if isValid(owner):
            on_done(out, err)
        elif err is None:
            diagnostics.reveal(out)

    bridge = _Bridge(QApplication.instance(), finish)

    def run() -> None:
        try:
            out, err = diagnostics.export(), None
        except Exception as e:
            out, err = None, e
        try:
            bridge.done.emit(out, err)
        except RuntimeError:  # bridge 在匯出途中被刪（程式結束）
            pass

    threading.Thread(target=run, daemon=True, name="diag-export").start()
