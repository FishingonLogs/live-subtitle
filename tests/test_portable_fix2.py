"""免安裝版第二輪審查修正。"""

import os
import threading
import zipfile

import pytest

from livesub import diagnostics, models, paths, setup_cli
from tests.test_portable import KEY, _bundle_copy, _install, _run_dialog, bundle  # noqa: F401
from tests.test_portable_fix import _hw, _model_entries, _pack
import sys


# --- 1. 沒有中文語音 ---

@pytest.mark.parametrize("skip", [False, True])
def test_choose_without_zh_voice_ignores_text_checks(monkeypatch, skip):
    monkeypatch.setattr(setup_cli, "bench_audio", lambda: (None, None))
    monkeypatch.setattr(setup_cli, "ensure_models", lambda p: None)
    monkeypatch.setattr(setup_cli, "probe", lambda p, a, e: {"ok": True, "text": "", "decode_5s": 0.1,
                                                             "similarity": None, "partial_text": "",
                                                             "partial_similarity": None})
    p, _ = setup_cli.choose(_hw(), None, skip)
    assert p.name == "cpu-low"


def test_choose_without_zh_voice_still_checks_time_budget_but_cpu_low_kept(monkeypatch):
    monkeypatch.setattr(setup_cli, "bench_audio", lambda: (None, None))
    monkeypatch.setattr(setup_cli, "ensure_models", lambda p: None)
    monkeypatch.setattr(setup_cli, "probe", lambda p, a, e: {"ok": True, "text": "", "decode_5s": 99.0,
                                                             "similarity": None})
    p, log = setup_cli.choose(_hw(), None, False)
    assert p.name == "cpu-low" and log[-1]["slow_warning"] is True


def test_choose_with_expected_text_still_rejects_empty(monkeypatch):
    monkeypatch.setattr(setup_cli, "bench_audio", lambda: (None, "你好"))
    monkeypatch.setattr(setup_cli, "ensure_models", lambda p: None)
    monkeypatch.setattr(setup_cli, "probe", lambda p, a, e: {"ok": True, "text": "", "decode_5s": 0.1,
                                                             "similarity": None})
    with pytest.raises(SystemExit):
        setup_cli.choose(_hw(), None, False)


# --- 2. --conservative ---

def _main_conservative(monkeypatch, argv):
    seen = {}

    def choose(hw, forced, skip):
        seen["forced"], seen["skip"] = forced, skip
        from livesub import profiles
        return profiles.PROFILES[forced or "cpu-low"], []

    monkeypatch.setattr(setup_cli, "choose", choose)
    monkeypatch.setattr(setup_cli, "probe_translation", lambda p: {"ok": True})
    monkeypatch.setattr(setup_cli.models, "check_policy", lambda: [])
    assert setup_cli.main(argv) == 0
    return seen


def test_conservative_flag_does_not_write_override(monkeypatch):
    from livesub import config

    seen = _main_conservative(monkeypatch, ["--conservative", "--no-shortcut"])
    assert seen == {"forced": "cpu-low", "skip": True}
    s = config.load()
    assert s.runtime.profile == "cpu-low" and s.runtime.profile_override == ""


def test_profile_flag_still_writes_override(monkeypatch):
    from livesub import config

    _main_conservative(monkeypatch, ["--profile", "cpu-low", "--no-shortcut"])
    assert config.load().runtime.profile_override == "cpu-low"


def test_conservative_command_uses_flag_and_retry_uses_default(qtbot):
    from livesub.ui import firstrun

    assert firstrun.conservative_command()[-1] == "--conservative"
    assert "--profile" not in firstrun.conservative_command()
    code = "import sys; print('RUN ' + sys.argv[1]); sys.exit(1)"
    dlg = firstrun.FirstRunDialog(command=[sys.executable, "-c", code, "default"],
                                  conservative=[sys.executable, "-c", code, "cons"])
    qtbot.addWidget(dlg)
    dlg.show()
    qtbot.waitUntil(dlg.retry_button.isEnabled, timeout=20000)
    dlg.conservative_button.click()
    qtbot.waitUntil(lambda: "RUN cons" in dlg._text.toPlainText() and dlg.retry_button.isEnabled(), timeout=20000)
    dlg.retry_button.click()
    qtbot.waitUntil(lambda: "RUN default" in dlg._text.toPlainText(), timeout=20000)
    assert dlg._cmd == dlg._command


# --- 3. 取消與結束碼 ---

def test_cancel_after_success_accepts(qtbot):
    dlg = _run_dialog(qtbot, [sys.executable, "-c", "print('ok')"])
    dlg.show()
    qtbot.waitUntil(lambda: not dlg.finish_button.isHidden(), timeout=20000)
    dlg.cancel_button.click()
    assert dlg.result() == 1  # Accepted


def test_cancel_before_success_rejects(qtbot):
    dlg = _run_dialog(qtbot, [sys.executable, "-c", "import time; time.sleep(30)"])
    dlg.show()
    qtbot.waitUntil(lambda: dlg._proc is not None, timeout=5000)
    dlg.cancel_button.click()
    assert dlg.result() == 0


def test_run_returns_zero_when_user_cancels_setup(monkeypatch, qapp):
    from livesub import __main__ as m

    monkeypatch.setattr(m, "needs_setup", lambda s, p=None: True)
    monkeypatch.setattr("livesub.ui.firstrun.run_first_run", lambda *a: False)
    from PySide6.QtWidgets import QApplication

    class Reuse(QApplication):  # 測試行程已經有一個 QApplication
        def __new__(cls, argv):
            return qapp

        def __init__(self, argv):
            pass

    monkeypatch.setattr("PySide6.QtWidgets.QApplication", Reuse)
    import argparse

    assert m._run(argparse.Namespace(config=None, profile=None)) == 0


# --- 4. 單一實例 ---

def test_lock_other_error_does_not_block(monkeypatch):
    from PySide6.QtCore import QLockFile

    from livesub.__main__ import acquire_instance_lock

    monkeypatch.setattr(QLockFile, "tryLock", lambda self, t=0: False)
    monkeypatch.setattr(QLockFile, "error", lambda self: QLockFile.LockError.PermissionError)
    assert acquire_instance_lock() == (None, False)
    monkeypatch.setattr(QLockFile, "error", lambda self: QLockFile.LockError.LockFailedError)
    assert acquire_instance_lock() == (None, True)


def test_lock_stale_time_disabled():
    from livesub.__main__ import acquire_instance_lock

    lock, _ = acquire_instance_lock()
    try:
        assert lock.staleLockTime() == 0
    finally:
        lock.unlock()


def test_main_skips_lock_for_test_flags(monkeypatch, qapp):
    from livesub import __main__ as m

    calls = []
    monkeypatch.setattr(m, "acquire_instance_lock", lambda: calls.append(1) or (None, True))
    monkeypatch.setattr(m, "_setup_logging", lambda v: None)
    monkeypatch.setattr(m, "_run", lambda a: 7)
    assert m.main(["--quit-after", "1"]) == 7
    assert m.main(["--source", "x.wav"]) == 7
    assert m.main(["--screenshot", "x.png"]) == 7
    assert calls == []


def test_already_running_message():
    from livesub.__main__ import ALREADY_RUNNING

    assert "可能正在第一次設定" in ALREADY_RUNNING and "工作列" in ALREADY_RUNNING


# --- 5. 舊格式 log ---

def test_strip_old_format_lines_mixed_with_new():
    from livesub.core.textproc import LOG_TEXT_MARK as M

    log = ("2026-12-01 10:00:00,001 INFO livesub.core.pipeline: final #3 [zh/切段] 1.20s asr=0.50s：舊格式字幕甲乙\n"
           "2026-12-01 10:00:01,001 DEBUG livesub.core.pipeline: 丟棄辨識結果 '謝謝收看'（low_conf=True, voiced=0.20）\n"
           '2026-12-01 10:00:02,001 DEBUG livesub.core.pipeline: 丟棄辨識結果 "it\'s ok"（low_conf=False）\n'
           "2026-12-01 10:00:03,001 INFO livesub.core.pipeline: final #4 [en] 1.00s asr=0.40s：old line 1\n續行內容\n"
           f"2026-12-01 10:00:04,001 INFO livesub.core.pipeline: final #5 [zh] 1.00s asr=0.40s：{M}新格式\n"
           "2026-12-01 10:00:05,001 INFO livesub.app: 啟動")
    out = diagnostics.strip_subtitle_text(log)
    for secret in ("舊格式字幕甲乙", "謝謝收看", "it's ok", "old line", "續行內容", "新格式"):
        assert secret not in out
    assert "final #3 [zh/切段] 1.20s asr=0.50s：<字幕內容已移除" in out
    assert "丟棄辨識結果 <字幕內容已移除" in out and "（low_conf=True, voiced=0.20）" in out
    assert "啟動" in out and M not in out


# --- 6. _swap_in ---

def test_swap_in_uses_unique_old_when_stale_old_cannot_be_removed(tmp_path, monkeypatch):
    target = tmp_path / "m"
    target.mkdir()
    (target / "f").write_text("old")
    stale = tmp_path / "m.old"
    stale.mkdir()
    tmp = tmp_path / "m.partial"
    tmp.mkdir()
    (tmp / "f").write_text("new")
    real = models.shutil.rmtree

    def rmtree(p, *a, **k):
        if str(p) == str(stale):
            return
        return real(p, *a, **k)

    monkeypatch.setattr(models.shutil, "rmtree", rmtree)
    models._swap_in(tmp, target)
    assert (target / "f").read_text() == "new" and stale.exists()


def test_swap_in_restores_old_when_replace_fails(tmp_path, monkeypatch):
    target = tmp_path / "m"
    target.mkdir()
    (target / "f").write_text("old")
    tmp = tmp_path / "m.partial"
    tmp.mkdir()
    real = models._rename_retry

    def rename(src, dst):
        if src == tmp:
            raise PermissionError("locked")
        return real(src, dst)

    monkeypatch.setattr(models, "_rename_retry", rename)
    with pytest.raises(PermissionError):
        models._swap_in(tmp, target)
    assert (target / "f").read_text() == "old"


def test_swap_in_restore_failure_raises_original(tmp_path, monkeypatch):
    target = tmp_path / "m"
    target.mkdir()
    tmp = tmp_path / "m.partial"
    tmp.mkdir()
    real = models._rename_retry

    def rename(src, dst):
        if src == tmp:
            raise PermissionError("original")
        if dst == target:
            raise OSError("restore failed")
        return real(src, dst)

    monkeypatch.setattr(models, "_rename_retry", rename)
    with pytest.raises(PermissionError, match="original"):
        models._swap_in(tmp, target)


def test_swap_in_old_cleanup_failure_is_only_logged(tmp_path, monkeypatch):
    target = tmp_path / "m"
    target.mkdir()
    tmp = tmp_path / "m.partial"
    tmp.mkdir()
    (tmp / "f").write_text("new")
    real = models.shutil.rmtree

    def rmtree(p, *a, **k):
        if str(p).endswith(".old") and not k.get("ignore_errors"):
            raise OSError("busy")
        return real(p, *a, **k)

    monkeypatch.setattr(models.shutil, "rmtree", rmtree)
    models._swap_in(tmp, target)
    assert (target / "f").read_text() == "new"


# --- 7. import_pack ---

def test_import_pack_only_flat_registered_filenames(tmp_path):
    name = models._dirname(KEY)
    entries = _model_entries(tmp_path)
    entries[f"models/{name}/sub/model.bin"] = b"deep"
    entries[f"models/{name}/extra.exe"] = b"bad"
    entries[f"models/{name}/README.md"] = b"doc"
    models.import_pack(_pack(tmp_path, entries))
    got = {p.name for p in (paths.models_dir() / name).iterdir()}
    assert got == {*models.REGISTRY[KEY].files, models.MANIFEST, "README.md"}


def test_import_pack_rejects_hash_mismatch(tmp_path):
    entries = _model_entries(tmp_path)
    k = next(k for k in entries if k.endswith("model.bin"))
    entries[k] = b"y"  # 大小相同、內容不同
    assert models.import_pack(_pack(tmp_path, entries)) == []
    assert not models.is_downloaded(KEY)
    assert not list(paths.models_dir().glob("*.importing"))


def test_import_pack_skips_item_on_oserror(tmp_path, monkeypatch):
    entries = _model_entries(tmp_path)
    seen = []
    real_open = open

    def fake_open(p, mode="r", *a, **k):
        if "wb" in mode and str(p).endswith("tokenizer.json"):
            raise OSError("disk")
        return real_open(p, mode, *a, **k)

    monkeypatch.setattr(models, "open", fake_open, raising=False)
    assert models.import_pack(_pack(tmp_path, entries), progress=seen.append) == []
    assert any("略過" in m for m in seen)


def test_import_pack_cancel_before_files_cleans_up(tmp_path):
    ev = threading.Event()
    ev.set()
    assert models.import_pack(_pack(tmp_path, _model_entries(tmp_path)), cancel=ev) == []
    assert not models.is_downloaded(KEY) and not list(paths.models_dir().glob("*.importing"))


def test_import_pack_cancel_midway_keeps_completed_keys(tmp_path):
    ev = threading.Event()
    e1 = _model_entries(tmp_path, prefix="models/", key="whisper-base")
    e2 = _model_entries(tmp_path, prefix="models/", key="whisper-tiny")
    z = _pack(tmp_path, {**e1, **e2})
    calls = {"n": 0}
    real = models._verify_dir

    def verify(key, d):
        calls["n"] += 1
        ev.set()  # 第一個模型驗證後取消：第二個不該換上
        return real(key, d)

    models._verify_dir, orig = verify, models._verify_dir
    try:
        done = models.import_pack(z, cancel=ev)
    finally:
        models._verify_dir = orig
    assert len(done) == 1 and calls["n"] == 1
    assert not list(paths.models_dir().glob("*.importing"))


def test_firstrun_cancel_sets_import_event_and_ignores_late_result(qtbot):
    dlg = _run_dialog(qtbot, [sys.executable, "-c", "import time; time.sleep(30)"])
    dlg.show()
    dlg.reject()
    assert dlg._import_cancel.is_set()
    before = dlg._text.toPlainText()
    dlg._import_done(["x"], None)
    assert dlg._text.toPlainText() == before


# --- 8. diagexport ---

def test_export_async_bridge_parent_is_qapp_and_survives_owner_deletion(qtbot, monkeypatch):
    from PySide6.QtWidgets import QApplication, QWidget

    from livesub.ui import diagexport

    revealed, called = [], []
    gate = threading.Event()

    def slow_export():
        gate.wait(5)
        return "OUT"

    monkeypatch.setattr(diagnostics, "export", slow_export)
    monkeypatch.setattr(diagnostics, "reveal", revealed.append)
    owner = QWidget()
    bridges = []
    real = diagexport._Bridge

    class Spy(real):
        def __init__(self, parent, cb):
            super().__init__(parent, cb)
            bridges.append(self)

    monkeypatch.setattr(diagexport, "_Bridge", Spy)
    diagexport.export_async(owner, lambda o, e: called.append(o))
    assert bridges[0].parent() is QApplication.instance()
    owner.deleteLater()
    del owner
    QApplication.sendPostedEvents(None, 0)
    gate.set()
    qtbot.waitUntil(lambda: revealed == ["OUT"], timeout=5000)
    assert called == []


def test_export_async_calls_back_when_owner_alive(qtbot, monkeypatch):
    from PySide6.QtWidgets import QWidget

    from livesub.ui import diagexport

    monkeypatch.setattr(diagnostics, "export", lambda: "OUT")
    owner = QWidget()
    qtbot.addWidget(owner)
    got = []
    diagexport.export_async(owner, lambda o, e: got.append((o, e)))
    qtbot.waitUntil(lambda: got == [("OUT", None)], timeout=5000)


# --- 9. is_downloaded 順序 ---

def test_is_downloaded_checks_user_dir_first(bundle, monkeypatch):
    _install(models.user_dir(KEY), KEY)
    monkeypatch.setattr(models, "_bundle_dir", lambda k: pytest.fail("不該去找 bundle"))
    assert models.is_downloaded(KEY)


# --- 第三輪：保守模式清掉舊的手動指定、首次換上不誤報、鎖資料夾建立失敗不擋啟動 ---

def test_conservative_clears_stale_override(monkeypatch):
    from livesub import config

    s = config.load()
    s.runtime.profile_override = "intel-gpu"
    config.save(s)
    seen = _main_conservative(monkeypatch, ["--conservative", "--no-shortcut"])
    assert seen == {"forced": "cpu-low", "skip": True}
    r = config.load().runtime
    assert r.profile == "cpu-low" and r.profile_override == ""


def test_swap_in_first_time_does_not_warn(tmp_path, caplog):
    target = tmp_path / "m"
    tmp = tmp_path / "m.partial"
    tmp.mkdir()
    (tmp / "f").write_text("new")
    with caplog.at_level("WARNING"):
        models._swap_in(tmp, target)
    assert (target / "f").read_text() == "new"
    assert "刪除舊模型備份失敗" not in caplog.text


def test_instance_lock_mkdir_failure_does_not_block(monkeypatch, tmp_path):
    from livesub import __main__ as m, paths

    bad = tmp_path / "cfg"
    monkeypatch.setattr(paths, "config_dir", lambda: bad)
    monkeypatch.setattr(type(bad), "mkdir", lambda self, *a, **k: (_ for _ in ()).throw(PermissionError("denied")))
    assert m.acquire_instance_lock() == (None, False)
