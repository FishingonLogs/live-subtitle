"""免安裝版：模型雙位置、第一次設定判斷、setup 的 bundle 模式、診斷匯出、第一次開啟視窗。"""

import json
import sys
import zipfile

import pytest

from livesub import config, diagnostics, hardware, models, paths, profiles, setup_cli

from PySide6.QtCore import QProcess

KEY = "whisper-base"
NOT_RUNNING = QProcess.ProcessState.NotRunning


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    b = tmp_path / "bundle"
    (b / "models").mkdir(parents=True)
    monkeypatch.setenv("LIVESUB_BUNDLE_DIR", str(b))
    return b


def _install(d, key=KEY, content=b"x"):
    d.mkdir(parents=True)
    files = {}
    for f in models.REGISTRY[key].files:
        (d / f).write_bytes(content)
        files[f] = {"size": len(content), "sha256": models._sha256(d / f)}
    (d / models.MANIFEST).write_text(json.dumps({"revision": models.REGISTRY[key].revision, "files": files}))
    return d


def _bundle_copy(bundle, key=KEY, content=b"x"):
    return _install(bundle / "models" / models.user_dir(key).name, key, content)


def _snapshot(d):
    return {p.name: p.read_bytes() for p in sorted(d.iterdir())}


def test_bundle_dir_reads_env(monkeypatch, tmp_path):
    monkeypatch.delenv("LIVESUB_BUNDLE_DIR", raising=False)
    assert paths.bundle_dir() is None and paths.bundle_models_dir() is None
    monkeypatch.setenv("LIVESUB_BUNDLE_DIR", "")
    assert paths.bundle_dir() is None
    monkeypatch.setenv("LIVESUB_BUNDLE_DIR", str(tmp_path / "b"))
    assert paths.bundle_dir() == tmp_path / "b"
    assert paths.bundle_models_dir() == tmp_path / "b" / "models"


def test_local_dir_prefers_valid_user_then_bundle_then_user(bundle):
    assert models.local_dir(KEY) == models.user_dir(KEY) and not models.is_downloaded(KEY)
    b = _bundle_copy(bundle)
    assert models.local_dir(KEY) == b and models.is_downloaded(KEY)
    u = _install(models.user_dir(KEY))
    assert models.local_dir(KEY) == u
    (u / "model.bin").write_bytes(b"xx")  # user 那份壞了 → 退回 bundle
    assert models.local_dir(KEY) == b and models.is_downloaded(KEY)


def test_download_force_writes_user_dir_and_never_touches_bundle(bundle, monkeypatch):
    b = _bundle_copy(bundle)
    before = _snapshot(b)
    spec = models.REGISTRY[KEY]

    def fake_snapshot(repo, revision, local_dir, allow_patterns):
        from pathlib import Path

        for f in spec.files:
            (Path(local_dir) / f).write_bytes(b"good")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    monkeypatch.setattr(models, "_remote_lfs_hashes", lambda s: {})
    out = models.download(KEY, force=True)
    assert out == models.user_dir(KEY)
    assert _snapshot(b) == before and sorted(p.name for p in b.iterdir()) == sorted(before)
    assert not list((bundle / "models").glob("*.partial"))
    assert models.local_dir(KEY) == models.user_dir(KEY)


def test_ensure_redownloads_corrupt_bundle_into_user_dir(bundle, monkeypatch):
    b = _bundle_copy(bundle, content=b"abc")
    (b / "model.bin").write_bytes(b"abd")  # 大小相同、內容損毀
    before = _snapshot(b)
    spec = models.REGISTRY[KEY]

    def fake_snapshot(repo, revision, local_dir, allow_patterns):
        from pathlib import Path

        for f in spec.files:
            (Path(local_dir) / f).write_bytes(b"abc")

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    monkeypatch.setattr(models, "_remote_lfs_hashes", lambda s: {})
    assert models.local_dir(KEY) == b and models.verify(KEY) == ["model.bin"]
    setup_cli._ensure(KEY)
    assert models.local_dir(KEY) == models.user_dir(KEY) and models.verify(KEY) == []
    assert _snapshot(b) == before


def test_resolve_error_message(bundle):
    with pytest.raises(FileNotFoundError, match="請重新開啟即時字幕"):
        models.resolve(KEY)


def _settings(name="cpu-low"):
    s = config.Settings()
    s.runtime.profile = name
    return s


def _needed(name="cpu-low"):
    p = profiles.get(name)
    return [p.asr_model, "mt-zh-en", "mt-en-zh"] + ([p.partial_model] if p.partial_model else [])


def test_needs_setup_false_when_not_bundle(monkeypatch):
    from livesub.__main__ import needs_setup

    monkeypatch.delenv("LIVESUB_BUNDLE_DIR", raising=False)
    assert needs_setup(_settings()) is False


def test_needs_setup_bundle_cases(bundle, monkeypatch):
    from livesub.__main__ import needs_setup

    s = _settings()
    monkeypatch.setattr(models, "is_downloaded", lambda k: True)
    assert needs_setup(s) is True  # 沒有 setup.json
    paths.config_dir().mkdir(parents=True, exist_ok=True)
    (paths.config_dir() / "setup.json").write_text("{}")
    assert needs_setup(s) is False
    missing = _needed()[1]
    monkeypatch.setattr(models, "is_downloaded", lambda k: k != missing)
    assert needs_setup(s) is True


def test_needs_setup_checks_partial_model(bundle, monkeypatch):
    from livesub.__main__ import needs_setup

    import dataclasses

    name = "cpu-low"
    monkeypatch.setitem(profiles.PROFILES, name,
                        dataclasses.replace(profiles.PROFILES[name], partial_model="ov-whisper-base"))
    paths.config_dir().mkdir(parents=True, exist_ok=True)
    (paths.config_dir() / "setup.json").write_text("{}")
    partial = profiles.get(name).partial_model
    monkeypatch.setattr(models, "is_downloaded", lambda k: k != partial)
    assert needs_setup(_settings(name)) is True


def test_setup_bundle_mode_drops_nvidia_and_skips_shortcut(bundle, monkeypatch, capsys):
    seen = {}
    hw = hardware.HardwareInfo(os="windows", arch="x86_64", cpu_name="x", physical_cores=8, logical_cores=16,
                               ram_gb=16.0, gpus=[hardware.GPUInfo("nvidia", "RTX", 8192),
                                                  hardware.GPUInfo("intel", "UHD", 0)])
    monkeypatch.setattr(hardware, "detect", lambda: hw)

    def fake_choose(h, forced, skip):
        seen["gpus"] = [g.vendor for g in h.gpus]
        return profiles.PROFILES["cpu-low"], []

    monkeypatch.setattr(setup_cli, "choose", fake_choose)
    monkeypatch.setattr(setup_cli, "probe_translation", lambda p: {"ok": True})
    monkeypatch.setattr(setup_cli.models, "check_policy", lambda: [])
    monkeypatch.setattr(setup_cli, "create_shortcuts", lambda project: seen.setdefault("shortcut", True) and [])
    monkeypatch.setattr("truststore.inject_into_ssl", lambda: seen.setdefault("trust", True))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    setup_cli.main([])
    assert seen["gpus"] == ["intel"] and "shortcut" not in seen and seen["trust"]
    assert "NVIDIA 加速版之後提供" in capsys.readouterr().out
    import os

    assert "HF_HUB_OFFLINE" not in os.environ


def test_diagnostics_export_masks_user(tmp_path, monkeypatch):
    home = tmp_path / "Users" / "fakeuser"
    home.mkdir(parents=True)
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERNAME", "fakeuser")
    monkeypatch.setattr(diagnostics, "_gpu_info", lambda: f"driver at {home}")
    data = paths.data_dir()
    data.mkdir(parents=True)
    fwd = str(home).replace("\\", "/")
    (data / "livesub.log").write_text(f"open {home}\\x and {fwd}/y by FakeUser", "utf-8")
    (data / "livesub.log.1").write_text(f"old {str(home).upper()}", "utf-8")
    (data / "crash.log").write_text("Windows fatal exception", "utf-8")
    paths.config_dir().mkdir(parents=True, exist_ok=True)
    (paths.config_dir() / "setup.json").write_text(json.dumps({"p": str(home)}), "utf-8")
    out = diagnostics.export(tmp_path / "out")
    assert out.suffix == ".zip" and out.name.startswith("即時字幕-診斷-")
    with zipfile.ZipFile(out) as z:
        names = z.namelist()
        assert {"livesub.log", "livesub.log.1", "crash.log", "setup.json", "system.txt"} <= set(names)
        assert "setup.log" not in names
        for n in names:
            text = z.read(n).decode("utf-8")
            assert "fakeuser" not in text.lower(), n
        assert "<USER>" in z.read("livesub.log").decode("utf-8")
        assert "版" in z.read("system.txt").decode("utf-8")


def _run_dialog(qtbot, cmd):
    from livesub.ui.firstrun import FirstRunDialog

    dlg = FirstRunDialog(command=cmd)
    qtbot.addWidget(dlg)
    return dlg


def test_firstrun_success_accepts_and_writes_log(qtbot):
    dlg = _run_dialog(qtbot, [sys.executable, "-c", "print('ok')"])
    dlg.show()
    qtbot.waitUntil(lambda: not dlg.finish_button.isHidden(), timeout=20000)
    assert dlg.result() == 0 and "設定完成" in dlg._text.toPlainText()
    with qtbot.waitSignal(dlg.accepted, timeout=5000):
        dlg.finish_button.click()
    assert "ok" in (paths.data_dir() / "setup.log").read_text("utf-8")
    assert "ok" in dlg._text.toPlainText()


def test_firstrun_failure_enables_retry(qtbot):
    dlg = _run_dialog(qtbot, [sys.executable, "-c", "import sys; sys.exit(3)"])
    dlg.show()
    qtbot.waitUntil(dlg.retry_button.isEnabled, timeout=20000)
    assert "設定沒有完成" in dlg._text.toPlainText() and dlg.result() == 0


def test_firstrun_start_failure_enables_retry(qtbot, tmp_path):
    dlg = _run_dialog(qtbot, [str(tmp_path / "nope.exe")])
    dlg.show()
    qtbot.waitUntil(dlg.retry_button.isEnabled, timeout=20000)


def test_firstrun_cancel_kills_child(qtbot):
    dlg = _run_dialog(qtbot, [sys.executable, "-c", "import time; time.sleep(60)"])
    dlg.show()
    qtbot.waitUntil(lambda: dlg._proc is not None and dlg._proc.state() != NOT_RUNNING, timeout=5000)
    dlg.cancel_button.click()
    assert dlg._proc.state() == NOT_RUNNING and dlg.result() == 0
