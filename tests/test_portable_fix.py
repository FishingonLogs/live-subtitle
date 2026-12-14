"""免安裝版審查後的修正：逃生門、單一實例、模型包匯入、manifest 容錯、診斷遮罩與字幕內容移除。"""

import json
import os
import sys
import zipfile

import pytest

from livesub import config, diagnostics, hardware, models, paths, profiles, setup_cli
from tests.test_portable import KEY, _bundle_copy, _install, _run_dialog, _settings, bundle  # noqa: F401


def _pack(tmp_path, entries, name="pack.zip"):
    z = tmp_path / name
    with zipfile.ZipFile(z, "w") as f:
        for n, data in entries.items():
            f.writestr(n, data)
    return z


def _model_entries(tmp_path, prefix="LiveSubtitle-0.2.0/models/", key=KEY):
    src = _install(tmp_path / "src" / models._dirname(key), key)
    return {f"{prefix}{src.name}/{p.name}": p.read_bytes() for p in src.iterdir()}


# --- 逃生門 ---

def _hw():
    return hardware.HardwareInfo(os="windows", arch="x86_64", cpu_name="x", physical_cores=2, logical_cores=4,
                                 ram_gb=8.0, gpus=[])


def test_cpu_low_slow_but_correct_is_kept_with_warning(monkeypatch, capsys):
    monkeypatch.setattr(setup_cli, "bench_audio", lambda: (None, None))
    monkeypatch.setattr(setup_cli, "ensure_models", lambda p: None)
    monkeypatch.setattr(setup_cli, "probe", lambda p, a, e: {"ok": True, "text": "ok", "decode_5s": 99.0,
                                                             "similarity": 1.0})
    p, log = setup_cli.choose(_hw(), "cpu-low", False)
    assert p.name == "cpu-low" and log[-1]["slow_warning"] is True
    assert "字幕會延遲數秒" in capsys.readouterr().out


def test_cpu_low_slow_not_forced_also_kept(monkeypatch):
    monkeypatch.setattr(setup_cli, "bench_audio", lambda: (None, None))
    monkeypatch.setattr(setup_cli, "ensure_models", lambda p: None)
    monkeypatch.setattr(setup_cli, "probe", lambda p, a, e: {"ok": True, "text": "ok", "decode_5s": 99.0,
                                                             "similarity": 1.0})
    p, _ = setup_cli.choose(_hw(), None, False)
    assert p.name == "cpu-low"


def test_bench_audio_without_zh_voice_uses_synthetic_signal(monkeypatch):
    seen = {}

    class R:
        returncode = 2

    def fake_run(cmd, **kw):
        seen["ps"] = cmd[-1]
        return R()

    monkeypatch.setattr("subprocess.run", fake_run)
    monkeypatch.setattr(sys, "platform", "win32")
    audio, expected = setup_cli.bench_audio()
    assert expected is None and len(audio) == 16000 * 5
    assert "exit 2" in seen["ps"] and not (paths.cache_dir() / "bench_zh.wav").exists()


# --- 第一次設定視窗 ---

def test_firstrun_failure_shows_code_and_escape_buttons(qtbot):
    dlg = _run_dialog(qtbot, [sys.executable, "-c", "import sys; sys.exit(3)"])
    dlg.show()
    qtbot.waitUntil(dlg.retry_button.isEnabled, timeout=20000)
    text = dlg._text.toPlainText()
    assert "錯誤碼 3（0x00000003）" in text and "用最保守模式重試" in text and "匯入模型包" in text
    assert dlg.conservative_button.isEnabled() and dlg.import_button.isEnabled()


def test_firstrun_conservative_button_runs_conservative_command_and_log_appends(qtbot):
    code = "import os; print('xet=' + os.environ.get('HF_HUB_DISABLE_XET', '') + ' bars=' + os.environ.get('HF_HUB_DISABLE_PROGRESS_BARS', ''))"
    from livesub.ui.firstrun import FirstRunDialog

    dlg = FirstRunDialog(command=[sys.executable, "-c", "import sys; sys.exit(1)"],
                         conservative=[sys.executable, "-c", code])
    qtbot.addWidget(dlg)
    dlg.show()
    qtbot.waitUntil(dlg.conservative_button.isEnabled, timeout=20000)
    dlg.conservative_button.click()
    qtbot.waitUntil(lambda: not dlg.finish_button.isHidden(), timeout=20000)
    assert "xet=1 bars=1" in dlg._text.toPlainText()
    log = (paths.data_dir() / "setup.log").read_text("utf-8")
    assert log.count("===") >= 4 and "結束碼 1" in log and "結束碼 0" in log


def test_firstrun_decodes_split_multibyte_and_cr_lines(qtbot):
    code = ("import sys,time;b='中文進度'.encode();o=sys.stdout.buffer;o.write(b[:2]);o.flush();time.sleep(0.5);"
            "o.write(b[2:]+b'\\r50%\\r\\n100%\\n');o.flush()")
    dlg = _run_dialog(qtbot, [sys.executable, "-c", code])
    dlg.show()
    qtbot.waitUntil(lambda: not dlg.finish_button.isHidden(), timeout=20000)
    lines = dlg._text.toPlainText().splitlines()
    assert "中文進度" in lines and "50%" in lines and "100%" in lines and "\ufffd" not in "".join(lines)


def test_firstrun_success_shows_final_warning(qtbot):
    dlg = _run_dialog(qtbot, [sys.executable, "-c", "print('提醒：這台電腦較慢');print('完成')"])
    dlg.show()
    qtbot.waitUntil(lambda: not dlg.finish_button.isHidden(), timeout=20000)
    assert dlg._text.toPlainText().rstrip().endswith("這台電腦較慢")


def test_firstrun_log_open_failure_does_not_crash(qtbot, monkeypatch):
    monkeypatch.setattr(paths, "data_dir", lambda: paths.config_dir() / "file.txt" / "sub")
    (paths.config_dir()).mkdir(parents=True, exist_ok=True)
    (paths.config_dir() / "file.txt").write_text("x")
    dlg = _run_dialog(qtbot, [sys.executable, "-c", "print('ok')"])
    dlg.show()
    qtbot.waitUntil(lambda: not dlg.finish_button.isHidden(), timeout=20000)
    assert dlg._log is None


def test_firstrun_import_button_imports_then_reruns(qtbot, tmp_path, monkeypatch):
    z = _pack(tmp_path, _model_entries(tmp_path))
    dlg = _run_dialog(qtbot, [sys.executable, "-c", "import sys; sys.exit(1)"])
    dlg.show()
    qtbot.waitUntil(dlg.import_button.isEnabled, timeout=20000)
    monkeypatch.setattr(dlg, "_pick_zip", lambda: str(z))
    dlg._command = [sys.executable, "-c", "print('rerun')"]
    dlg.import_button.click()
    qtbot.waitUntil(lambda: not dlg.finish_button.isHidden(), timeout=30000)
    text = dlg._text.toPlainText()
    assert KEY in text and "rerun" in text and models.is_downloaded(KEY)


def test_firstrun_import_without_models_reports_and_reenables(qtbot, tmp_path, monkeypatch):
    z = _pack(tmp_path, {"readme.txt": "x"})
    dlg = _run_dialog(qtbot, [sys.executable, "-c", "import sys; sys.exit(1)"])
    dlg.show()
    qtbot.waitUntil(dlg.import_button.isEnabled, timeout=20000)
    monkeypatch.setattr(dlg, "_pick_zip", lambda: str(z))
    dlg.import_button.click()
    qtbot.waitUntil(lambda: "沒有可用的模型" in dlg._text.toPlainText(), timeout=10000)
    qtbot.waitUntil(dlg.import_button.isEnabled, timeout=5000)


# --- 單一實例 ---

def test_instance_lock_second_acquire_fails_until_unlock():
    from livesub.__main__ import acquire_instance_lock

    a, running = acquire_instance_lock()
    assert a is not None and not running and acquire_instance_lock() == (None, True)
    a.unlock()
    b, _ = acquire_instance_lock()
    assert b is not None
    b.unlock()


# --- 模型包匯入與容錯 ---

def test_import_pack_extracts_registered_folders_only(tmp_path):
    entries = _model_entries(tmp_path)
    entries["LiveSubtitle-0.2.0/models/not-a-model/x.bin"] = b"zzz"
    entries["LiveSubtitle-0.2.0/readme.txt"] = b"hi"
    z = _pack(tmp_path, entries)
    seen = []
    assert models.import_pack(z, progress=seen.append) == [KEY]
    assert models.is_downloaded(KEY) and models.verify(KEY) == []
    assert not (paths.models_dir() / "not-a-model").exists()
    assert not list(paths.models_dir().glob("*.importing"))


def test_import_pack_rejects_zip_slip_and_absolute(tmp_path):
    name = models._dirname(KEY)
    entries = _model_entries(tmp_path)
    entries[f"models/{name}/../../../evil.txt"] = b"x"
    entries[f"/models/{name}/abs.txt"] = b"x"
    entries[f"C:/models/{name}/drive.txt"] = b"x"
    entries[f"models\\{name}\\..\\bs.txt"] = b"x"
    z = _pack(tmp_path, entries)
    models.import_pack(z)
    assert not (paths.models_dir().parent / "evil.txt").exists()
    assert not (paths.models_dir() / "abs.txt").exists() and not (tmp_path / "evil.txt").exists()
    got = {p.name for p in (paths.models_dir() / name).iterdir()}
    assert got == {*models.REGISTRY[KEY].files, models.MANIFEST}


def test_import_pack_ignores_incomplete_model(tmp_path):
    entries = _model_entries(tmp_path)
    del entries[next(k for k in entries if k.endswith("model.bin"))]
    assert models.import_pack(_pack(tmp_path, entries)) == []
    assert not models.is_downloaded(KEY)


def test_bundle_dir_accepts_extra_nesting(bundle, tmp_path):
    name = models._dirname(KEY)
    for rel in (f"extra/models/{name}", f"models/extra/{name}", f"models/extra/models/{name}"):
        import shutil

        shutil.rmtree(bundle, ignore_errors=True)
        (bundle / "models").mkdir(parents=True)
        d = _install(bundle / rel)
        assert models._bundle_dir(KEY) == d and models.is_downloaded(KEY), rel


@pytest.mark.parametrize("manifest", ["[]", "3", '{"revision": "%REV%", "files": []}',
                                      '{"revision": "%REV%", "files": {"model.bin": 5}}',
                                      '{"revision": "%REV%", "files": {"model.bin": {"size": "1"}}}',
                                      '{"revision": "%REV%"}', "not json"])
def test_malformed_manifest_is_invalid_without_raising(bundle, manifest):
    d = _install(models.user_dir(KEY))
    (d / models.MANIFEST).write_text(manifest.replace("%REV%", models.REGISTRY[KEY].revision), "utf-8")
    assert not models._valid(KEY, d) and not models.is_downloaded(KEY)
    assert models.verify(KEY) == list(models.REGISTRY[KEY].files)


def test_verify_checks_revision(bundle):
    d = _install(models.user_dir(KEY))
    m = json.loads((d / models.MANIFEST).read_text())
    m["revision"] = "0" * 40
    (d / models.MANIFEST).write_text(json.dumps(m))
    assert models.verify(KEY) == list(models.REGISTRY[KEY].files)


def test_ensure_drops_corrupt_user_dir_and_uses_good_bundle(bundle, monkeypatch):
    b = _bundle_copy(bundle, content=b"abc")
    u = _install(models.user_dir(KEY), content=b"abc")
    (u / "model.bin").write_bytes(b"abd")  # 大小相同、內容損毀
    monkeypatch.setattr(models, "download", lambda *a, **k: pytest.fail("不該連網"))
    setup_cli._ensure(KEY)
    assert not u.exists() and models.local_dir(KEY) == b and models.verify(KEY) == []


def test_download_swap_retries_permission_error_and_cleans_old(bundle, monkeypatch):
    from pathlib import Path

    spec = models.REGISTRY[KEY]
    old = _install(models.user_dir(KEY), content=b"old")

    def fake_snapshot(repo, revision, local_dir, allow_patterns):
        for f in spec.files:
            (Path(local_dir) / f).write_bytes(b"new")

    real = Path.rename
    fails = {"n": 2}

    def flaky(self, dst):
        if self.name.endswith(".partial") and fails["n"] > 0:
            fails["n"] -= 1
            raise PermissionError("locked")
        return real(self, dst)

    sleeps = []
    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    monkeypatch.setattr(models, "_remote_lfs_hashes", lambda s: {})
    monkeypatch.setattr(Path, "rename", flaky)
    monkeypatch.setattr(models.time, "sleep", sleeps.append)
    msgs = []
    models.download(KEY, force=True, progress=msgs.append)
    assert sleeps == [1, 1] and (old / "model.bin").read_bytes() == b"new"
    assert not old.with_name(old.name + ".old").exists()
    assert any("下載中" in m for m in msgs) and "下載完成，檢查檔案…" in msgs


# --- NVIDIA 殘留、當機紀錄 ---

def test_needs_setup_true_for_cuda_profile_in_bundle(bundle, monkeypatch):
    from livesub.__main__ import needs_setup

    paths.config_dir().mkdir(parents=True, exist_ok=True)
    (paths.config_dir() / "setup.json").write_text("{}")
    monkeypatch.setattr(models, "is_downloaded", lambda k: True)
    assert needs_setup(_settings("nvidia-mid")) is True
    assert needs_setup(_settings("cpu-low")) is False


def _run_setup_main(monkeypatch, bundle_on, args=()):
    hw = hardware.HardwareInfo(os="windows", arch="x86_64", cpu_name="x", physical_cores=8, logical_cores=16,
                               ram_gb=16.0, gpus=[])
    monkeypatch.setattr(hardware, "detect", lambda: hw)
    monkeypatch.setattr(setup_cli, "choose", lambda h, f, s: (profiles.PROFILES["cpu-low"], []))
    monkeypatch.setattr(setup_cli, "probe_translation", lambda p: {"ok": True})
    monkeypatch.setattr(setup_cli.models, "check_policy", lambda: [])
    monkeypatch.setattr("truststore.inject_into_ssl", lambda: None)
    return setup_cli.main(["--no-shortcut", *args])


def test_setup_main_clears_cuda_override_in_bundle(bundle, monkeypatch):
    s = config.Settings()
    s.runtime.profile, s.runtime.profile_override = "nvidia-mid", "nvidia-mid"
    config.save(s)
    _run_setup_main(monkeypatch, True)
    r = config.load().runtime
    assert r.profile == "cpu-low" and r.profile_override == ""


def test_setup_main_keeps_override_outside_bundle(monkeypatch):
    monkeypatch.delenv("LIVESUB_BUNDLE_DIR", raising=False)
    s = config.Settings()
    s.runtime.profile, s.runtime.profile_override = "nvidia-mid", "nvidia-mid"
    config.save(s)
    _run_setup_main(monkeypatch, False)
    assert config.load().runtime.profile_override == "nvidia-mid"


def test_setup_main_sets_download_env_and_crash_log(bundle, monkeypatch):
    monkeypatch.delenv("HF_HUB_DISABLE_XET", raising=False)
    monkeypatch.delenv("HF_HUB_DISABLE_PROGRESS_BARS", raising=False)
    _run_setup_main(monkeypatch, True)
    assert os.environ["HF_HUB_DISABLE_XET"] == "1" and os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] == "1"
    assert (paths.data_dir() / "crash.log").exists()


# --- 文字 ---

def test_cpu_only_notice_depends_on_bundle(bundle, monkeypatch):
    n = profiles.cpu_only_notice()
    assert "install.ps1" not in n and "NVIDIA" not in n and "字幕會延遲數秒" in n
    monkeypatch.delenv("LIVESUB_BUNDLE_DIR")
    assert profiles.cpu_only_notice() == profiles.CPU_ONLY_NOTICE


# --- 診斷 ---

def test_strip_subtitle_text_replaces_after_mark():
    from livesub.core.textproc import LOG_TEXT_MARK as M

    log = ("2026-12-14 10:00:00,001 INFO livesub.core.pipeline: final #3 [zh] 1.20s asr=0.50s："
           f"{M}大家好，歡迎光臨\n"
           f"2026-12-14 10:00:01,001 DEBUG livesub.core.pipeline: 丟棄辨識結果（low_conf=True, voiced=0.20）{M}'謝謝'\n"
           "2026-12-14 10:00:02,001 INFO livesub.app: 啟動\n"
           f"2026-12-14 10:00:03,001 INFO x: final #4：{M}第一行\n第二行\n"
           "2026-12-14 10:00:04,001 INFO x: 結束")
    out = diagnostics.strip_subtitle_text(log)
    assert "大家好" not in out and "謝謝" not in out and "第一行" not in out and "第二行" not in out
    assert "：<字幕內容已移除，7 字>" in out and "<字幕內容已移除，4 字>" in out
    assert "<字幕內容已移除，8 字>" in out
    assert "啟動" in out and "結束" in out and M not in out


def test_pipeline_log_calls_use_text_mark():
    import inspect

    from livesub.core import pipeline

    src = inspect.getsource(pipeline)
    assert src.count("LOG_TEXT_MARK") >= 2


def test_export_removes_subtitle_text_but_not_other_lines(tmp_path, monkeypatch):
    from livesub.core.textproc import LOG_TEXT_MARK as M

    monkeypatch.setattr(diagnostics, "_gpu_info", lambda: "gpu")
    data = paths.data_dir()
    data.mkdir(parents=True)
    (data / "livesub.log").write_text(f"2026-12-14 10:00:00,001 INFO p: final #1：{M}機密內容\n", "utf-8")
    out = diagnostics.export(tmp_path / "o")
    with zipfile.ZipFile(out) as z:
        t = z.read("livesub.log").decode("utf-8")
    assert "機密內容" not in t and "字幕內容已移除，4 字" in t


def _mask(monkeypatch, tmp_path, user, home_name=None):
    home = tmp_path / "Users" / (home_name or user)
    home.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("USERPROFILE", str(home))
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERNAME", user)
    monkeypatch.setattr(diagnostics, "_short_path", lambda p: "")
    return home, diagnostics._mask_pattern()


def test_mask_catches_unicode_escape_and_url_forms(tmp_path, monkeypatch):
    home, pat = _mask(monkeypatch, tmp_path, "王小明")
    text = ("name \\u738b\\u5c0f\\u660e and \\u738B\\u5C0F\\u660E and %E7%8E%8B%E5%B0%8F%E6%98%8E and 王小明 "
            f"path {str(home).replace(chr(92), '/')}/x")
    out = pat.sub("<USER>", text)
    assert "738b" not in out.lower() and "E7%8E" not in out and "王小明" not in out and "Users" not in out


def test_mask_short_name_does_not_hit_inside_words(tmp_path, monkeypatch):
    _, pat = _mask(monkeypatch, tmp_path, "pc")
    out = pat.sub("<USER>", "pcie bus, user pc, (pc), epc")
    assert "pcie" in out and "epc" in out and out.count("<USER>") == 2


def test_mask_home_name_differs_from_username(tmp_path, monkeypatch):
    _, pat = _mask(monkeypatch, tmp_path, "someone", home_name="homefolder")
    out = pat.sub("<USER>", "a someone b homefolder c")
    assert "someone" not in out and "homefolder" not in out


def test_gpu_ps_sets_utf8_output():
    assert diagnostics.GPU_PS.startswith("[Console]::OutputEncoding=[Text.Encoding]::UTF8;")


def test_reveal_uses_quoted_command_string(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: seen.append(a))
    p = tmp_path / "有 空白" / "x.zip"
    diagnostics.reveal(p)
    assert seen == [(f'explorer /select,"{p}"',)]
