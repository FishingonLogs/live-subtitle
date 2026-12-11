"""LiveSubApp 的整合行為（不跑真模型）。"""

import pytest

from livesub import profiles
from livesub.config import Settings
from livesub.core.status import PipelineState, PipelineStatus

from test_pipeline import FakeASR, FakeMT, FakeSource, FakeVAD

pytestmark = pytest.mark.gui


@pytest.fixture
def app(qtbot, tmp_path, monkeypatch):
    from livesub.ui import app as app_mod

    monkeypatch.setattr(app_mod, "list_input_devices", lambda: [])
    a = app_mod.LiveSubApp(
        app_mod.QApplication.instance(), Settings(), profiles.get("cpu-high"), tmp_path / "config.toml",
        pipeline_kwargs=dict(source_factory=lambda _s: FakeSource([(0.5, False)]),
                             asr_factory=lambda _p: FakeASR(), mt_factory=lambda _p, _s: FakeMT(),
                             vad_factory=FakeVAD, require_models=False),
    )
    a.hotkeys.unregister()
    yield a
    a._cancel_restart()
    a.pipeline.stop(wait=True)
    a.overlay.close()
    a.panel.hide()
    if a.tray:
        a.tray.hide()


def test_restart_retry_is_paced_not_a_feedback_loop(app, qtbot, monkeypatch):
    """舊推論還沒結束時，start() 會送出狀態事件；重試必須照 timer 節奏，不能被狀態事件連鎖觸發。"""
    calls = []

    def refused_start():
        calls.append(1)
        app.bridge.status.emit(PipelineStatus(state=PipelineState.IDLE, message="上一次的辨識還在結束中"))

    monkeypatch.setattr(app.pipeline, "start", refused_start)
    app._restart_pending = True
    app._on_status(PipelineStatus(state=PipelineState.IDLE))
    qtbot.wait(1300)
    assert 2 <= len(calls) <= 4  # 約每 0.5 秒一次
    app.stop()  # 使用者按停止：取消待重啟
    n = len(calls)
    qtbot.wait(700)
    assert len(calls) == n
    assert not app._restart_timer.isActive()


def _notice_app(app_mod, tmp_path, calls):
    return app_mod.LiveSubApp(
        app_mod.QApplication.instance(), Settings(), profiles.get("intel-gpu-lite"), tmp_path / "config.toml",
        pipeline_kwargs=dict(source_factory=lambda _s: FakeSource([(0.5, False)]),
                             asr_factory=lambda _p: FakeASR(), mt_factory=lambda _p, _s: FakeMT(),
                             vad_factory=FakeVAD, require_models=False),
        notice="遷移提示", on_notice_shown=lambda: calls.append(1))


def test_notice_flag_saved_only_after_shown_and_message_kept_after_start(qtbot, tmp_path, monkeypatch):
    from livesub.ui import app as app_mod

    monkeypatch.setattr(app_mod, "list_input_devices", lambda: [])
    calls = []
    a = _notice_app(app_mod, tmp_path, calls)
    a.hotkeys.unregister()
    try:
        assert calls == []  # 建構時還沒顯示，不存
        a.show()
        assert calls == [1]
        a.show()
        assert calls == [1]
        a._on_status(PipelineStatus(state=PipelineState.LOADING))  # --start 立刻開始
        assert a._notice == "遷移提示"
        a._on_status(PipelineStatus(state=PipelineState.RUNNING))
        assert a._notice == "遷移提示"  # 剛進入 RUNNING，還不到 8 秒
        a._notice_run_t -= app_mod.NOTICE_MIN_S + 1
        a._on_status(PipelineStatus(state=PipelineState.RUNNING))
        assert a._notice == ""
    finally:
        a.pipeline.stop(wait=True)
        a.overlay.close()
        a.panel.hide()
        if a.tray:
            a.tray.hide()


def test_notice_hold_counts_from_first_running_not_from_show(qtbot, tmp_path, monkeypatch):
    from livesub.ui import app as app_mod

    monkeypatch.setattr(app_mod, "list_input_devices", lambda: [])
    a = _notice_app(app_mod, tmp_path, [])
    a.hotkeys.unregister()
    try:
        a.show()
        a._notice_t -= app_mod.NOTICE_MIN_S + 100  # 面板顯示很久之後才按開始
        a._on_status(PipelineStatus(state=PipelineState.LOADING))
        assert a._notice == "遷移提示"
        a._on_status(PipelineStatus(state=PipelineState.RUNNING))
        assert a._notice == "遷移提示"
        a._on_status(PipelineStatus(state=PipelineState.FAILED, message="真的錯誤"))
        assert a._status.message == "真的錯誤"
    finally:
        a.pipeline.stop(wait=True)
        a.overlay.close()
        a.panel.hide()
        if a.tray:
            a.tray.hide()


def test_settings_change_after_mark_keeps_flag_true_on_disk(qtbot, tmp_path, monkeypatch):
    import copy

    from livesub import config
    from livesub.ui import app as app_mod

    monkeypatch.setattr(app_mod, "list_input_devices", lambda: [])
    path = tmp_path / "config.toml"
    s0 = Settings()
    s0.runtime.profile = "intel-gpu"
    config.save(s0, path)
    a = app_mod.LiveSubApp(
        app_mod.QApplication.instance(), copy.deepcopy(s0), profiles.get("intel-gpu-lite"), path,
        pipeline_kwargs=dict(source_factory=lambda _s: FakeSource([(0.5, False)]),
                             asr_factory=lambda _p: FakeASR(), mt_factory=lambda _p, _s: FakeMT(),
                             vad_factory=FakeVAD, require_models=False),
        notice="遷移提示", on_notice_shown=lambda: profiles.mark_migration_notice_shown(path))
    a.hotkeys.unregister()
    try:
        a.show()
        assert config.load(path).runtime.lite_migration_notice_shown is True
        s = copy.deepcopy(s0)  # 面板手上的舊副本，旗標仍是 False
        s.display.font_size = 40
        a._on_settings(s)
        a._save()
        r = config.load(path)
        assert r.display.font_size == 40 and r.runtime.lite_migration_notice_shown is True
    finally:
        a.pipeline.stop(wait=True)
        a.overlay.close()
        a.panel.hide()
        if a.tray:
            a.tray.hide()
