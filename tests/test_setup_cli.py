"""setup_cli 的校正邏輯（用假引擎，不載入真模型）。"""

import numpy as np
import pytest

from dataclasses import replace

from livesub import profiles, setup_cli
from livesub.core.asr import AsrResult

# 手動 intel-gpu 已不出即時字；用「small＋獨立 base partial 引擎」的組合測試雙引擎校準
DUAL = replace(profiles.get("intel-gpu"), partial_model="ov-whisper-base", partial_interval_s=0.2)
AUDIO = np.zeros(16000 * 5, np.float32)


class Eng:
    def __init__(self, text, seconds, fail=False):
        self.text, self.seconds, self.fail = text, seconds, fail
        self.calls = 0

    def transcribe(self, audio, language=None, prompt=None, final=True):
        self.calls += 1
        if self.fail:
            raise RuntimeError("GPU 編譯失敗")
        return AsrResult(self.text, "zh", None, None, self.seconds)


@pytest.fixture
def engines(monkeypatch):
    made = {}

    def build(p):
        made[p.asr_model] = made.get(p.asr_model) or Eng(setup_cli.BENCH_TEXT, 0.3)
        return made[p.asr_model]

    monkeypatch.setattr("livesub.core.asr.build_asr", build)
    monkeypatch.setattr(setup_cli.models, "is_downloaded", lambda key: True)
    return made


def test_probe_loads_partial_engine_and_measures_under_load(engines):
    p = DUAL
    r = setup_cli.probe(p, AUDIO, setup_cli.BENCH_TEXT)
    assert r["ok"] and r["partial_similarity"] == 1.0 and r["partial_s"] == 0.3
    assert engines[p.partial_model].calls >= 2  # 暖機＋定稿期間持續推論


def test_probe_fails_when_partial_engine_broken(engines):
    p = DUAL
    engines[p.partial_model] = Eng("", 0.1, fail=True)
    r = setup_cli.probe(p, AUDIO, setup_cli.BENCH_TEXT)
    assert not r["ok"] and "即時辨識模型" in r["error"]


def test_profile_without_partial_model_skips_partial_probe(engines):
    r = setup_cli.probe(profiles.get("intel-gpu-lite"), AUDIO, setup_cli.BENCH_TEXT)
    assert r["ok"] and "partial_s" not in r


def test_partial_model_download_failure_does_not_abort(monkeypatch):
    p = DUAL
    monkeypatch.setattr(setup_cli.models, "is_downloaded", lambda key: key != p.partial_model)
    monkeypatch.setattr(setup_cli.models, "verify", lambda key: [])

    def download(key, progress=None, force=False):
        raise OSError("網路中斷")

    monkeypatch.setattr(setup_cli.models, "download", download)
    setup_cli.ensure_models(p)  # 不丟例外


@pytest.mark.parametrize("text, ok", [
    ("大家好,欢迎参加今天的工作房。", True),  # 截斷、簡體、一個同音錯字：仍算正確
    ("大家好，歡迎參加今天的工作坊。我們今天", True),
    ("!!!!!!!!!!!!", False),  # 亂碼
    ("Thank you for watching.", False),
    ("", False),
    ("的", False),  # 每個字都對，但漏了大半
    ("大家好", False),
])
def test_similarity_tolerates_truncated_bench_audio(text, ok):
    sim = setup_cli._similarity(text, setup_cli.BENCH_TEXT)
    assert (sim >= setup_cli.MIN_SIMILARITY) == ok


class FailsWhenBusy(Eng):
    """暖機（第一次）可以過，開始和定稿並行之後就出錯。"""

    def transcribe(self, audio, language=None, prompt=None, final=True):
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError("GPU 記憶體不足")
        return AsrResult(self.text, "zh", None, None, self.seconds)


def test_probe_fails_when_partial_breaks_under_load(engines):
    p = DUAL
    engines[p.partial_model] = FailsWhenBusy(setup_cli.BENCH_TEXT, 0.1)
    r = setup_cli.probe(p, AUDIO, setup_cli.BENCH_TEXT)
    assert not r["ok"] and "並行時" in r["error"]


def test_probe_fails_when_partial_hangs(engines, monkeypatch):
    import threading

    gate = threading.Event()

    class Hangs(Eng):
        def transcribe(self, audio, language=None, prompt=None, final=True):
            self.calls += 1
            if self.calls > 1:
                gate.wait(5)
            return AsrResult(self.text, "zh", None, None, self.seconds)

    monkeypatch.setattr(setup_cli, "PARTIAL_JOIN_S", 0.2)
    p = DUAL
    engines[p.partial_model] = Hangs(setup_cli.BENCH_TEXT, 0.1)
    try:
        r = setup_cli.probe(p, AUDIO, setup_cli.BENCH_TEXT)
    finally:
        gate.set()
    assert not r["ok"] and "沒有回應" in r["error"]


def _stub_choose(monkeypatch, name):
    monkeypatch.setattr(setup_cli, "choose", lambda hw, forced, skip: (profiles.PROFILES[name], []))
    monkeypatch.setattr(setup_cli, "probe_translation", lambda p: {"ok": True})
    monkeypatch.setattr(setup_cli.models, "check_policy", lambda: [])


@pytest.mark.parametrize("name,shown", [("cpu-high", True), ("cpu-low", True), ("nvidia-mid", False),
                                         ("intel-gpu", False)])
def test_main_shows_cpu_notice_only_for_cpu_profiles(monkeypatch, tmp_path, capsys, name, shown):
    _stub_choose(monkeypatch, name)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    setup_cli.main(["--no-shortcut"])
    assert (profiles.CPU_ONLY_NOTICE in capsys.readouterr().out) is shown


def _hw(intel):
    from livesub import hardware
    gpus = [hardware.GPUInfo("nvidia", "GTX", 2048)] + ([hardware.GPUInfo("intel", "HD 630", 0)] if intel else [])
    return hardware.HardwareInfo(os="windows", arch="x86_64", cpu_name="x", physical_cores=8, logical_cores=16,
                                 ram_gb=16.0, gpus=gpus)


def _run_choose(monkeypatch, hw, ov=True):
    ensured, probed = [], []

    def fake_probe(p, audio, expected):
        probed.append(p.name)
        ok = p.name in ("cpu-high", "intel-gpu-lite")
        return {"ok": ok, "error": "x", "text": "ok", "decode_5s": 0.1, "similarity": 1.0, "partial_text": "ok"}

    monkeypatch.setattr(setup_cli, "cuda_ready", lambda: True)
    monkeypatch.setattr(setup_cli, "bench_audio", lambda: (None, None))
    monkeypatch.setattr(setup_cli, "ensure_models", lambda p: ensured.append(p.name))
    monkeypatch.setattr(setup_cli, "probe", fake_probe)
    monkeypatch.setattr(profiles, "probe_openvino_gpu", lambda: ov)
    p, _ = setup_cli.choose(hw, "nvidia-low", False)
    return p.name, ensured, probed


def test_nvidia_low_falls_back_to_intel_gpu_when_available(monkeypatch):
    assert profiles.PROFILES["nvidia-low"].fallback == "intel-gpu-lite"
    name, ensured, _ = _run_choose(monkeypatch, _hw(intel=True))
    assert name == "intel-gpu-lite" and ensured == ["nvidia-low", "intel-gpu-lite"]


@pytest.mark.parametrize("intel,ov", [(False, None), (True, False)])
def test_nvidia_low_skips_intel_levels_without_usable_igpu(monkeypatch, capsys, intel, ov):
    name, ensured, _ = _run_choose(monkeypatch, _hw(intel=intel), ov=ov)
    assert name == "cpu-high" and ensured == ["nvidia-low", "cpu-high"]
    assert "略過" in capsys.readouterr().out


def test_main_forced_profile_is_kept_as_override(monkeypatch, tmp_path):
    from livesub import config
    _stub_choose(monkeypatch, "intel-gpu")
    for k in ("LOCALAPPDATA", "APPDATA", "XDG_CONFIG_HOME", "HOME"):
        monkeypatch.setenv(k, str(tmp_path))
    setup_cli.main(["--no-shortcut", "--profile", "intel-gpu"])
    r = config.load().runtime
    assert r.profile == "intel-gpu" and r.profile_override == "intel-gpu"
    assert profiles.resolve(r).name == "intel-gpu"
    setup_cli.main(["--no-shortcut"])
    assert profiles.resolve(config.load().runtime).name == "intel-gpu"


def test_choose_skips_cpu_high_on_few_cores(monkeypatch, capsys):
    from livesub import hardware
    hw = hardware.HardwareInfo(os="windows", arch="x86_64", cpu_name="x", physical_cores=4, logical_cores=8,
                               ram_gb=16.0, gpus=[hardware.GPUInfo("intel", "UHD 620", 0)])
    probed = []

    def fake_probe(p, audio, expected):
        probed.append(p.name)
        return {"ok": p.name == "cpu-low", "error": "x", "text": "ok", "decode_5s": 0.1, "similarity": 1.0}

    monkeypatch.setattr(setup_cli, "bench_audio", lambda: (None, None))
    monkeypatch.setattr(setup_cli, "ensure_models", lambda p: None)
    monkeypatch.setattr(setup_cli, "probe", fake_probe)
    monkeypatch.setattr(profiles, "probe_openvino_gpu", lambda: True)
    p, _ = setup_cli.choose(hw, None, False)
    assert p.name == "cpu-low" and "cpu-high" not in probed and "少於 6 核" in capsys.readouterr().out


class SeqEng:
    """依序回傳預先設定的耗時（final 與 partial 分開排）。"""
    def __init__(self, finals, partials):
        self.finals, self.partials = list(finals), list(partials)

    def transcribe(self, audio, language=None, prompt=None, final=True):
        q = self.finals if final else self.partials
        return AsrResult(setup_cli.BENCH_TEXT, "zh", None, None, q.pop(0) if len(q) > 1 else q[0])


def test_probe_decode_uses_median_of_three(monkeypatch):
    eng = SeqEng([0.9, 0.2, 0.3], [0.1])
    monkeypatch.setattr("livesub.core.asr.build_asr", lambda p: eng)
    r = setup_cli.probe(profiles.get("cpu-high"), AUDIO, setup_cli.BENCH_TEXT)
    assert r["decode_5s"] == 0.3


def test_probe_shared_engine_measures_partial_wait(monkeypatch):
    eng = SeqEng([0.5, 0.5, 0.5], [0.3, 0.1, 0.4, 0.2])  # 第一筆是暖機
    monkeypatch.setattr("livesub.core.asr.build_asr", lambda p: eng)
    r = setup_cli.probe(profiles.get("intel-gpu-lite"), AUDIO, setup_cli.BENCH_TEXT)
    assert r["decode_5s"] == 0.5 and r["shared_wait_s"] == 0.25


def _lite_choose(monkeypatch, decode, wait, ok=True, sim=1.0):
    from livesub import hardware
    hw = hardware.HardwareInfo(os="windows", arch="x86_64", cpu_name="x", physical_cores=8, logical_cores=16,
                               ram_gb=16.0, gpus=[hardware.GPUInfo("intel", "Arc", 0)])
    probed = []

    def fake_probe(p, audio, expected):
        probed.append(p.name)
        if p.name != "intel-gpu-lite":
            return {"ok": True, "text": "ok", "decode_5s": 0.1, "similarity": 1.0}
        return {"ok": ok, "error": "x", "text": "ok", "decode_5s": decode, "shared_wait_s": wait, "similarity": sim}

    monkeypatch.setattr(setup_cli, "bench_audio", lambda: (None, "大家好"))
    monkeypatch.setattr(setup_cli, "ensure_models", lambda p: None)
    monkeypatch.setattr(setup_cli, "probe", fake_probe)
    monkeypatch.setattr(profiles, "probe_openvino_gpu", lambda: True)
    p, log = setup_cli.choose(hw, None, False)
    return p.name, log, probed


def test_lite_budget_is_one_second():
    assert setup_cli.DECODE_BUDGET["intel-gpu-lite"] == 1.0


def test_lite_within_budget_no_warning(monkeypatch):
    name, log, _ = _lite_choose(monkeypatch, 0.6, 0.3)
    assert name == "intel-gpu-lite" and not log[-1].get("slow_warning")


def test_lite_slow_with_shared_wait_is_kept_with_warning(monkeypatch, capsys):
    name, log, probed = _lite_choose(monkeypatch, 0.7, 0.4)  # 單看 0.7 合格，加共用等待 1.1 超標
    assert name == "intel-gpu-lite" and probed == ["intel-gpu-lite"] and log[-1]["slow_warning"] is True
    assert "插電" in capsys.readouterr().out


def test_lite_wrong_output_still_downgrades(monkeypatch):
    name, _, probed = _lite_choose(monkeypatch, 0.3, 0.1, sim=0.1)
    assert name == "cpu-high" and probed == ["intel-gpu-lite", "cpu-high"]


def test_lite_load_failure_still_downgrades(monkeypatch):
    name, _, _ = _lite_choose(monkeypatch, 0, 0, ok=False)
    assert name == "cpu-high"


def test_main_prints_slow_warning_in_summary(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(setup_cli, "choose", lambda hw, forced, skip: (
        profiles.PROFILES["intel-gpu-lite"], [{"ok": True, "slow_warning": True}]))
    monkeypatch.setattr(setup_cli, "probe_translation", lambda p: {"ok": True})
    for k in ("LOCALAPPDATA", "APPDATA", "XDG_CONFIG_HOME", "HOME"):
        monkeypatch.setenv(k, str(tmp_path))
    setup_cli.main(["--no-shortcut"])
    assert "插電" in capsys.readouterr().out


def test_shared_wait_uses_same_5s_audio_as_final(monkeypatch):
    lens = []

    class Spy(SeqEng):
        def transcribe(self, audio, language=None, prompt=None, final=True):
            lens.append((final, len(audio)))
            return super().transcribe(audio, language, prompt, final)

    eng = Spy([0.5], [0.3])
    monkeypatch.setattr("livesub.core.asr.build_asr", lambda p: eng)
    setup_cli.probe(profiles.get("intel-gpu-lite"), AUDIO, setup_cli.BENCH_TEXT)
    assert lens[-2:] == [(False, len(AUDIO))] * 2


def test_budget_uses_unrounded_medians(monkeypatch, capsys):
    from livesub import hardware
    hw = hardware.HardwareInfo(os="windows", arch="x86_64", cpu_name="x", physical_cores=8, logical_cores=16,
                               ram_gb=16.0, gpus=[hardware.GPUInfo("intel", "Arc", 0)])

    def fake_probe(p, audio, expected):
        # 顯示值 0.50 + 0.50 = 1.0 剛好合格，但原始值 0.504 + 0.504 > 1.0
        return {"ok": True, "text": "ok", "decode_5s": 0.5, "shared_wait_s": 0.5, "similarity": 1.0,
                "raw": {"decode_5s": 0.504, "shared_wait_s": 0.504}}

    monkeypatch.setattr(setup_cli, "bench_audio", lambda: (None, "大家好"))
    monkeypatch.setattr(setup_cli, "ensure_models", lambda p: None)
    monkeypatch.setattr(setup_cli, "probe", fake_probe)
    monkeypatch.setattr(profiles, "probe_openvino_gpu", lambda: True)
    p, log = setup_cli.choose(hw, None, False)
    assert p.name == "intel-gpu-lite" and log[-1]["slow_warning"] is True


def _forced_lite(monkeypatch, skip):
    from livesub import hardware
    hw = hardware.HardwareInfo(os="windows", arch="x86_64", cpu_name="x", physical_cores=8, logical_cores=16,
                               ram_gb=16.0, gpus=[hardware.GPUInfo("intel", "Arc", 0)])
    monkeypatch.setattr(setup_cli, "bench_audio", lambda: (None, None))
    monkeypatch.setattr(setup_cli, "ensure_models", lambda p: None)
    monkeypatch.setattr(setup_cli, "probe", lambda p, a, e: {
        "ok": True, "text": "ok", "decode_5s": 0.9, "shared_wait_s": 0.5, "similarity": 1.0})
    return setup_cli.choose(hw, "intel-gpu-lite", skip)


def test_forced_lite_slow_prints_warning_but_is_kept(monkeypatch, capsys):
    p, _ = _forced_lite(monkeypatch, False)
    assert p.name == "intel-gpu-lite" and "插電" in capsys.readouterr().out


def test_forced_lite_skip_bench_no_warning(monkeypatch, capsys):
    p, _ = _forced_lite(monkeypatch, True)
    assert p.name == "intel-gpu-lite" and "插電" not in capsys.readouterr().out


def _slow_chain(monkeypatch, hw, slow_prefixes):
    probed = []

    def fake_probe(p, audio, expected):
        probed.append(p.name)
        slow = p.name.startswith(slow_prefixes)
        return {"ok": True, "text": "ok", "decode_5s": 99.0 if slow else 0.1, "similarity": 1.0}

    monkeypatch.setattr(setup_cli, "bench_audio", lambda: (None, None))
    monkeypatch.setattr(setup_cli, "ensure_models", lambda p: None)
    monkeypatch.setattr(setup_cli, "probe", fake_probe)
    monkeypatch.setattr(setup_cli, "cuda_ready", lambda: True)
    monkeypatch.setattr(profiles, "probe_openvino_gpu", lambda: True)
    p, log = setup_cli.choose(hw, None, False)
    return p.name, log, probed


def test_nvidia_levels_slow_with_correct_output_keep_downgrading(monkeypatch):
    from livesub import hardware
    hw = hardware.HardwareInfo(os="windows", arch="x86_64", cpu_name="x", physical_cores=8, logical_cores=16,
                               ram_gb=32.0, gpus=[hardware.GPUInfo("nvidia", "RTX 4090", 24000)])
    name, log, probed = _slow_chain(monkeypatch, hw, ("nvidia",))
    assert not name.startswith("nvidia") and probed[0].startswith("nvidia")
    assert not any(r.get("slow_warning") for r in log)


def test_cpu_high_slow_with_correct_output_downgrades_to_cpu_low(monkeypatch):
    from livesub import hardware
    hw = hardware.HardwareInfo(os="windows", arch="x86_64", cpu_name="x", physical_cores=8, logical_cores=16,
                               ram_gb=16.0)
    name, log, probed = _slow_chain(monkeypatch, hw, ("cpu-high",))
    assert name == "cpu-low" and probed == ["cpu-high", "cpu-low"]
    assert not any(r.get("slow_warning") for r in log)


def _rerun_setup(monkeypatch, tmp_path, old_profile, new_profile, override="", args=()):
    from livesub import config
    for k in ("LOCALAPPDATA", "APPDATA", "XDG_CONFIG_HOME", "HOME"):
        monkeypatch.setenv(k, str(tmp_path))
    s = config.Settings()
    s.runtime.profile = old_profile
    s.runtime.profile_override = override
    config.save(s)
    _stub_choose(monkeypatch, new_profile)
    setup_cli.main(["--no-shortcut", *args])
    return config.load().runtime


def test_rerun_setup_migrating_old_intel_gpu_prints_notice_and_marks_shown(monkeypatch, tmp_path, capsys):
    r = _rerun_setup(monkeypatch, tmp_path, "intel-gpu", "intel-gpu-lite")
    assert profiles.LITE_MIGRATION_NOTICE in capsys.readouterr().out
    assert r.profile == "intel-gpu-lite" and r.lite_migration_notice_shown is True


@pytest.mark.parametrize("old,override,args", [("cpu-high", "", ()), ("intel-gpu", "intel-gpu", ()),
                                               ("intel-gpu", "", ("--profile", "intel-gpu-lite"))])
def test_rerun_setup_other_cases_no_notice(monkeypatch, tmp_path, capsys, old, override, args):
    r = _rerun_setup(monkeypatch, tmp_path, old, "intel-gpu-lite", override, args)
    assert profiles.LITE_MIGRATION_NOTICE not in capsys.readouterr().out
    assert r.lite_migration_notice_shown is False
