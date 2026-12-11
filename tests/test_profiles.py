import pytest

from livesub import hardware as hw
from livesub import models, profiles


def _info(gpus=(), ram=16.0, cores=8, os="windows", arch="x86_64"):
    return hw.HardwareInfo(os=os, arch=arch, cpu_name="x", physical_cores=cores, logical_cores=cores * 2,
                           ram_gb=ram, gpus=list(gpus))


def NV(mb):
    return hw.GPUInfo("nvidia", "RTX", mb)


INTEL = hw.GPUInfo("intel", "Intel(R) Arc(TM) Graphics", 0)


@pytest.mark.parametrize("info,ov,expected", [
    (_info([NV(24576)]), None, "nvidia-high"),
    (_info([NV(8188)]), None, "nvidia-high"),
    (_info([NV(7982)]), None, "nvidia-high"),
    (_info([NV(6144)]), None, "nvidia-mid"),
    (_info([NV(4096)]), None, "nvidia-mid"),
    (_info([NV(2048)]), None, "nvidia-low"),
    (_info([INTEL, NV(12288)]), None, "nvidia-high"),
    (_info([INTEL], ram=32), None, "intel-gpu-lite"),
    (_info([INTEL], ram=32), True, "intel-gpu-lite"),
    (_info([INTEL], ram=8), None, "intel-gpu-lite"),
    (_info([INTEL], ram=4), None, "intel-gpu-lite"),
    (_info([INTEL], ram=32), False, "cpu-high"),
    (_info([INTEL], ram=32, arch="arm64"), None, "cpu-high"),
    (_info([hw.GPUInfo("amd", "Radeon", 0)], cores=8, ram=16), None, "cpu-high"),
    (_info([], cores=4, ram=16), None, "cpu-low"),
    (_info([], cores=8, ram=4), None, "cpu-low"),
    (_info([hw.GPUInfo("apple", "M2", 0)], os="darwin", arch="arm64", cores=8), None, "cpu-high"),
    (_info([NV(8192)], os="darwin"), None, "cpu-high"),
])
def test_select_profile_table(info, ov, expected):
    assert profiles.select_profile(info, openvino_gpu=ov).name == expected


def test_nvidia_high_uses_turbo():
    p = profiles.select_profile(_info([NV(8188)]))
    assert (p.asr_model, p.asr_compute_type, p.beam_final) == ("whisper-large-v3-turbo", "float16", 3)
    assert "breeze-asr-25" in models.REGISTRY
    assert all(q.asr_model != "breeze-asr-25" for q in profiles.PROFILES.values())


def test_is_cpu_only_follows_device():
    cpu = {n for n, p in profiles.PROFILES.items() if p.is_cpu_only}
    assert cpu == {"cpu-high", "cpu-low"}
    assert all("無加速" in profiles.PROFILES[n].label for n in cpu)


def test_threads_leave_headroom():
    assert profiles.select_profile(_info([], cores=16, ram=32)).cpu_threads == 8
    assert profiles.select_profile(_info([], cores=2, ram=8)).cpu_threads == 2


def test_fallback_chains_end_on_cpu_and_terminate():
    for p in profiles.PROFILES.values():
        seen, cur = [], p
        while cur is not None:
            assert cur.name not in seen, "fallback 有循環"
            seen.append(cur.name)
            cur = profiles.downgrade(cur)
        assert seen[-1] == "cpu-low"


def test_all_profile_models_registered():
    for p in profiles.PROFILES.values():
        assert p.asr_model in models.REGISTRY
        kind = models.REGISTRY[p.asr_model].kind
        assert kind == ("asr-openvino" if p.asr_backend == "openvino" else "asr-ct2")
        if p.partial_model:  # 獨立 partial 引擎用同一個後端、同一個裝置
            assert p.partial_model in models.REGISTRY
            assert models.REGISTRY[p.partial_model].kind == kind
            assert p.partial_interval_s > 0


def test_get_unknown():
    with pytest.raises(KeyError):
        profiles.get("gpu-ultra")


def test_resolve_migrates_auto_selected_intel_gpu_to_lite():
    from types import SimpleNamespace as R
    assert profiles.resolve(R(profile="intel-gpu", profile_override="", cpu_threads=4)).name == "intel-gpu-lite"
    assert profiles.resolve(R(profile="", profile_override="intel-gpu", cpu_threads=4)).name == "intel-gpu"
    assert profiles.resolve(R(profile="intel-gpu", profile_override="", cpu_threads=4), "intel-gpu").name == "intel-gpu"


def test_manual_intel_gpu_has_no_partial():
    p = profiles.get("intel-gpu")
    assert p.partial_interval_s == 0.0 and p.partial_model == ""


def _migration_settings(tmp_path, monkeypatch, **kw):
    from livesub import config
    for k in ("LOCALAPPDATA", "APPDATA", "XDG_CONFIG_HOME", "HOME"):
        monkeypatch.setenv(k, str(tmp_path))
    s = config.Settings()
    s.runtime.profile = "intel-gpu"
    for k, v in kw.items():
        setattr(s.runtime, k, v)
    return s, tmp_path / "c.toml"


def test_migration_notice_shown_once_and_saved(tmp_path, monkeypatch):
    from livesub import config
    s, path = _migration_settings(tmp_path, monkeypatch)
    config.save(s, path)
    n = profiles.migration_notice(s, None)
    assert "livesub-setup --profile intel-gpu" in n and "base" in n
    assert config.load(path).runtime.lite_migration_notice_shown is False  # 提示送出前不存
    assert profiles.mark_migration_notice_shown(path) is True
    assert config.load(path).runtime.lite_migration_notice_shown is True
    assert profiles.migration_notice(config.load(path), None) == ""
    assert profiles.resolve(config.load(path).runtime).name == "intel-gpu-lite"  # 之後仍照樣遷移，只是不再提示


def test_migration_notice_not_for_manual_or_other_profiles(tmp_path, monkeypatch):
    s, path = _migration_settings(tmp_path, monkeypatch, profile_override="intel-gpu")
    assert profiles.migration_notice(s, None) == ""
    s, path = _migration_settings(tmp_path, monkeypatch)
    assert profiles.migration_notice(s, "intel-gpu") == ""
    s, path = _migration_settings(tmp_path, monkeypatch)
    s.runtime.profile = "intel-gpu-lite"
    assert profiles.migration_notice(s, None) == "" and not path.exists()


def test_mark_only_writes_the_flag_not_in_memory_changes(tmp_path, monkeypatch):
    from livesub import config
    s, path = _migration_settings(tmp_path, monkeypatch)
    config.save(s, path)
    s.display.mode = "chinese"  # 記憶體裡的暫時值不得被寫進去
    before = config.load(path).display.mode
    profiles.mark_migration_notice_shown(path)
    assert config.load(path).display.mode == before


def test_mark_save_failure_is_swallowed_and_flag_unset(tmp_path, monkeypatch, caplog):
    from livesub import config
    s, path = _migration_settings(tmp_path, monkeypatch)
    config.save(s, path)

    def boom(*a, **k):
        raise PermissionError("locked")

    monkeypatch.setattr(config, "save", boom)
    assert profiles.mark_migration_notice_shown(path) is False
    assert config.load(path).runtime.lite_migration_notice_shown is False
    assert "下次啟動會再提示" in caplog.text


def test_mark_corrupt_config_swallowed(tmp_path, monkeypatch, caplog):
    s, path = _migration_settings(tmp_path, monkeypatch)

    def boom(*a, **k):
        raise ValueError("bad toml")

    from livesub import config
    monkeypatch.setattr(config, "load", boom)
    assert profiles.mark_migration_notice_shown(path) is False
    assert "下次啟動會再提示" in caplog.text
