"""硬體等級（profile）表與自動選擇。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

from .hardware import HardwareInfo


CPU_ONLY_NOTICE = ("目前以 CPU 執行辨識，字幕會延遲數秒。NVIDIA 顯卡或 Intel 內顯可加速：若電腦有，"
                   "請確認驅動後重新執行安裝程式；AMD 內顯目前不支援加速。")
CPU_ONLY_NOTICE_BUNDLE = ("目前以 CPU 執行辨識，字幕會延遲數秒。"
                          "這版免安裝版的 Intel 內顯加速需要較新的顯示卡驅動。")


def cpu_only_notice() -> str:
    from . import paths

    return CPU_ONLY_NOTICE_BUNDLE if paths.bundle_dir() is not None else CPU_ONLY_NOTICE


LITE_MIGRATION_NOTICE = ("為了字幕速度，這台電腦已改用 Whisper base 辨識，錯字率會比 small 高。"
                         "要切回 small，請執行 livesub-setup --profile intel-gpu。")


@dataclass(frozen=True)
class Profile:
    name: str
    label: str
    asr_backend: str  # "faster-whisper" / "openvino"
    asr_model: str  # models.REGISTRY key
    asr_device: str  # "cuda" / "cpu" / "GPU"（OpenVINO 裝置名）
    asr_compute_type: str  # faster-whisper 的 compute_type；OpenVINO 不用
    beam_final: int
    partial_interval_s: float  # 0 = 不出 partial；有獨立 partial 引擎時是「最短間隔」，引擎一空就接著跑
    mt_device: str  # "cuda" / "cpu"
    mt_compute_type: str
    cpu_threads: int = 0  # 0 = 自動
    max_segment_s: float = 8.0
    fallback: str | None = None  # 初始化或校正失敗時退到哪一級
    # 邊講邊出字用的獨立模型（另開一個引擎、另一條執行緒，不與 final 排隊）。空字串 = 與 final 共用引擎。
    partial_model: str = ""
    extra: str = "none"  # 需要的 pyproject extra

    @property
    def is_cpu_only(self) -> bool:
        return self.asr_device == "cpu"

    def to_dict(self) -> dict:
        return asdict(self)


PROFILES: dict[str, Profile] = {p.name: p for p in [
    # Breeze-ASR-25 在 T4 上 p90 1.67 秒且幾乎不出標點；turbo 準確度只差約 2 個百分點、p90 0.72 秒
    Profile("nvidia-high", "NVIDIA 高階（VRAM ≥ 8GB）", "faster-whisper", "whisper-large-v3-turbo", "cuda", "float16",
            beam_final=3, partial_interval_s=0.3, mt_device="cuda", mt_compute_type="float16",
            fallback="nvidia-mid", extra="cuda"),
    Profile("nvidia-mid", "NVIDIA 中階（VRAM 4–8GB）", "faster-whisper", "whisper-large-v3-turbo", "cuda",
            "int8_float16", beam_final=3, partial_interval_s=0.3, mt_device="cuda", mt_compute_type="int8_float16",
            fallback="nvidia-low", extra="cuda"),
    Profile("nvidia-low", "NVIDIA 入門（VRAM < 4GB）", "faster-whisper", "whisper-small", "cuda", "int8_float16",
            beam_final=3, partial_interval_s=0.3, mt_device="cpu", mt_compute_type="int8",
            fallback="intel-gpu-lite", extra="cuda"),
    # 內顯 small：只供 --profile 手動指定，準確度優先、不保證 1.5 秒。12/10 實測 small 不開即時出字 p90 約 1.5–1.6 秒；
    # 加上 base 即時出字搶同一顆 GPU 後 2.2–2.9 秒，所以只出定稿、不出即時字
    Profile("intel-gpu", "Intel 內顯 small（準確度優先，只出定稿、不保證 1.5 秒）", "openvino", "ov-whisper-small", "GPU", "",
            beam_final=1, partial_interval_s=0.0, mt_device="cpu", mt_compute_type="int8",
            fallback="intel-gpu-lite", extra="intel"),
    Profile("intel-gpu-lite", "Intel 內顯輕量（OpenVINO）", "openvino", "ov-whisper-base", "GPU", "",
            beam_final=1, partial_interval_s=0.3, mt_device="cpu", mt_compute_type="int8",
            fallback="cpu-high", extra="intel"),
    Profile("cpu-high", "CPU（無加速，字幕延遲數秒）", "faster-whisper", "whisper-small", "cpu", "int8",
            beam_final=1, partial_interval_s=0.0, mt_device="cpu", mt_compute_type="int8",
            max_segment_s=6.0, fallback="cpu-low"),
    Profile("cpu-low", "CPU 輕量（無加速，字幕延遲數秒）", "faster-whisper", "whisper-base", "cpu", "int8",
            beam_final=1, partial_interval_s=2.0, mt_device="cpu", mt_compute_type="int8",
            max_segment_s=6.0, fallback=None),
]}


def select_profile(hw: HardwareInfo, openvino_gpu: bool | None = None) -> Profile:
    """依硬體挑等級。

    openvino_gpu：OpenVINO 是否真的看得到 GPU。None 表示尚未確認（安裝前），
    此時只要有 Intel 顯示卡就先假設可用。
    """
    nv = hw.nvidia
    if nv is not None and hw.os in ("windows", "linux"):
        if nv.vram_mb >= 7800:  # 標稱 8GB 的卡常回報 8188/7982 之類
            p = PROFILES["nvidia-high"]
        elif nv.vram_mb >= 3800:
            p = PROFILES["nvidia-mid"]
        else:
            p = PROFILES["nvidia-low"]
    elif (hw.intel_gpu is not None and hw.arch == "x86_64" and hw.os in ("windows", "linux")
          and openvino_gpu is not False):
        # 12/10 實測：base 定稿兩台 p90 0.6–0.8 秒；small 加即時出字兩台都超過 1.5 秒
        p = PROFILES["intel-gpu-lite"]
    elif hw.physical_cores >= 6 and hw.ram_gb >= 7.5:
        p = PROFILES["cpu-high"]
    else:
        p = PROFILES["cpu-low"]
    return with_threads(p, hw)


def with_threads(p: Profile, hw: HardwareInfo) -> Profile:
    if p.cpu_threads:
        return p
    # CT2 在 CPU 上用實體核心數最穩；保留 2 核給 UI 與音訊
    return replace(p, cpu_threads=max(2, min(8, hw.physical_cores - 2)))


def downgrade(p: Profile) -> Profile | None:
    return PROFILES[p.fallback] if p.fallback else None


def probe_openvino_gpu() -> bool | None:
    """OpenVINO 是否看得到 GPU。沒裝 OpenVINO 回傳 None。"""
    try:
        import openvino as ov
    except Exception:
        return None
    try:
        return any(d.startswith("GPU") for d in ov.Core().available_devices)
    except Exception:
        return False


def lite_migration_pending(runtime, cli_profile: str | None = None) -> bool:
    """設定檔裡是自動選到的 intel-gpu（非手動指定）：執行時會改用 intel-gpu-lite。"""
    return runtime.profile == "intel-gpu" and not cli_profile and not runtime.profile_override


def migration_notice(settings, cli_profile: str | None = None) -> str:
    """發生遷移且還沒提示過：回傳提示文字，否則空字串。不存檔；提示真的送出後再呼叫 mark_migration_notice_shown。"""
    r = settings.runtime
    if not lite_migration_pending(r, cli_profile) or r.lite_migration_notice_shown:
        return ""
    return LITE_MIGRATION_NOTICE


def mark_migration_notice_shown(config_path=None) -> bool:
    """只把「已提示」旗標寫進磁碟上的設定檔（不帶入記憶體裡的暫時設定）。失敗只記 log，下次啟動再提示。"""
    import logging

    from . import config

    try:
        s = config.load(config_path)
        if not lite_migration_pending(s.runtime) or s.runtime.lite_migration_notice_shown:
            return False
        s.runtime.lite_migration_notice_shown = True
        config.save(s, config_path)
        return True
    except Exception as e:
        logging.getLogger(__name__).warning("遷移提示旗標存檔失敗，下次啟動會再提示：%s", e)
        return False


def resolve(runtime, cli_profile: str | None = None) -> Profile:
    """決定這次執行用哪個等級：命令列 > 手動指定 > setup 結果 > 現場偵測。"""
    import os

    from . import hardware

    name = cli_profile or runtime.profile_override or runtime.profile
    if lite_migration_pending(runtime, cli_profile):
        name = "intel-gpu-lite"  # 12/10 前安裝自動選的 small 等級實測超標；手動指定的不動
    if name:
        p = get(name)
        threads = getattr(runtime, "cpu_threads", 0)
        if threads:  # setup 依真實實體核心數校正過
            return replace(p, cpu_threads=threads)
        logical = os.cpu_count() or 4
        hw = hardware.HardwareInfo(os="", arch="", cpu_name="", physical_cores=max(1, logical // 2),
                                   logical_cores=logical, ram_gb=0)
        return with_threads(p, hw)
    hw = hardware.detect()
    return select_profile(hw, probe_openvino_gpu() if hw.intel_gpu else None)


def get(name: str) -> Profile:
    if name not in PROFILES:
        raise KeyError(f"未知的等級：{name}（可用：{', '.join(PROFILES)}）")
    return PROFILES[name]
