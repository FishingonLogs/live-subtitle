"""livesub-setup：偵測硬體 → 選等級 → 下載模型 → 實際載入與校正 → 寫入設定 → 建立捷徑。

    livesub-setup [--profile NAME] [--skip-bench] [--no-shortcut]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import config, hardware, models, paths, profiles
from .profiles import Profile

# 5 秒音訊的定稿解碼時間上限（秒）。有獨立 partial 引擎的等級，量的是「partial 同時在跑」時的時間。
# 鏈上最後一個 GPU 等級放寬：再降下去是 CPU，只會更慢。
DECODE_BUDGET = {
    "nvidia-high": 0.8, "nvidia-mid": 0.8, "nvidia-low": 0.8,
    "intel-gpu": 1.2, "intel-gpu-lite": 1.0,  # lite 的 1.0：句尾靜音已占 0.5 秒，加上要等共用引擎的 partial，總預算 1.5 秒
    "cpu-high": 3.4, "cpu-low": 3.4,
}
PARTIAL_BUDGET = 0.6  # 獨立 partial 引擎在定稿同時進行時，單次推論的中位數上限（秒）
PARTIAL_JOIN_S = 10.0  # 校正結束後等 partial 推論收尾的上限；超過就判定這一級不可用
MIN_MATCHED_CHARS = 6  # 5 秒測試音至少要辨識出這麼多個對得上的字（擋住只輸出「的」之類的異常）
SLOW_LITE_WARNING = "這台電腦內顯偏慢，字幕可能延遲超過 1.5 秒；筆電請插電並使用高效能電源模式。"
SAFETY_MODEL = "whisper-base"  # CPU 保底：一律下載，離線時也能退回
BENCH_TEXT = "大家好，歡迎參加今天的工作坊。我們今天要介紹圖書館的數位資源，以及如何查詢期刊論文。"


def say(msg: str) -> None:
    print(msg, flush=True)


def bench_audio() -> tuple[np.ndarray, str | None]:
    """校正用音訊：Windows 用內建 TTS 合成一段中文；其他平台用合成訊號（只量時間）。"""
    from .core.audio import read_wav

    out = paths.cache_dir() / "bench_zh.wav"
    if not out.exists() and sys.platform == "win32":
        out.parent.mkdir(parents=True, exist_ok=True)
        ps = (
            "Add-Type -AssemblyName System.Speech;"
            "$s=New-Object System.Speech.Synthesis.SpeechSynthesizer;"
            "$v=$s.GetInstalledVoices()|?{$_.VoiceInfo.Culture.Name -like 'zh-*'}|select -First 1;"
            "if($v){$s.SelectVoice($v.VoiceInfo.Name)};"
            "$f=New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000,"
            "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono);"
            "$s.SetOutputToWaveFile($env:LIVESUB_WAV,$f);$s.Speak($env:LIVESUB_TEXT);$s.Dispose()"
        )
        env = {**os.environ, "LIVESUB_WAV": str(out), "LIVESUB_TEXT": BENCH_TEXT}  # 路徑含引號也安全
        try:
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], timeout=60, capture_output=True,
                           creationflags=0x08000000, env=env)
        except (OSError, subprocess.SubprocessError):
            pass
    if out.exists() and out.stat().st_size > 10000:
        a = read_wav(out)
        return a[: 16000 * 5], BENCH_TEXT
    rng = np.random.default_rng(0)
    t = np.arange(16000 * 5) / 16000
    a = (0.2 * np.sin(2 * np.pi * 180 * t) * (1 + np.sin(2 * np.pi * 3 * t)) + 0.02 * rng.standard_normal(t.size))
    return a.astype(np.float32), None


def ensure_models(p: Profile) -> None:
    for key in dict.fromkeys([p.asr_model, SAFETY_MODEL, "mt-zh-en", "mt-en-zh"]):
        _ensure(key)
    if p.partial_model:
        try:  # 即時模型下載失敗不中止安裝：校正時會判定這一級不可用並降級
            _ensure(p.partial_model)
        except Exception as e:
            say(f"即時辨識模型 {p.partial_model} 下載失敗：{e}")


def _ensure(key: str) -> None:
    if models.is_downloaded(key):
        bad = models.verify(key)
        if not bad:
            return
        say(f"{key} 檔案損毀（{', '.join(bad)}），重新下載")
        models.download(key, progress=say, force=True)
    else:
        models.download(key, progress=say)


MIN_SIMILARITY = 0.5


def cuda_ready() -> bool:
    """CTranslate2 是否真的能用 CUDA（驅動、cuBLAS/cuDNN 都要在）。下載大模型前先確認。"""
    try:
        from .core.asr import add_cuda_dll_dirs

        add_cuda_dll_dirs()
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _similarity(text: str, expected: str | None) -> float | None:
    """輸出中有多少比例的字對得上預期文字（忽略標點與空白）。

    測試音只取前 5 秒，句子會被截斷，所以不跟整句比，只看「說出來的字對不對」；
    目的是抓 GPU 編譯器出錯時的亂碼輸出。
    """
    if not expected:
        return None
    import re
    from difflib import SequenceMatcher

    from .core.textproc import to_traditional

    def norm(s: str) -> str:
        return re.sub(r"[\W_]+", "", s)

    got, want = norm(to_traditional(text)), norm(expected)
    if not got:
        return 0.0
    matched = sum(b.size for b in SequenceMatcher(None, got, want, autojunk=False).get_matching_blocks())
    if matched < MIN_MATCHED_CHARS:  # 輸出太少：就算每個字都對，也代表大量漏字
        return 0.0
    return round(matched / len(got), 2)


def probe(p: Profile, audio: np.ndarray, expected: str | None) -> dict:
    """實際載入並推論。回傳結果字典（ok / 秒數 / 文字 / 錯誤）。

    有獨立 partial 引擎的等級：兩個引擎都載入、都檢查輸出，並在 partial 連續推論的同時量定稿時間，
    與執行期的負載一致（兩者會搶同一張顯示卡）。
    """
    import threading

    from .core.asr import build_asr

    t0 = time.perf_counter()
    try:
        eng = build_asr(p)
        load_s = time.perf_counter() - t0
        eng.transcribe(audio[:16000], language="zh", final=False)  # 暖機（OpenVINO 會編譯並快取）
    except Exception as e:  # 驅動、DLL、記憶體不足…
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    peng = None
    res: dict = {"ok": True, "load_s": round(load_s, 2)}
    if p.partial_model:
        try:
            if not models.is_downloaded(p.partial_model):
                raise RuntimeError("模型未下載")
            peng = build_asr(replace(p, asr_model=p.partial_model))
            ptext = peng.transcribe(audio, language="zh", final=False).text  # 暖機兼檢查輸出
        except Exception as e:
            return {"ok": False, "error": f"即時辨識模型 {p.partial_model}：{type(e).__name__}: {e}"}
        res["partial_text"] = ptext
        res["partial_similarity"] = _similarity(ptext, expected)

    raw: dict[str, float] = {}  # 未四捨五入的中位數，供 choose 與預算比較
    partial_times: list[float] = []
    partial_errors: list[BaseException] = []
    started, done = threading.Event(), threading.Event()

    def keep_partial_busy():
        try:
            while not done.is_set():
                started.set()
                partial_times.append(peng.transcribe(audio[:16000 * 2], language="zh", final=False).seconds)
        except BaseException as e:  # 背景執行緒的例外不會自己傳回主執行緒
            partial_errors.append(e)
        finally:
            started.set()

    th = threading.Thread(target=keep_partial_busy, daemon=True) if peng is not None else None
    try:
        if th:
            th.start()
            started.wait(10)  # 確定 partial 已經在推論，定稿才開始量
        runs = [eng.transcribe(audio, language="zh", final=True) for _ in range(3)]
        if p.partial_interval_s > 0 and not p.partial_model and p.asr_backend == "openvino":
            # 共用引擎：final 到的時候可能剛好有一次 partial 在跑，最壞要多等一次
            wait_raw = float(np.median(
                [eng.transcribe(audio, language="zh", final=False).seconds for _ in range(2)]))
            res["shared_wait_s"] = round(wait_raw, 2)
            raw["shared_wait_s"] = wait_raw
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        done.set()
        if th:
            th.join(timeout=PARTIAL_JOIN_S)
    if th is not None:
        if th.is_alive():
            return {"ok": False, "error": f"即時辨識模型 {p.partial_model}：推論超過 {PARTIAL_JOIN_S:.0f} 秒沒有回應"}
        if partial_errors:
            e = partial_errors[0]
            return {"ok": False, "error": f"即時辨識模型 {p.partial_model}（並行時）：{type(e).__name__}: {e}"}
        if not partial_times:
            return {"ok": False, "error": f"即時辨識模型 {p.partial_model}：沒有量到任何推論"}
        raw["partial_s"] = float(np.median(partial_times))
        res["partial_s"] = round(raw["partial_s"], 2)
    raw["decode_5s"] = float(np.median([r.seconds for r in runs]))
    res.update(decode_5s=round(raw["decode_5s"], 2), text=runs[-1].text,
               similarity=_similarity(runs[-1].text, expected), raw=raw)
    return res


def probe_translation(p: Profile) -> dict:
    from .core.translate import CT2Translator

    try:
        tr = CT2Translator(models.resolve("mt-zh-en"), models.resolve("mt-en-zh"), p.mt_device,
                           p.mt_compute_type)
        t = time.perf_counter()
        en = tr.translate("大家好，歡迎參加今天的工作坊。", "zh", "en")
        zh = tr.translate("Welcome to today's workshop.", "en", "zh")
        return {"ok": True, "seconds": round((time.perf_counter() - t) / 2, 3), "zh_en": en, "en_zh": zh}
    except Exception as e:
        if p.mt_device == "cuda":
            return probe_translation(replace(p, mt_device="cpu", mt_compute_type="int8"))
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}


def choose(hw: hardware.HardwareInfo, forced: str | None, skip_bench: bool) -> tuple[Profile, list[dict]]:
    ov = None
    if forced:
        p = profiles.with_threads(profiles.get(forced), hw)
    else:
        ov = profiles.probe_openvino_gpu() if hw.intel_gpu else None
        p = profiles.select_profile(hw, ov)
        if p.asr_device == "cuda" and not cuda_ready():
            say("偵測到 NVIDIA 顯示卡，但 CUDA 無法使用（驅動或函式庫問題），改用其他等級")
            p = profiles.select_profile(replace(hw, gpus=[g for g in hw.gpus if g.vendor != "nvidia"]), ov)
    say(f"初步等級：{p.name}（{p.label}）")
    audio, expected = bench_audio()
    log = []
    while p is not None:
        ensure_models(p)
        say(f"測試 {p.name}：載入 {p.asr_model} …")
        r = probe(p, audio, expected)
        r["profile"] = p.name
        log.append(r)
        if not r["ok"]:
            say(f"  失敗：{r['error']}")
        else:
            raw = r.get("raw", {})
            decode = raw.get("decode_5s", r["decode_5s"])
            wait = raw.get("shared_wait_s", r.get("shared_wait_s", 0))
            pcost = raw.get("partial_s", r.get("partial_s", 0))
            within = decode + wait <= DECODE_BUDGET[p.name] and pcost <= PARTIAL_BUDGET
            say(f"  5 秒音訊解碼 {r['decode_5s']} 秒（上限 {DECODE_BUDGET[p.name]}），輸出：{r['text'][:40]}")
            if "shared_wait_s" in r:
                say(f"  共用引擎最壞多等一次即時辨識 {wait} 秒，合計 {round(decode + wait, 2)} 秒")
            if "partial_s" in r:
                say(f"  即時辨識 {r['partial_s']} 秒／次（上限 {PARTIAL_BUDGET}），輸出：{r['partial_text'][:40]}")
            sim, psim = r.get("similarity"), r.get("partial_similarity")
            if (sim is not None and sim < MIN_SIMILARITY) or not r["text"].strip():
                # 能跑但辨識結果是空的或亂碼（例如 GPU 編譯器出錯）：不能採用
                say(f"  辨識結果不正確（相似度 {sim}），降一級")
            elif p.partial_model and ((psim is not None and psim < MIN_SIMILARITY) or not r["partial_text"].strip()):
                say(f"  即時辨識結果不正確（相似度 {psim}），降一級")
            elif skip_bench or within or (forced and p.name != "intel-gpu-lite"):
                return p, log
            elif p.name == "intel-gpu-lite":
                # 輸出正確、只是偏慢：再退只會退到 CPU（更慢），所以保留並警告（手動指定時也一樣）
                r["slow_warning"] = True
                say(f"  {SLOW_LITE_WARNING}")
                return p, log
            else:
                say("  太慢，降一級")
        nxt = profiles.downgrade(p)
        while nxt is not None and nxt.asr_backend == "openvino":
            if hw.intel_gpu is not None and ov is None:
                ov = profiles.probe_openvino_gpu()
            if hw.intel_gpu is not None and ov is not False:
                break
            say(f"本機沒有可用的 Intel 內顯，略過 {nxt.label}")
            nxt = profiles.downgrade(nxt)
        if nxt is not None and nxt.name == "cpu-high" and hw.physical_cores < 6:
            say(f"CPU 少於 6 核，略過 {nxt.label}")  # 與 select_profile 的門檻一致；少核跑 small 比 base 慢
            nxt = profiles.downgrade(nxt)
        p = profiles.with_threads(nxt, hw) if nxt else None
    raise SystemExit("所有等級都無法使用，請查看上方錯誤訊息")


def create_shortcuts(project: Path) -> list[str]:
    if sys.platform != "win32":
        return []
    pyw = project / ".venv" / "Scripts" / "pythonw.exe"
    if not pyw.exists():
        return []
    made = []
    # 桌面用 Known Folder 取得（OneDrive 備份會把桌面搬到 OneDrive\桌面）；路徑都用環境變數傳，避免引號問題
    ps = (
        "[Console]::OutputEncoding=[Text.Encoding]::UTF8;"  # 否則中文路徑以 cp950 輸出，回讀會亂碼
        "$d=[Environment]::GetFolderPath($env:LS_FOLDER);if(-not $d){exit 3};"
        "$p=Join-Path $d '即時字幕.lnk';$w=New-Object -ComObject WScript.Shell;$l=$w.CreateShortcut($p);"
        "$l.TargetPath=$env:LS_TARGET;$l.Arguments='-m livesub';$l.WorkingDirectory=$env:LS_CWD;"
        "$l.Description='即時字幕';$l.Save();Write-Output $p"
    )
    for folder in ("Desktop", "Programs"):
        env = {**os.environ, "LS_FOLDER": folder, "LS_TARGET": str(pyw), "LS_CWD": str(project)}
        try:
            r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], timeout=30, capture_output=True,
                               creationflags=0x08000000, env=env)
            lnk = r.stdout.decode("utf-8", "replace").strip().splitlines()
            if r.returncode == 0 and lnk and Path(lnk[-1]).exists():
                made.append(lnk[-1])
            else:
                say(f"建立{folder}捷徑失敗：{r.stderr.decode('utf-8', 'replace')[:200]}")
        except (OSError, subprocess.SubprocessError) as e:
            say(f"建立{folder}捷徑失敗：{e}")
    return made


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    ap = argparse.ArgumentParser(prog="livesub-setup", description="偵測硬體、下載模型並寫入設定")
    ap.add_argument("--profile", choices=sorted(profiles.PROFILES), help="跳過自動選擇，直接用這個等級")
    ap.add_argument("--skip-bench", action="store_true", help="不因速度降級（只要能載入就用）")
    ap.add_argument("--no-shortcut", action="store_true")
    args = ap.parse_args(argv)

    if models.check_policy():
        raise SystemExit("模型清單不合規：" + "; ".join(models.check_policy()))
    hw = hardware.detect()
    gpus = ", ".join(f"{g.name}{f' {g.vram_mb}MB' if g.vram_mb else ''}" for g in hw.gpus) or "無"
    say(f"CPU：{hw.cpu_name}（{hw.physical_cores} 核）  RAM：{hw.ram_gb} GB  GPU：{gpus}")

    p, log = choose(hw, args.profile, args.skip_bench)
    mt = probe_translation(p)
    say(f"翻譯測試：{mt}")

    s = config.load()
    if (s.runtime.profile == "intel-gpu" and not s.runtime.profile_override and not args.profile
            and p.name == "intel-gpu-lite"):
        say(profiles.LITE_MIGRATION_NOTICE)  # 舊使用者重跑安裝被改成 lite：這裡就說明，執行期不必再提示
        s.runtime.lite_migration_notice_shown = True
    s.runtime.profile = p.name
    if args.profile:  # 手動指定記成 override，執行期的自動遷移（intel-gpu → lite）不會動到它
        s.runtime.profile_override = p.name
    s.runtime.cpu_threads = p.cpu_threads  # 依真實實體核心數校正的值，執行期沿用
    config.save(s)
    info = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "hardware": hw.to_dict(), "profile": p.name,
            "probes": log, "translation": mt, "forced": args.profile}
    (paths.config_dir() / "setup.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), "utf-8")

    if not args.no_shortcut:
        for lnk in create_shortcuts(Path(__file__).resolve().parents[2]):
            say(f"已建立捷徑：{lnk}")
    if p.is_cpu_only:
        say(profiles.CPU_ONLY_NOTICE)
    if log and log[-1].get("slow_warning"):
        say(SLOW_LITE_WARNING)
    say(f"完成！使用等級：{p.label}。設定檔：{paths.config_file()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
