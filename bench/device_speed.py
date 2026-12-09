#!/usr/bin/env python
"""live-subtitle 實機測速：在使用者硬體上量「切段後辨識＋翻譯」每段延遲，回答「這台跑不跑得動」。

流程：FLEURS 句子接成約 60 秒串流 → 真正的 SileroVAD＋Segmenter 切成 6–8 秒段 → 真實 ASR／MT 模型逐段計時
（先暖機一次）→ 輸出 JSON＋Markdown，含主機資訊、每段 ASR／MT／總延遲 p50/p90/max、RTF、超門檻比例、
整串 CER/WER，以及是否達標（硬限制：辨識＋翻譯 ≤ 1.5 秒、翻譯 ≤ 0.5 秒，以 p90 判定）。

安裝與執行（乾淨 Windows＋Python 3.12，在 repo 根目錄）：

    py -3.12 -m venv .venv-bench
    .venv-bench\\Scripts\\activate
    pip install -e .[intel]          # Intel 內顯（OpenVINO GPU）；NVIDIA 改 .[cuda]；純 CPU 免 extra
    pip install -r bench\\requirements-bench.txt
    python bench\\device_speed.py --tier intel-gpu --mt quickmt --out out-atron
    python bench\\device_speed.py --asr whisper-small --device cpu --mt quickmt --out out-cpu
    python bench\\device_speed.py --asr ov-whisper-small --device NPU --mt none --n-streams 2

--tier 用 profiles.PROFILES 的 ASR 模型與裝置（--device 可覆寫）；--asr 直接指定 models.REGISTRY 的 key。
--mt ollama:<model> 需本機 Ollama 已 pull 該模型（建構時會驗證權重 sha256）。
模型下載到 <cache>/livesub-home（未設 LIVESUB_HOME 時）；FLEURS 音檔快取在 <cache>/fleurs-audio。
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import longseg  # noqa: E402

LIMIT_S = longseg.ASR_MT_LIMIT_S
MT_LIMIT_S = longseg.MT_LIMIT_S


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- 主機 ----

def host_info(device: str) -> dict:
    from livesub import hardware

    hw = hardware.detect()
    info = {"host": platform.node(), "os": f"{platform.system()} {platform.release()}", "python": platform.python_version(),
            "cpu": hw.cpu_name, "physical_cores": hw.physical_cores, "logical_cores": hw.logical_cores,
            "ram_gb": round(hw.ram_gb, 1), "gpus": [f"{g.name}" + (f" ({g.vram_mb} MB)" if g.vram_mb else "")
                                                       for g in hw.gpus]}
    try:
        import openvino as ov

        core = ov.Core()
        info["openvino_devices"] = {d: core.get_property(d, "FULL_DEVICE_NAME") for d in core.available_devices}
    except Exception:
        pass
    try:
        import ctranslate2

        info["cuda_devices"] = ctranslate2.get_cuda_device_count()
    except Exception:
        pass
    return info


# ---------------------------------------------------------------- 模型 ----

def make_profile(a):
    from livesub import models, profiles

    if a.tier:
        p = profiles.get(a.tier)
        if a.device:
            p = dataclasses.replace(p, asr_device=a.device)
        if a.mt_device:
            p = dataclasses.replace(p, mt_device=a.mt_device)
    else:
        if not a.asr or not a.device:
            raise SystemExit("沒有 --tier 時必須同時給 --asr 與 --device")
        if a.asr not in models.REGISTRY:
            raise SystemExit(f"未知的 ASR 模型 {a.asr}（可用：{', '.join(k for k, m in models.REGISTRY.items() if m.kind.startswith('asr'))}）")
        kind = models.REGISTRY[a.asr].kind
        ov = kind == "asr-openvino"
        if ov and a.device == "cuda" or not ov and a.device not in ("cpu", "cuda"):
            raise SystemExit(f"{a.asr}（{kind}）不能用裝置 {a.device}")
        ct = "int8_float16" if a.device == "cuda" else "int8"
        p = profiles.Profile("custom", f"{a.asr}@{a.device}", "openvino" if ov else "faster-whisper", a.asr, a.device,
                             "" if ov else ct, beam_final=1, partial_interval_s=0.0, mt_device=a.mt_device or "cpu",
                             mt_compute_type="int8", max_segment_s=8.0, extra="intel" if ov else "none")
    from livesub import hardware

    hw = hardware.detect()
    p = profiles.with_threads(p, hw)
    if a.max_segment_s:
        p = dataclasses.replace(p, max_segment_s=a.max_segment_s)
    return p


def build_engines(a, p):
    from livesub import models
    from livesub.core import translate
    from livesub.core.asr import build_asr

    log(f"[模型] ASR {p.asr_model} on {p.asr_device}")
    models.download(p.asr_model, progress=log)
    t = time.perf_counter()
    asr = build_asr(p)
    log(f"  載入 {time.perf_counter() - t:.1f}s")
    mt, mt_name = None, "none"
    if a.mt == "quickmt":
        for k in ("mt-zh-en", "mt-en-zh"):
            models.download(k, progress=log)
        mt = translate.CT2Translator(models.resolve("mt-zh-en"), models.resolve("mt-en-zh"), p.mt_device,
                                     p.mt_compute_type, threads=2)
        mt_name = f"quickmt@{p.mt_device}"
    elif a.mt.startswith("ollama:"):
        import colab_bench as cb

        model = a.mt.split(":", 1)[1]
        if not cb.ollama_up():
            raise SystemExit("Ollama 沒在執行（http://127.0.0.1:11434）；請先啟動並 `ollama pull " + model + "`")
        mt = translate.OllamaTranslator(model, cb.OLLAMA_URL, timeout=30)  # 建構時驗證權重 digest
        mt_name = f"ollama:{model}"
    elif a.mt != "none":
        raise SystemExit("--mt 只接受 quickmt / ollama:<model> / none")
    return asr, mt, mt_name


def make_fns(asr, mt, lang: str, tgt: str):
    from livesub.core.asr import ZH_PROMPT

    def asr_fn(audio):
        r = asr.transcribe(audio, language=None, prompt=ZH_PROMPT if lang == "zh" else None, final=True)
        return r.text, r.seconds

    def mt_fn(text):
        t = time.perf_counter()
        out = mt.translate(text, lang, tgt, None)
        return out, time.perf_counter() - t

    return asr_fn, (mt_fn if mt is not None else None)


# ---------------------------------------------------------------- 結論 ----

def verdict(stats: dict, has_mt: bool) -> tuple[bool, list[str]]:
    why = []
    t = stats["total_s"]["p90"]
    if t is None:
        return False, ["沒有任何切段"]
    if t > LIMIT_S:
        why.append(f"辨識＋翻譯 p90 {t:.2f}s > {LIMIT_S}s")
    if has_mt and stats["mt_s"]["p90"] > MT_LIMIT_S:
        why.append(f"翻譯 p90 {stats['mt_s']['p90']:.2f}s > {MT_LIMIT_S}s")
    if stats["rtf"] is not None and stats["rtf"] >= 1:
        why.append(f"RTF {stats['rtf']:.2f} ≥ 1（跟不上即時）")
    return not why, why


def _row(name, s):
    f = lambda d: f"{d['p50']:.2f} / {d['p90']:.2f} / {d['max']:.2f}"  # noqa: E731
    return f"| {name} | {s['n_segments']} | {f(s['seg_len_s'])} | {f(s['asr_s'])} | {f(s['mt_s'])} | {f(s['total_s'])} | " \
           f"{s['rtf']:.2f} | {s['over_limit_ratio']:.0%} | {s['forced_ratio']:.0%} |"


def render_md(res: dict) -> str:
    h, c = res["host"], res["config"]
    L = [f"# live-subtitle 實機測速：{h['host']}", "",
         f"- CPU：{h['cpu']}（{h['physical_cores']}C/{h['logical_cores']}T），RAM {h['ram_gb']} GB",
         f"- GPU：{'、'.join(h['gpus']) or '無'}" + (f"；OpenVINO 裝置：{h['openvino_devices']}" if h.get("openvino_devices") else ""),
         f"- {h['os']}，Python {h['python']}",
         f"- ASR：{c['asr_model']} @ {c['asr_device']}（{c['asr_engine']}）；MT：{c['mt']}；段長上限 {c['max_segment_s']}s；"
         f"{c['n_streams']} 串、共 {res['audio_s']:.0f}s 音訊", "",
         f"## 結論：{'達標' if res['pass'] else '未達標'}", ""]
    L += [f"- {w}" for w in res["fail_reasons"]] or [f"- 辨識＋翻譯 p90 ≤ {LIMIT_S}s、翻譯 p90 ≤ {MT_LIMIT_S}s、RTF < 1"]
    L += ["", "## 延遲（秒，p50 / p90 / max）", "",
          "| 語言 | 段數 | 段長 | ASR | MT | 總延遲 | RTF | 超 1.5s | forced |", "|---|---|---|---|---|---|---|---|---|",
          _row("全部", res["stats"])]
    L += [_row(r["lang"] + ("→" + r["tgt"] if res["config"]["mt"] != "none" else ""), r["stats"]) for r in res["by_lang"]]
    L += ["", "## 整串辨識錯誤率（切段後、文件層級）", ""]
    L += [f"- {r['lang']}：{r['doc_error_metric']} {r['doc_error']:.1%}" for r in res["by_lang"] if r["doc_error"] is not None]
    if any("mt_chrf" in r for r in res["by_lang"]):
        L += ["", "## 翻譯（對齊到參考句後）", ""]
        L += [f"- {r['lang']}→{r['tgt']}：chrF {r['mt_chrf']}" for r in res["by_lang"] if "mt_chrf" in r]
    L += ["", f"> 速度只代表這台機器在 {res['timestamp']} 的狀態（插電、溫度、背景程式都會影響）。"]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- 主流程 ----

def run(a) -> dict:
    p = make_profile(a)
    home = Path(a.cache).expanduser()
    os.environ.setdefault("LIVESUB_HOME", str(home / "livesub-home"))
    import colab_bench as cb

    langs = [x for x in a.lang.split(",") if x in ("zh", "en")]
    count = {l: sum(1 for i in range(a.n_streams) if langs[i % len(langs)] == l) for l in langs}
    host = host_info(p.asr_device)
    asr, mt, mt_name = build_engines(a, p)

    items = cb.load_dataset(max(count.values()) * 9 + 4, home / "fleurs-audio")
    streams = {}
    for l in langs:
        if count[l]:
            streams[l] = longseg.build_streams(items, l, a.target_s, seed=cb.SEED, n_streams=count[l])
            if len(streams[l]) < count[l]:
                log(f"警告：{l} 只湊出 {len(streams[l])} 串（要求 {count[l]}）")

    from livesub.core.vad import SileroVAD
    from livesub.core.segmenter import SegmenterConfig

    vad = SileroVAD()
    all_asr, all_mt, all_dur, all_forced, by_lang = [], [], [], [], []
    for l, sts in streams.items():
        tgt = "en" if l == "zh" else "zh"
        asr_fn, mt_fn = make_fns(asr, mt, l, tgt)
        warm = longseg.segment_stream(sts[0].audio, p.max_segment_s, vad, SegmenterConfig())
        wa = max(warm, key=lambda s: s.duration).audio
        log(f"[暖機] {l}")
        wt, _ = asr_fn(wa)
        if mt_fn:
            mt_fn(wt or "Hello.")
        log(f"[計時] {l} {len(sts)} 串")
        t = time.perf_counter()
        r = longseg.run_longseg(sts, asr_fn, mt_fn, l, tgt, p.max_segment_s, vad=vad, cfg=SegmenterConfig())
        log(f"  完成 {time.perf_counter() - t:.0f}s：{r['stats']['n_segments']} 段，"
            f"總延遲 p90 {r['stats']['total_s']['p90']}s，{r['doc_error_metric']} {r['doc_error']}")
        if mt_fn and r["mt_pairs"]:
            try:
                sc, _ = cb.score_mt(*zip(*r["mt_pairs"]), tgt, use_comet=False, gpu=False)
                r["mt_chrf"] = sc["chrf"]
            except Exception as e:
                log(f"  chrF 評分失敗：{e}")
        r["audio_s"] = sum(s.duration for s in sts)
        by_lang.append(r)

    # 合併統計需要原始每段數值；run_longseg 只回傳彙總，所以重算彙總以各語言加權
    tot = sum(r["stats"]["n_segments"] for r in by_lang)
    pooled = pool_stats([r["_raw"] for r in by_lang]) if all("_raw" in r for r in by_lang) else by_lang[0]["stats"]
    ok, why = verdict(pooled, mt is not None)
    return {
        "timestamp": time.strftime("%Y-%m-%d %H:%M"), "host": host,
        "config": {"tier": a.tier, "asr_model": p.asr_model, "asr_device": p.asr_device, "asr_engine": asr.name,
                   "mt": mt_name, "max_segment_s": p.max_segment_s, "n_streams": sum(len(v) for v in streams.values()),
                   "cpu_threads": p.cpu_threads},
        "audio_s": sum(r["audio_s"] for r in by_lang), "n_segments": tot,
        "stats": pooled, "pass": ok, "fail_reasons": why,
        "by_lang": [{k: v for k, v in r.items() if k not in ("mt_pairs", "_raw")} for r in by_lang],
    }


def pool_stats(raws: list[dict]) -> dict:
    asr_s = [x for r in raws for x in r["asr_s"]]
    mt_s = [x for r in raws for x in r["mt_s"]]
    durs = [x for r in raws for x in r["durs"]]
    forced = [x for r in raws for x in r["forced"]]
    return longseg.latency_stats(asr_s, mt_s, durs, forced)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="live-subtitle 實機測速（切段後辨識＋翻譯延遲）")
    ap.add_argument("--tier", help="profiles.PROFILES 的等級名（例：intel-gpu、nvidia-low、cpu-high）")
    ap.add_argument("--asr", help="models.REGISTRY 的 ASR key（例：whisper-small、ov-whisper-small）")
    ap.add_argument("--device", help="cpu / cuda / GPU / NPU / CPU（OpenVINO 用大寫）；--tier 時為覆寫")
    ap.add_argument("--mt", default="quickmt", help="quickmt / ollama:<model> / none")
    ap.add_argument("--mt-device", help="MT 裝置 cpu / cuda（預設用等級設定或 cpu）")
    ap.add_argument("--lang", default="zh,en", help="要測的來源語言，逗號分隔；串流輪流分配給各語言")
    ap.add_argument("--n-streams", type=int, default=4, help="約 60 秒一串（預設 4 串 ≈ 4 分鐘）")
    ap.add_argument("--target-s", type=float, default=60.0)
    ap.add_argument("--max-segment-s", type=float, default=0.0, help="覆寫段長上限（預設用等級設定）")
    ap.add_argument("--out", default="bench-out-device", help="輸出資料夾")
    ap.add_argument("--cache", default="~/.cache/livesub-bench", help="FLEURS 音檔與 livesub 模型的快取位置")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    a = parse_args(argv)
    res = run(a)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "device_speed.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), "utf-8")
    md = render_md(res)
    (out / "device_speed.md").write_text(md, "utf-8")
    log("\n" + md)


if __name__ == "__main__":
    main()
