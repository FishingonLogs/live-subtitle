#!/usr/bin/env python
"""live-subtitle 實機測速：在使用者硬體上量「切段後辨識＋翻譯」每段延遲，回答「這台跑不跑得動」。

流程：FLEURS 句子接成約 60 秒串流 → 真正的 SileroVAD＋Segmenter 切成 6–8 秒段 → 真實 ASR／MT 模型逐段計時
（先暖機一次）→ 輸出 JSON＋Markdown，含主機資訊、每段 ASR／MT／總延遲 p50/p90/max、RTF、超門檻比例、
整串 CER/WER，以及逐語言是否達標（硬限制：辨識＋翻譯 ≤ 1.5 秒、翻譯 ≤ 0.5 秒；「達標」看 p90 與超標比例，「嚴格達標」要求所有段 ≤ 1.5 秒）。
預設只量 final 辨識；加 --with-partial 會在 final 進行時另開執行緒用獨立 partial 引擎對「下一段已累積的音訊」反覆辨識，模擬 App 兩引擎搶同一顆 GPU。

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
import threading
import time
from contextlib import contextmanager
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

def default_beam(asr_model: str) -> int:
    """自訂 --asr 的預設 beam：該模型出現在某個等級就用那個等級的 beam_final，否則 1。"""
    from livesub import profiles

    return next((p.beam_final for p in profiles.PROFILES.values() if p.asr_model == asr_model), 1)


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
        beam = a.beam if a.beam else default_beam(a.asr)
        p = profiles.Profile("custom", f"{a.asr}@{a.device}", "openvino" if ov else "faster-whisper", a.asr, a.device,
                             "" if ov else ct, beam_final=beam, partial_interval_s=0.0, mt_device=a.mt_device or "cpu",
                             mt_compute_type="int8", max_segment_s=8.0, extra="intel" if ov else "none")
    from livesub import hardware

    hw = hardware.detect()
    p = profiles.with_threads(p, hw)
    if a.tier and a.beam:
        p = dataclasses.replace(p, beam_final=a.beam)
    if a.max_segment_s:
        p = dataclasses.replace(p, max_segment_s=a.max_segment_s)
    if getattr(a, "partial_interval_s", None) is not None:
        p = dataclasses.replace(p, partial_interval_s=a.partial_interval_s)
    if getattr(a, "partial_model", None):
        p = dataclasses.replace(p, partial_model=a.partial_model)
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
                                     p.mt_compute_type, threads=a.mt_threads)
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


def instrument_engine_calls(asr) -> dict:
    """計算引擎底層推論呼叫次數（faster-whisper 的 model.transcribe／OpenVINO 的 _generate）。

    auto 模式下「偵測到非 zh/en 而重跑」會讓底層呼叫次數多於 transcribe() 次數；asr.py 不暴露這件事，bench 端包裝計數。
    """
    c = {"calls": 0}

    def wrap(fn):
        def inner(*x, **k):
            c["calls"] += 1
            return fn(*x, **k)
        return inner

    if hasattr(asr, "_generate"):
        asr._generate = wrap(asr._generate)
    elif hasattr(asr, "model") and hasattr(asr.model, "transcribe"):
        asr.model.transcribe = wrap(asr.model.transcribe)
    else:
        c["unsupported"] = True
    return c


def new_lang_stats() -> dict:
    return {"transcribes": 0, "detected": {"zh": 0, "en": 0, "other": 0}}


def make_fns(asr, mt, lang: str, tgt: str, language_mode: str = "auto", lang_stats: dict | None = None):
    from livesub.core import textproc
    from livesub.core.asr import ZH_PROMPT

    language = lang if language_mode == "fixed" else None

    def asr_fn(audio):
        r = asr.transcribe(audio, language=language, prompt=ZH_PROMPT if lang == "zh" else None, final=True)
        if lang_stats is not None:
            lang_stats["transcribes"] += 1
            lang_stats["detected"][r.language if r.language in ("zh", "en") else "other"] += 1
        low_conf = ((r.no_speech_prob is not None and r.no_speech_prob > 0.5)
                    or (r.avg_logprob is not None and r.avg_logprob < -0.8))
        return textproc.clean(r.text, confident=not low_conf, taiwan_phrases=True), r.seconds

    def mt_fn(text):
        t = time.perf_counter()
        out = mt.translate(text, lang, tgt, None)
        return out, time.perf_counter() - t

    return asr_fn, (mt_fn if mt is not None else None)


def finish_lang_stats(ls: dict, engine_calls: dict | None, mode: str) -> dict:
    n = ls["transcribes"]
    out = {"mode": mode, "transcribes": n, "detected": dict(ls["detected"])}
    if engine_calls is not None and not engine_calls.get("unsupported"):
        out["engine_calls"] = engine_calls["calls"]
        out["reruns"] = max(0, engine_calls["calls"] - n)
        out["rerun_ratio"] = round(out["reruns"] / n, 3) if n else None
    return out


class PartialSim:
    """在 final 進行時，另開執行緒用獨立 partial 引擎對「下一段（尚在進行中）已累積的音訊」反覆辨識。

    時間軸：第 k 段 final 於串流時間 end_k 開始（說話者此時已開始講第 k+1 段）；final 跑了 t 秒時，
    下一段已累積的音訊＝串流 [start_{k+1}, min(end_k + t, end_{k+1})]。與 App 相同：引擎一空就拿最新的音訊，
    且兩次 partial 起點至少相隔 interval_s；累積音訊不足 min_s 時不跑；累積到下一段結尾（等於它的 final 該開始了）就停。
    """

    def __init__(self, partial_fn, interval_s: float, min_s: float = 0.4, sr: int = longseg.SR):
        self.partial_fn, self.interval_s, self.min_s, self.sr = partial_fn, interval_s, min_s, sr
        self.latencies: list[float] = []
        self.n_overlapped = 0  # final 期間實際跑過至少一次 partial 的次數
        self.n_without = 0  # final 期間一次 partial 都沒跑到（final 太快、或下一段累積不足）
        self.n_tail = 0  # 跨過 final 結束才完成的 partial 次數（延遲照算）
        self.n_errors = 0
        self.first_error: str | None = None

    @contextmanager
    def during(self, audio, segs, k):
        if k + 1 >= len(segs):
            yield
            return
        cur, nxt = segs[k], segs[k + 1]
        stop = threading.Event()
        t0 = time.perf_counter()
        ran = [0]

        def loop():
            last = None
            while not stop.is_set():
                if last is not None and stop.wait(max(0.0, last + self.interval_s - time.perf_counter())):
                    break
                T = min(cur.end + (time.perf_counter() - t0), nxt.end)
                if T >= nxt.end:
                    break
                if T - nxt.start < self.min_s:
                    stop.wait(0.01)
                    continue
                last = time.perf_counter()
                try:
                    _, sec = self.partial_fn(audio[int(nxt.start * self.sr):int(T * self.sr)])
                except Exception as e:
                    self.n_errors += 1
                    self.first_error = self.first_error or f"{type(e).__name__}: {e}"
                    break
                self.latencies.append(float(sec))
                ran[0] += 1
                if stop.is_set():
                    self.n_tail += 1

        th = threading.Thread(target=loop, name="bench-partial", daemon=True)
        th.start()
        try:
            yield
        finally:
            stop.set()
            th.join()
            if ran[0]:
                self.n_overlapped += 1
            else:
                self.n_without += 1

    def stats(self) -> dict:
        return {"n_partials": len(self.latencies), "n_finals_overlapped": self.n_overlapped,
                "n_finals_without_partial": self.n_without, "n_tail": self.n_tail, "n_errors": self.n_errors,
                "first_error": self.first_error, "latency_s": longseg.dist(self.latencies)}


def make_partial_fn(asr_partial, lang: str, language_mode: str):
    language = lang if language_mode == "fixed" else None

    def fn(audio):
        r = asr_partial.transcribe(audio, language=language, prompt=None, final=False)
        return r.text, r.seconds

    return fn


def build_partial_engine(a, p):
    """--with-partial 且等級有獨立 partial 模型時建出引擎；否則回傳 (None, 原因)。"""
    from livesub import models
    from livesub.core.asr import build_asr

    if not getattr(p, "partial_model", "") or p.partial_interval_s <= 0:
        return None, ("此設定沒有獨立 partial 引擎（partial_model 為空或 partial_interval_s=0）："
                      "App 以共用引擎、final 優先排程，partial 只在引擎空閒時跑，不影響 final，本工具不模擬")
    dev = getattr(a, "partial_device", None) or p.asr_device
    log(f"[模型] partial ASR {p.partial_model} on {dev}")
    models.download(p.partial_model, progress=log)
    return build_asr(dataclasses.replace(p, asr_model=p.partial_model, asr_device=dev)), None


# ---------------------------------------------------------------- 結論 ----

def pool_raws(raws: list[dict]) -> dict:
    return {"asr_s": [x for r in raws for x in r["asr_s"]], "mt_s": [x for r in raws for x in r["mt_s"]],
            "durs": [x for r in raws for x in r["durs"]], "forced": [x for r in raws for x in r["forced"]],
            "n_empty": sum(r.get("n_empty", 0) for r in raws)}


def stats_of(raw: dict) -> dict:
    return longseg.latency_stats(raw["asr_s"], raw["mt_s"], raw["durs"], raw["forced"], n_empty=raw.get("n_empty", 0))


def overall_verdict(by_lang: list[dict], skipped: dict) -> dict:
    """整體＝所有要測的語言都達標；有語言沒測成也算未達標。"""
    why = [f"{r['lang']}：{w}" for r in by_lang for w in r["stats"]["fail_reasons"]]
    why += [f"{l}：未完成（{reason}）" for l, reason in skipped.items()]
    return {"pass": bool(by_lang) and all(r["stats"]["pass"] for r in by_lang) and not skipped,
            "strict_pass": bool(by_lang) and all(r["stats"]["strict_pass"] for r in by_lang) and not skipped,
            "fail_reasons": why}


def _f(d, k):
    return "-" if d is None or d.get(k) is None else f"{d[k]:.2f}"


def _d3(d):
    return " / ".join(_f(d, k) for k in ("p50", "p90", "max"))


def _pct(x):
    return "-" if x is None else f"{x:.0%}"


def _row(name, s):
    return f"| {name} | {s['n_segments']} | {s['n_empty_segments']} | {_d3(s['seg_len_s'])} | {_d3(s['asr_s'])} | " \
           f"{_d3(s['mt_s'])} | {_d3(s['total_s'])} | {'-' if s['rtf'] is None else format(s['rtf'], '.2f')} | " \
           f"{_pct(s['over_limit_ratio'])} | {_pct(s['forced_ratio'])} |"


def _yn(b):
    return "是" if b else "否"


def render_md(res: dict) -> str:
    h, c = res.get("host") or {}, res.get("config") or {}
    L = [f"# live-subtitle 實機測速：{h.get('host', '?')}", ""]
    if h:
        L += [f"- CPU：{h.get('cpu')}（{h.get('physical_cores')}C/{h.get('logical_cores')}T），RAM {h.get('ram_gb')} GB",
              f"- GPU：{'、'.join(h.get('gpus') or []) or '無'}"
              + (f"；OpenVINO 裝置：{h['openvino_devices']}" if h.get("openvino_devices") else ""),
              f"- {h.get('os')}，Python {h.get('python')}"]
    if c:
        L.append(f"- ASR：{c.get('asr_model')} @ {c.get('asr_device')}（{c.get('asr_engine')}），beam {c.get('beam')}，"
                 f"compute_type {c.get('compute_type') or '-'}，cpu_threads {c.get('cpu_threads')}；MT：{c.get('mt')}；"
                 f"段長上限 {c.get('max_segment_s')}s；{c.get('n_streams')} 串、共 {(res.get('audio_s') or 0):.0f}s 音訊，"
                 f"重複 {c.get('repeat', 1)} 次")
    if res.get("status") == "incomplete":
        L += ["", "## 結論：未完成", "", f"- {res.get('reason')}"]
        return "\n".join(L) + "\n"
    L += ["", f"## 結論：{'達標' if res['pass'] else '未達標'}（嚴格達標：{_yn(res['strict_pass'])}）", "",
          f"- 達標＝每個語言都：總延遲 p90 ≤ {LIMIT_S}s、超 {LIMIT_S}s 比例 ≤ {longseg.OVER_RATIO_LIMIT:.0%}、"
          f"翻譯 p90 ≤ {MT_LIMIT_S}s、RTF < 1；嚴格達標＝所有段 ≤ {LIMIT_S}s"]
    L += [f"- {w}" for w in res["fail_reasons"]]
    L += ["", "| 語言 | 達標 | 嚴格達標 | 超標比例 | 總延遲 p50 / p90 / max |", "|---|---|---|---|---|"]
    L += [f"| {r['lang']} | {_yn(r['stats']['pass'])} | {_yn(r['stats']['strict_pass'])} | "
          f"{_pct(r['stats']['over_limit_ratio'])} | {_d3(r['stats']['total_s'])} |" for r in res["by_lang"]]
    L += ["", "## 延遲（秒，p50 / p90 / max）", "",
          "| 語言 | 段數 | 空段 | 段長 | ASR | MT（排除空段） | 總延遲 | RTF | 超 1.5s | forced |",
          "|---|---|---|---|---|---|---|---|---|---|", _row("全部（合併，僅供參考）", res["stats"])]
    L += [_row(r["lang"] + ("→" + r["tgt"] if c.get("mt") != "none" else ""), r["stats"]) for r in res["by_lang"]]
    if c.get("repeat", 1) > 1:
        L += ["", "## 各次重複（總延遲 p50 / p90，秒）", ""]
        for r in res["by_lang"]:
            L.append(f"- {r['lang']}：" + "；".join(f"第 {i + 1} 次 {_f(x, 'p50')} / {_f(x, 'p90')}"
                                                  for i, x in enumerate(r.get("repeats") or [])))
    if c.get("tag"):
        L.insert(1, f"- 標籤：{c['tag']}")
    sg = c.get("segmenter")
    if sg:
        L += ["", "## 設定", "", f"- 語言模式：{c.get('language_mode', 'auto')}；MT threads：{c.get('mt_threads') if c.get('mt_threads') is not None else '-（MT 不在 CPU 或未用 quickmt，此設定無效）'}",
              "- 切段設定：" + ", ".join(f"{k}={v}" for k, v in sg.items() if k != "overrides")
              + (f"（覆寫：{sg['overrides']}）" if sg.get("overrides") else "（皆為 App 預設）")]
    ls = [(r["lang"], r["language_stats"]) for r in res["by_lang"] if r.get("language_stats")]
    if ls:
        L += ["", "## 語言判斷", ""]
        for lang, x in ls:
            d = x["detected"]
            line = f"- {lang}（{x['mode']}）：{x['transcribes']} 次 final（含暖機），回報語言 zh {d['zh']} / en {d['en']} / 其他 {d['other']}"
            if "reruns" in x:
                line += f"；引擎因偵測到非 zh/en 而重跑 {x['reruns']} 次（{_pct(x['rerun_ratio'])}）"
            L.append(line)
        L.append("- 重跑次數＝底層推論呼叫數 − transcribe 次數；fixed 模式應為 0。引擎回報的語言已是限縮 zh/en 之後的結果，「其他」通常為 0。")
    if c.get("with_partial") or c.get("partial_measured") or c.get("partial_note"):
        L += ["", "## partial（模擬）", ""]
        pt = c.get("partial")
        if pt and pt.get("n_errors"):
            L += [f"- **partial 模擬有錯誤，本次 final 延遲不可信**：{c.get('partial_error')}"]
        if c.get("partial_measured") or (pt and pt.get("n_errors")):
            L += [f"- partial 次數 {pt['n_partials']}（{pt['n_finals_overlapped']} 次 final 期間實際跑到 partial，"
                  f"{pt['n_finals_without_partial']} 次沒跑到）；其中 {pt['n_tail']} 次跨過 final 結束才完成（延遲照算）；單次 partial 推論耗時 p50 / p90 / max："
                  f"{_d3(pt['latency_s'])} 秒",
                  "- 方案：第 k 段 final 開始時（串流時間＝該段結尾），另一執行緒以獨立 partial 引擎對「第 k+1 段已累積的音訊」"
                  "反覆辨識（引擎一空就取最新、起點至少間隔 partial_interval_s、累積 < 0.4s 不跑、累積到該段結尾即停），直到 final 完成。",
                  "- 方向：本模擬只涵蓋 final 進行期間的競爭，未模擬第 k 段自己說話期間的 partial 與排隊等待，"
                  "因此 final 延遲是下限估計（實際 App 可能更慢）。",
                  "- 近似：(1) 離線依序跑，final 不含排隊等待，只反映與 partial 的算力互搶；(2) 只模擬「final 進行中」的 partial，"
                  "段落自己說話期間、沒有 final 在跑時的 partial 不算；(3) partial 延遲＝單次推論秒數，不含 App 的等待引擎與事件傳遞；"
                  "(4) partial 語言參數沿用 --language（App auto 模式用 partial 偵測到的語言當 hint）；(5) 音訊以實際流逝時間取樣，不做播放。"]
        else:
            L.append(f"- 未模擬：{c.get('partial_note') or '未指定 --with-partial'}")
    L += ["", "## 整串辨識錯誤率（切段後、文件層級）", ""]
    L += [f"- {r['lang']}：{r['doc_error_metric']} {r['doc_error']:.1%}" for r in res["by_lang"] if r.get("doc_error") is not None]
    if any("mt_chrf" in r for r in res["by_lang"]):
        L += ["", "## 翻譯（對齊到參考句後）", ""]
        L += [f"- {r['lang']}→{r['tgt']}：chrF {r['mt_chrf']}" for r in res["by_lang"] if "mt_chrf" in r]
    L += ["", f"> 速度只代表這台機器在 {res.get('timestamp')} 的狀態（插電、溫度、背景程式都會影響）。",
          ("> 本次已模擬 partial 同時佔用裝置，見上方 partial 一節。" if c.get("partial_measured")
             else "> 本次只量 final 辨識；實際 App 另有 partial 辨識同時佔用裝置，實際延遲會更高。")
          + (f"（此設定 partial 間隔 {c.get('partial_interval_s')}s，partial 模型 {c.get('partial_model') or '無'}{('@' + c['partial_device']) if c.get('partial_device') else ''}）" if c else "")]
    return "\n".join(L) + "\n"


# ---------------------------------------------------------------- 主流程 ----

class Incomplete(Exception):
    pass


def lang_counts(n_streams: int, langs: list[str]) -> dict:
    return {l: sum(1 for i in range(n_streams) if langs[i % len(langs)] == l) for l in langs}


def measure_lang(l, sts, asr_fn, mt_fn, p, vad, repeat, score=None, seg_cfg=None, partial=None):
    """量一個語言；暖機串沒切出任何段時回傳 None（呼叫端記為未完成）。"""
    from dataclasses import replace

    from livesub.core.segmenter import SegmenterConfig

    base_cfg = seg_cfg or SegmenterConfig()
    tgt = "en" if l == "zh" else "zh"
    warm = longseg.segment_stream(sts[0].audio, p.max_segment_s, vad, replace(base_cfg))
    if not warm:
        return None
    wt, _ = asr_fn(max(warm, key=lambda s: s.duration).audio)
    if partial:
        partial.partial_fn(max(warm, key=lambda s: s.duration).audio)
    if mt_fn:
        mt_fn(wt or "Hello.")
    runs = []
    for k in range(repeat):
        log(f"[計時] {l} {len(sts)} 串（第 {k + 1}/{repeat} 次）")
        t = time.perf_counter()
        r = longseg.run_longseg(sts, asr_fn, mt_fn, l, tgt, p.max_segment_s, vad=vad, cfg=replace(base_cfg),
                             final_ctx=partial.during if partial else None)
        log(f"  完成 {time.perf_counter() - t:.0f}s：{r['stats']['n_segments']} 段，總延遲 p90 {r['stats']['total_s']['p90']}s")
        runs.append(r)
    r = runs[0]
    if score and mt_fn and r["mt_pairs"]:
        score(r, tgt)
    r["repeats"] = [x["stats"]["total_s"] for x in runs]
    r["_raw"] = pool_raws([x["_raw"] for x in runs])
    r["stats"] = stats_of(r["_raw"])
    r["audio_s"] = sum(s.duration for s in sts)
    if partial:
        r["partial"] = partial.stats()
        r["_partial_s"] = list(partial.latencies)
    return r


def seg_config_dict(p, overrides) -> dict:
    from livesub.core.segmenter import SegmenterConfig

    d = dataclasses.asdict(SegmenterConfig(**(overrides or {})))
    d["max_segment_s"] = p.max_segment_s
    d["partial_interval_s"] = 0.0  # segment_stream 一律關掉 Segmenter 的 partial 事件；partial 由 PartialSim 模擬
    d["overrides"] = dict(overrides or {})
    return d


def seg_overrides(a) -> dict:
    return {k[4:]: v for k, v in vars(a).items() if k.startswith("seg_") and v is not None}


def assemble(a, p, host, asr, mt_name, by_lang, skipped, streams, partial_note=None, seg_overrides=None) -> dict:
    pooled = stats_of(pool_raws([r["_raw"] for r in by_lang])) if by_lang else None
    ov = overall_verdict(by_lang, skipped)
    cfg = {"tier": a.tier, "asr_model": p.asr_model, "asr_device": p.asr_device,
           "asr_engine": getattr(asr, "name", None), "mt": mt_name, "max_segment_s": p.max_segment_s,
           "n_streams": sum(len(v) for v in streams.values()), "repeat": a.repeat, "beam": p.beam_final,
           "compute_type": p.asr_compute_type or None, "cpu_threads": p.cpu_threads,
           "partial_interval_s": p.partial_interval_s, "partial_model": getattr(p, "partial_model", None),
           "partial_device": (getattr(a, "partial_device", None) or p.asr_device) if getattr(a, "with_partial", False) else None,
           "partial_measured": False, "tag": getattr(a, "tag", "") or None,
           "language_mode": getattr(a, "language", "auto"), "mt_threads": getattr(a, "mt_threads", 2) if mt_name.startswith("quickmt@cpu") else None,
           "segmenter": seg_config_dict(p, seg_overrides)}
    if getattr(a, "with_partial", False):
        cfg["with_partial"] = True
        pl = [x for r in by_lang for x in r.get("_partial_s", [])]
        ps = [r["partial"] for r in by_lang if "partial" in r]
        cfg["partial_note"] = partial_note
        if ps:
            agg = {k: sum(x[k] for x in ps) for k in ("n_finals_overlapped", "n_finals_without_partial", "n_tail", "n_errors")}
            err = next((x["first_error"] for x in ps if x["first_error"]), None)
            cfg["partial"] = {"n_partials": len(pl), **agg, "first_error": err, "latency_s": longseg.dist(pl)}
            # 發生錯誤時 partial_measured=False 並附 partial_error：只看這個旗標的下游不會把壞掉的模擬當成「partial 幾乎不影響 final」
            cfg["partial_measured"] = agg["n_errors"] == 0
            if agg["n_errors"]:
                cfg["partial_error"] = f"partial 模擬發生 {agg['n_errors']} 次錯誤，第一則：{err}"
    base = {"timestamp": time.strftime("%Y-%m-%d %H:%M"), "host": host, "config": cfg}
    if not by_lang:
        return {**base, "status": "incomplete", "pass": False, "strict_pass": False, "audio_s": 0,
                "reason": "；".join(f"{l}：{r}" for l, r in skipped.items()) or "沒有任何語言完成量測",
                "fail_reasons": ov["fail_reasons"], "skipped": skipped, "by_lang": []}
    return {**base, "status": "complete" if not skipped else "partial",
            "audio_s": sum(r["audio_s"] for r in by_lang), "n_segments": pooled["n_segments"],
            "stats": pooled, **ov, "skipped": skipped,
            "by_lang": [{k: v for k, v in r.items() if k not in ("mt_pairs", "_raw", "_partial_s")} for r in by_lang]}


def run(a) -> dict:
    p = make_profile(a)
    home = Path(a.cache).expanduser()
    os.environ.setdefault("LIVESUB_HOME", str(home / "livesub-home"))
    import colab_bench as cb

    langs = [x for x in a.lang.split(",") if x in ("zh", "en")]
    count = lang_counts(a.n_streams, langs)
    host = host_info(p.asr_device)
    asr, mt, mt_name = build_engines(a, p)
    engine_calls = instrument_engine_calls(asr)
    asr_partial, partial_note = (build_partial_engine(a, p) if a.with_partial else (None, None))
    if a.with_partial and asr_partial is None:
        log(f"警告：{partial_note}")
    ov = seg_overrides(a)

    items = cb.load_dataset(max(count.values()) * 9 + 4, home / "fleurs-audio")
    streams, skipped = {}, {}
    for l in langs:
        if not count[l]:
            skipped[l] = f"--n-streams {a.n_streams} 不足以分配給每個語言"
            continue
        streams[l] = longseg.build_streams(items, l, a.target_s, seed=cb.SEED, n_streams=count[l])
        if not streams[l]:
            skipped[l] = f"資料集 {len(items)} 句湊不出任何 {a.target_s:.0f} 秒串流"
            log(f"錯誤：{l} {skipped[l]}")
        elif len(streams[l]) < count[l]:
            log(f"警告：{l} 只湊出 {len(streams[l])} 串（要求 {count[l]}）")

    from livesub.core.segmenter import SegmenterConfig
    from livesub.core.vad import SileroVAD

    def score(r, tgt):
        try:
            sc, _ = cb.score_mt(*zip(*r["mt_pairs"]), tgt, use_comet=False, gpu=False)
            r["mt_chrf"] = sc["chrf"]
        except Exception as e:
            log(f"  chrF 評分失敗：{e}")

    vad = SileroVAD()
    by_lang = []
    for l, sts in list(streams.items()):
        if not sts:
            continue
        ls = new_lang_stats()
        calls0 = engine_calls["calls"]
        asr_fn, mt_fn = make_fns(asr, mt, l, "en" if l == "zh" else "zh", a.language, ls)
        sim = PartialSim(make_partial_fn(asr_partial, l, a.language), p.partial_interval_s) if asr_partial else None
        log(f"[暖機] {l}")
        r = measure_lang(l, sts, asr_fn, mt_fn, p, vad, a.repeat, score, SegmenterConfig(**ov), sim)
        if r is None:
            skipped[l] = "暖機串沒有切出任何段（VAD 未偵測到語音）"
            log(f"錯誤：{l} {skipped[l]}")
            continue
        r["language_stats"] = finish_lang_stats(ls, {"calls": engine_calls["calls"] - calls0,
                                                     **({"unsupported": True} if engine_calls.get("unsupported") else {})}, a.language)
        by_lang.append(r)
    return assemble(a, p, host, asr, mt_name, by_lang, skipped, streams, partial_note, ov)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="live-subtitle 實機測速（切段後辨識＋翻譯延遲）")
    ap.add_argument("--tier", help="profiles.PROFILES 的等級名（例：intel-gpu、nvidia-low、cpu-high）")
    ap.add_argument("--asr", help="models.REGISTRY 的 ASR key（例：whisper-small、ov-whisper-small）")
    ap.add_argument("--device", help="cpu / cuda / GPU / NPU / CPU（OpenVINO 用大寫）；--tier 時為覆寫")
    ap.add_argument("--mt", default="quickmt", help="quickmt / ollama:<model> / none")
    ap.add_argument("--mt-device", help="MT 裝置 cpu / cuda（預設用等級設定或 cpu）")
    ap.add_argument("--lang", default="zh,en", help="要測的來源語言，逗號分隔；串流輪流分配給各語言")
    ap.add_argument("--n-streams", type=int, default=4, help="約 60 秒一串（預設 4 串 ≈ 4 分鐘）")
    ap.add_argument("--beam", type=int, default=0,
                    help="final 辨識 beam（0＝自訂 --asr 時依 PROFILES 同模型等級的 beam_final、查無則 1；--tier 時用等級設定）")
    ap.add_argument("--repeat", type=int, default=1, help="同一組串流重複量測次數（看暖機後穩態）")
    ap.add_argument("--target-s", type=float, default=60.0)
    ap.add_argument("--max-segment-s", type=float, default=0.0, help="覆寫段長上限（預設用等級設定）")
    ap.add_argument("--language", choices=("auto", "fixed"), default="auto",
                    help="final 的語言參數：auto＝None（引擎自動判斷）；fixed＝傳入該串流已知的來源語言（zh/en，對應 App 選定來源語言）")
    ap.add_argument("--with-partial", action="store_true",
                    help="final 進行時另開執行緒用獨立 partial 引擎（等級的 partial_model）對下一段已累積音訊反覆辨識，模擬內顯互搶")
    ap.add_argument("--partial-device", default=None,
                    help="partial 引擎的裝置（預設同 final；例：CPU＝partial 改在 CPU 跑、不搶內顯）")
    ap.add_argument("--partial-model", default=None,
                    help="覆寫 partial 模型（例：intel-gpu-lite 用 ov-whisper-base，以獨立引擎並行模擬共用引擎時 partial 佔住引擎的等待；並行比 App 的排隊更嚴，是上限估計）")
    ap.add_argument("--partial-interval-s", type=float, default=None,
                    help="覆寫等級的 partial_interval_s（兩次 partial 起點的最小間隔）")
    ap.add_argument("--mt-threads", type=int, default=2, help="quickmt（CTranslate2）CPU threads（App 預設 2）")
    ap.add_argument("--tag", default="", help="附加在輸出資料夾名與 json 的標籤，方便同機器多組比較")
    from livesub.core.segmenter import SegmenterConfig

    for f in dataclasses.fields(SegmenterConfig):
        if f.name in ("max_segment_s", "partial_interval_s", "partial_min_s"):
            continue  # 段長上限用 --max-segment-s；partial 事件不使用
        ap.add_argument("--seg-" + f.name.replace("_", "-"), dest="seg_" + f.name, type=type(f.default), default=None,
                        help=f"切段設定 SegmenterConfig.{f.name}（App 預設 {f.default}）")
    ap.add_argument("--out", default="bench-out-device", help="輸出資料夾")
    ap.add_argument("--cache", default="~/.cache/livesub-bench", help="FLEURS 音檔與 livesub 模型的快取位置")
    a = ap.parse_args(argv)
    if not [x for x in a.lang.split(",") if x in ("zh", "en")]:
        ap.error("--lang 必須至少包含 zh 或 en（逗號分隔）")
    if a.n_streams < 1 or a.repeat < 1:
        ap.error("--n-streams 與 --repeat 必須 ≥ 1")
    if a.mt_threads < 1:
        ap.error("--mt-threads 必須 ≥ 1")
    return a


def write_outputs(res: dict, out: Path) -> str:
    out.mkdir(parents=True, exist_ok=True)
    (out / "device_speed.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), "utf-8")
    md = render_md(res)
    (out / "device_speed.md").write_text(md, "utf-8")
    return md


def main(argv=None) -> None:
    a = parse_args(argv)
    out = Path(f"{a.out}-{a.tag}" if a.tag else a.out)
    try:
        res = run(a)
    except (Incomplete, SystemExit):
        raise
    except Exception as e:
        res = {"status": "incomplete", "pass": False, "strict_pass": False, "reason": f"{type(e).__name__}: {e}",
               "timestamp": time.strftime("%Y-%m-%d %H:%M"), "args": vars(a), "by_lang": [], "tag": a.tag or None}
        log("\n" + write_outputs(res, out))
        raise SystemExit(2)
    log("\n" + write_outputs(res, out))
    if res["status"] == "incomplete":
        raise SystemExit(2)


if __name__ == "__main__":
    code = 0
    try:
        main()
    except SystemExit as e:
        if e.code is None or isinstance(e.code, int):
            code = e.code or 0
        else:
            log(e.code)
            code = 1
    # 12/10 TMU2：結果寫完後直譯器收尾卡住 1.5 小時（單核空轉）；列出殘留執行緒後強制結束
    alive = [t.name for t in threading.enumerate() if t is not threading.main_thread() and not t.daemon]
    if alive:
        log(f"[收尾] 殘留非 daemon 執行緒：{alive}")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
