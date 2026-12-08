#!/usr/bin/env python
"""live-subtitle 準確度測試（Colab GPU 用）。資料：FLEURS test（CC-BY-4.0）的 zh/en 對齊句子。

三層：asr（各等級辨識 CER/WER）、mt（純文字翻譯 BLEU/chrF/COMET）、e2e（辨識輸出再翻譯）。
只使用 livesub.models.REGISTRY 與 Ollama 允許清單內的模型，外加評分用的 Unbabel/wmt22-comet-da。
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
import unicodedata
from pathlib import Path

import numpy as np

FLEURS_REPO = "google/fleurs"
FLEURS_LANG = {"zh": "cmn_hans_cn", "en": "en_us"}
DEFAULT_LLMS = "gemma3:4b,gemma3:12b,llama3.1:8b,ycchen/breeze-7b-instruct-v1_0,phi4-mini"
COMET_MODEL = "Unbabel/wmt22-comet-da"
OLLAMA_URL = "http://127.0.0.1:11434"
SEED = 1234
SPEED_NOTE = "Colab 硬體，速度僅供參考"


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- 資料 ----

def read_tsv(path: str) -> dict[str, dict]:
    """FLEURS tsv 無表頭：id, 檔名, raw transcription, normalized transcription, 字元化, 取樣點數, 性別。"""
    out: dict[str, dict] = {}
    for line in Path(path).read_text("utf-8").split("\n"):
        c = line.rstrip("\r").split("\t")
        if len(c) < 3 or not c[0]:
            continue
        out.setdefault(c[0], {"file": c[1], "raw": c[2]})  # 同 id 多個錄音取第一個
    return out


def extract_wavs(tar_path: str, wanted: set[str], dest: Path) -> None:
    need = {f for f in wanted if not (dest / f).exists()}
    if not need:
        return
    dest.mkdir(parents=True, exist_ok=True)
    log(f"從 {Path(tar_path).name} 解出 {len(need)} 個音檔（需掃描整個壓縮檔）…")
    with tarfile.open(tar_path, "r|gz") as tf:
        for m in tf:
            base = os.path.basename(m.name)
            if m.isfile() and base in need:
                (dest / base).write_bytes(tf.extractfile(m).read())
                need.discard(base)
                if not need:
                    break
    if need:
        log(f"警告：壓縮檔內找不到 {len(need)} 個音檔")


def load_wav(path: Path) -> np.ndarray:
    """讀 RIFF WAV（FLEURS 是 float32 mono 16k；也支援 16-bit PCM）。"""
    import struct

    b = Path(path).read_bytes()
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(b):
        cid, size = b[pos:pos + 4], struct.unpack("<I", b[pos + 4:pos + 8])[0]
        body = b[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
        elif cid == b"data":
            data = body
            break
        pos += 8 + size + (size & 1)
    if fmt is None or data is None:
        raise ValueError(f"{Path(path).name}: 不是有效的 WAV")
    tag, ch, sr, _, _, bits = fmt
    if tag == 3 and bits == 32:
        a = np.frombuffer(data[:len(data) // 4 * 4], "<f4").astype(np.float32)
    elif tag in (1, 0xFFFE) and bits == 16:
        a = np.frombuffer(data[:len(data) // 2 * 2], "<i2").astype(np.float32) / 32768.0
    else:
        raise ValueError(f"{Path(path).name}: 不支援的格式 tag={tag} bits={bits}")
    if ch > 1:
        a = a[:len(a) // ch * ch].reshape(-1, ch).mean(1)
    if sr != 16000:
        a = np.interp(np.linspace(0, len(a) - 1, int(len(a) * 16000 / sr)), np.arange(len(a)), a)
    return np.ascontiguousarray(a, np.float32)


def load_dataset(n: int, cache: Path) -> list[dict]:
    from huggingface_hub import hf_hub_download
    from livesub.core import textproc

    tsv, tar = {}, {}
    for lang, d in FLEURS_LANG.items():
        tsv[lang] = read_tsv(hf_hub_download(FLEURS_REPO, f"data/{d}/test.tsv", repo_type="dataset"))
        tar[lang] = hf_hub_download(FLEURS_REPO, f"data/{d}/audio/test.tar.gz", repo_type="dataset")
    common = sorted(set(tsv["zh"]) & set(tsv["en"]), key=lambda x: int(x) if x.isdigit() else x)
    ids = sorted(random.Random(SEED).sample(common, min(n, len(common))),
                 key=lambda x: int(x) if x.isdigit() else x)
    log(f"FLEURS 兩語言共有 {len(common)} 句，抽 {len(ids)} 句（seed={SEED}）")
    for lang in FLEURS_LANG:
        extract_wavs(tar[lang], {tsv[lang][i]["file"] for i in ids}, cache / FLEURS_LANG[lang])
    items = []
    for i in ids:
        wz = cache / FLEURS_LANG["zh"] / tsv["zh"][i]["file"]
        we = cache / FLEURS_LANG["en"] / tsv["en"][i]["file"]
        if not (wz.exists() and we.exists()):
            log(f"略過 id {i}：音檔缺少")
            continue
        zh_raw, en_raw = tsv["zh"][i]["raw"], tsv["en"][i]["raw"]
        items.append({"id": i, "wav": {"zh": wz, "en": we}, "raw": {"zh": zh_raw, "en": en_raw},
                      "zh_trad": textproc.to_traditional(zh_raw, True)})
    return items


# ---------------------------------------------------------------- 指標 ----

_cc_t2s = None


def _t2s(s: str) -> str:
    global _cc_t2s
    if _cc_t2s is None:
        from opencc import OpenCC
        _cc_t2s = OpenCC("t2s")
    return _cc_t2s.convert(s)


def _drop_punct(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return "".join(c for c in s if unicodedata.category(c)[0] not in "PSZC" and not c.isspace())


def norm_zh_ref(s: str) -> str:
    from livesub.core import textproc
    return _drop_punct(_t2s(textproc.to_traditional(s, True)))


def norm_zh_hyp(s: str) -> str:
    return _drop_punct(_t2s(s))


def norm_en(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", s.replace("-", " ")).split())


def asr_error(lang: str, ref: str, hyp: str) -> float | None:
    import jiwer
    if lang == "zh":
        r, h = norm_zh_ref(ref), norm_zh_hyp(hyp)
        fn = jiwer.cer
    else:
        r, h = norm_en(ref), norm_en(hyp)
        fn = jiwer.wer
    return float(fn(r, h)) if r else None


def asr_corpus(lang: str, refs: list[str], hyps: list[str]) -> float:
    import jiwer
    if lang == "zh":
        pairs = [(norm_zh_ref(r), norm_zh_hyp(h)) for r, h in zip(refs, hyps)]
        fn = jiwer.cer
    else:
        pairs = [(norm_en(r), norm_en(h)) for r, h in zip(refs, hyps)]
        fn = jiwer.wer
    pairs = [p for p in pairs if p[0]]
    return float(fn([p[0] for p in pairs], [p[1] for p in pairs]))


_comet = None
_comet_failed: str | None = None


def comet_available(enabled: bool) -> bool:
    global _comet, _comet_failed
    if not enabled or _comet_failed:
        return False
    if _comet is None:
        try:
            from comet import download_model, load_from_checkpoint
            _comet = load_from_checkpoint(download_model(COMET_MODEL))
        except Exception as e:
            _comet_failed = f"{type(e).__name__}: {e}"
            log(f"COMET 無法使用，略過 COMET 指標：{_comet_failed}")
            return False
    return True


def release_comet() -> None:
    global _comet
    _comet = None
    free_memory()


def free_memory() -> None:
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def score_mt(srcs, hyps, refs, tgt: str, use_comet: bool, gpu: bool) -> tuple[dict, list[dict]]:
    """回傳（整體指標, 每句指標）。"""
    import sacrebleu

    tok = "zh" if tgt == "zh" else "13a"
    bleu = sacrebleu.corpus_bleu(hyps, [refs], tokenize=tok).score
    chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
    per = [{"chrf": sacrebleu.sentence_chrf(h, [r]).score} for h, r in zip(hyps, refs)]
    res = {"bleu": round(bleu, 2), "chrf": round(chrf, 2), "comet": None, "n": len(hyps)}
    if comet_available(use_comet):
        out = _comet.predict([{"src": s, "mt": h, "ref": r} for s, h, r in zip(srcs, hyps, refs)],
                             batch_size=32, gpus=1 if gpu else 0, progress_bar=False, num_workers=1)
        res["comet"] = round(float(out.system_score), 4)
        for p, s in zip(per, out.scores):
            p["comet"] = round(float(s), 4)
    return res, per


def med(xs: list[float]) -> float | None:
    return round(statistics.median(xs), 3) if xs else None


# ---------------------------------------------------------------- Ollama ----

def ollama_cli(*args: str, check=False, timeout=None) -> subprocess.CompletedProcess:
    return subprocess.run(["ollama", *args], capture_output=True, text=True, check=check, timeout=timeout)


def ollama_up() -> bool:
    import urllib.request
    try:
        urllib.request.urlopen(OLLAMA_URL + "/api/tags", timeout=2).read()
        return True
    except Exception:
        return False


def ensure_ollama() -> str | None:
    """安裝（若未安裝）並啟動 ollama serve；成功回傳 None，失敗回傳原因。可重跑。"""
    try:
        if shutil.which("ollama") is None:
            if sys.platform != "linux":
                return "未安裝 ollama（非 Linux，不自動安裝）"
            log("安裝 Ollama…")
            subprocess.run("command -v zstd >/dev/null || (apt-get update -qq && apt-get install -y -qq zstd); "
                           "curl -fsSL https://ollama.com/install.sh | sh", shell=True, check=True)
        if not ollama_up():
            log("啟動 ollama serve…")
            subprocess.Popen(["ollama", "serve"], stdout=open("ollama-serve.log", "ab"), stderr=subprocess.STDOUT,
                             start_new_session=True)
            for _ in range(60):
                if ollama_up():
                    break
                time.sleep(1)
        return None if ollama_up() else "ollama serve 啟動逾時"
    except Exception as e:
        return f"{type(e).__name__}: {e}"


def build_ollama(model: str):
    """拉模型並建立 translator（建構時會驗證權重 digest）；回傳 (translator|None, 原因)。"""
    from livesub.core.translate import OllamaTranslator

    try:
        p = ollama_cli("pull", model, timeout=1800)
        if p.returncode != 0:
            return None, f"ollama pull 失敗：{(p.stderr or p.stdout).strip()[-200:]}"
        tr = OllamaTranslator(model, OLLAMA_URL, timeout=60)
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    try:  # 暖機：第一次呼叫要載入權重，給比較長的時限；不計入速度
        t, tr.timeout = tr.timeout, 600
        tr.translate("Hello.", "en", "zh")
        tr.timeout = t
    except Exception as e:
        return None, f"暖機失敗：{type(e).__name__}: {e}"
    return tr, None


def stop_ollama(model: str) -> None:
    try:
        ollama_cli("stop", model, timeout=60)
    except Exception:
        pass


# ---------------------------------------------------------------- 主流程 ----

class Bench:
    def __init__(self, a):
        self.a = a
        self.out = Path(a.out)
        self.out.mkdir(parents=True, exist_ok=True)
        self.rpath, self.spath = self.out / "results.json", self.out / "samples.jsonl"
        self.stages = set(a.stages)
        self.use_comet = not a.no_comet
        self.unload = None  # LLM 翻完、評分前先卸載，避免 Ollama 與 COMET 同時佔記憶體
        self.cuda = False
        self.results: dict = {"env": {}, "asr": {}, "mt": {}, "e2e": {}}
        self.asr_out: dict[str, dict[tuple[str, str], dict]] = {}
        self.items: list[dict] = []
        if a.resume and self.rpath.exists():
            self.results = json.loads(self.rpath.read_text("utf-8"))
            env = self.results.get("env", {})
            if env.get("n") not in (None, a.n) or env.get("seed") not in (None, SEED):
                sys.exit(f"--resume 的 n/seed 與既有結果不同（{env.get('n')}/{env.get('seed')}）")
            if self.spath.exists():
                for line in self.spath.read_text("utf-8").splitlines():
                    r = json.loads(line)
                    if r["stage"] == "asr":
                        self.asr_out.setdefault(r["system"], {})[(r["dir"], r["id"])] = r
        else:
            self.spath.write_text("", "utf-8")

    def save(self) -> None:
        tmp = self.rpath.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.results, ensure_ascii=False, indent=1), "utf-8")
        tmp.replace(self.rpath)

    def add_samples(self, recs: list[dict]) -> None:
        with open(self.spath, "a", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def done(self, section: str, key: str) -> bool:
        return self.results[section].get(key, {}).get("status") == "done"

    # ---- 環境 ----
    def record_env(self) -> None:
        from importlib import metadata

        def ver(p):
            try:
                return metadata.version(p)
            except Exception:
                return None

        gpu = None
        try:
            gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                 capture_output=True, text=True, timeout=20).stdout.strip() or None
        except Exception:
            pass
        try:
            import ctranslate2
            self.cuda = ctranslate2.get_cuda_device_count() > 0 and not self.a.cpu_only
        except Exception:
            self.cuda = False
        commit = None
        try:
            commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True,
                                    text=True).stdout.strip() or None
        except Exception:
            pass
        ollama_v = None
        if shutil.which("ollama"):
            ollama_v = ollama_cli("--version").stdout.strip()
        self.results["env"] = {
            "gpu": gpu, "cuda_available_ct2": self.cuda, "python": sys.version.split()[0],
            "commit": commit, "n": self.a.n, "seed": SEED, "speed_note": SPEED_NOTE,
            "packages": {p: ver(p) for p in ("faster-whisper", "ctranslate2", "openvino-genai", "sacrebleu", "jiwer",
                                             "unbabel-comet", "opencc-python-reimplemented", "huggingface_hub",
                                             "torch")},
            "ollama": ollama_v, "tiers": self.a.tiers, "llms": self.a.llms, "stages": sorted(self.stages),
            "comet": COMET_MODEL if self.use_comet else None,
            "deviations": ["OpenVINO 等級在 Colab 無 Intel GPU，改用 device=CPU", "FLEURS 為整句錄音（約 5-15 秒），"
                           "比實際 pipeline 的 6-8 秒切段長", "辨識語言用 auto，zh 句帶 ZH_PROMPT、en 句不帶（模擬 partial 已判對語言）"],
        }
        self.save()

    # ---- A 辨識 ----
    def asr_tier(self, tier: str) -> None:
        from livesub import models
        from livesub.core import textproc
        from livesub.core.asr import ZH_PROMPT, build_asr
        from livesub.profiles import get

        if self.done("asr", tier):
            log(f"[asr] {tier} 已完成，略過")
            return
        p = get(tier)
        if p.asr_backend == "openvino":
            device, note = "CPU", "Colab 無 Intel GPU，OpenVINO 改用 CPU（原定 " + p.asr_device + "）"
        elif p.asr_device == "cuda":
            device, note = "cuda", None
            if not self.cuda:
                self.results["asr"][tier] = {"status": "skipped", "reason": "沒有 CUDA"}
                self.save()
                log(f"[asr] {tier} 略過：沒有 CUDA")
                return
        else:
            device, note = "cpu", None
        log(f"[asr] {tier}：{p.asr_model} on {device}")
        eng = None
        try:
            models.download(p.asr_model, progress=log)
            eng = build_asr(dataclasses.replace(p, asr_device=device, cpu_threads=2))
            eng.transcribe(load_wav(self.items[0]["wav"]["en"]))  # 暖機
            recs, errors = [], 0
            for lang in ("zh", "en"):
                for it in self.items:
                    audio = load_wav(it["wav"][lang])
                    try:
                        r = eng.transcribe(audio, language=None, prompt=ZH_PROMPT if lang == "zh" else None,
                                           final=True)
                    except Exception as e:
                        errors += 1
                        log(f"  辨識失敗 {lang}/{it['id']}：{e}")
                        recs.append({"stage": "asr", "system": tier, "dir": lang, "id": it["id"], "src": "",
                                     "ref": it["raw"][lang], "hyp": "", "raw": "", "lang_det": None, "lang_pp": None,
                                     "sec": None, "score": 1.0, "error": str(e)})
                        continue
                    low_conf = ((r.no_speech_prob is not None and r.no_speech_prob > 0.5)
                                or (r.avg_logprob is not None and r.avg_logprob < -0.8))
                    text = textproc.clean(r.text, confident=not low_conf, taiwan_phrases=True)
                    lang_pp = textproc.detect_lang(text, r.language) if text else (r.language or "zh")
                    err = asr_error(lang, it["raw"][lang], text)
                    recs.append({"stage": "asr", "system": tier, "dir": lang, "id": it["id"], "src": "",
                                 "ref": it["raw"][lang], "hyp": text, "raw": r.text, "lang_det": r.language,
                                 "lang_pp": lang_pp, "sec": round(r.seconds, 3), "score": err})
            m = {"status": "done", "model": p.asr_model, "backend": p.asr_backend, "device": device,
                 "compute_type": p.asr_compute_type or None, "beam": p.beam_final, "deviation": note,
                 "errors": errors, "speed_note": SPEED_NOTE}
            for lang, key in (("zh", "cer"), ("en", "wer")):
                rs = [r for r in recs if r["dir"] == lang]
                m[lang] = {key: round(asr_corpus(lang, [r["ref"] for r in rs], [r["hyp"] for r in rs]), 4),
                           "n": len(rs), "median_sec": med([r["sec"] for r in rs if r["sec"] is not None]),
                           "lang_error_det": round(sum(r["lang_det"] != lang for r in rs) / len(rs), 4),
                           "lang_error_pp": round(sum(r["lang_pp"] != lang for r in rs) / len(rs), 4)}
            self.add_samples(recs)
            self.asr_out[tier] = {(r["dir"], r["id"]): r for r in recs}
            self.results["asr"][tier] = m
        except Exception as e:
            log(f"[asr] {tier} 失敗：{type(e).__name__}: {e}")
            self.results["asr"][tier] = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
        finally:
            del eng
            free_memory()
            self.save()

    # ---- B/C 共用 ----
    def translate_all(self, tr, pairs: list[tuple[str, str, str, str]]):
        """pairs: (text, src, tgt, id)；回傳 (hyps, secs, errors)。空字串不呼叫翻譯器。"""
        hyps, secs, errors = [], [], 0
        for text, src, tgt, _ in pairs:
            if not text.strip():
                hyps.append("")
                continue
            t = time.perf_counter()
            try:
                hyps.append(tr.translate(text, src, tgt, None))
                secs.append(time.perf_counter() - t)
            except Exception as e:
                errors += 1
                hyps.append("")
                if errors <= 3:
                    log(f"  翻譯失敗 {tr.name} {src}->{tgt}：{type(e).__name__}: {e}")
        return hyps, secs, errors

    def mt_refs(self, d: str) -> tuple[list[str], list[str]]:
        """d = zh-en / en-zh；回傳 (原文, 參考)。"""
        if d == "zh-en":
            return [it["zh_trad"] for it in self.items], [it["raw"]["en"] for it in self.items]
        return [it["raw"]["en"] for it in self.items], [it["zh_trad"] for it in self.items]

    def mt_system(self, name: str, tr) -> None:
        m = {"status": "done", "speed_note": SPEED_NOTE}
        recs, secs_all, errs = [], [], 0
        outs = []
        for d in ("zh-en", "en-zh"):
            src, tgt = d.split("-")
            srcs, refs = self.mt_refs(d)
            outs.append((d, tgt, srcs, refs, *self.translate_all(tr, [(s, src, tgt, it["id"]) for s, it in zip(srcs, self.items)])))
        if self.unload:
            self.unload()
        for d, tgt, srcs, refs, hyps, secs, errors in outs:
            res, per = score_mt(srcs, hyps, refs, tgt, self.use_comet, self.cuda)
            res["median_sec"] = med(secs)
            res["errors"] = errors
            m[d] = res
            secs_all += secs
            errs += errors
            for it, s, h, r, p in zip(self.items, srcs, hyps, refs, per):
                recs.append({"stage": "mt", "system": name, "dir": d, "id": it["id"], "src": s, "ref": r, "hyp": h,
                             "score": p["chrf"], **({"comet": p["comet"]} if "comet" in p else {})})
        m["median_sec"] = med(secs_all)
        self.add_samples(recs)
        self.results["mt"][name] = m

    def mt_stage(self) -> None:
        from livesub import models
        from livesub.core.translate import CT2Translator

        if not self.done("mt", "quickmt"):
            log("[mt] quickmt")
            tr = None
            try:
                for k in ("mt-zh-en", "mt-en-zh"):
                    models.download(k, progress=log)
                tr = self.quickmt()
                self.mt_system("quickmt", tr)
            except Exception as e:
                log(f"[mt] quickmt 失敗：{type(e).__name__}: {e}")
                self.results["mt"]["quickmt"] = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
            finally:
                del tr
                free_memory()
                self.save()
        self.llm_loop("mt", self.mt_system)
        release_comet()

    def quickmt(self):
        from livesub import models
        from livesub.core.translate import CT2Translator

        dev, ct = ("cuda", "float16") if self.cuda else ("cpu", "int8")
        return CT2Translator(models.resolve("mt-zh-en"), models.resolve("mt-en-zh"), dev, ct, threads=2)

    def llm_loop(self, section: str, fn) -> None:
        """對每個 LLM 依序：建 translator → fn(name, tr) → 釋放。fn 的 name 為 ollama:<model>。"""
        if not self.a.llms:
            return
        pending = [m for m in self.a.llms if not self.done(section, f"ollama:{m}")]
        if not pending:
            return
        why = ensure_ollama()
        for model in pending:
            key = f"ollama:{model}"
            if why:
                self.results[section][key] = {"status": "skipped", "reason": why}
                self.save()
                continue
            log(f"[{section}] {key}")
            release_comet()
            tr, reason = build_ollama(model)
            if tr is None:
                log(f"  略過 {model}：{reason}")
                self.results[section][key] = {"status": "skipped", "reason": reason}
                self.save()
                continue
            self.unload = lambda m=model: stop_ollama(m)
            try:
                fn(key, tr)
            except Exception as e:
                log(f"  {key} 失敗：{type(e).__name__}: {e}")
                self.results[section][key] = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
            finally:
                self.unload = None
                del tr
                stop_ollama(model)
                free_memory()
                self.save()

    # ---- C 端到端 ----
    def e2e_system(self, key: str, tr, tier: str) -> None:
        asr = self.asr_out[tier]
        m = {"status": "done", "asr_tier": tier, "translator": tr.name, "speed_note": SPEED_NOTE}
        recs, secs_all, outs = [], [], []
        for d in ("zh-en", "en-zh"):
            lang = d.split("-")[0]
            _, refs = self.mt_refs(d)
            true_src, _ = self.mt_refs(d)
            pairs, used = [], []
            for it in self.items:
                a = asr.get((lang, it["id"]), {})
                text = a.get("hyp", "")
                sl = a.get("lang_pp") or lang
                pairs.append((text, sl, "en" if sl == "zh" else "zh", it["id"]))
            outs.append((d, refs, true_src, pairs, *self.translate_all(tr, pairs)))
        if self.unload:
            self.unload()
        for d, refs, true_src, pairs, hyps, secs, errors in outs:
            res, per = score_mt(true_src, hyps, refs, d.split("-")[1], self.use_comet, self.cuda)
            res["median_sec"] = med(secs)
            res["errors"] = errors
            m[d] = res
            secs_all += secs
            for it, pr, h, r, ts, p in zip(self.items, pairs, hyps, refs, true_src, per):
                recs.append({"stage": "e2e", "system": key, "dir": d, "id": it["id"], "src": pr[0], "true_src": ts,
                             "ref": r, "hyp": h, "score": p["chrf"], **({"comet": p["comet"]} if "comet" in p else {})})
        m["median_sec"] = med(secs_all)
        self.add_samples(recs)
        self.results["e2e"][key] = m

    def ensure_asr(self, tier: str) -> bool:
        if tier not in self.asr_out and not self.done("asr", tier):
            self.asr_tier(tier)
        return tier in self.asr_out

    def e2e_stage(self) -> None:
        from livesub import models

        todo = []
        for tier in self.a.tiers:
            key = f"{tier}+quickmt"
            if self.done("e2e", key):
                continue
            if not self.ensure_asr(tier):
                self.results["e2e"][key] = {"status": "skipped", "reason": "沒有辨識輸出（asr 略過或失敗）"}
                self.save()
                continue
            todo.append(tier)
        if todo:
            for k in ("mt-zh-en", "mt-en-zh"):
                models.download(k, progress=log)
            tr = None
            try:
                tr = self.quickmt()
                for tier in todo:
                    key = f"{tier}+quickmt"
                    log(f"[e2e] {key}")
                    try:
                        self.e2e_system(key, tr, tier)
                    except Exception as e:
                        log(f"  {key} 失敗：{type(e).__name__}: {e}")
                        self.results["e2e"][key] = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
                    self.save()
            finally:
                del tr
                free_memory()
        self.best_combo()
        release_comet()

    def best_combo(self) -> None:
        cands = {k: v for k, v in self.results["mt"].items()
                 if k.startswith("ollama:") and v.get("status") == "done"
                 and v["zh-en"].get("comet") is not None and v["en-zh"].get("comet") is not None}
        if not cands or "nvidia-high" not in self.a.tiers:
            return
        best = max(cands, key=lambda k: cands[k]["zh-en"]["comet"] + cands[k]["en-zh"]["comet"])
        key = f"nvidia-high+{best}"
        if self.done("e2e", key) or not self.ensure_asr("nvidia-high"):
            return
        model = best.split(":", 1)[1]
        log(f"[e2e] 最佳組合 {key}")
        why = ensure_ollama()
        if why:
            self.results["e2e"][key] = {"status": "skipped", "reason": why}
            self.save()
            return
        release_comet()
        tr, reason = build_ollama(model)
        if tr is None:
            self.results["e2e"][key] = {"status": "skipped", "reason": reason}
            self.save()
            return
        self.unload = lambda: stop_ollama(model)
        try:
            self.e2e_system(key, tr, "nvidia-high")
        except Exception as e:
            self.results["e2e"][key] = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
        finally:
            self.unload = None
            del tr
            stop_ollama(model)
            free_memory()
            self.save()

    # ---- 執行 ----
    def run(self) -> None:
        cache = Path(self.a.cache).expanduser()
        self.record_env()
        self.items = load_dataset(self.a.n, cache / "fleurs-audio")
        if not self.items:
            sys.exit("沒有可用的資料")
        if "asr" in self.stages:
            for t in self.a.tiers:
                self.asr_tier(t)
        if "mt" in self.stages:
            self.mt_stage()
        if "e2e" in self.stages:
            self.e2e_stage()
        self.save()
        text = make_summary(self.results, self.spath)
        (self.out / "summary.md").write_text(text, "utf-8")
        log("\n" + text)
        log(f"BENCH_DONE {self.out}")


# ---------------------------------------------------------------- 摘要 ----

def _f(x, pct=False, nd=2):
    if x is None:
        return "-"
    return f"{x * 100:.1f}%" if pct else f"{x:.{nd}f}"


def _examples(recs: list[dict], higher_is_worse: bool, fields: list[tuple[str, str]], k: int = 5) -> list[str]:
    """從最差 20% 內等距挑 k 句。"""
    recs = [r for r in recs if r.get("score") is not None]
    if not recs:
        return []
    recs.sort(key=lambda r: r["score"], reverse=higher_is_worse)
    top = recs[:max(k, len(recs) // 5)]
    idx = sorted({round(i * (len(top) - 1) / max(k - 1, 1)) for i in range(k)}) if len(top) > k else range(len(top))
    out = []
    for i in idx:
        r = top[i]
        out.append(f"- id {r['id']}（{r['dir']}，score={r['score']:.3f}）")
        for label, key in fields:
            out.append(f"  - {label}：{r.get(key, '')}")
    return out


def make_summary(results: dict, spath: Path) -> str:
    samples = [json.loads(l) for l in spath.read_text("utf-8").splitlines() if l.strip()]
    env = results.get("env", {})
    L = ["# live-subtitle 準確度測試", "",
         f"- GPU：{env.get('gpu')}；commit：{env.get('commit')}；每語言 n={env.get('n')}；seed={env.get('seed')}",
         f"- 速度欄位為{SPEED_NOTE}；OpenVINO 等級在 Colab 以 CPU 執行（非 Intel GPU）。", ""]

    def by(stage, system):
        return [r for r in samples if r["stage"] == stage and r["system"] == system]

    # A
    L += ["## A. 辨識（final 辨識＋textproc.clean）", "",
          "| 等級 | 模型 | 裝置 | zh CER | en WER | zh 中位秒 | en 中位秒 | 語言判錯 zh/en（pipeline 判斷） | 備註 |",
          "|---|---|---|---|---|---|---|---|---|"]
    ok = {k: v for k, v in results["asr"].items() if v.get("status") == "done"}
    for k, v in results["asr"].items():
        if v.get("status") != "done":
            L.append(f"| {k} | - | - | - | - | - | - | - | {v.get('status')}：{v.get('reason', '')} |")
            continue
        L.append(f"| {k} | {v['model']} | {v['device']}/{v['compute_type'] or '-'} | {_f(v['zh']['cer'], True)} | "
                 f"{_f(v['en']['wer'], True)} | {_f(v['zh']['median_sec'])} | {_f(v['en']['median_sec'])} | "
                 f"{_f(v['zh']['lang_error_pp'], True)} / {_f(v['en']['lang_error_pp'], True)} | {v['deviation'] or ''} |")
    if ok:
        worst = max(ok, key=lambda k: ok[k]["zh"]["cer"] + ok[k]["en"]["wer"])
        L += ["", f"### A 錯例（最弱等級 {worst}，最差 20% 內等距 5 句）", ""]
        L += _examples(by("asr", worst), True, [("參考", "ref"), ("辨識", "hyp"), ("原始輸出", "raw")])

    # B / C
    def table(title, section, stage, note):
        rows = results[section]
        L.extend(["", f"## {title}", "", note, "",
                  "| 系統 | zh→en BLEU | chrF | COMET | en→zh BLEU | chrF | COMET | 中位秒 | 備註 |",
                  "|---|---|---|---|---|---|---|---|---|"])
        good = {}
        for k, v in rows.items():
            if v.get("status") != "done":
                L.append(f"| {k} | - | - | - | - | - | - | - | {v.get('status')}：{v.get('reason', '')} |")
                continue
            good[k] = v
            a, b = v["zh-en"], v["en-zh"]
            L.append(f"| {k} | {_f(a['bleu'], nd=1)} | {_f(a['chrf'], nd=1)} | {_f(a['comet'], nd=3)} | "
                     f"{_f(b['bleu'], nd=1)} | {_f(b['chrf'], nd=1)} | {_f(b['comet'], nd=3)} | "
                     f"{_f(v['median_sec'])} | |")
        if good:
            worst = min(good, key=lambda k: good[k]["zh-en"]["chrf"] + good[k]["en-zh"]["chrf"])
            L.extend(["", f"### {title[0]} 錯例（最弱系統 {worst}，chrF 最差 20% 內等距 5 句）", ""])
            fields = [("原文", "src"), ("參考", "ref"), ("譯文", "hyp")]
            if stage == "e2e":
                fields = [("真實原文", "true_src"), ("辨識文字", "src"), ("參考", "ref"), ("譯文", "hyp")]
            L.extend(_examples(by(stage, worst), False, fields))

    table("B. 純文字翻譯（輸入為正確原文）", "mt", "mt", "zh→en 原文為 zh 轉台灣正體；en→zh 參考為 zh 轉台灣正體。")
    table("C. 端到端（辨識輸出 → 翻譯）", "e2e", "e2e", "翻譯方向依 pipeline 的語言判斷；參考同 B；COMET 的 src 用真實原文。"
          "最後一列（若有）為 B 中 COMET 最高的 LLM 搭配 nvidia-high 辨識。")
    return "\n".join(L) + "\n"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="live-subtitle Colab 準確度測試")
    ap.add_argument("--n", type=int, default=250, help="每語言抽樣句數")
    ap.add_argument("--stages", default="asr,mt,e2e")
    ap.add_argument("--tiers", default="all", help="逗號分隔；all＝全部 7 級")
    ap.add_argument("--llms", default=DEFAULT_LLMS, help="逗號分隔；空字串＝不測 LLM")
    ap.add_argument("--out", default="bench-out")
    ap.add_argument("--resume", action="store_true", help="跳過 results.json 中已完成的項目")
    ap.add_argument("--smoke", action="store_true", help="極小規模自測：n=3、cpu-low＋quickmt、不跑 LLM 與 COMET")
    ap.add_argument("--no-comet", action="store_true")
    ap.add_argument("--cpu-only", action="store_true", help="不用 CUDA（nvidia 等級會略過）")
    ap.add_argument("--cache", default="~/.cache/livesub-bench", help="FLEURS 音檔與 livesub 模型的快取位置")
    a = ap.parse_args(argv)
    if a.smoke:
        a.n, a.tiers, a.llms, a.no_comet, a.cpu_only = 3, "cpu-low", "", True, True
    a.stages = [s for s in a.stages.split(",") if s]
    bad = set(a.stages) - {"asr", "mt", "e2e"}
    if bad:
        ap.error(f"未知的 stage：{bad}")
    os.environ.setdefault("LIVESUB_HOME", str(Path(a.cache).expanduser() / "livesub-home"))
    from livesub.profiles import PROFILES
    a.tiers = list(PROFILES) if a.tiers == "all" else [t for t in a.tiers.split(",") if t]
    unknown = set(a.tiers) - set(PROFILES)
    if unknown:
        ap.error(f"未知的等級：{unknown}")
    a.llms = [m.strip() for m in a.llms.split(",") if m.strip()]
    return a


def main(argv=None) -> None:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    Bench(parse_args(argv)).run()


if __name__ == "__main__":
    main()
