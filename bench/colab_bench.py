#!/usr/bin/env python
"""live-subtitle 準確度測試（Colab GPU 用）。資料：FLEURS test（CC-BY-4.0）的 zh/en 對齊句子。

六段：asr（各等級辨識 CER/WER）、asr2（第二輪候選辨識模型）、punct（Breeze 輸出補標點）、
mt（純文字翻譯 BLEU/chrF/COMET）、e2e（辨識輸出再翻譯）、
longseg（句子接成約 60 秒串流，經 VAD＋Segmenter 切段後辨識＋翻譯，量文件層級錯誤率與每段延遲）。
只使用 livesub.models.REGISTRY／BENCH_CANDIDATES 與 Ollama 允許清單內的模型，外加評分用的 Unbabel/wmt22-comet-da。
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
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
from decimal import Decimal
from pathlib import Path

import numpy as np

FLEURS_REPO = "google/fleurs"
FLEURS_LANG = {"zh": "cmn_hans_cn", "en": "en_us"}
DEFAULT_LLMS = "gemma3:4b,gemma3:12b,translategemma:4b,gemma4:e2b,gemma4:e4b,llama3.1:8b"
DEFAULT_ASR2 = "cohere-transcribe,voxtral-realtime,nemotron-asr-stream"
PUNCT_LLM = "gemma3:1b"
ASR_P90_LIMIT = 1.2
MT_P90_LIMIT = 0.5
VOXTRAL_MIN_GIB = 15.5
COMET_MODEL = "Unbabel/wmt22-comet-da"
OLLAMA_URL = "http://127.0.0.1:11434"
SEED = 1234
SPEED_NOTE = "Colab 硬體，速度僅供參考"
WARMUP_TEXT = {"zh": "你好，今天天氣很好。", "en": "Hello, the weather is nice today."}


def log(*a):
    print(*a, flush=True)


# ---------------------------------------------------------------- 純函式（可單元測試） ----

_ZH_DIGIT = {"零": 0, "〇": 0, "一": 1, "二": 2, "兩": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7,
             "八": 8, "九": 9}
_ZH_UNIT = {"十": 10, "百": 100, "千": 1000}
_ZH_BIG = {"萬": 10 ** 4, "万": 10 ** 4, "億": 10 ** 8, "亿": 10 ** 8}
_ZH_CN = "".join([*_ZH_DIGIT, *_ZH_UNIT, *_ZH_BIG])
_ZH_DIGS = "".join(_ZH_DIGIT)
_ZH_EXPR_PAT = rf"(?:\d+(?:\.\d+)?|[{_ZH_CN}])+(?:[點点](?:[{_ZH_DIGS}]+|\d+))?"
_ZH_EXPR = re.compile(_ZH_EXPR_PAT)
_ZH_PERCENT = re.compile(f"百分之({_ZH_EXPR_PAT})")
_ZH_TOKEN = re.compile(r"\d+(?:\.\d+)?|.")


def _fmt_dec(d: Decimal) -> str:
    return "0" if d == 0 else format(d.normalize(), "f")


def _zh_head_value(head: str) -> Decimal | None:
    """整數部分（可含阿拉伯數字，如 3萬5千、2.5億）；無法解析回傳 None。"""
    toks = _ZH_TOKEN.findall(head)
    if not toks:
        return None
    if len(toks) > 1 and all(t in _ZH_DIGIT for t in toks):  # 二零二四：逐位
        return Decimal("".join(str(_ZH_DIGIT[t]) for t in toks))
    total = section = Decimal(0)
    cur: Decimal | None = None
    zero = False
    for i, t in enumerate(toks):
        if t in ("零", "〇"):
            zero = True
        elif t in _ZH_DIGIT or t[0].isdigit():
            if cur is not None:
                return None
            cur = Decimal(_ZH_DIGIT[t]) if t in _ZH_DIGIT else Decimal(t)
            if i == len(toks) - 1 and i > 0 and not zero and toks[i - 1] in "百千萬万億亿" and t in _ZH_DIGIT:
                u = _ZH_UNIT.get(toks[i - 1]) or _ZH_BIG[toks[i - 1]]
                section += cur * u / 10  # 一千二、三萬五
                cur = None
        elif t in _ZH_UNIT:
            section += (1 if cur is None else cur) * _ZH_UNIT[t]
            cur = None
        elif t in _ZH_BIG:
            base = section + (cur or 0)
            total += (base or 1) * _ZH_BIG[t]
            section, cur = Decimal(0), None
        else:
            return None
    return total + section + (cur or 0)


def _zh_expr_value(text: str) -> str:
    """一段「阿拉伯數字／中文數字／單位」混合的數字寫法 → 阿拉伯數字字串；純阿拉伯或無法解析就原樣。"""
    if not any(c in _ZH_CN or c in "點点" for c in text):
        return text
    head, frac = re.split(r"[點点]", text, maxsplit=1) if re.search("[點点]", text) else (text, "")
    v = _zh_head_value(head) if head else Decimal(0)
    if v is None or (frac and not all(c in _ZH_DIGIT or c.isdigit() for c in frac)):
        return text
    out = _fmt_dec(v)
    if frac:
        out += "." + "".join(str(_ZH_DIGIT[c]) if c in _ZH_DIGIT else c for c in frac)
    return out


def zh_numnorm(s: str) -> str:
    """中文數字寫法轉阿拉伯數字（二十三→23、3萬5千→35000、2.5億→250000000、三點五→3.5、百分之十→10%）。
    小數點與百分號保留；無法解析的保持原文。"""
    s = _ZH_PERCENT.sub(lambda m: _zh_expr_value(m.group(1)) + "%", s)
    return _ZH_EXPR.sub(lambda m: _zh_expr_value(m.group(0)), s)


_EN_UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen".split())}
_EN_TENS = {w: 20 + 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split())}
_EN_SCALES = {"thousand": 10 ** 3, "million": 10 ** 6, "billion": 10 ** 9, "trillion": 10 ** 12}
_EN_DIGITS = {w: i for w, i in _EN_UNITS.items() if i < 10}
_EN_NUMWORDS = {*_EN_UNITS, *_EN_TENS, *_EN_SCALES, "hundred"}
_EN_DIGIT_SCALE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(thousand|million|billion|trillion)\b", re.I)
_EN_A_SCALE = re.compile(r"\ba\s+(?=(?:hundred|thousand|million|billion|trillion)\b)", re.I)


def _en_value(words: list[str]) -> list[int]:
    """一串數字詞切成數字（twenty twenty four→[20, 24]；one hundred and five→[105]）。"""
    nums, cur, total, last = [], 0, 0, None

    def flush():
        nonlocal cur, total, last
        nums.append(total + cur)
        cur = total = 0
        last = None

    for w in words:
        if w == "and":
            continue
        kind = ("unit" if w in _EN_UNITS and _EN_UNITS[w] < 10 else "teen" if w in _EN_UNITS
                else "tens" if w in _EN_TENS else "hundred" if w == "hundred" else "scale")
        if last is not None and ((kind in ("unit", "teen") and last in ("unit", "teen", "tens-unit"))
                                 or (kind in ("tens", "teen") and last in ("tens", "tens-unit", "unit", "teen"))):
            if not (kind == "unit" and last == "tens"):
                flush()
        if kind in ("unit", "teen"):
            cur += _EN_UNITS[w]
            last = "tens-unit" if kind == "unit" and last == "tens" else kind
        elif kind == "tens":
            cur += _EN_TENS[w]
            last = "tens"
        elif kind == "hundred":
            cur = (cur or 1) * 100
            last = "hundred"
        else:
            total += (cur or 1) * _EN_SCALES[w]
            cur = 0
            last = "scale"
    flush()
    return nums


def en_numnorm(text: str) -> str:
    """英文數字詞轉數字（twenty three→23、a hundred and twenty→120、5 million→5000000、1.5 billion→1500000000、
    three point five→3.5、50 percent→50%）。無法解析的保持原文。"""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    text = _EN_DIGIT_SCALE.sub(lambda m: _fmt_dec(Decimal(m.group(1)) * _EN_SCALES[m.group(2).lower()]), text)
    text = _EN_A_SCALE.sub("one ", text)
    ws = [(m.group(0).lower(), m.start(), m.end()) for m in re.finditer(r"[A-Za-z]+", text)]
    out, pos, i = [], 0, 0

    def joined(a: int, b: int) -> bool:
        return bool(re.fullmatch(r"[\s\-]+", text[ws[a][2]:ws[b][1]]))

    while i < len(ws):
        if ws[i][0] not in _EN_NUMWORDS:
            i += 1
            continue
        j = i
        while j + 1 < len(ws) and joined(j, j + 1):
            nxt = ws[j + 1][0]
            if nxt in _EN_NUMWORDS:
                j += 1
            elif nxt == "and" and j + 2 < len(ws) and ws[j][0] in ("hundred", "thousand", "million", "billion") \
                    and ws[j + 2][0] in _EN_NUMWORDS and joined(j + 1, j + 2):
                j += 2
            else:
                break
        nums = _en_value([w for w, _, _ in ws[i:j + 1]])
        s = "".join(map(str, nums)) if len(nums) > 1 and all(10 <= n < 100 or n == 0 for n in nums) \
            else " ".join(map(str, nums))
        end = ws[j][2]
        k = j
        if k + 2 < len(ws) and ws[k + 1][0] == "point" and joined(k, k + 1) \
                and ws[k + 2][0] in _EN_DIGITS and joined(k + 1, k + 2):
            digits, k = "", k + 2
            while k < len(ws) and ws[k][0] in _EN_DIGITS and (k == j + 2 or joined(k - 1, k)):
                digits += str(_EN_DIGITS[ws[k][0]])
                end = ws[k][2]
                k += 1
            s += "." + digits
        out.append(text[pos:ws[i][1]])
        out.append(s)
        pos = end
        i = k if k > j else j + 1
    out.append(text[pos:])
    return re.sub(r"(\d)\s*(?:per\s?cent\b|%)", r"\1%", "".join(out), flags=re.I)


_ZH_PUNCT_MAP = {",": "，", ";": "；", ":": "：", "?": "？", "!": "！", ".": "。", "(": "（", ")": "）"}


def _is_cjk_char(c: str) -> bool:
    return bool(c) and ("一" <= c <= "鿿" or "㐀" <= c <= "䶿")


def to_fullwidth_zh_punct(text: str) -> str:
    """與中文相鄰的半形標點換全形（小數點與英文句內標點不動），並去掉標點旁的空白。"""
    chars = list(text)
    for i, c in enumerate(chars):
        if c not in _ZH_PUNCT_MAP:
            continue
        j = i - 1
        while j >= 0 and chars[j] == " ":
            j -= 1
        k = i + 1
        while k < len(chars) and chars[k] == " ":
            k += 1
        prev, nxt = chars[j] if j >= 0 else "", chars[k] if k < len(chars) else ""
        if (_is_cjk_char(prev) or _is_cjk_char(nxt)) and not (c == "." and nxt.isdigit()):
            chars[i] = _ZH_PUNCT_MAP[c]
    out = "".join(chars)
    return re.sub(r" *([，；：？！。（）]) *", r"\1", out).strip()


def has_punct(s: str) -> bool:
    return any(unicodedata.category(c).startswith("P") for c in s)


def _strip_punct_space(s: str) -> str:
    return "".join(c for c in s if unicodedata.category(c)[0] not in "PZC")


def gemma_punct_result(orig: str, out: str) -> tuple[str, bool]:
    """檢查 LLM 加標點的結果：只准增減標點與空白（比對用 casefold）。回傳 (文字, 是否退回原文)；輸出保留原文大小寫。"""
    out = " ".join(out.strip().split())
    if not out or _strip_punct_space(out).casefold() != _strip_punct_space(orig).casefold():
        return orig, True
    kept = [c for c in orig if unicodedata.category(c)[0] not in "PZC"]
    if sum(unicodedata.category(c)[0] not in "PZC" for c in out) == len(kept):
        it = iter(kept)
        out = "".join(c if unicodedata.category(c)[0] in "PZC" else next(it) for c in out)
    return to_fullwidth_zh_punct(out), False


def madlad_prompt(text: str, tgt: str) -> str:
    return f"<2{tgt}> {text.strip()}"


_TG_NAME = {"zh": ("Chinese", "zh-TW"), "en": ("English", "en")}


def translategemma_prompt(text: str, src: str, tgt: str) -> str:
    """TranslateGemma 模型卡規定的單一 user 訊息；指令與原文之間要空兩行。"""
    (sn, sc), (tn, tc) = _TG_NAME[src], _TG_NAME[tgt]
    return (f"You are a professional {sn} ({sc}) to {tn} ({tc}) translator. Your goal is to accurately convey the "
            f"meaning and nuances of the original {sn} text while adhering to {tn} grammar, vocabulary, and cultural "
            f"sensitivities.\nProduce only the {tn} translation, without any additional explanations or commentary. "
            f"Please translate the following {sn} text into {tn}:\n\n\n{text.strip()}")


def pctl(xs: list[float], q: float = 90) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return round(s[min(len(s) - 1, max(0, int(np.ceil(q / 100 * len(s))) - 1))], 3)


def pack_outputs(out: Path, log_path: Path | None = None) -> tuple[Path, str]:
    """把 out 資料夾（與 log 檔，若存在）打包成 <out>.tar.gz；回傳 (路徑, sha256)。"""
    out = Path(out)
    dest = out.with_name(out.name + ".tar.gz")
    tmp = dest.with_name(dest.name + ".tmp")
    with tarfile.open(tmp, "w:gz") as tf:
        tf.add(out, arcname=out.name)
        if log_path and Path(log_path).is_file():
            tf.add(log_path, arcname=f"{out.name}-log/{Path(log_path).name}")
    tmp.replace(dest)
    h = hashlib.sha256()
    with open(dest, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return dest, h.hexdigest()


# ---- 健康度：錯誤／空輸出／逾時 ----

MIN_OK_RATE = 0.8


def is_timeout(e: BaseException) -> bool:
    import socket
    import urllib.error

    if isinstance(e, (TimeoutError, socket.timeout)):
        return True
    return isinstance(e, urllib.error.URLError) and isinstance(e.reason, (TimeoutError, socket.timeout))


def new_health() -> dict:
    return {"attempts": 0, "ok": 0, "empty": 0, "errors": 0, "timeouts": 0}


def health_of(recs: list[dict]) -> dict:
    """asr／punct 記錄 → 逐語言（dir）的 attempts/ok/empty/errors/timeouts。有 error 欄＝失敗；無 error 但輸出空＝空輸出。"""
    out: dict[str, dict] = {}
    for r in recs:
        h = out.setdefault(r["dir"], new_health())
        h["attempts"] += 1
        if r.get("error") is not None:
            h["errors"] += 1
            h["timeouts"] += bool(r.get("timeout"))
        elif not (r.get("hyp") or "").strip():
            h["empty"] += 1
        else:
            h["ok"] += 1
    return out


def health_verdict(per_dir: dict[str, dict]) -> str | None:
    """任一方向成功率（ok／attempts）< 80% 回傳原因字串，否則 None（None 才可標 done）。"""
    bad = []
    for d, h in per_dir.items():
        if h["attempts"] and h["ok"] / h["attempts"] < MIN_OK_RATE:
            bad.append(f"{d} 成功率 {h['ok']}/{h['attempts']}（錯誤 {h['errors']}、逾時 {h['timeouts']}、空輸出 {h['empty']}）")
    return ("低於 80%：" + "；".join(bad)) if bad else None


def health_cell(h: dict | None) -> str:
    if not h:
        return "-"
    return f"{h['errors']}錯（{h['timeouts']}逾時）/{h['empty']}空/{h['attempts']}"


def apply_health(m: dict, per_dir: dict[str, dict]) -> dict:
    """把 per_dir 寫入 m["health"]；成功率不足就把 m 的 status 改成 error 並寫 reason（resume 會重跑）。"""
    m["health"] = per_dir
    why = health_verdict(per_dir)
    if why:
        m["status"], m["reason"] = "error", why
    return m


def latency_for_failure(e: BaseException, elapsed: float, timeout_s: float | None) -> float:
    """失敗句計入延遲的秒數：逾時用逾時秒數，其餘用實際耗時。"""
    return float(timeout_s) if is_timeout(e) and timeout_s else float(elapsed)


def strip_punct_input(s: str) -> str:
    """送進補標點模型前先去掉既有標點（數字間的小數點／逗號保留）。"""
    out = "".join(c for i, c in enumerate(s) if unicodedata.category(c)[0] != "P"
                  or (c in ".," and 0 < i < len(s) - 1 and s[i - 1].isdigit() and s[i + 1].isdigit()))
    return " ".join(out.split())


def asr_complete(have: set, ids: list[str]) -> bool:
    """該系統的 (語言, ID) 集合是否涵蓋 zh／en 全部抽樣句。"""
    return {(lang, i) for lang in ("zh", "en") for i in ids} <= set(have)


def restat(stats: dict, raw: dict) -> dict:
    """longseg 回傳的延遲百分位是 np.percentile（線性內插）；用本檔 pctl（nearest-rank）依原始值重算。"""
    def dist(xs):
        return {"p50": pctl(xs, 50), "p90": pctl(xs, 90), "max": round(max(xs), 3) if xs else None}

    total = [a + m for a, m in zip(raw["asr_s"], raw["mt_s"])]
    return {**stats, "seg_len_s": dist(raw["durs"]), "asr_s": dist(raw["asr_s"]), "mt_s": dist(raw["mt_s"]),
            "total_s": dist(total), "pctl_method": "nearest-rank（colab_bench.pctl 由原始值重算）"}


def best_combo_skip_reason(results: dict, use_comet: bool, comet_failed: str | None, tiers: list[str]) -> str | None:
    """best_combo 不能執行的原因（None＝可以執行）。缺 COMET 要明說，不可靜默消失。"""
    if "nvidia-high" not in tiers:
        return "--tiers 不含 nvidia-high"
    done = [k for k, v in results["mt"].items() if k.startswith("ollama:") and v.get("status") == "done"]
    if not done:
        return "沒有完成的 LLM 翻譯結果（mt 的 ollama 系統）"
    if not use_comet:
        return "需要 COMET 挑最佳 LLM，但本次使用 --no-comet（請在主環境 --resume 補跑）"
    if comet_failed:
        return f"需要 COMET 挑最佳 LLM，但 COMET 無法使用：{comet_failed}"
    if not any(results["mt"][k]["zh-en"].get("comet") is not None and results["mt"][k]["en-zh"].get("comet") is not None
               for k in done):
        return "LLM 翻譯結果沒有 COMET 分數（評分被延後或失敗，見各系統備註）"
    return None


# ---- Ollama 常駐模型 ----

def parse_ollama_ps(text: str) -> list[str]:
    """`ollama ps` 輸出（首列為表頭 NAME ID SIZE PROCESSOR UNTIL）→ 常駐模型名稱。"""
    lines = [l for l in text.splitlines() if l.strip()]
    return [l.split()[0] for l in lines[1:]] if lines and lines[0].split()[0].upper() == "NAME" else []


def confirm_ollama_idle(ps, stop, sleep=time.sleep, tries: int = 3, wait: float = 5.0) -> tuple[bool, list[str]]:
    """確認 Ollama 沒有常駐模型：仍有就再 stop 一次並等待，最多 tries 輪。回傳 (已清空, 仍常駐的模型)。"""
    left: list[str] = []
    for i in range(tries):
        left = ps()
        if not left:
            return True, []
        for m in left:
            stop(m)
        sleep(wait)
    left = ps()
    return not left, left


# ---- madlad 轉檔 ----

MADLAD_MIN_CT2 = (4, 9, 1)
MADLAD_MIN_RAM_GIB = 14.0
MADLAD_SANITY = [("en", "zh", "Good morning, how are you today?"), ("en", "zh", "The meeting will start at three o'clock."),
                 ("en", "zh", "Please send me the report tomorrow."), ("zh", "en", "今天天氣很好，我們去公園散步。"),
                 ("zh", "en", "請問最近的車站在哪裡？"), ("zh", "en", "這個問題的答案並不簡單。")]


def ct2_version_ok(ver: str | None) -> bool:
    try:
        parts = tuple(int(x) for x in re.findall(r"\d+", ver or "")[:3])
    except ValueError:
        return False
    return len(parts) >= 2 and (parts + (0,) * 3)[:3] >= MADLAD_MIN_CT2


def available_ram_gib() -> float | None:
    try:
        import psutil
        return psutil.virtual_memory().available / 2 ** 30
    except ImportError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2 ** 20
    except OSError:
        pass
    return None


def ct2_version() -> str | None:
    try:
        import ctranslate2
        return ctranslate2.__version__
    except ImportError:
        return None


def check_sanity_output(inp: str, out: str, tgt: str) -> str | None:
    """madlad 轉檔後的 sanity：輸出非空、含目標語言字元、與輸入不同。通過回傳 None。"""
    if not out or not out.strip():
        return "輸出為空"
    if out.strip() == inp.strip():
        return "輸出與輸入相同"
    if tgt == "zh" and not any(_is_cjk_char(c) for c in out):
        return "輸出不含中文字元"
    if tgt == "en" and not re.search(r"[A-Za-z]", out):
        return "輸出不含英文字母"
    return None


def madlad_ct2_dir(cache: Path, revision: str, quant: str) -> Path:
    return Path(cache).expanduser() / "ct2" / f"madlad400-3b-mt@{revision[:12]}-{quant}"


# ---- asr2 ----

HF_IGNORE_FULL = ["consolidated.safetensors", "*.onnx", "*.h5", "*.msgpack", "*.gguf", "original/*",
                  "*.nemo", "*.py", "*.png"]


def hf_download_kwargs(only: tuple[str, ...] | None) -> dict:
    return {"allow_patterns": list(only)} if only else {"ignore_patterns": list(HF_IGNORE_FULL)}


def pick_dtype_name(capability_major: int) -> str:
    """Ampere（compute capability 8.x）以上才用 bf16；T4（7.5）等用 float16。"""
    return "bfloat16" if capability_major >= 8 else "float16"


def as_text(x) -> str:
    """把 decode 的結果收斂成 str（list 取第一個）；其餘型別丟 TypeError。"""
    if isinstance(x, (list, tuple)) and x:
        x = x[0]
    if not isinstance(x, str):
        raise TypeError(f"辨識輸出型別應為 str，實得 {type(x).__name__}")
    return x


def is_access_error(e: BaseException) -> bool:
    """gated 未同意／repo 不存在／HTTP 401、403。以例外型別與 status code 判斷，不比對訊息字串。"""
    try:
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
        if isinstance(e, (GatedRepoError, RepositoryNotFoundError)):
            return True
    except ImportError:
        pass
    code = getattr(getattr(e, "response", None), "status_code", None)
    return code in (401, 403)


def read_samples(path: Path) -> list[dict]:
    """讀 samples.jsonl；壞掉的行（例如寫到一半被中斷的最後一行）略過並警告。"""
    out, bad = [], 0
    for n, line in enumerate(Path(path).read_text("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            bad += 1
            log(f"警告：{Path(path).name} 第 {n} 行無法解析（可能寫到一半被中斷），已略過")
    return out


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


def _drop_punct(s: str, keep_num: bool = False) -> str:
    """去標點與空白；keep_num 時保留數字間的小數點與數字後的百分號（3.5≠35、50%≠50）。"""
    s = unicodedata.normalize("NFKC", s).lower()
    out = []
    for i, c in enumerate(s):
        if keep_num and ((c == "." and 0 < i < len(s) - 1 and s[i - 1].isdigit() and s[i + 1].isdigit())
                         or (c == "%" and i > 0 and s[i - 1].isdigit())):
            out.append(c)
        elif unicodedata.category(c)[0] not in "PSZC" and not c.isspace():
            out.append(c)
    return "".join(out)


def norm_zh_ref(s: str, numnorm: bool = False) -> str:
    from livesub.core import textproc
    t = _t2s(textproc.to_traditional(s, True))
    return _drop_punct(zh_numnorm(t) if numnorm else t, numnorm)


def norm_zh_hyp(s: str, numnorm: bool = False) -> str:
    t = _t2s(s)
    return _drop_punct(zh_numnorm(t) if numnorm else t, numnorm)


def norm_en(s: str, numnorm: bool = False) -> str:
    if numnorm:
        s = en_numnorm(s)
    s = unicodedata.normalize("NFKC", s).lower().replace("-", " ")
    if numnorm:  # 保留數字間的小數點與數字後的百分號
        s = re.sub(r"[^a-z0-9'%. ]+", " ", s)
        s = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", s)
        s = re.sub(r"(?<!\d)%", " ", s)
        return " ".join(s.split())
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", s).split())


def asr_error(lang: str, ref: str, hyp: str, numnorm: bool = False) -> float | None:
    import jiwer
    if lang == "zh":
        r, h = norm_zh_ref(ref, numnorm), norm_zh_hyp(hyp, numnorm)
        fn = jiwer.cer
    else:
        r, h = norm_en(ref, numnorm), norm_en(hyp, numnorm)
        fn = jiwer.wer
    return float(fn(r, h)) if r else None


def asr_corpus(lang: str, refs: list[str], hyps: list[str], numnorm: bool = False) -> float:
    import jiwer
    if lang == "zh":
        pairs = [(norm_zh_ref(r, numnorm), norm_zh_hyp(h, numnorm)) for r, h in zip(refs, hyps)]
        fn = jiwer.cer
    else:
        pairs = [(norm_en(r, numnorm), norm_en(h, numnorm)) for r, h in zip(refs, hyps)]
        fn = jiwer.wer
    pairs = [p for p in pairs if p[0]]
    return float(fn([p[0] for p in pairs], [p[1] for p in pairs]))


_comet = None
_comet_failed: str | None = None
_comet_deferred: str | None = None


def ollama_ps() -> list[str]:
    try:
        p = ollama_cli("ps", timeout=20)
    except Exception:
        return []
    return parse_ollama_ps(p.stdout) if p.returncode == 0 else []


def comet_available(enabled: bool) -> bool:
    """載入 COMET 前先確認 Ollama 沒有常駐模型（記憶體不可同時佔用）；仍有就延後評分並記錄原因。"""
    global _comet, _comet_failed, _comet_deferred
    _comet_deferred = None
    if not enabled or _comet_failed:
        return False
    if _comet is None:
        if shutil.which("ollama") and ollama_up():
            idle, left = confirm_ollama_idle(ollama_ps, stop_ollama, sleep=lambda x: time.sleep(x))
            if not idle:
                _comet_deferred = f"Ollama 仍有常駐模型（{', '.join(left)}），COMET 評分延後（譯文已保留於 samples）"
                log(_comet_deferred)
                return False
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
    nn = zh_numnorm if tgt == "zh" else en_numnorm
    chrf_nn = sacrebleu.corpus_chrf([nn(h) for h in hyps], [[nn(r) for r in refs]]).score
    res = {"bleu": round(bleu, 2), "chrf": round(chrf, 2), "chrf_numnorm": round(chrf_nn, 2), "comet": None,
           "n": len(hyps)}
    if use_comet:
        if not comet_available(True):
            res["comet_note"] = _comet_deferred or f"COMET 無法使用：{_comet_failed}"
        else:
            out = _comet.predict([{"src": s, "mt": h, "ref": r} for s, h, r in zip(srcs, hyps, refs)],
                                 batch_size=32, gpus=1 if gpu else 0, progress_bar=False, num_workers=1)
            res["comet"] = round(float(out.system_score), 4)
            for p, s in zip(per, out.scores):
                p["comet"] = round(float(s), 4)
    return res, per


def med(xs: list[float]) -> float | None:
    return round(statistics.median(xs), 3) if xs else None


def asr_metrics(recs: list[dict]) -> dict:
    """asr 記錄 → 各語言 CER/WER（含數字正規化）、中位與 p90 秒、語言判錯率、有標點句比例。"""
    m, allsecs = {}, []
    for lang, key in (("zh", "cer"), ("en", "wer")):
        rs = [r for r in recs if r["dir"] == lang]
        secs = [r["sec"] for r in rs if r["sec"] is not None]
        allsecs += secs
        dets = [r for r in rs if r["lang_det"] is not None]
        m[lang] = {key: round(asr_corpus(lang, [r["ref"] for r in rs], [r["hyp"] for r in rs]), 4),
                   key + "_numnorm": round(asr_corpus(lang, [r["ref"] for r in rs], [r["hyp"] for r in rs], True), 4),
                   "n": len(rs), "median_sec": med(secs), "p90_sec": pctl(secs),
                   "lang_error_det": round(sum(r["lang_det"] != lang for r in dets) / len(dets), 4) if dets else None,
                   "lang_error_pp": round(sum(r["lang_pp"] != lang for r in rs) / len(rs), 4),
                   "punct_rate": round(sum(has_punct(r["hyp"]) for r in rs if r["hyp"]) / max(1, sum(bool(r["hyp"]) for r in rs)), 4)}
    m["p90_sec"] = pctl(allsecs)
    apply_health(m, {lang: health_of(recs).get(lang, new_health()) for lang in ("zh", "en")})
    return m


def asr_rec(system: str, lang: str, it: dict, hyp: str, raw: str, lang_det, lang_pp, sec, error: str | None = None,
            timeout: bool = False) -> dict:
    rec = {"stage": "asr", "system": system, "dir": lang, "id": it["id"], "src": "", "ref": it["raw"][lang],
           "hyp": hyp, "raw": raw, "lang_det": lang_det, "lang_pp": lang_pp, "sec": sec}
    if error is not None:
        return {**rec, "score": 1.0, "score_numnorm": 1.0, "error": error, "timeout": timeout}
    return {**rec, "score": asr_error(lang, it["raw"][lang], hyp),
            "score_numnorm": asr_error(lang, it["raw"][lang], hyp, True)}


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
    cls = ollama_cls()
    kind = "punct" if model == PUNCT_LLM else "translategemma" if model.startswith("translategemma") else "base"
    try:
        p = ollama_cli("pull", model, timeout=1800)
        if p.returncode != 0:
            return None, f"ollama pull 失敗：{(p.stderr or p.stdout).strip()[-200:]}"
        tr = cls[kind](model, OLLAMA_URL, timeout=60)
    except Exception as e:
        stop_ollama(model)
        return None, f"{type(e).__name__}: {e}"
    t, tr.timeout = tr.timeout, 600
    try:  # 暖機：第一次呼叫要載入權重，給比較長的時限；不計入速度
        tr.punctuate("你好") if kind == "punct" else tr.translate("Hello.", "en", "zh")
    except Exception as e:
        stop_ollama(model)  # 暖機失敗也要卸載，避免殘留佔記憶體
        return None, f"暖機失敗：{type(e).__name__}: {e}"
    finally:
        tr.timeout = t
    return tr, None


def stop_ollama(model: str) -> None:
    try:
        ollama_cli("stop", model, timeout=60)
    except Exception:
        pass


# ---------------------------------------------------------------- 第二輪：引擎 ----

_OLLAMA_CLS: dict = {}


def ollama_cls() -> dict:
    """依賴 livesub 的 Ollama 子類別（延後建立，讓純函式測試不需要 livesub 路徑）。"""
    if not _OLLAMA_CLS:
        from livesub.core.translate import OllamaTranslator, _post_json

        class TranslateGemma(OllamaTranslator):
            def _prompt(self, text, src, tgt, context):
                return [{"role": "user", "content": translategemma_prompt(text, src, tgt)}]

        class OllamaPunct(OllamaTranslator):
            SYSTEM = ("You add punctuation to Chinese speech-recognition text. Insert full-width Chinese punctuation "
                      "(，。？！、：；) only. Do not change, add, delete, reorder or translate any character. "
                      "Output only the punctuated text.")

            def punctuate(self, text: str) -> tuple[str, bool]:
                data = _post_json(self.url + "/api/chat", {
                    "model": self.model, "stream": False, "think": False,
                    "messages": [{"role": "system", "content": self.SYSTEM}, {"role": "user", "content": text}],
                    "options": {"temperature": 0, "num_predict": 512}}, self.timeout)
                return gemma_punct_result(text, data.get("message", {}).get("content", ""))

        _OLLAMA_CLS.update(base=OllamaTranslator, translategemma=TranslateGemma, punct=OllamaPunct)
    return _OLLAMA_CLS


class MadladTranslator:
    """madlad400-3b-mt 的 CT2 版；以 <2en>/<2zh> 前綴指定目標語言，en→zh 轉台灣正體。"""

    name = "madlad400-3b-mt"

    def __init__(self, ct2_dir: Path, spm_path: Path, device: str, compute_type: str):
        import ctranslate2
        import sentencepiece as spm

        self._tr = ctranslate2.Translator(str(ct2_dir), device=device, compute_type=compute_type,
                                          inter_threads=1, intra_threads=2)
        self._sp = spm.SentencePieceProcessor(model_file=str(spm_path))

    def translate(self, text, src, tgt, context=None) -> str:
        from livesub.core import textproc

        toks = [self._sp.id_to_piece(i) for i in self._sp.encode(madlad_prompt(text, tgt))] + ["</s>"]
        res = self._tr.translate_batch([toks], beam_size=2, max_decoding_length=min(512, len(toks) * 3 + 20),
                                       repetition_penalty=1.1)
        out = self._sp.decode_pieces(res[0].hypotheses[0]).strip()
        if tgt == "zh":
            out = textproc.fix_spacing(textproc.to_traditional(out, True))
        return textproc.collapse_repeats(out)

    def close(self) -> None:
        self._tr = self._sp = None


class XlmrPunct:
    """punct-xlmr（1-800-BAD-CODE，ONNX）：自行用 onnxruntime＋sentencepiece 推論，不執行 repo 內任何 .py。
    介面依 punctuators 套件的 ONNX 匯出：input_ids → pre_preds, post_preds, cap_preds, sbd_preds。"""

    def __init__(self, d: Path):
        import onnxruntime as ort
        import sentencepiece as spm
        import yaml

        cfg = yaml.safe_load((d / "config.yaml").read_text("utf-8"))
        self.pre, self.post = cfg.get("pre_labels"), cfg.get("post_labels")
        if not self.pre or not self.post:
            raise ValueError("config.yaml 缺少 pre_labels/post_labels，格式與預期不同")
        self.null, self.acr = cfg.get("null_token", "<NULL>"), cfg.get("acronym_token", "<ACRONYM>")
        self.maxlen = int(cfg.get("max_length", 256))
        self.sp = spm.SentencePieceProcessor(model_file=str(d / "sp.model"))
        prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(str(d / "model.onnx"), providers=prov)
        self.inp = self.sess.get_inputs()[0].name
        self.bos = self.sp.bos_id() if self.sp.bos_id() >= 0 else 0
        self.eos = self.sp.eos_id() if self.sp.eos_id() >= 0 else 2

    def punctuate(self, text: str) -> tuple[str, bool]:
        ids, parts = self.sp.encode(text), []
        step = self.maxlen - 2
        for st in range(0, len(ids), step):
            chunk = ids[st:st + step]
            x = np.array([[self.bos, *chunk, self.eos]], dtype=np.int64)
            res = self.sess.run(None, {self.inp: x})
            pre, post, cap = res[0][0][1:-1], res[1][0][1:-1], res[2][0][1:-1]
            for i, tid in enumerate(chunk):
                piece = self.sp.id_to_piece(tid).replace("\u2581", " ")
                chars = [c.upper() if k < len(cap[i]) and cap[i][k] else c for k, c in enumerate(piece.lstrip())]
                lead = piece[:len(piece) - len(piece.lstrip())]
                pl, po = self.pre[int(pre[i])], self.post[int(post[i])]
                parts.append((pl if pl != self.null else "") + lead + "".join(chars)
                             + (po if po not in (self.null, self.acr) else ""))
        return gemma_punct_result(text, "".join(parts))


def hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok
    try:
        from huggingface_hub import get_token
        return get_token()
    except Exception:
        return None


def hf_snapshot(spec, token: str | None, only: tuple[str, ...] | None = None) -> Path:
    """只下載釘選 revision；回傳本機資料夾並確認必要檔案都在。"""
    from huggingface_hub import snapshot_download

    d = Path(snapshot_download(spec.repo, revision=spec.revision, token=token, **hf_download_kwargs(only)))
    missing = [f for f in spec.files if not (d / f).is_file()]
    if missing:
        raise RuntimeError(f"{spec.repo}@{spec.revision[:8]} 缺少檔案：{', '.join(missing)}")
    return d


def build_asr2_engine(key: str, path: Path):
    """回傳 fn(audio, lang)->text。依各模型卡的官方 transformers 範例；不使用 trust_remote_code。"""
    import torch

    dtype_name = pick_dtype_name(torch.cuda.get_device_capability()[0])
    dtype = getattr(torch, dtype_name)
    if key == "cohere-transcribe":
        from transformers import AutoProcessor, CohereAsrForConditionalGeneration

        proc = AutoProcessor.from_pretrained(path)
        model = CohereAsrForConditionalGeneration.from_pretrained(path, dtype=dtype, device_map="auto")

        def run(audio, lang):
            inp = proc(audio, sampling_rate=16000, return_tensors="pt", language=lang, punctuation=True)
            inp.to(model.device, dtype=model.dtype)
            out = model.generate(**inp, max_new_tokens=256)
            try:
                txt = proc.decode(out, skip_special_tokens=True, audio_chunk_index=inp.get("audio_chunk_index"),
                                  language=lang)
            except TypeError:
                txt = proc.decode(out, skip_special_tokens=True)
            return txt[0] if isinstance(txt, list) else txt
    elif key == "voxtral-realtime":
        from transformers import AutoProcessor, VoxtralRealtimeForConditionalGeneration

        proc = AutoProcessor.from_pretrained(path)
        model = VoxtralRealtimeForConditionalGeneration.from_pretrained(path, dtype=dtype, device_map="auto")

        def run(audio, lang):
            inp = proc(audio, return_tensors="pt")
            inp = inp.to(model.device, dtype=model.dtype)
            return proc.batch_decode(model.generate(**inp), skip_special_tokens=True)[0]
    elif key == "nemotron-asr-stream":
        from transformers import AutoModelForRNNT, AutoProcessor

        proc = AutoProcessor.from_pretrained(path)
        model = AutoModelForRNNT.from_pretrained(path, dtype=dtype, device_map="auto")
        sr = proc.feature_extractor.sampling_rate

        def run(audio, lang):
            inp = proc(audio, sampling_rate=sr, language={"zh": "zh-CN", "en": "en-US"}[lang])
            inp.to(model.device, dtype=model.dtype)
            out = model.generate(**inp, return_dict_in_generate=True)
            return proc.decode(out.sequences[0], skip_special_tokens=True)
    else:
        raise KeyError(key)

    def timed(audio, lang):
        torch.cuda.synchronize()
        t = time.perf_counter()
        txt = as_text(run(audio, lang))
        torch.cuda.synchronize()
        return txt, time.perf_counter() - t

    timed.dtype = dtype_name
    return timed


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
        self.results: dict = {"env": {}, "asr": {}, "punct": {}, "mt": {}, "e2e": {}, "longseg": {}, "convert": {}}
        self.ls_pairs: dict[tuple[str, str], list] = {}
        self.asr_out: dict[str, dict[tuple[str, str], dict]] = {}
        self.items: list[dict] = []
        if a.resume and self.rpath.exists():
            self.results = json.loads(self.rpath.read_text("utf-8"))
            self.results.setdefault("punct", {})
            self.results.setdefault("longseg", {})
            self.results.setdefault("convert", {})
            env = self.results.get("env", {})
            if env.get("n") not in (None, a.n) or env.get("seed") not in (None, SEED):
                sys.exit(f"--resume 的 n/seed 與既有結果不同（{env.get('n')}/{env.get('seed')}）")
            if self.spath.exists():
                raw = self.spath.read_text("utf-8")
                recs = read_samples(self.spath)
                if (raw and not raw.endswith("\n")) or len(recs) != sum(bool(l.strip()) for l in raw.splitlines()):
                    self.rewrite_samples(recs)  # 去掉壞行，避免後續附加接在半行後面
                for r in recs:
                    if r["stage"] in ("asr", "punct"):
                        self.asr_out.setdefault(r["system"], {})[(r["dir"], r["id"])] = r
                    elif r["stage"] == "longseg_pair":
                        pl = self.ls_pairs.setdefault((r["system"], r["dir"]), [])
                        pl.append((r["src"], r["hyp"], r["ref"]))
        else:
            self.spath.write_text("", "utf-8")

    def rewrite_samples(self, recs: list[dict]) -> None:
        tmp = self.spath.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), "utf-8")
        tmp.replace(self.spath)

    def drop_samples(self, stage: str, system: str) -> None:
        """重跑某系統前，移除它舊的樣本，避免 samples.jsonl 重複。"""
        self.asr_out.pop(system, None)
        if self.spath.exists():
            self.rewrite_samples([r for r in read_samples(self.spath)
                                  if not (r["stage"] == stage and r["system"] == system)])

    def save(self) -> None:
        if _comet_failed:
            self.results["env"]["comet_failed"] = _comet_failed
        tmp = self.rpath.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.results, ensure_ascii=False, indent=1), "utf-8")
        tmp.replace(self.rpath)

    def add_samples(self, recs: list[dict]) -> None:
        with open(self.spath, "a", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    def done(self, section: str, key: str) -> bool:
        return self.results[section].get(key, {}).get("status") == "done"

    def out_ok(self, section: str, key: str) -> bool:
        """done 且樣本的 (語言, ID) 集合完整（resume 時防止只剩一部分句子）。"""
        return self.done(section, key) and asr_complete(set(self.asr_out.get(key, {})), [it["id"] for it in self.items])

    def asr_ok(self, key: str) -> bool:
        return self.out_ok("asr", key)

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
                                             "torch", "transformers", "onnxruntime", "sentencepiece",
                                             "mistral-common")},
            "ollama": ollama_v, "tiers": self.a.tiers, "llms": self.a.llms, "stages": sorted(self.stages),
            "longseg_streams": self.a.longseg_streams, "asr2": self.a.asr2, "punct_tier": self.a.punct_tier, "mt_extra": self.a.mt_extra,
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

        if self.asr_ok(tier):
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
                    t0 = time.perf_counter()
                    try:
                        r = eng.transcribe(audio, language=None, prompt=ZH_PROMPT if lang == "zh" else None,
                                           final=True)
                    except Exception as e:
                        errors += 1
                        log(f"  辨識失敗 {lang}/{it['id']}：{e}")
                        recs.append(asr_rec(tier, lang, it, "", "", None, None,
                                            round(latency_for_failure(e, time.perf_counter() - t0, None), 3),
                                            error=str(e), timeout=is_timeout(e)))
                        continue
                    low_conf = ((r.no_speech_prob is not None and r.no_speech_prob > 0.5)
                                or (r.avg_logprob is not None and r.avg_logprob < -0.8))
                    text = textproc.clean(r.text, confident=not low_conf, taiwan_phrases=True)
                    lang_pp = textproc.detect_lang(text, r.language) if text else (r.language or "zh")
                    recs.append(asr_rec(tier, lang, it, text, r.text, r.language, lang_pp, round(r.seconds, 3)))
            m = {"status": "done", "model": p.asr_model, "backend": p.asr_backend, "device": device,
                 "compute_type": p.asr_compute_type or None, "beam": p.beam_final, "deviation": note,
                 "errors": errors, "speed_note": SPEED_NOTE, **asr_metrics(recs)}
            self.drop_samples("asr", tier)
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

    # ---- A2 候選辨識（asr2）----
    def asr2_skip(self, key: str, reason: str) -> None:
        log(f"[asr2] {key} 略過：{reason}")
        self.results["asr"][key] = {"status": "skipped", "reason": reason, "asr2": True}
        self.save()

    def asr2_stage(self) -> None:
        for key in self.a.asr2:
            self.asr2_model(key)

    def asr2_model(self, key: str) -> None:
        from livesub import models
        from livesub.core import textproc

        if self.asr_ok(key):
            log(f"[asr2] {key} 已完成，略過")
            return
        if self.a.smoke:
            return self.asr2_skip(key, "--smoke 不跑 asr2")
        bad = models.check_policy()
        if bad:
            self.results["asr"][key] = {"status": "error", "reason": "模型 registry 不合規：" + "; ".join(bad), "asr2": True}
            return self.save()
        spec = models.BENCH_CANDIDATES[key]
        if not self.cuda:
            return self.asr2_skip(key, "沒有 CUDA")
        token = hf_token()
        if key == "cohere-transcribe" and not token:
            return self.asr2_skip(key, "沒有 HF_TOKEN（gated 模型：需在 HF 同意條款並設定 HF_TOKEN）")
        if key == "voxtral-realtime":
            try:
                import torch
                gib = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
            except Exception as e:
                return self.asr2_skip(key, f"無法讀取 GPU 記憶體：{e}")
            if gib < VOXTRAL_MIN_GIB:
                return self.asr2_skip(key, f"GPU 記憶體 {gib:.1f} GiB < 需求 16 GB（請用 L4 以上）")
        log(f"[asr2] {key}：{spec.repo}@{spec.revision[:8]}")
        fn = None
        try:
            try:
                path = hf_snapshot(spec, token)
            except Exception as e:
                if is_access_error(e):
                    return self.asr2_skip(key, f"無法下載（gated 未同意或 token 無權限）：{type(e).__name__}")
                raise
            try:
                fn = build_asr2_engine(key, path)
            except ImportError as e:
                return self.asr2_skip(key, f"依賴未安裝或版本過舊（見 requirements-asr2.txt）：{e}")
            for lang in ("zh", "en"):  # 暖機：中英各一次，並確認輸出是 str
                as_text(fn(load_wav(self.items[0]["wav"][lang]), lang)[0])
            recs, errors = [], 0
            for lang in ("zh", "en"):
                for it in self.items:
                    audio = load_wav(it["wav"][lang])
                    t0 = time.perf_counter()
                    try:
                        raw, sec = fn(audio, lang)
                    except Exception as e:
                        errors += 1
                        log(f"  辨識失敗 {lang}/{it['id']}：{e}")
                        recs.append(asr_rec(key, lang, it, "", "", None, None,
                                            round(latency_for_failure(e, time.perf_counter() - t0, None), 3),
                                            error=str(e), timeout=is_timeout(e)))
                        continue
                    text = textproc.clean(raw, confident=True, taiwan_phrases=True)
                    recs.append(asr_rec(key, lang, it, text, raw, None, textproc.detect_lang(text, lang) if text else lang,
                                        round(sec, 3)))
            self.results["asr"][key] = {
                "status": "done", "asr2": True, "model": f"{spec.repo}@{spec.revision[:8]}", "backend": "transformers",
                "device": "cuda", "compute_type": getattr(fn, "dtype", "unknown"), "beam": None,
                "deviation": "辨識語言由程式指定（cohere/nemotron）或模型自判（voxtral）；模型自帶標點保留",
                "errors": errors, "speed_note": SPEED_NOTE, **asr_metrics(recs)}
            self.drop_samples("asr", key)
            self.add_samples(recs)
            self.asr_out[key] = {(r["dir"], r["id"]): r for r in recs}
        except Exception as e:
            log(f"[asr2] {key} 失敗：{type(e).__name__}: {e}")
            self.results["asr"][key] = {"status": "error", "reason": f"{type(e).__name__}: {e}", "asr2": True}
        finally:
            del fn
            free_memory()
            self.save()

    # ---- P 標點還原 ----
    def punct_stage(self) -> None:
        from livesub import models

        src = self.a.punct_tier
        methods = [("punct-xlmr", self.make_xlmr), (f"punct-{PUNCT_LLM}", self.make_gemma_punct)]
        for name, make in methods:
            key = f"{src}+{name}"
            if self.out_ok("punct", key):
                log(f"[punct] {key} 已完成，略過")
                continue
            if not self.ensure_asr(src):
                self.results["punct"][key] = {"status": "skipped", "reason": f"{src} 沒有辨識輸出（asr 略過或失敗）"}
                self.save()
                continue
            log(f"[punct] {key}")
            closer = None
            try:
                apply, closer, reason = make(models)
                if apply is None:
                    log(f"  略過：{reason}")
                    self.results["punct"][key] = {"status": "skipped", "reason": reason}
                    continue
                self.run_punct(key, src, apply)
            except Exception as e:
                log(f"  {key} 失敗：{type(e).__name__}: {e}")
                self.results["punct"][key] = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
            finally:
                if closer:
                    closer()
                free_memory()
                self.save()

    def run_punct(self, key: str, src: str, apply) -> None:
        """輸入先去掉既有標點；逐句 try/except（失敗句退回原 hyp 並計 errors）；例外時也寫出已完成的樣本。"""
        base, recs, secs = self.asr_out[src], [], []
        apply("你好")  # 暖機
        fb_n = errors = timeouts = 0
        self.drop_samples("punct", key)
        try:
            for lang in ("zh", "en"):
                for it in self.items:
                    a = base.get((lang, it["id"]))
                    if a is None:
                        continue
                    r = {**a, "stage": "punct", "system": key, "src": a["hyp"]}
                    if lang == "zh" and a["hyp"].strip():
                        inp = strip_punct_input(a["hyp"])
                        r["src"] = inp
                        t = time.perf_counter()
                        try:
                            out, fb = apply(inp)
                        except Exception as e:
                            out, fb = a["hyp"], False
                            r["error"], r["timeout"] = f"{type(e).__name__}: {e}", is_timeout(e)
                            errors += 1
                            timeouts += r["timeout"]
                        r["sec"] = round(time.perf_counter() - t, 3)
                        secs.append(r["sec"])
                        fb_n += fb
                        r["hyp"], r["fallback"] = out, fb
                        r["score"], r["score_numnorm"] = asr_error("zh", it["raw"]["zh"], out),                             asr_error("zh", it["raw"]["zh"], out, True)
                    else:
                        r["sec"] = None
                    recs.append(r)
        except BaseException:
            self.add_samples(recs)
            raise
        zh = [r for r in recs if r["dir"] == "zh"]
        clean = [r for r in zh if r["hyp"] and "sec" in r and r["sec"] is not None
                 and not r.get("fallback") and "error" not in r]
        attempts = len(secs)
        self.results["punct"][key] = apply_health({
            "status": "done", "source": src, "n": attempts, "median_sec": med(secs), "p90_sec": pctl(secs),
            "fallback_to_original": fb_n, "fallback_rate": round(fb_n / attempts, 4) if attempts else None,
            "errors": errors, "timeouts": timeouts, "speed_note": SPEED_NOTE,
            "punct_rate_before": round(sum(has_punct(base[("zh", r["id"])]["hyp"]) for r in clean) / max(1, len(clean)), 4),
            "punct_rate_after": round(sum(has_punct(r["hyp"]) for r in clean) / max(1, len(clean)), 4),
            "punct_rate_n": len(clean),
            "cer": round(asr_corpus("zh", [r["ref"] for r in zh], [r["hyp"] for r in zh]), 4)},
            {"zh": {"attempts": attempts, "ok": attempts - errors, "empty": 0, "errors": errors,
                    "timeouts": timeouts}})
        self.add_samples(recs)
        self.asr_out[key] = {(r["dir"], r["id"]): r for r in recs}

    def make_xlmr(self, models):
        if self.a.smoke:
            return None, None, "--smoke 不下載大型模型"
        try:
            d = hf_snapshot(models.BENCH_CANDIDATES["punct-xlmr"], None,
                            only=models.BENCH_CANDIDATES["punct-xlmr"].files)
            return XlmrPunct(d).punctuate, None, None
        except ImportError as e:
            return None, None, f"依賴未安裝：{e}"
        except ValueError as e:
            return None, None, str(e)

    def make_gemma_punct(self, models):
        if self.a.smoke:
            return None, None, "--smoke 不跑 LLM"
        why = ensure_ollama()
        if why:
            return None, None, why
        release_comet()
        tr, reason = build_ollama(PUNCT_LLM)
        if tr is None:
            return None, None, reason
        return tr.punctuate, lambda: stop_ollama(PUNCT_LLM), None

    # ---- madlad400-3b-mt ----
    def convert_madlad(self, src_dir: Path, quant: str, dest: Path) -> Path:
        tmp = dest.with_name(dest.name + ".partial")
        shutil.rmtree(tmp, ignore_errors=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        # 用目前 Python 環境（asr2 venv）裡的 converter；PATH 上的可能屬於系統 Python，相依版本不同
        exe = Path(sys.executable).with_name("ct2-transformers-converter")
        cmd = [str(exe)] if exe.exists() else [sys.executable, "-m", "ctranslate2.converters.transformers"]
        log(f"轉 CT2（{quant}）：{src_dir.name} → {dest.name}（需數分鐘、約 12 GB 磁碟與 14 GB 以上可用 RAM）")
        subprocess.run([*cmd, "--model", str(src_dir), "--output_dir", str(tmp), "--quantization", quant,
                        "--low_cpu_mem_usage", "--copy_files", "spiece.model"], check=True)
        shutil.rmtree(dest, ignore_errors=True)
        tmp.rename(dest)
        return dest

    def madlad_quant(self) -> tuple[str, str]:
        return ("int8_float16", "cuda") if self.cuda else ("int8", "cpu")

    def madlad_sanity(self, ct2: Path, quant: str, dev: str) -> list[str]:
        """3 句英→中、3 句中→英；回傳不通過的描述（空清單＝通過）。"""
        tr = MadladTranslator(ct2, ct2 / "spiece.model", dev, quant)
        bad = []
        try:
            for src, tgt, text in MADLAD_SANITY:
                out = tr.translate(text, src, tgt)
                why = check_sanity_output(text, out, tgt)
                if why:
                    bad.append(f"{src}->{tgt}「{text}」→「{out}」：{why}")
        finally:
            tr.close()
        return bad

    def madlad_convert_stage(self) -> None:
        """在 asr2 venv 執行：下載釘選 revision → 轉 CT2 → sanity。結果寫入 results["convert"]。"""
        from livesub import models

        name = "madlad400-3b-mt"
        if name not in self.a.mt_extra:
            return
        prev = self.results["convert"].get(name, {})
        if prev.get("status") == "done" and (Path(prev.get("ct2_dir", "")) / "model.bin").is_file():
            log("[madlad-convert] 已完成，略過")
            return
        quant, dev = self.madlad_quant()
        res = {"status": "error", "quantization": quant, "ctranslate2": None}
        self.results["convert"][name] = res
        try:
            if models.check_policy():
                raise RuntimeError("模型 registry 不合規")
            spec = models.BENCH_CANDIDATES[name]
            dest = madlad_ct2_dir(self.a.cache, spec.revision, quant)
            res["ct2_dir"] = str(dest)
            ver = ct2_version()
            res["ctranslate2"] = ver
            if ver is None:
                res.update(status="skipped", reason="未安裝 ctranslate2（請在 asr2 venv 安裝 requirements-bench.txt）")
                return
            if not ct2_version_ok(ver):
                res["reason"] = (f"ctranslate2 {ver} < 4.9.1：舊版轉出的 MADLAD 權重會產生錯誤輸出"
                                 "（見 OpenNMT/CTranslate2 PR #2161），請升級後重跑")
                return
            if not (dest / "model.bin").is_file():
                gib = available_ram_gib()
                res["available_ram_gib"] = None if gib is None else round(gib, 1)
                if gib is None or gib < MADLAD_MIN_RAM_GIB:
                    res.update(status="skipped", reason=(
                        f"可用 RAM {'未知' if gib is None else f'{gib:.1f} GiB'} < {MADLAD_MIN_RAM_GIB:.0f} GiB："
                        "轉檔需高 RAM 執行階段"))
                    return
                try:
                    # tokenizer_config／added_tokens／special_tokens_map 不能省：少了它們 T5Tokenizer 會自加
                    # 100 個 <extra_id_*>，詞表變 256101，ct2 轉檔因與模型 256000 不符而失敗
                    src = hf_snapshot(spec, hf_token(), only=("config.json", "model.safetensors", "spiece.model",
                                                              "tokenizer.json", "tokenizer_config.json",
                                                              "added_tokens.json", "special_tokens_map.json",
                                                              "generation_config.json"))
                except Exception as e:
                    if is_access_error(e):
                        res.update(status="skipped", reason=f"無法下載：{type(e).__name__}")
                        return
                    raise
                self.convert_madlad(src, quant, dest)
            bad = self.madlad_sanity(dest, quant, dev)
            res["sanity"] = [f"{s}->{t}" for s, t, _ in MADLAD_SANITY]
            if bad:
                failed = dest.with_name(dest.name + ".failed")
                shutil.rmtree(failed, ignore_errors=True)
                dest.rename(failed)
                res["reason"] = "轉檔後 sanity 不通過：" + "；".join(bad)
                return
            res["status"] = "done"
        except ImportError as e:
            res.update(status="skipped", reason=f"依賴未安裝：{e}")
        except Exception as e:
            log(f"[madlad-convert] 失敗：{type(e).__name__}: {e}")
            res["reason"] = f"{type(e).__name__}: {e}"
        finally:
            if res.get("reason"):
                log(f"[madlad-convert] {res['status']}：{res['reason']}")
            free_memory()
            self.save()

    def madlad_stage(self) -> None:
        """翻譯端（主環境）：只載入已轉好的 CT2 目錄，不下載、不轉檔。"""
        name = "madlad400-3b-mt"
        if name not in self.a.mt_extra or self.done("mt", name):
            return
        log(f"[mt] {name}")
        release_comet()
        tr = None
        try:
            conv = self.results["convert"].get(name, {})
            if conv.get("status") != "done" or not (Path(conv.get("ct2_dir", "")) / "model.bin").is_file():
                self.results["mt"][name] = {"status": "skipped", "reason": (
                    f"尚未成功轉檔（convert：{conv.get('status', '未執行')}"
                    f"{'：' + conv['reason'] if conv.get('reason') else ''}）；先在 asr2 venv 跑 --stages madlad-convert")}
                return
            ct2 = Path(conv["ct2_dir"])
            quant, dev = self.madlad_quant()
            tr = MadladTranslator(ct2, ct2 / "spiece.model", dev, quant)
            self.unload = tr.close
            self.mt_system(name, tr)
        except ImportError as e:
            self.results["mt"][name] = {"status": "skipped", "reason": f"依賴未安裝：{e}"}
        except Exception as e:
            log(f"[mt] {name} 失敗：{type(e).__name__}: {e}")
            self.results["mt"][name] = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
        finally:
            self.unload = None
            if tr:
                tr.close()
            del tr
            free_memory()
            self.save()

    # ---- B/C 共用 ----
    def translate_all(self, tr, pairs: list[tuple[str, str, str, str]]):
        """pairs: (text, src, tgt, id)；回傳 (hyps, secs, health)。空字串不呼叫翻譯器。
        每個方向先做一次不計時的暖機翻譯；失敗句以實際耗時（逾時則以逾時秒數）計入 secs，不從延遲統計排除。"""
        hyps, secs, h = [], [], new_health()
        h["empty_input"] = sum(not p[0].strip() for p in pairs)
        for src, tgt in sorted({(p[1], p[2]) for p in pairs if p[0].strip()}):
            try:
                tr.translate(WARMUP_TEXT.get(src, WARMUP_TEXT['en']), src, tgt, None)
            except Exception as e:
                log(f"  暖機翻譯失敗 {getattr(tr, 'name', '?')} {src}->{tgt}：{type(e).__name__}: {e}")
        for text, src, tgt, _ in pairs:
            if not text.strip():
                hyps.append("")
                continue
            h["attempts"] += 1
            t = time.perf_counter()
            try:
                out = tr.translate(text, src, tgt, None)
                secs.append(time.perf_counter() - t)
                hyps.append(out)
                if out.strip():
                    h["ok"] += 1
                else:
                    h["empty"] += 1
            except Exception as e:
                h["errors"] += 1
                h["timeouts"] += is_timeout(e)
                hyps.append("")
                secs.append(latency_for_failure(e, time.perf_counter() - t, getattr(tr, "timeout", None)))
                if h["errors"] <= 3:
                    log(f"  翻譯失敗 {getattr(tr, 'name', '?')} {src}->{tgt}：{type(e).__name__}: {e}")
        return hyps, secs, h

    def mt_refs(self, d: str) -> tuple[list[str], list[str]]:
        """d = zh-en / en-zh；回傳 (原文, 參考)。"""
        if d == "zh-en":
            return [it["zh_trad"] for it in self.items], [it["raw"]["en"] for it in self.items]
        return [it["raw"]["en"] for it in self.items], [it["zh_trad"] for it in self.items]

    def mt_system(self, name: str, tr) -> None:
        m = {"status": "done", "speed_note": SPEED_NOTE}
        recs, secs_all, errs = [], [], 0
        outs, healths = [], {}
        for d in ("zh-en", "en-zh"):
            src, tgt = d.split("-")
            srcs, refs = self.mt_refs(d)
            outs.append((d, tgt, srcs, refs, *self.translate_all(tr, [(s, src, tgt, it["id"]) for s, it in zip(srcs, self.items)])))
        if self.unload:
            self.unload()
        for d, tgt, srcs, refs, hyps, secs, hl in outs:
            res, per = score_mt(srcs, hyps, refs, tgt, self.use_comet, self.cuda)
            res["median_sec"], res["p90_sec"] = med(secs), pctl(secs)
            res["errors"], res["health"] = hl["errors"], hl
            healths[d] = hl
            m[d] = res
            secs_all += secs
            errs += hl["errors"]
            for it, s, h, r, p in zip(self.items, srcs, hyps, refs, per):
                recs.append({"stage": "mt", "system": name, "dir": d, "id": it["id"], "src": s, "ref": r, "hyp": h,
                             "score": p["chrf"], **({"comet": p["comet"]} if "comet" in p else {})})
        m["median_sec"], m["p90_sec"] = med(secs_all), pctl(secs_all)
        apply_health(m, healths)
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
        self.madlad_stage()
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
        recs, secs_all, outs, healths = [], [], [], {}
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
        for d, refs, true_src, pairs, hyps, secs, hl in outs:
            res, per = score_mt(true_src, hyps, refs, d.split("-")[1], self.use_comet, self.cuda)
            res["median_sec"], res["p90_sec"] = med(secs), pctl(secs)
            res["errors"], res["health"] = hl["errors"], hl
            healths[d] = hl
            m[d] = res
            secs_all += secs
            for it, pr, h, r, ts, p in zip(self.items, pairs, hyps, refs, true_src, per):
                recs.append({"stage": "e2e", "system": key, "dir": d, "id": it["id"], "src": pr[0], "true_src": ts,
                             "ref": r, "hyp": h, "score": p["chrf"], **({"comet": p["comet"]} if "comet" in p else {})})
        m["median_sec"], m["p90_sec"] = med(secs_all), pctl(secs_all)
        apply_health(m, healths)
        self.add_samples(recs)
        self.results["e2e"][key] = m

    def ensure_asr(self, tier: str) -> bool:
        """該等級的辨識結果完整且健康（done＋(語言, ID) 集合完整）才回傳 True；否則（含不完整）重跑該系統。"""
        if not self.asr_ok(tier):
            self.asr_tier(tier)
        return self.asr_ok(tier)

    def e2e_sources(self) -> list[str]:
        """端到端的辨識來源：各等級、asr2 系統、標點還原版本。"""
        keys = list(self.a.tiers)
        keys += [k for k in self.a.asr2 if "asr2" in self.stages or k in self.asr_out or self.done("asr", k)]
        keys += [f"{self.a.punct_tier}+{n}" for n in ("punct-xlmr", f"punct-{PUNCT_LLM}")
                 if "punct" in self.stages or f"{self.a.punct_tier}+{n}" in self.asr_out]
        return keys

    def e2e_stage(self) -> None:
        from livesub import models

        todo = []
        for src in self.e2e_sources():
            key = f"{src}+quickmt"
            if self.done("e2e", key):
                continue
            if src in self.a.tiers:
                ok = self.ensure_asr(src)
                why = "沒有辨識輸出（asr 略過或失敗）"
            else:
                ok = self.asr_ok(src) or self.out_ok("punct", src)
                r = self.results["asr"].get(src) or self.results["punct"].get(src) or {}
                why = f"沒有辨識輸出（{r.get('status', '未執行')}：{r.get('reason', '')}）"
            if not ok:
                self.results["e2e"][key] = {"status": "skipped", "reason": why}
                self.save()
                continue
            todo.append(src)
        if todo:
            for k in ("mt-zh-en", "mt-en-zh"):
                models.download(k, progress=log)
            tr = None
            try:
                tr = self.quickmt()
                for src in todo:
                    key = f"{src}+quickmt"
                    log(f"[e2e] {key}")
                    try:
                        self.e2e_system(key, tr, src)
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
        why = best_combo_skip_reason(self.results, self.use_comet, _comet_failed, self.a.tiers)
        if why or not cands:
            if why and not self.done("e2e", "best-combo"):
                self.results["e2e"]["best-combo"] = {"status": "skipped", "reason": why}
                self.save()
            return
        self.results["e2e"].pop("best-combo", None)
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

    # ---- L 長音訊切段 ----
    def ls_engine_tier(self, tier: str):
        """回傳 (fn(audio, lang)->(text, sec), closer, meta, max_segment_s) 或 (None, 原因)。清理方式同 asr_tier。"""
        from livesub import models
        from livesub.core import textproc
        from livesub.core.asr import ZH_PROMPT, build_asr
        from livesub.profiles import get

        p = get(tier)
        if p.asr_backend == "openvino":
            device, note = "CPU", "Colab 無 Intel GPU，OpenVINO 改用 CPU（原定 " + p.asr_device + "）"
        elif p.asr_device == "cuda":
            if not self.cuda:
                return None, "沒有 CUDA"
            device, note = "cuda", None
        else:
            device, note = "cpu", None
        models.download(p.asr_model, progress=log)
        eng = build_asr(dataclasses.replace(p, asr_device=device, cpu_threads=2))

        def fn(audio, lang):
            r = eng.transcribe(audio, language=None, prompt=ZH_PROMPT if lang == "zh" else None, final=True)
            low_conf = ((r.no_speech_prob is not None and r.no_speech_prob > 0.5)
                        or (r.avg_logprob is not None and r.avg_logprob < -0.8))
            return textproc.clean(r.text, confident=not low_conf, taiwan_phrases=True), r.seconds

        meta = {"model": p.asr_model, "device": device, "deviation": note}
        return (fn, lambda: None, meta, p.max_segment_s), None

    def ls_engine_asr2(self, key: str):
        from livesub import models
        from livesub.core import textproc

        if models.check_policy():
            return None, "模型 registry 不合規"
        if not self.cuda:
            return None, "沒有 CUDA"
        spec = models.BENCH_CANDIDATES[key]
        token = hf_token()
        if key == "cohere-transcribe" and not token:
            return None, "沒有 HF_TOKEN"
        try:
            path = hf_snapshot(spec, token)
            raw_fn = build_asr2_engine(key, path)
        except ImportError as e:
            return None, f"依賴未安裝：{e}"
        except Exception as e:
            if is_access_error(e):
                return None, f"無法下載：{type(e).__name__}"
            raise

        def fn(audio, lang):
            raw, sec = raw_fn(audio, lang)
            return textproc.clean(raw, confident=True, taiwan_phrases=True), sec

        from livesub.profiles import get

        meta = {"model": f"{spec.repo}@{spec.revision[:8]}", "device": "cuda",
                "deviation": f"段長上限沿用 {self.a.punct_tier} 等級"}
        return (fn, lambda: None, meta, get(self.a.punct_tier).max_segment_s), None

    def ls_build_streams(self) -> dict:
        import longseg

        n = self.a.longseg_streams
        need = n * 9 + 4
        items = self.items
        if len(items) < need:
            items = load_dataset(need, Path(self.a.cache).expanduser() / "fleurs-audio")
        streams = {}
        for lang in ("zh", "en"):
            streams[lang] = longseg.build_streams(items, lang, 60.0, seed=SEED, n_streams=n)
            if len(streams[lang]) < n:
                log(f"警告：{lang} 只湊出 {len(streams[lang])} 串（要求 {n}）")
        return streams

    def ls_run(self, key: str, src: str, streams: dict, asr_fn, tr, max_seg: float, meta: dict, vad=None,
               punct=None, langs=("zh", "en"), cache: dict | None = None) -> None:
        """asr_fn(audio, lang)->(text, sec)；tr 有 translate(text, src, tgt, None)。punct 只作用在 zh→en 的翻譯前。
        只做計時與 chrF；COMET 在所有系統跑完、引擎釋放後由 ls_comet 補。"""
        import longseg

        cache = {} if cache is None else cache
        m = {"status": "done", "asr": src, "translator": getattr(tr, "name", "quickmt"), "max_segment_s": max_seg,
             "punct": punct is not None, "speed_note": SPEED_NOTE, **{k: v for k, v in meta.items() if v is not None}}
        recs = []
        for lang in langs:
            tgt = "en" if lang == "zh" else "zh"

            def asr(audio, lang=lang):
                k = (lang, hashlib.md5(audio.tobytes()).hexdigest())
                if k not in cache:
                    cache[k] = asr_fn(audio, lang)
                return cache[k]

            def mt(text, lang=lang, tgt=tgt):
                t = time.perf_counter()
                if punct is not None and lang == "zh":
                    text = punct(text)[0]
                out = tr.translate(text, lang, tgt, None)
                return out, time.perf_counter() - t

            r = longseg.run_longseg(streams[lang], asr, mt, lang, tgt, max_seg, vad=vad)
            r["stats"] = restat(r["stats"], r["_raw"])  # 百分位統一用本檔 nearest-rank pctl
            d = f"{lang}-{tgt}"
            refs = [s["ref_text"] for s in r["per_stream"]]
            hyps = [s["asr_text"] for s in r["per_stream"]]
            m[d] = {"stats": r["stats"], "doc_error": r["doc_error"], "doc_error_metric": r["doc_error_metric"],
                    "doc_error_numnorm": round(asr_corpus(lang, refs, hyps, True), 4)}
            pairs = r["mt_pairs"]
            self.ls_pairs[(key, d)] = pairs
            if pairs:
                s, h, rf = (list(x) for x in zip(*pairs))
                res, _ = score_mt(s, h, rf, tgt, False, False)
                m[d].update({"chrf": res["chrf"], "chrf_numnorm": res["chrf_numnorm"], "comet": None, "n_pairs": len(pairs)})
            for st in r["per_stream"]:
                recs.append({"stage": "longseg", "system": key, "dir": d, "id": st["stream"], "src": st["asr_text"],
                             "ref": st["ref_text"], "hyp": st.get("mt_text", ""), "n_segments": st["n_segments"],
                             "duration_s": st["duration_s"]})
            recs += [{"stage": "longseg_pair", "system": key, "dir": d, "id": i, "src": a, "hyp": b, "ref": c}
                     for i, (a, b, c) in enumerate(pairs)]
        self.add_samples(recs)
        self.results["longseg"][key] = m

    def ls_comet(self) -> None:
        if not self.use_comet:
            return
        for key, v in self.results["longseg"].items():
            for d in ("zh-en", "en-zh"):
                if v.get("status") != "done" or d not in v or v[d].get("comet", 1) is not None:
                    continue
                pairs = self.ls_pairs.get((key, d))
                if not pairs:
                    continue
                s, h, rf = (list(x) for x in zip(*pairs))
                res, _ = score_mt(s, h, rf, d.split("-")[1], True, self.cuda)
                v[d]["comet"] = res["comet"]
            self.save()
        release_comet()

    def longseg_stage(self) -> None:
        from livesub import models

        systems = [(t, "tier") for t in self.a.tiers]
        systems += [(k, "asr2") for k in self.a.asr2 if self.done("asr", k)]
        pk = f"{self.a.punct_tier}+punct-xlmr+quickmt"
        todo = []
        for src, kind in systems:
            key = f"{src}+quickmt"
            want_punct = src == self.a.punct_tier and kind == "tier" and not self.done("longseg", pk)
            if not self.done("longseg", key) or want_punct:
                todo.append((src, kind, key, want_punct))
        if todo:
            streams = self.ls_build_streams()
            if not streams["zh"] and not streams["en"]:
                sys.exit("longseg 湊不出任何串流")
            for k in ("mt-zh-en", "mt-en-zh"):
                models.download(k, progress=log)
            from livesub.core.vad import SileroVAD

            vad = SileroVAD()
            tr = self.quickmt()
            for s_, t_ in (("en", "zh"), ("zh", "en")):
                tr.translate(WARMUP_TEXT[s_], s_, t_, None)
            punct, punct_closer = None, None
            if any(t[3] for t in todo):
                punct, punct_closer, why = self.make_xlmr(models)
                if punct is None:
                    log(f"[longseg] 略過標點版：{why}")
                    self.results["longseg"][pk] = {"status": "skipped", "reason": why}
                    self.save()
            try:
                for src, kind, key, want_punct in todo:
                    log(f"[longseg] {key}")
                    closer = None
                    try:
                        eng, why = self.ls_engine_tier(src) if kind == "tier" else self.ls_engine_asr2(src)
                        if eng is None:
                            self.results["longseg"][key] = {"status": "skipped", "reason": why}
                            continue
                        fn, closer, meta, max_seg = eng
                        for wl in ("zh", "en"):
                            if streams[wl]:
                                fn(streams[wl][0].audio[:16000 * 3], wl)
                        cache = {}
                        if not self.done("longseg", key):
                            self.ls_run(key, src, streams, fn, tr, max_seg, meta, vad, cache=cache)
                        if want_punct and punct is not None and streams["zh"]:
                            self.ls_run(pk, src, streams, fn, tr, max_seg, meta, vad, punct, ("zh",), cache)
                    except Exception as e:
                        log(f"  {key} 失敗：{type(e).__name__}: {e}")
                        self.results["longseg"][key] = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
                    finally:
                        if closer:
                            closer()
                        free_memory()
                        self.save()
            finally:
                if punct_closer:
                    punct_closer()
                del tr
                free_memory()
        self.ls_comet()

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
        if "asr2" in self.stages:
            self.asr2_stage()
        if "madlad-convert" in self.stages:
            self.madlad_convert_stage()
        if "punct" in self.stages:
            self.punct_stage()
        if "mt" in self.stages:
            self.mt_stage()
        if "e2e" in self.stages:
            self.e2e_stage()
        if "longseg" in self.stages:
            self.longseg_stage()
        self.save()
        text = make_summary(self.results, self.spath)
        (self.out / "summary.md").write_text(text, "utf-8")
        log("\n" + text)
        log(f"BENCH_DONE {self.out}")
        try:
            tgz, sha = pack_outputs(self.out, Path(self.a.log) if self.a.log else None)
            log(f"已打包：{tgz}")
            log(f"sha256：{sha}（下載後可先確認再關執行階段）")
        except Exception as e:
            log(f"打包失敗：{type(e).__name__}: {e}")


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


def _over(p90, limit: float) -> str:
    return "-" if p90 is None else (f"超過（>{limit}s）" if p90 > limit else f"符合（≤{limit}s）")


def make_summary(results: dict, spath: Path) -> str:
    samples = read_samples(spath)
    env = results.get("env", {})
    L = ["# live-subtitle 準確度測試", "",
         f"- GPU：{env.get('gpu')}；commit：{env.get('commit')}；每語言 n={env.get('n')}；seed={env.get('seed')}",
         f"- 速度欄位為{SPEED_NOTE}；OpenVINO 等級在 Colab 以 CPU 執行（非 Intel GPU）。",
         f"- 速度門檻（即時字幕硬限制，以 Colab 的 p90 比對，僅供參考）：辨識每段 ≤{ASR_P90_LIMIT}s、翻譯每句 ≤{MT_P90_LIMIT}s。",
         "- 「數字正規化」欄＝中文數字（二十三、一百零五、三點五、百分之十）與英文數字詞（twenty three）先轉成阿拉伯數字再計分；"
         "未標示者為原始分數；數字正規化計分保留小數點與百分號（三點五≠三十五、fifty percent≠50）。",
         "- 延遲百分位一律為 nearest-rank（colab_bench.pctl；longseg 由原始值重算）。失敗／逾時的句子以實際耗時"
         "（逾時以逾時秒數）計入，不從延遲排除。「錯誤／空輸出」欄＝錯誤數（含逾時）/空輸出數/嘗試數；"
         "任一方向成功率 < 80% 該系統標為 error（--resume 會重跑）。"]
    if not env.get("comet"):
        L.append("- COMET 未計算：本次使用 --no-comet；需要 COMET 的欄位（COMET、best_combo 最佳組合）會空白或標為略過，"
                 "請在主環境 --resume 補跑。")
    elif env.get("comet_failed"):
        L.append(f"- COMET 無法使用：{env['comet_failed']}；需要 COMET 的欄位與 best_combo 已標明略過。")
    L.append("")

    def by(stage, system):
        return [r for r in samples if r["stage"] == stage and r["system"] == system]

    # A
    L += ["## A. 辨識（final 辨識＋textproc.clean；含第二輪候選 asr2）", "",
          "| 系統 | 模型 | 裝置 | zh CER | zh CER 數字正規化 | en WER | en WER 數字正規化 | zh 中位/p90 秒 | en 中位/p90 秒 | "
          "速度門檻（p90） | zh 有標點句比例 | 語言判錯 zh/en（pipeline 判斷） | 錯誤／空輸出 zh/en | 備註 |",
          "|" + "---|" * 14]
    ok = {k: v for k, v in results["asr"].items() if v.get("status") == "done"}
    for k, v in results["asr"].items():
        if v.get("status") != "done":
            L.append(f"| {k} | " + "- | " * 12 + f"{v.get('status')}：{v.get('reason', '')} |")
            continue
        z, e = v["zh"], v["en"]
        L.append(f"| {k} | {v['model']} | {v['device']}/{v['compute_type'] or '-'} | {_f(z['cer'], True)} | "
                 f"{_f(z.get('cer_numnorm'), True)} | {_f(e['wer'], True)} | {_f(e.get('wer_numnorm'), True)} | "
                 f"{_f(z['median_sec'])} / {_f(z.get('p90_sec'))} | {_f(e['median_sec'])} / {_f(e.get('p90_sec'))} | "
                 f"{_over(v.get('p90_sec'), ASR_P90_LIMIT)} | {_f(z.get('punct_rate'), True)} | "
                 f"{_f(z['lang_error_pp'], True)} / {_f(e['lang_error_pp'], True)} | "
                 f"{health_cell(v.get('health', {}).get('zh'))} ; {health_cell(v.get('health', {}).get('en'))} | "
                 f"{v['deviation'] or ''} |")
    if ok:
        worst = max(ok, key=lambda k: ok[k]["zh"]["cer"] + ok[k]["en"]["wer"])
        L += ["", f"### A 錯例（最弱系統 {worst}，最差 20% 內等距 5 句）", ""]
        L += _examples(by("asr", worst), True, [("參考", "ref"), ("辨識", "hyp"), ("原始輸出", "raw")])

    # P
    if results.get("punct"):
        L += ["", "## P. 標點還原（Breeze 輸出補標點；端到端比較見 C）", "",
              "| 系統 | 加標點每句 中位/p90 秒 | 有標點句比例 前→後（不含退回句） | 退回原文 次數（比例） | 錯誤／空輸出 zh | "
              "zh CER（全部句，含空輸出） | 備註 |", "|---|---|---|---|---|---|---|"]
        for k, v in results["punct"].items():
            if v.get("status") != "done":
                L.append(f"| {k} | - | - | - | - | - | {v.get('status')}：{v.get('reason', '')} |")
                continue
            L.append(f"| {k} | {_f(v['median_sec'])} / {_f(v['p90_sec'])} | {_f(v['punct_rate_before'], True)} → "
                     f"{_f(v['punct_rate_after'], True)} | {v['fallback_to_original']}（{_f(v.get('fallback_rate'), True)}） | "
                     f"{health_cell(v.get('health', {}).get('zh'))} | {_f(v['cer'], True)} | {SPEED_NOTE} |")

    # B / C
    def table(title, section, stage, note):
        rows = results[section]
        L.extend(["", f"## {title}", "", note, "",
                  "| 系統 | zh→en BLEU | chrF | chrF 數字正規化 | COMET | en→zh BLEU | chrF | chrF 數字正規化 | COMET | "
                  "中位秒 | p90 秒 | 速度門檻（p90） | 錯誤／空輸出 zh→en ; en→zh | 備註 |",
                  "|" + "---|" * 14])
        good = {}
        for k, v in rows.items():
            if v.get("status") != "done":
                L.append(f"| {k} | " + "- | " * 12 + f"{v.get('status')}：{v.get('reason', '')} |")
                continue
            good[k] = v
            a, b = v["zh-en"], v["en-zh"]
            L.append(f"| {k} | {_f(a['bleu'], nd=1)} | {_f(a['chrf'], nd=1)} | {_f(a.get('chrf_numnorm'), nd=1)} | "
                     f"{_f(a['comet'], nd=3)} | {_f(b['bleu'], nd=1)} | {_f(b['chrf'], nd=1)} | "
                     f"{_f(b.get('chrf_numnorm'), nd=1)} | {_f(b['comet'], nd=3)} | {_f(v['median_sec'])} | "
                     f"{_f(v.get('p90_sec'))} | {_over(v.get('p90_sec'), MT_P90_LIMIT)} | "
                     f"{health_cell(a.get('health'))} ; {health_cell(b.get('health'))} | "
                     f"{a.get('comet_note') or b.get('comet_note') or ''} |")
        if good:
            worst = min(good, key=lambda k: good[k]["zh-en"]["chrf"] + good[k]["en-zh"]["chrf"])
            L.extend(["", f"### {title[0]} 錯例（最弱系統 {worst}，chrF 最差 20% 內等距 5 句）", ""])
            fields = [("原文", "src"), ("參考", "ref"), ("譯文", "hyp")]
            if stage == "e2e":
                fields = [("真實原文", "true_src"), ("辨識文字", "src"), ("參考", "ref"), ("譯文", "hyp")]
            L.extend(_examples(by(stage, worst), False, fields))

    table("B. 純文字翻譯（輸入為正確原文）", "mt", "mt", "zh→en 原文為 zh 轉台灣正體；en→zh 參考為 zh 轉台灣正體。")
    table("C. 端到端（辨識輸出 → 翻譯）", "e2e", "e2e", "翻譯方向依 pipeline 的語言判斷；參考同 B；COMET 的 src 用真實原文。"
          "速度欄位只計翻譯。含 asr2 系統＋quickmt、標點還原版本（nvidia-high+punct-*+quickmt）與 nvidia-high+quickmt 對照；"
          "最後一列（若有）為 B 中 COMET 最高的 LLM 搭配 nvidia-high 辨識。")

    # M
    if results.get("convert"):
        L += ["", "## M. madlad 轉檔（asr2 venv 的 madlad-convert stage）", "",
              "| 模型 | 狀態 | 量化 | ctranslate2 | 可用 RAM GiB | sanity（3 句 en→zh、3 句 zh→en） | 備註 |",
              "|---|---|---|---|---|---|---|"]
        for k, v in results["convert"].items():
            L.append(f"| {k} | {v.get('status')} | {v.get('quantization') or '-'} | {v.get('ctranslate2') or '-'} | "
                     f"{_f(v.get('available_ram_gib'), nd=1)} | {'通過' if v.get('status') == 'done' else '-'} | "
                     f"{v.get('reason') or ''} |")

    # L
    if results.get("longseg"):
        L += ["", "## L. 長音訊切段（FLEURS 句子接成約 60 秒串流 → SileroVAD＋Segmenter → 辨識 → quickmt；對齊到參考句後計 chrF／COMET）", "",
              f"- 延遲為{SPEED_NOTE}；超 1.5s＝辨識＋翻譯單段超過即時字幕硬限制的比例。文件 CER/WER 為整串（zh CER、en WER）。",
              "", "| 系統 | 段長上限 | 段長 zh p50/p90 | 段長 en p50/p90 | forced zh/en | zh CER | zh CER 數字正規化 | en WER | "
              "en WER 數字正規化 | zh→en chrF | zh→en COMET | en→zh chrF | en→zh COMET | 每段延遲 zh p50/p90 | "
              "每段延遲 en p50/p90 | 超 1.5s zh/en | 備註 |", "|" + "---|" * 17]
        pp = lambda s: "-" if not s else f"{_f(s['total_s']['p50'])} / {_f(s['total_s']['p90'])}"  # noqa: E731
        sl = lambda s: "-" if not s else f"{_f(s['seg_len_s']['p50'])} / {_f(s['seg_len_s']['p90'])}"  # noqa: E731
        for k, v in results["longseg"].items():
            if v.get("status") != "done":
                L.append(f"| {k} | " + "- | " * 15 + f"{v.get('status')}：{v.get('reason', '')} |")
                continue
            a, b = v.get("zh-en") or {}, v.get("en-zh") or {}
            sa, sb = a.get("stats"), b.get("stats")
            g = lambda d, f, **kw: _f(d.get(f), **kw)  # noqa: E731
            L.append(f"| {k} | {v['max_segment_s']} | {sl(sa)} | {sl(sb)} | "
                     f"{_f(sa and sa['forced_ratio'], True)} / {_f(sb and sb['forced_ratio'], True)} | "
                     f"{g(a, 'doc_error', pct=True)} | {g(a, 'doc_error_numnorm', pct=True)} | "
                     f"{g(b, 'doc_error', pct=True)} | {g(b, 'doc_error_numnorm', pct=True)} | "
                     f"{g(a, 'chrf', nd=1)} | {g(a, 'comet', nd=3)} | {g(b, 'chrf', nd=1)} | {g(b, 'comet', nd=3)} | "
                     f"{pp(sa)} | {pp(sb)} | {_f(sa and sa['over_limit_ratio'], True)} / "
                     f"{_f(sb and sb['over_limit_ratio'], True)} | {v.get('deviation') or ''} |")
    return "\n".join(L) + "\n"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="live-subtitle Colab 準確度測試")
    ap.add_argument("--n", type=int, default=250, help="每語言抽樣句數")
    ap.add_argument("--stages", default="asr,asr2,madlad-convert,punct,mt,e2e,longseg",
                    help="Colab 雙環境：asr2 venv 跑 asr2,madlad-convert（可加 longseg --no-comet --tiers \"\"），主環境 --resume 跑其餘")
    ap.add_argument("--longseg-streams", type=int, default=4, help="longseg：每語言串流數（約 60 秒一串，預設 4 串 ≈ 4 分鐘）")
    ap.add_argument("--tiers", default="all", help="逗號分隔；all＝全部 7 級（asr2 不受影響）")
    ap.add_argument("--asr2", default=DEFAULT_ASR2, help="第二輪候選辨識模型（逗號分隔；空字串＝不測）")
    ap.add_argument("--punct-tier", default="nvidia-high", help="標點還原的辨識來源等級")
    ap.add_argument("--mt-extra", default="madlad400-3b-mt", help="額外的純文字翻譯系統（空字串＝不測）")
    ap.add_argument("--llms", default=DEFAULT_LLMS, help="逗號分隔；空字串＝不測 LLM")
    ap.add_argument("--out", default="bench-out")
    ap.add_argument("--log", default="", help="log 檔路徑；結束打包時一併放入 <out>.tar.gz")
    ap.add_argument("--resume", action="store_true", help="跳過 results.json 中已完成的項目")
    ap.add_argument("--smoke", action="store_true",
                    help="極小規模自測：n=3、cpu-low＋quickmt、不跑 LLM／COMET／asr2／madlad／punct-xlmr")
    ap.add_argument("--no-comet", action="store_true")
    ap.add_argument("--cpu-only", action="store_true", help="不用 CUDA（nvidia 等級會略過）")
    ap.add_argument("--cache", default="~/.cache/livesub-bench", help="FLEURS 音檔與 livesub 模型的快取位置")
    a = ap.parse_args(argv)
    if a.smoke:
        a.n, a.tiers, a.llms, a.no_comet, a.cpu_only = 3, "cpu-low", "", True, True
        a.asr2, a.mt_extra, a.punct_tier, a.longseg_streams = "", "", "cpu-low", 1
    a.stages = [s for s in a.stages.split(",") if s]
    bad = set(a.stages) - {"asr", "asr2", "madlad-convert", "punct", "mt", "e2e", "longseg"}
    if bad:
        ap.error(f"未知的 stage：{bad}")
    os.environ.setdefault("LIVESUB_HOME", str(Path(a.cache).expanduser() / "livesub-home"))
    from livesub import models
    from livesub.profiles import PROFILES
    a.tiers = list(PROFILES) if a.tiers == "all" else [t for t in a.tiers.split(",") if t]
    unknown = set(a.tiers) - set(PROFILES)
    if unknown:
        ap.error(f"未知的等級：{unknown}")
    if a.punct_tier not in PROFILES:
        ap.error(f"未知的 --punct-tier：{a.punct_tier}")
    a.asr2 = [m.strip() for m in a.asr2.split(",") if m.strip()]
    unknown = {m for m in a.asr2 if models.BENCH_CANDIDATES.get(m) is None
               or models.BENCH_CANDIDATES[m].kind != "bench-asr-hf"}
    if unknown:
        ap.error(f"未知的 asr2 模型：{unknown}")
    a.mt_extra = [m.strip() for m in a.mt_extra.split(",") if m.strip()]
    if set(a.mt_extra) - {"madlad400-3b-mt"}:
        ap.error(f"未知的 --mt-extra：{set(a.mt_extra) - {'madlad400-3b-mt'}}")
    a.llms = [m.strip() for m in a.llms.split(",") if m.strip()]
    return a


def main(argv=None) -> None:
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    Bench(parse_args(argv)).run()


if __name__ == "__main__":
    main()
