"""長音訊切段評測：把 FLEURS 單句接成約 60 秒串流，經真正的 SileroVAD＋Segmenter 切段後再辨識／翻譯。

第一輪是單句直接辨識，句子比實際切段長、也沒有 VAD 切段；這裡還原實際管線（段長 6–8 秒、可能在句中強制切段），
並量每段延遲（硬限制：辨識＋翻譯 ≤ 1.5 秒；翻譯 ≤ 0.5 秒）。

翻譯評分：整串譯文與參考句的切分不同，用 align_sentences（類似 mwerSegmenter 的編輯距離對齊）
把譯文重新切回參考句，再交給 colab_bench.score_mt 算 chrF／COMET。
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SR = 16000
ASR_MT_LIMIT_S = 1.5
MT_LIMIT_S = 0.5
OVER_RATIO_LIMIT = 0.10


# ---------------------------------------------------------------- 串流 ----

@dataclass
class RefSentence:
    start: float
    end: float
    text: str  # 本語言參考句（原文）
    src: str  # 給 MT 評分用的來源句（zh 用繁體）
    ref_tr: str  # 另一語言的參考譯文


@dataclass
class Stream:
    lang: str
    audio: np.ndarray
    refs: list[RefSentence]

    @property
    def duration(self) -> float:
        return len(self.audio) / SR


def _item_audio(item: dict, lang: str) -> np.ndarray:
    if "audio" in item:
        return item["audio"][lang]
    from colab_bench import load_wav

    return load_wav(item["wav"][lang])


def build_streams(items: list[dict], lang: str, target_s: float = 60.0, gap_s: tuple[float, float] = (0.3, 0.8),
                  seed: int = 1234, n_streams: int | None = None, noise: float = 0.0005) -> list[Stream]:
    """依序取 items（colab_bench.load_dataset 的輸出）接成串流；每串累積到 ≥ target_s 就收，剩下的不足一串則丟棄。

    句間插入 gap_s 範圍內的隨機靜音（含極小底噪，避免全零）；串流開頭也有一段靜音。
    """
    tgt = "en" if lang == "zh" else "zh"
    rng = np.random.default_rng(seed)

    def silence() -> np.ndarray:
        n = int(rng.uniform(*gap_s) * SR)
        return (rng.standard_normal(n) * noise).astype(np.float32)

    streams: list[Stream] = []
    parts: list[np.ndarray] = []
    refs: list[RefSentence] = []
    pos = 0
    for it in items:
        if n_streams is not None and len(streams) >= n_streams:
            break
        if not parts:
            g = silence()
            parts.append(g)
            pos = len(g)
        a = np.asarray(_item_audio(it, lang), np.float32)
        raw = it["raw"]
        trad = it.get("zh_trad", raw["zh"])
        src = trad if lang == "zh" else raw["en"]
        ref_tr = trad if tgt == "zh" else raw["en"]  # 目標為中文時一律用繁體參考（與 colab_bench.mt_refs 一致）
        refs.append(RefSentence(pos / SR, (pos + len(a)) / SR, raw[lang], src, ref_tr))
        parts.append(a)
        pos += len(a)
        g = silence()
        parts.append(g)
        pos += len(g)
        if pos / SR >= target_s:
            streams.append(Stream(lang, np.concatenate(parts), refs))
            parts, refs, pos = [], [], 0
    return streams


# ---------------------------------------------------------------- 切段 ----

@dataclass
class Seg:
    audio: np.ndarray
    start: float
    end: float
    forced: bool
    voiced_ratio: float = 1.0

    @property
    def duration(self) -> float:
        return self.end - self.start


def segment_stream(audio: np.ndarray, max_segment_s: float, vad=None, cfg=None, chunk: int = 1600) -> list[Seg]:
    """與 pipeline._capture_loop 相同：chunk → Framer → vad.probs → Segmenter.feed，最後 flush。

    vad 預設用 SileroVAD；測試可傳任何有 probs(frames) 的物件。起訖時間由 final 音訊在串流中的位置反查
    （Segmenter 輸出的是串流的連續切片，位置必為 FRAME 的整數倍）。
    """
    from livesub.core.segmenter import Segmenter, SegmenterConfig
    from livesub.core.vad import FRAME, Framer, SileroVAD

    cfg = cfg or SegmenterConfig()
    cfg.max_segment_s = max_segment_s
    cfg.partial_interval_s = 0.0
    vad = vad or SileroVAD()
    if hasattr(vad, "reset"):
        vad.reset()
    audio = np.ascontiguousarray(audio, np.float32)
    seg, framer = Segmenter(cfg), Framer()
    events = []
    for i in range(0, len(audio), chunk):
        frames = framer.push(audio[i:i + chunk])
        if len(frames):
            events += seg.feed(frames, vad.probs(frames))
    events += seg.flush()

    nf = len(audio) // FRAME
    fr = audio[:nf * FRAME].reshape(nf, FRAME) if nf else np.zeros((0, FRAME), np.float32)
    out: list[Seg] = []
    lo = 0
    for ev in events:
        if ev.kind != "final":
            continue
        n = len(ev.audio)
        start = None
        for k in np.flatnonzero((fr[lo:] == ev.audio[:FRAME]).all(1)) + lo if len(fr) > lo else []:
            if np.array_equal(audio[k * FRAME:k * FRAME + n], ev.audio):
                start = int(k) * FRAME
                lo = int(k) + 1
                break
        if start is None:  # 不應發生；退而求其次接在前一段後面
            start = int(out[-1].end * SR) if out else 0
        out.append(Seg(ev.audio, start / SR, (start + n) / SR, ev.forced, ev.voiced_ratio))
    return out


# ---------------------------------------------------------------- 對齊 ----

def _default_norms(lang: str):
    import colab_bench as cb

    return (cb.norm_zh_ref, cb.norm_zh_hyp) if lang == "zh" else (cb.norm_en, cb.norm_en)


def _units(text: str, lang: str, norm) -> tuple[list[str], list[tuple[str, int]]]:
    """共用 tokenizer（參考端與假設端都用）。回傳 (groups, units)。

    groups：原文片段（zh 一字、en 一詞；沒有 key 的標點／空白併入前一片段）。
    units：[(比對 key, 所屬 group 索引)]；正規化後一個詞變成多個 key（hands-free→"hands free"、3.5→"3 5"）時展開成多個 unit。
    """
    groups: list[str] = []
    units: list[tuple[str, int]] = []
    lead = ""
    for piece in (list(text) if lang == "zh" else text.split()):
        keys = [k for k in norm(piece).split()] if lang == "en" else [c for c in norm(piece) if not c.isspace()]
        if keys:
            groups.append(lead + piece)
            lead = ""
            units += [(k, len(groups) - 1) for k in keys]
        elif groups:
            groups[-1] += piece
        else:
            lead += piece
    return groups, units


def _ref_keys(text: str, lang: str, norm) -> list[str]:
    if lang == "zh":  # 整句正規化（繁簡／詞彙轉換需要上下文），再逐字
        return [c for c in norm(text) if not c.isspace()]
    return [k for k, _ in _units(text, lang, norm)[1]]


def align_sentences(hyp_text: str, refs: list[str], lang: str, norm_ref=None, norm_hyp=None) -> list[str]:
    """把整串譯文切成 len(refs) 段，使各段與對應參考句的編輯距離總和最小（mwerSegmenter 的目標函數）。

    做法：把所有參考句的 token 串成一條，與譯文 token 做一次完整 Levenshtein DP（O(M·N)），回溯最佳路徑；
    路徑離開各參考句最後一個 token 所在列時所在的欄，就是該句的譯文邊界（句界處多出來的譯文詞歸給下一句）。
    lang="zh" 以字為單位，"en" 以詞為單位；兩端用同一個 tokenizer，一詞展開成多個 token 時，
    該詞整個歸給「第一個 token 所在」的那一段。回傳每個參考句對應的譯文片段（保留原文字元）。
    """
    d_ref, d_hyp = _default_norms(lang) if norm_ref is None or norm_hyp is None else (norm_ref, norm_hyp)
    ref_tok: list[str] = []
    ends: list[int] = []
    for r in refs:
        ref_tok += _ref_keys(r, lang, d_ref)
        ends.append(len(ref_tok))
    groups, units = _units(hyp_text, lang, d_hyp)
    hk = [u[0] for u in units]
    m, n = len(ref_tok), len(hk)
    D = np.zeros((m + 1, n + 1), np.int32)
    D[0] = np.arange(n + 1)
    D[:, 0] = np.arange(m + 1)
    for i in range(1, m + 1):
        ri = ref_tok[i - 1]
        row, prev = D[i], D[i - 1]
        for j in range(1, n + 1):
            row[j] = min(prev[j - 1] + (ri != hk[j - 1]), prev[j] + 1, row[j - 1] + 1)
    cut_at_row: dict[int, int] = {}
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and D[i, j] == D[i - 1, j - 1] + (ref_tok[i - 1] != hk[j - 1]):
            cut_at_row[i] = j
            i, j = i - 1, j - 1
        elif i > 0 and D[i, j] == D[i - 1, j] + 1:
            cut_at_row[i] = j
            i -= 1
        else:
            j -= 1
    cuts = [0]
    for e in ends:
        cuts.append(cut_at_row.get(e, cuts[-1]) if e > 0 else cuts[-1])
    cuts[-1] = n
    for k in range(1, len(cuts)):
        cuts[k] = max(cuts[k], cuts[k - 1])
    first_unit: dict[int, int] = {}
    for ui, (_, g) in enumerate(units):
        first_unit.setdefault(g, ui)
    seg_groups: list[list[str]] = [[] for _ in refs]
    k = 0
    for g, txt in enumerate(groups):
        u = first_unit[g]
        while k < len(refs) - 1 and u >= cuts[k + 1]:
            k += 1
        seg_groups[k].append(txt)
    sep = "" if lang == "zh" else " "
    return [sep.join(x) for x in seg_groups]


# ---------------------------------------------------------------- 統計 ----

def pctl(xs: list[float], q: float = 90, nd: int | None = None) -> float | None:
    """nearest-rank 百分位（與 colab_bench.pctl 同定義）；nd 為四捨五入位數，None 表示不捨入。"""
    if not xs:
        return None
    s = sorted(xs)
    v = float(s[min(len(s) - 1, max(0, int(np.ceil(q / 100 * len(s))) - 1))])
    return v if nd is None else round(v, nd)


def dist(xs: list[float]) -> dict:
    return {"p50": pctl(xs, 50, 3), "p90": pctl(xs, 90, 3), "max": round(max(xs), 3) if xs else None}


def latency_stats(asr_s: list[float], mt_s: list, durs: list[float], forced: list[bool],
                  limit: float = ASR_MT_LIMIT_S, mt_limit: float = MT_LIMIT_S, n_empty: int = 0,
                  ratio_limit: float = OVER_RATIO_LIMIT) -> dict:
    """mt_s 的元素為 None 代表該段沒有翻譯（空段或不測翻譯）：不進 MT 統計，總延遲仍計 ASR 時間。

    判定一律用未四捨五入的數值：達標＝p90 總延遲 ≤ limit、超標比例 ≤ ratio_limit、MT p90 ≤ mt_limit、RTF < 1；
    嚴格達標＝所有段總延遲 ≤ limit。
    """
    mts = [m for m in mt_s if m is not None]
    total = [a + (m or 0.0) for a, m in zip(asr_s, mt_s)]
    n = len(total)
    over = sum(t > limit for t in total) / n if n else None
    rtf = sum(total) / sum(durs) if durs and sum(durs) else None
    why: list[str] = []
    if not n:
        why.append("沒有任何切段")
    else:
        if pctl(total, 90) > limit:
            why.append(f"總延遲 p90 {pctl(total, 90):.2f}s > {limit}s")
        if over > ratio_limit:
            why.append(f"超 {limit}s 比例 {over:.0%} > {ratio_limit:.0%}")
        if mts and pctl(mts, 90) > mt_limit:
            why.append(f"翻譯 p90 {pctl(mts, 90):.2f}s > {mt_limit}s")
        if rtf is not None and rtf >= 1:
            why.append(f"RTF {rtf:.2f} ≥ 1（跟不上即時）")
    return {
        "n_segments": n, "n_empty_segments": n_empty, "n_mt_segments": len(mts),
        "seg_len_s": dist(durs),
        "forced_ratio": round(sum(forced) / n, 3) if n else None,
        "asr_s": dist(asr_s), "mt_s": dist(mts), "total_s": dist(total),
        "over_limit_ratio": round(over, 3) if n else None,
        "mt_over_limit_ratio": round(sum(m > mt_limit for m in mts) / len(mts), 3) if mts else None,
        "rtf": round(rtf, 3) if rtf is not None else None,
        "limit_s": limit,
        "pass": not why, "strict_pass": bool(n) and max(total) <= limit, "fail_reasons": why,
    }


# ---------------------------------------------------------------- 主流程 ----

def run_longseg(streams: list[Stream], asr_fn, mt_fn, lang: str, tgt: str, max_segment_s: float = 8.0,
                vad=None, cfg=None, doc_error=None, norm_ref=None, norm_hyp=None, final_ctx=None) -> dict:
    """asr_fn(audio)->(text, sec)；mt_fn(text)->(text, sec) 或 None（不測翻譯）。

    回傳 dict：stats（延遲／段長）、doc_error（整串 CER/WER）、per_stream、mt_pairs
    （對齊後的 (src_ref, hyp, ref) 句對，交給 colab_bench.score_mt）。doc_error 可注入（測試用）。
    final_ctx(stream_audio, segs, k) 回傳 context manager，包住第 k 段的 final 辨識（用來在 final 進行時同時跑 partial）。
    """
    from contextlib import nullcontext
    from dataclasses import replace

    if doc_error is None:
        import colab_bench as cb

        def doc_error(lang, refs, hyps):
            if lang == "zh":  # 兩側同一套：先轉繁體（台灣詞彙），避免只套在參考端造成假錯
                from livesub.core import textproc

                refs = [textproc.to_traditional(x, True) for x in refs]
                hyps = [textproc.to_traditional(x, True) for x in hyps]
            return cb.asr_corpus(lang, refs, hyps)

    sep = "" if lang == "zh" else " "
    asr_s, mt_s, durs, forced, n_empty = [], [], [], [], 0
    ref_docs, hyp_docs, per_stream, pairs = [], [], [], []
    for si, st in enumerate(streams):
        segs = segment_stream(st.audio, max_segment_s, vad, replace(cfg) if cfg else None)
        texts, trs = [], []
        for k, sg in enumerate(segs):
            with final_ctx(st.audio, segs, k) if final_ctx else nullcontext():
                t, a = asr_fn(sg.audio)
            asr_s.append(float(a))
            durs.append(sg.duration)
            forced.append(sg.forced)
            texts.append(t)
            if not t.strip():
                n_empty += 1
            if mt_fn is not None and t.strip():
                o, m = mt_fn(t)
                mt_s.append(float(m))
                trs.append(o)
            else:
                mt_s.append(None)
        hyp_doc = sep.join(x for x in texts if x)
        ref_doc = sep.join(r.text for r in st.refs)
        hyp_docs.append(hyp_doc)
        ref_docs.append(ref_doc)
        rec = {"stream": si, "lang": lang, "duration_s": round(st.duration, 1), "n_segments": len(segs),
               "n_refs": len(st.refs), "asr_text": hyp_doc, "ref_text": ref_doc}
        if mt_fn is not None:
            hyp_tr = sep_of(tgt).join(x for x in trs if x)
            aligned = align_sentences(hyp_tr, [r.ref_tr for r in st.refs], tgt, norm_ref, norm_hyp)
            rec["mt_text"] = hyp_tr
            pairs += [(r.src, h, r.ref_tr) for r, h in zip(st.refs, aligned)]
        per_stream.append(rec)
    return {
        "lang": lang, "tgt": tgt, "max_segment_s": max_segment_s,
        "stats": latency_stats(asr_s, mt_s, durs, forced, n_empty=n_empty),
        "doc_error": round(float(doc_error(lang, ref_docs, hyp_docs)), 4) if ref_docs else None,
        "doc_error_metric": "CER" if lang == "zh" else "WER",
        "per_stream": per_stream, "mt_pairs": pairs,
        "_raw": {"asr_s": asr_s, "mt_s": mt_s, "durs": durs, "forced": forced, "n_empty": n_empty},
    }


def sep_of(lang: str) -> str:
    return "" if lang == "zh" else " "
