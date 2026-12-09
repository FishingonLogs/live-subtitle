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
        src = it.get("zh_trad", raw["zh"]) if lang == "zh" else raw["en"]
        refs.append(RefSentence(pos / SR, (pos + len(a)) / SR, raw[lang], src, raw[tgt]))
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


def _hyp_units(text: str, lang: str, norm) -> list[tuple[str, str]]:
    """回傳 [(比對用 key, 原文片段)]；沒有 key 的字元（標點、空白）併入前一個單位。"""
    units: list[tuple[str, str]] = []
    lead = ""
    if lang == "zh":
        pieces = [(c, c) for c in text]
    else:
        pieces = [(w, w) for w in text.split()]
    for raw, orig in pieces:
        key = norm(raw)
        if lang == "en":
            key = key.strip()
        if key:
            units.append((key, lead + orig))
            lead = ""
        elif units:
            units[-1] = (units[-1][0], units[-1][1] + orig)
        else:
            lead += orig
    return units


def align_sentences(hyp_text: str, refs: list[str], lang: str, norm_ref=None, norm_hyp=None) -> list[str]:
    """把整串譯文切成 len(refs) 段，使各段與對應參考句的編輯距離總和最小（mwerSegmenter 的目標函數）。

    做法：把所有參考句的 token 串成一條，與譯文 token 做一次完整 Levenshtein DP（O(M·N)），回溯最佳路徑；
    路徑離開各參考句最後一個 token 所在列時所在的欄，就是該句的譯文邊界（句界處多出來的譯文詞歸給下一句）。
    因為最佳路徑在每個句界都有確定的欄位，總成本等於「自由選邊界、各句編輯距離相加」的最小值。
    lang="zh" 以字為單位，"en" 以詞為單位。回傳每個參考句對應的譯文片段（保留原文字元）。
    """
    d_ref, d_hyp = _default_norms(lang) if norm_ref is None or norm_hyp is None else (norm_ref, norm_hyp)
    ref_tok: list[str] = []
    ends: list[int] = []
    for r in refs:
        s = d_ref(r)
        ref_tok += list(s) if lang == "zh" else s.split()
        ends.append(len(ref_tok))
    units = _hyp_units(hyp_text, lang, d_hyp)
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
    sep = "" if lang == "zh" else " "
    return [sep.join(u[1] for u in units[cuts[k]:cuts[k + 1]]) for k in range(len(refs))]


# ---------------------------------------------------------------- 統計 ----

def pctl(xs: list[float], q: float) -> float | None:
    return round(float(np.percentile(xs, q)), 3) if xs else None


def dist(xs: list[float]) -> dict:
    return {"p50": pctl(xs, 50), "p90": pctl(xs, 90), "max": round(max(xs), 3) if xs else None}


def latency_stats(asr_s: list[float], mt_s: list[float], durs: list[float], forced: list[bool],
                  limit: float = ASR_MT_LIMIT_S, mt_limit: float = MT_LIMIT_S) -> dict:
    total = [a + m for a, m in zip(asr_s, mt_s)]
    n = len(total)
    return {
        "n_segments": n,
        "seg_len_s": dist(durs),
        "forced_ratio": round(sum(forced) / n, 3) if n else None,
        "asr_s": dist(asr_s), "mt_s": dist(mt_s), "total_s": dist(total),
        "over_limit_ratio": round(sum(t > limit for t in total) / n, 3) if n else None,
        "mt_over_limit_ratio": round(sum(m > mt_limit for m in mt_s) / n, 3) if n else None,
        "rtf": round(sum(total) / sum(durs), 3) if durs and sum(durs) else None,
        "limit_s": limit,
    }


# ---------------------------------------------------------------- 主流程 ----

def run_longseg(streams: list[Stream], asr_fn, mt_fn, lang: str, tgt: str, max_segment_s: float = 8.0,
                vad=None, cfg=None, doc_error=None, norm_ref=None, norm_hyp=None) -> dict:
    """asr_fn(audio)->(text, sec)；mt_fn(text)->(text, sec) 或 None（不測翻譯）。

    回傳 dict：stats（延遲／段長）、doc_error（整串 CER/WER）、per_stream、mt_pairs
    （對齊後的 (src_ref, hyp, ref) 句對，交給 colab_bench.score_mt）。doc_error 可注入（測試用）。
    """
    from dataclasses import replace

    if doc_error is None:
        import colab_bench as cb

        def doc_error(lang, refs, hyps):
            return cb.asr_corpus(lang, refs, hyps)

    sep = "" if lang == "zh" else " "
    asr_s, mt_s, durs, forced = [], [], [], []
    ref_docs, hyp_docs, per_stream, pairs = [], [], [], []
    for si, st in enumerate(streams):
        segs = segment_stream(st.audio, max_segment_s, vad, replace(cfg) if cfg else None)
        texts, trs = [], []
        for sg in segs:
            t, a = asr_fn(sg.audio)
            asr_s.append(float(a))
            durs.append(sg.duration)
            forced.append(sg.forced)
            texts.append(t)
            if mt_fn is not None:
                o, m = mt_fn(t) if t.strip() else ("", 0.0)
                mt_s.append(float(m))
                trs.append(o)
            else:
                mt_s.append(0.0)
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
        "stats": latency_stats(asr_s, mt_s, durs, forced),
        "doc_error": round(float(doc_error(lang, ref_docs, hyp_docs)), 4) if ref_docs else None,
        "doc_error_metric": "CER" if lang == "zh" else "WER",
        "per_stream": per_stream, "mt_pairs": pairs,
        "_raw": {"asr_s": asr_s, "mt_s": mt_s, "durs": durs, "forced": forced},
    }


def sep_of(lang: str) -> str:
    return "" if lang == "zh" else " "
