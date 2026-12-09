import os
import re
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))

import longseg as L  # noqa: E402

SR = L.SR


def nz(s):
    return re.sub(r"[^\w\s]", "", s.lower())


def nzs(s):
    return nz(s).replace(" ", "")


def en_align(hyp, refs):
    return L.align_sentences(hyp, refs, "en", nz, nz)


def zh_align(hyp, refs):
    return L.align_sentences(hyp, refs, "zh", nzs, nzs)


def tone(sec, amp=0.3, f=300):
    t = np.arange(int(sec * SR)) / SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def item(sec, i):
    return {"audio": {"zh": tone(sec, f=200 + i), "en": tone(sec, f=300 + i)},
            "raw": {"zh": f"中文{i}", "en": f"english {i}"}}


class EnergyVAD:
    def probs(self, frames):
        return (np.abs(frames).mean(1) > 0.02).astype(np.float32)


def test_build_streams_timeline():
    items = [item(10, i) for i in range(20)]
    streams = L.build_streams(items, "zh", target_s=60, gap_s=(0.3, 0.8), seed=1)
    assert len(streams) >= 2
    for st in streams:
        assert st.duration >= 60
        for r, nxt in zip(st.refs, st.refs[1:]):
            assert 0.3 - 0.01 <= nxt.start - r.end <= 0.8 + 0.01
        assert 0.3 - 0.01 <= st.refs[0].start <= 0.8 + 0.01
        for r in st.refs:
            seg = st.audio[int(r.start * SR):int(r.end * SR)]
            assert len(seg) == 10 * SR
            assert np.abs(seg).max() > 0.2
        gap = st.audio[int(st.refs[0].end * SR) + 10:int(st.refs[1].start * SR) - 10]
        assert np.abs(gap).max() < 0.01
        assert st.refs[0].ref_tr.startswith("english")
    assert streams[0].refs[0].text == "中文0"


def test_build_streams_deterministic_and_limit():
    items = [item(10, i) for i in range(30)]
    a = L.build_streams(items, "en", seed=5, n_streams=2)
    b = L.build_streams(items, "en", seed=5, n_streams=2)
    assert len(a) == 2
    assert np.array_equal(a[0].audio, b[0].audio)
    assert a[0].refs[0].ref_tr == "中文0"
    assert len(L.build_streams(items[:3], "en")) == 0


def test_align_identical():
    refs = ["the cat sat", "on the mat today", "good night"]
    assert en_align(" ".join(refs), refs) == refs
    zr = ["今天天氣很好", "我們去公園玩", "晚安"]
    assert zh_align("".join(zr), zr) == zr


def test_align_missing_word():
    refs = ["the cat sat down", "on the mat today", "good night everyone"]
    out = en_align("the cat down on the mat today good night everyone", refs)
    assert out == ["the cat down", "on the mat today", "good night everyone"]
    zr = ["今天天氣很好", "我們去公園玩", "晚安大家"]
    assert zh_align("今天天氣好我們去公園玩晚安大家", zr) == ["今天天氣好", "我們去公園玩", "晚安大家"]


def test_align_extra_word_and_punct():
    refs = ["the cat sat", "on the mat", "good night"]
    out = en_align("The cat really sat. On the big mat. Good night!", refs)
    assert out == ["The cat really sat.", "On the big mat.", "Good night!"]


def test_align_boundary_shift():
    refs = ["i like apples and oranges", "she prefers bananas", "they sell grapes"]
    hyp = "i like apples and oranges she prefers bananas they sell grapes"
    assert en_align(hyp, refs) == refs
    # 譯文把句界附近的詞放到不同位置：以整體編輯距離最小切分
    hyp2 = "i like apples and oranges she prefers bananas and they sell grapes"
    out = en_align(hyp2, refs)
    assert out[0] == refs[0]
    assert out[1].startswith("she prefers bananas")
    assert out[2].endswith("they sell grapes")
    assert " ".join(out) == hyp2


def test_align_zh_shift_and_total_cost():
    refs = ["我喜歡蘋果", "她喜歡香蕉", "他們賣葡萄"]
    out = zh_align("我喜歡蘋果她很喜歡香蕉他們賣葡萄", refs)
    assert out == ["我喜歡蘋果", "她很喜歡香蕉", "他們賣葡萄"]
    assert "".join(out) == "我喜歡蘋果她很喜歡香蕉他們賣葡萄"


def test_align_optimal_vs_bruteforce():
    import itertools

    refs = ["a b c d", "e f g", "h i j"]
    hyp = "a b d e f x g h j"
    toks = hyp.split()

    def ed(a, b):
        D = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
        for i in range(1, len(a) + 1):
            for j in range(1, len(b) + 1):
                D[i][j] = min(D[i - 1][j - 1] + (a[i - 1] != b[j - 1]), D[i - 1][j] + 1, D[i][j - 1] + 1)
        return D[-1][-1]

    best = min(
        sum(ed(r.split(), toks[x:y]) for r, (x, y) in zip(refs, [(0, p), (p, q), (q, len(toks))]))
        for p, q in itertools.combinations_with_replacement(range(len(toks) + 1), 2))
    out = en_align(hyp, refs)
    got = sum(ed(r.split(), o.split()) for r, o in zip(refs, out))
    assert got == best


def test_align_empty_hyp():
    assert en_align("", ["a b", "c"]) == ["", ""]


def test_latency_stats():
    asr = [0.5, 1.0, 1.4, 0.2]
    mt = [0.1, 0.6, 0.2, 0.0]
    st = L.latency_stats(asr, mt, [6, 7, 8, 3], [False, True, False, False])
    assert st["n_segments"] == 4
    assert st["forced_ratio"] == 0.25
    assert st["over_limit_ratio"] == 0.5  # 1.6, 1.6
    assert st["mt_over_limit_ratio"] == 0.25
    assert st["asr_s"]["max"] == 1.4
    assert st["total_s"]["p50"] == pytest.approx(np.median([0.6, 1.6, 1.6, 0.2]), abs=1e-3)
    assert st["rtf"] == pytest.approx(sum(a + m for a, m in zip(asr, mt)) / 24, abs=1e-3)
    assert L.latency_stats([], [], [], [])["n_segments"] == 0


def test_segment_stream_positions_and_forced():
    gap = np.zeros(int(0.8 * SR), np.float32)
    audio = np.concatenate([gap, tone(3.0), gap, tone(20.0), gap]).astype(np.float32)
    segs = L.segment_stream(audio, 6.0, vad=EnergyVAD())
    assert len(segs) >= 5
    assert abs(segs[0].start - 0.5) < 0.15 and 3.0 < segs[0].duration < 4.2
    assert not segs[0].forced
    forced = [s for s in segs if s.forced]
    assert forced and all(s.duration <= 6.1 for s in segs)
    for s in segs:
        a = audio[int(round(s.start * SR)):int(round(s.end * SR))]
        assert np.array_equal(a, s.audio)
    for a, b in zip(segs, segs[1:]):
        assert b.start >= a.end - 1e-6


def test_run_longseg_with_fakes():
    items = [item(5, i) for i in range(30)]
    streams = L.build_streams(items, "en", target_s=30, n_streams=1, seed=2)
    calls = []

    def asr(a):
        calls.append(len(a))
        return "english", 0.3

    def mt(t):
        return "中文", 0.1

    r = L.run_longseg(streams, asr, mt, "en", "zh", 6.0, vad=EnergyVAD(),
                      doc_error=lambda lang, refs, hyps: 0.25, norm_ref=nzs, norm_hyp=nzs)
    assert r["stats"]["n_segments"] == len(calls) > 0
    assert r["stats"]["total_s"]["max"] == pytest.approx(0.4, abs=1e-3)
    assert r["stats"]["over_limit_ratio"] == 0
    assert r["doc_error"] == 0.25
    assert len(r["mt_pairs"]) == len(streams[0].refs)
    assert all(len(p) == 3 for p in r["mt_pairs"])
