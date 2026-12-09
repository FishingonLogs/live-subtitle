import hashlib
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import colab_bench as cb  # noqa: E402


@pytest.mark.parametrize("src,want", [
    ("二十三", "23"),
    ("一百零五", "105"),
    ("三點五", "3.5"),
    ("百分之十", "10%"),
    ("一千二百", "1200"),
    ("三萬五千", "35000"),
    ("二零二四年", "2024年"),
    ("百分之三點五", "3.5%"),
    ("第三名和十一月", "第3名和11月"),
    ("一億兩千萬", "120000000"),
    ("沒有數字", "沒有數字"),
])
def test_zh_numnorm(src, want):
    assert cb.zh_numnorm(src) == want


@pytest.mark.parametrize("src,want", [
    ("twenty three", "23"),
    ("twenty-three people", "23 people"),
    ("one hundred and five", "105"),
    ("three point five", "3.5"),
    ("two thousand twenty four", "2024"),
    ("nineteen ninety eight", "1998"),
    ("fifty percent of them", "50% of them"),
    ("Five Hundred", "500"),
    ("1,000 dollars", "1000 dollars"),
    ("no numbers here", "no numbers here"),
])
def test_en_numnorm(src, want):
    assert cb.en_numnorm(src) == want


def test_numnorm_scoring_equates_forms():
    pytest.importorskip("jiwer")
    pytest.importorskip("opencc")
    assert cb.asr_error("zh", "他有二十三歲", "他有23歲") > 0
    assert cb.asr_error("zh", "他有二十三歲", "他有23歲", True) == 0
    assert cb.asr_error("en", "there were twenty three of them", "there were 23 of them", True) == 0
    assert cb.asr_error("en", "fifty percent", "50%", True) == 0


def test_gemma_punct_accepts_punctuation_only():
    text, fell = cb.gemma_punct_result("今天天氣很好我們去公園", "今天天氣很好，我們去公園。")
    assert (text, fell) == ("今天天氣很好，我們去公園。", False)


def test_gemma_punct_fullwidth_and_halfwidth_comma():
    text, fell = cb.gemma_punct_result("你好我是小明", "你好, 我是小明.")
    assert (text, fell) == ("你好，我是小明。", False)


@pytest.mark.parametrize("out", ["今天天氣很好，我們去公園玩。", "", "Today is nice."])
def test_gemma_punct_falls_back_when_chars_change(out):
    orig = "今天天氣很好我們去公園"
    text, fell = cb.gemma_punct_result(orig, out)
    assert (text, fell) == (orig, True)


def test_fullwidth_keeps_decimal_and_english():
    assert cb.to_fullwidth_zh_punct("成長3.5倍,真的?") == "成長3.5倍，真的？"
    assert cb.to_fullwidth_zh_punct("It is 3.5, ok.") == "It is 3.5, ok."


def test_madlad_prefix():
    assert cb.madlad_prompt("你好", "en") == "<2en> 你好"
    assert cb.madlad_prompt("  Hello. ", "zh") == "<2zh> Hello."


def test_translategemma_prompt_format():
    p = cb.translategemma_prompt("Hello, how are you?", "en", "zh")
    assert p.startswith("You are a professional English (en) to Chinese (zh-TW) translator.")
    assert p.endswith("Please translate the following English text into Chinese:\n\n\nHello, how are you?")


def test_pctl():
    assert cb.pctl([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]) == 9
    assert cb.pctl([]) is None


def test_pack_outputs(tmp_path):
    out = tmp_path / "bench-out"
    out.mkdir()
    (out / "results.json").write_text("{}", "utf-8")
    log = tmp_path / "run.log"
    log.write_text("hello", "utf-8")
    tgz, sha = cb.pack_outputs(out, log)
    assert tgz == tmp_path / "bench-out.tar.gz"
    assert sha == hashlib.sha256(tgz.read_bytes()).hexdigest()
    with tarfile.open(tgz) as tf:
        names = tf.getnames()
    assert "bench-out/results.json" in names
    assert "bench-out-log/run.log" in names


def test_pack_outputs_without_log(tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    (out / "a.txt").write_text("x", "utf-8")
    tgz, _ = cb.pack_outputs(out, tmp_path / "missing.log")
    with tarfile.open(tgz) as tf:
        assert tf.getnames() == ["o", "o/a.txt"]


class _EnergyVAD:
    def probs(self, frames):
        return (np.abs(frames).mean(1) > 0.02).astype(np.float32)


class _FakeTr:
    name = "fake-mt"

    def translate(self, text, src, tgt, context=None):
        return ("translated " + text) if tgt == "en" else ("譯" + text)


def _longseg_bench(tmp_path):
    pytest.importorskip("jiwer")
    pytest.importorskip("opencc")
    pytest.importorskip("sacrebleu")
    import longseg

    sr = longseg.SR

    def tone(sec, f):
        return (0.3 * np.sin(2 * np.pi * f * np.arange(int(sec * sr)) / sr)).astype(np.float32)

    items = [{"audio": {"zh": tone(10, 200 + i), "en": tone(10, 300 + i)},
              "raw": {"zh": f"中文{i}", "en": f"english {i}"}} for i in range(14)]
    streams = {lang: longseg.build_streams(items, lang, 60.0, seed=1, n_streams=1) for lang in ("zh", "en")}
    a = cb.parse_args(["--smoke", "--out", str(tmp_path / "out")])
    return cb.Bench(a), streams


def test_longseg_stage_registered():
    a = cb.parse_args(["--smoke", "--out", "unused"])
    assert "longseg" in a.stages and a.stages[-1] == "longseg"
    assert a.longseg_streams == 1
    assert cb.parse_args(["--tiers", "cpu-low", "--out", "unused"]).longseg_streams == 4


def test_longseg_run_assembles_results_and_summary(tmp_path):
    b, streams = _longseg_bench(tmp_path)
    calls = []

    def asr_fn(audio, lang):
        calls.append(lang)
        return ("中文" if lang == "zh" else "english"), 0.2

    b.ls_run("cpu-low+quickmt", "cpu-low", streams, asr_fn, _FakeTr(), 6.0, {"model": "fake", "deviation": "測試"},
             vad=_EnergyVAD())
    r = b.results["longseg"]["cpu-low+quickmt"]
    assert r["status"] == "done" and r["max_segment_s"] == 6.0 and r["translator"] == "fake-mt"
    for d in ("zh-en", "en-zh"):
        assert r[d]["stats"]["n_segments"] > 0
        assert 0 < r[d]["stats"]["forced_ratio"] <= 1.0
        assert r[d]["doc_error"] is not None and r[d]["doc_error_numnorm"] is not None
        assert r[d]["comet"] is None and r[d]["n_pairs"] == len(streams[d[:2]][0].refs)
    assert r["zh-en"]["stats"]["total_s"]["p50"] >= 0.2
    recs = [json.loads(l) for l in b.spath.read_text("utf-8").splitlines()]
    assert {x["stage"] for x in recs} == {"longseg", "longseg_pair"}
    assert any(x["stage"] == "longseg" and x["dir"] == "zh-en" and x["src"].startswith("中文") for x in recs)

    n_asr = len(calls)
    b.ls_run("cpu-low+punct-xlmr+quickmt", "cpu-low", streams, asr_fn, _FakeTr(), 6.0, {},
             vad=_EnergyVAD(), punct=lambda t: (t + "。", False), langs=("zh",), cache={})
    p = b.results["longseg"]["cpu-low+punct-xlmr+quickmt"]
    assert p["punct"] and "zh-en" in p and "en-zh" not in p
    assert len(calls) > n_asr
    assert "。" in " ".join(h for _, h, _ in b.ls_pairs[("cpu-low+punct-xlmr+quickmt", "zh-en")])

    b.results["longseg"]["x+quickmt"] = {"status": "skipped", "reason": "沒有 CUDA"}
    text = cb.make_summary(b.results, b.spath)
    sec = text.split("## L.")[1]
    assert "cpu-low+quickmt" in sec and "punct-xlmr" in sec and "沒有 CUDA" in sec and "Colab" in sec
    row = next(l for l in sec.splitlines() if l.startswith("| cpu-low+quickmt"))
    assert row.count("|") == sec.splitlines()[4].count("|")


def test_longseg_asr_cache_shared_between_variants(tmp_path):
    b, streams = _longseg_bench(tmp_path)
    calls = []

    def asr_fn(audio, lang):
        calls.append(lang)
        return "中文", 0.1

    cache = {}
    b.ls_run("a", "s", streams, asr_fn, _FakeTr(), 6.0, {}, vad=_EnergyVAD(), langs=("zh",), cache=cache)
    n = len(calls)
    b.ls_run("b", "s", streams, asr_fn, _FakeTr(), 6.0, {}, vad=_EnergyVAD(), punct=lambda t: (t, False),
             langs=("zh",), cache=cache)
    assert len(calls) == n
