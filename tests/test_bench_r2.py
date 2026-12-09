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


# ---------------------------------------------------------------- 第二輪修正（fix1）----

@pytest.mark.parametrize("src,want", [
    ("3萬", "30000"),
    ("3萬5千", "35000"),
    ("2.5億", "250000000"),
    ("3.5萬", "35000"),
    ("100萬人", "1000000人"),
    ("百分之50", "50%"),
    ("百分之三點五", "3.5%"),
    ("百分之一百", "100%"),
    ("三萬五", "35000"),
    ("1億2千萬", "120000000"),
    ("三點一四", "3.14"),
    ("三點五", "3.5"),
    ("三十五", "35"),
    ("一百零五", "105"),
    ("一億兩千萬", "120000000"),
    ("二〇二四", "2024"),
    ("百分之十", "10%"),
    ("2024年", "2024年"),
    ("第3名", "第3名"),
])
def test_zh_numnorm_mixed_units(src, want):
    assert cb.zh_numnorm(src) == want


@pytest.mark.parametrize("src,want", [
    ("5 million people", "5000000 people"),
    ("1.5 billion", "1500000000"),
    ("2.5 Thousand", "2500"),
    ("a hundred and twenty", "120"),
    ("a thousand people", "1000 people"),
    ("fifty percent", "50%"),
    ("twenty twenty", "2020"),
    ("two thousand and five", "2005"),
    ("one hundred and five", "105"),
    ("a day", "a day"),
])
def test_en_numnorm_scales(src, want):
    assert cb.en_numnorm(src) == want


def test_numnorm_scoring_keeps_decimal_point_and_percent():
    pytest.importorskip("jiwer")
    pytest.importorskip("opencc")
    assert cb.asr_error("zh", "三點五", "三十五", True) > 0
    assert cb.asr_error("zh", "三點五", "3.5", True) == 0
    assert cb.asr_error("zh", "百分之五十", "50", True) > 0
    assert cb.asr_error("zh", "百分之五十", "50%", True) == 0
    assert cb.asr_error("zh", "3萬5千人", "三萬五千人", True) == 0
    assert cb.asr_error("en", "fifty percent", "50", True) > 0
    assert cb.asr_error("en", "fifty percent", "50%", True) == 0
    assert cb.asr_error("en", "three point five", "35", True) > 0
    assert cb.asr_error("en", "three point five", "3.5", True) == 0
    assert cb.asr_error("en", "five million people", "5,000,000 people", True) == 0
    assert cb.asr_error("zh", "他有二十三歲。", "他有23歲", True) == 0  # 句末標點仍會被去掉


def test_health_verdict_and_records():
    recs = [{"dir": "zh", "hyp": "好"}] * 8 + [{"dir": "zh", "hyp": "", }] + [
        {"dir": "zh", "hyp": "", "error": "x", "timeout": True}]
    h = cb.health_of(recs)["zh"]
    assert h == {"attempts": 10, "ok": 8, "empty": 1, "errors": 1, "timeouts": 1}
    assert cb.health_verdict({"zh": h}) is None  # 剛好 80%
    h2 = {"attempts": 10, "ok": 7, "empty": 1, "errors": 2, "timeouts": 0}
    assert "zh 成功率 7/10" in cb.health_verdict({"zh": h2, "en": cb.new_health()})
    assert cb.health_verdict({"zh": cb.new_health()}) is None
    m = cb.apply_health({"status": "done"}, {"en": h2})
    assert m["status"] == "error" and "低於 80%" in m["reason"]


def test_is_timeout_and_failure_latency():
    import socket
    import urllib.error
    assert cb.is_timeout(TimeoutError()) and cb.is_timeout(socket.timeout())
    assert cb.is_timeout(urllib.error.URLError(TimeoutError("t")))
    assert not cb.is_timeout(ValueError("timeout"))
    assert cb.latency_for_failure(TimeoutError(), 3.2, 60) == 60.0
    assert cb.latency_for_failure(TimeoutError(), 3.2, None) == 3.2
    assert cb.latency_for_failure(ValueError("x"), 0.4, 60) == 0.4


class _Items:
    @staticmethod
    def make(n, tmp_path, argv=()):
        a = cb.parse_args(["--smoke", "--out", str(tmp_path / "out"), *argv])
        b = cb.Bench(a)
        b.items = [{"id": str(i), "raw": {"zh": f"中文句子{i}", "en": f"english sentence {i}"},
                    "zh_trad": f"中文句子{i}"} for i in range(n)]
        return b


class _FlakyTr:
    name = "flaky"

    def __init__(self, fail_tgt=None, exc=None, empty_tgt=None):
        self.fail_tgt, self.exc, self.empty_tgt, self.timeout, self.calls = fail_tgt, exc, empty_tgt, 7.5, []

    def translate(self, text, src, tgt, context=None):
        self.calls.append((text, src, tgt))
        if tgt == self.fail_tgt:
            raise self.exc or RuntimeError("boom")
        return "" if tgt == self.empty_tgt else f"[{tgt}]{text}"


def test_translate_all_counts_errors_empty_and_keeps_failed_latency(tmp_path):
    b = _Items.make(5, tmp_path)
    tr = _FlakyTr(fail_tgt="zh", exc=TimeoutError("slow"))
    pairs = [("hello", "en", "zh", "1"), ("", "en", "zh", "2"), ("你好", "zh", "en", "3")]
    hyps, secs, h = b.translate_all(tr, pairs)
    assert hyps == ["", "", "[en]你好"]
    assert (h["attempts"], h["ok"], h["errors"], h["timeouts"], h["empty_input"]) == (2, 1, 1, 1, 1)
    assert 7.5 in secs and len(secs) == 2  # 逾時句以逾時秒數計入
    assert tr.calls[:2] == [("你好，今天天氣很好。", "zh", "en"), ("Hello, the weather is nice today.", "en", "zh")] \
        or {c[:3] for c in tr.calls[:2]} == {("你好，今天天氣很好。", "zh", "en"), ("Hello, the weather is nice today.", "en", "zh")}
    _, _, h2 = b.translate_all(_FlakyTr(empty_tgt="en"), [("你好", "zh", "en", "1")])
    assert h2["empty"] == 1 and h2["ok"] == 0


def test_translate_warmup_is_per_direction_and_untimed(tmp_path):
    b = _Items.make(3, tmp_path)
    tr = _FlakyTr()
    _, secs, h = b.translate_all(tr, [("a", "en", "zh", "1"), ("b", "en", "zh", "2")])
    assert len(tr.calls) == 3 and len(secs) == 2 and h["ok"] == 2  # 1 次暖機（en→zh）＋2 句
    assert tr.calls[0][0] == cb.WARMUP_TEXT["en"]


def test_mt_system_error_when_a_direction_is_below_80_percent(tmp_path):
    pytest.importorskip("sacrebleu")
    pytest.importorskip("jiwer")
    b = _Items.make(10, tmp_path)
    b.mt_system("flaky", _FlakyTr(fail_tgt="zh", exc=TimeoutError("slow")))
    m = b.results["mt"]["flaky"]
    assert m["status"] == "error" and "en-zh 成功率 0/10" in m["reason"]
    assert m["en-zh"]["health"]["timeouts"] == 10 and m["zh-en"]["health"]["ok"] == 10
    assert m["en-zh"]["p90_sec"] == 7.5 and m["p90_sec"] == 7.5  # 逾時計入延遲
    b.mt_system("ok", _FlakyTr())
    assert b.results["mt"]["ok"]["status"] == "done"
    text = cb.make_summary(b.results, b.spath)
    assert "錯誤／空輸出" in text and "error：低於 80%" in text


def test_asr_metrics_health_marks_error(tmp_path):
    pytest.importorskip("jiwer")
    pytest.importorskip("opencc")
    its = [{"id": str(i), "raw": {"zh": "你好嗎", "en": "how are you"}} for i in range(10)]
    recs = []
    for lang, good in (("zh", "你好嗎"), ("en", "how are you")):
        for i, it in enumerate(its):
            if i < 3:
                recs.append(cb.asr_rec("x", lang, it, "", "", None, None, 0.9, error="boom", timeout=i == 0))
            else:
                recs.append(cb.asr_rec("x", lang, it, good, good, None, lang, 0.5))
    m = cb.asr_metrics(recs)
    assert m["status"] == "error" and m["health"]["zh"]["timeouts"] == 1
    assert m["zh"]["p90_sec"] == 0.9  # 失敗句的耗時也進延遲統計


def test_best_combo_skip_reason_names_missing_comet():
    res = {"mt": {"ollama:a": {"status": "done", "zh-en": {"comet": None}, "en-zh": {"comet": None}}}}
    tiers = ["nvidia-high"]
    assert "--no-comet" in cb.best_combo_skip_reason(res, False, None, tiers)
    assert "COMET 無法使用：ImportError" in cb.best_combo_skip_reason(res, True, "ImportError: x", tiers)
    assert "沒有 COMET 分數" in cb.best_combo_skip_reason(res, True, None, tiers)
    assert "nvidia-high" in cb.best_combo_skip_reason(res, True, None, ["cpu-low"])
    assert "沒有完成" in cb.best_combo_skip_reason({"mt": {}}, True, None, tiers)
    res["mt"]["ollama:a"] = {"status": "done", "zh-en": {"comet": 0.8}, "en-zh": {"comet": 0.8}}
    assert cb.best_combo_skip_reason(res, True, None, tiers) is None


def test_best_combo_writes_visible_skip_row(tmp_path):
    b = _Items.make(2, tmp_path)
    b.use_comet = False
    b.a.tiers = ["nvidia-high"]
    d = {"bleu": 1.0, "chrf": 1.0, "chrf_numnorm": 1.0, "comet": None}
    b.results["mt"]["ollama:x"] = {"status": "done", "zh-en": d, "en-zh": d, "median_sec": 0.1}
    b.best_combo()
    assert b.results["e2e"]["best-combo"]["status"] == "skipped"
    assert "--no-comet" in b.results["e2e"]["best-combo"]["reason"]
    assert "--no-comet" in cb.make_summary(b.results, b.spath)


def test_parse_ollama_ps_and_idle_confirmation():
    ps = "NAME  ID  SIZE  PROCESSOR  UNTIL\ngemma3:4b  abc  4 GB  100% GPU  4 minutes from now\n"
    assert cb.parse_ollama_ps(ps) == ["gemma3:4b"]
    assert cb.parse_ollama_ps("NAME ID SIZE PROCESSOR UNTIL\n") == [] and cb.parse_ollama_ps("") == []
    state, stopped = {"loaded": ["m1"]}, []

    def stop(m):
        stopped.append(m)
        state["loaded"] = []

    ok, left = cb.confirm_ollama_idle(lambda: list(state["loaded"]), stop, sleep=lambda s: None)
    assert ok and left == [] and stopped == ["m1"]
    ok, left = cb.confirm_ollama_idle(lambda: ["stuck"], lambda m: None, sleep=lambda s: None, tries=2)
    assert not ok and left == ["stuck"]


def test_comet_deferred_when_ollama_still_resident(monkeypatch):
    pytest.importorskip("sacrebleu")
    monkeypatch.setattr(cb, "_comet", None)
    monkeypatch.setattr(cb, "_comet_failed", None)
    monkeypatch.setattr(cb.shutil, "which", lambda n: "ollama")
    monkeypatch.setattr(cb, "ollama_up", lambda: True)
    monkeypatch.setattr(cb, "ollama_ps", lambda: ["gemma3:12b"])
    monkeypatch.setattr(cb, "stop_ollama", lambda m: None)
    monkeypatch.setattr(cb.time, "sleep", lambda s: None)
    res, _ = cb.score_mt(["你好"], ["hello"], ["hello"], "en", True, False)
    assert res["comet"] is None and "Ollama 仍有常駐模型" in res["comet_note"] and "gemma3:12b" in res["comet_note"]
    assert cb._comet_failed is None  # 只是延後，不是永久失敗


def test_build_ollama_unloads_when_warmup_fails(monkeypatch):
    stopped = []

    class Boom:
        def __init__(self, model, url, timeout=8.0):
            self.timeout = timeout

        def translate(self, *a):
            assert self.timeout == 600
            raise TimeoutError("load")

    monkeypatch.setattr(cb, "ollama_cls", lambda: {"base": Boom, "translategemma": Boom, "punct": Boom})
    monkeypatch.setattr(cb, "ollama_cli", lambda *a, **k: cb.subprocess.CompletedProcess(a, 0, "", ""))
    monkeypatch.setattr(cb, "stop_ollama", lambda m: stopped.append(m))
    tr, why = cb.build_ollama("gemma4:e4b")
    assert tr is None and "暖機失敗" in why and stopped == ["gemma4:e4b"]


def test_strip_punct_input_and_gemma_casefold():
    assert cb.strip_punct_input("你好，世界。今天 3.5, ok?") == "你好世界今天 3.5 ok"
    assert cb.strip_punct_input("") == ""
    text, fell = cb.gemma_punct_result("Hello 你好世界", "hello, 你好世界。")
    assert (text, fell) == ("Hello，你好世界。", False)  # casefold 比對，輸出保留原 hyp 大小寫
    text, fell = cb.gemma_punct_result("Hello 世界", "Goodbye, 世界。")
    assert (text, fell) == ("Hello 世界", True)


def _punct_bench(tmp_path, n=12):
    b = _Items.make(n, tmp_path)
    src = {}
    for i, it in enumerate(b.items):
        hyp = "" if i == 1 else f"中文，句子{i}。"
        src[("zh", it["id"])] = cb.asr_rec("src", "zh", it, hyp, hyp, None, "zh", 0.3)
        src[("en", it["id"])] = cb.asr_rec("src", "en", it, "english", "english", None, "en", 0.3)
    b.asr_out["src"] = src
    return b


def test_run_punct_stats_cer_denominator_and_errors(tmp_path):
    pytest.importorskip("jiwer")
    pytest.importorskip("opencc")
    b = _punct_bench(tmp_path)
    seen = []

    def apply(t):
        seen.append(t)
        if t == "你好":
            return t, False
        if t.endswith("3"):
            raise RuntimeError("boom")
        if t.endswith("5"):
            return t, True
        return t + "。", False

    b.run_punct("src+punct-fake", "src", apply)
    m = b.results["punct"]["src+punct-fake"]
    assert all("，" not in t and "。" not in t for t in seen)  # 輸入已去標點
    assert m["status"] == "done" and m["n"] == 11 and m["errors"] == 1
    assert m["fallback_to_original"] == 1 and m["fallback_rate"] == round(1 / 11, 4)
    assert m["punct_rate_n"] == 9 and m["punct_rate_after"] == 1.0  # 不含退回句、錯誤句、空輸出
    recs = [json.loads(l) for l in b.spath.read_text("utf-8").splitlines()]
    zh = [r for r in recs if r["stage"] == "punct" and r["dir"] == "zh"]
    assert len(zh) == 12 and next(r for r in zh if r["src"].endswith("3"))["error"].startswith("RuntimeError")
    want = cb.asr_corpus("zh", [r["ref"] for r in zh], [r["hyp"] for r in zh])
    assert m["cer"] == round(want, 4)


def test_run_punct_error_status_below_80_and_partial_samples(tmp_path):
    pytest.importorskip("jiwer")
    pytest.importorskip("opencc")
    b = _punct_bench(tmp_path, 6)

    def fail(t):
        if t == "你好":
            return t, False
        raise RuntimeError("x")

    b.run_punct("src+punct-bad", "src", fail)
    assert b.results["punct"]["src+punct-bad"]["status"] == "error"

    class Stop(BaseException):
        pass

    n = {"c": 0}

    def interrupt(t):
        n["c"] += 1
        if n["c"] == 4:
            raise Stop()
        return t, False

    with pytest.raises(Stop):
        b.run_punct("src+punct-int", "src", interrupt)
    recs = [json.loads(l) for l in b.spath.read_text("utf-8").splitlines()]
    assert len([r for r in recs if r["system"] == "src+punct-int"]) == 3  # 例外前已完成的句子仍寫出
    assert len([r for r in recs if r["system"] == "src+punct-bad"]) == 12  # 重跑才會被取代，不重複


def test_drop_samples_prevents_duplicates(tmp_path):
    b = _Items.make(2, tmp_path)
    b.add_samples([{"stage": "asr", "system": "a", "dir": "zh", "id": "1"},
                   {"stage": "asr", "system": "b", "dir": "zh", "id": "1"}])
    b.drop_samples("asr", "a")
    assert [json.loads(l)["system"] for l in b.spath.read_text("utf-8").splitlines()] == ["b"]


def test_read_samples_skips_truncated_last_line(tmp_path, capsys):
    p = tmp_path / "s.jsonl"
    p.write_text('{"stage": "asr", "id": "1"}\n{"stage": "asr", "id": "2"}\n{"stage": "as', "utf-8")
    assert [r["id"] for r in cb.read_samples(p)] == ["1", "2"]
    assert "無法解析" in capsys.readouterr().out


def test_resume_survives_truncated_samples_and_repairs_file(tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "results.json").write_text(json.dumps({"env": {}, "asr": {"x": {"status": "done"}}, "punct": {}, "mt": {},
                                                  "e2e": {}}), "utf-8")
    rec = {"stage": "asr", "system": "x", "dir": "zh", "id": "1", "hyp": "好"}
    (out / "samples.jsonl").write_text(json.dumps(rec) + '\n{"stage": "asr", "sys', "utf-8")
    b = cb.Bench(cb.parse_args(["--smoke", "--resume", "--out", str(out)]))
    assert list(b.asr_out["x"]) == [("zh", "1")]
    assert (out / "samples.jsonl").read_text("utf-8").endswith("\n")
    b.add_samples([{**rec, "id": "2"}])
    assert len(cb.read_samples(out / "samples.jsonl")) == 2  # 之後的附加沒有接在半行後面


def test_asr_complete_and_ensure_asr_reruns_incomplete(tmp_path):
    ids = ["1", "2"]
    full = {(l, i) for l in ("zh", "en") for i in ids}
    assert cb.asr_complete(full, ids) and not cb.asr_complete(full - {("en", "2")}, ids)
    b = _Items.make(2, tmp_path)
    b.items = [{"id": i} for i in ids]
    b.results["asr"]["t"] = {"status": "done"}
    b.asr_out["t"] = {k: {} for k in full - {("en", "2")}}
    assert not b.asr_ok("t")
    calls = []

    def fake_asr_tier(tier):
        calls.append(tier)
        b.asr_out[tier] = {k: {} for k in full}

    b.asr_tier = fake_asr_tier
    assert b.ensure_asr("t") and calls == ["t"]
    assert b.ensure_asr("t") and calls == ["t"]  # 完整後不再重跑
    b.results["asr"]["t"] = {"status": "error", "reason": "x"}
    assert not b.asr_ok("t")


def test_restat_uses_nearest_rank_not_interpolation():
    raw = {"asr_s": [0.1, 0.2, 0.3, 0.4], "mt_s": [0.0, 0.0, 0.0, 0.0], "durs": [1, 2, 3, 4], "forced": [0] * 4}
    old = {"total_s": {"p50": float(np.percentile(raw["asr_s"], 50))}, "over_limit_ratio": 0.0}
    assert old["total_s"]["p50"] == 0.25
    s = cb.restat(old, raw)
    assert s["total_s"]["p50"] == 0.2 and s["total_s"]["p90"] == 0.4 and s["over_limit_ratio"] == 0.0
    assert s["seg_len_s"]["p90"] == 4 and "nearest-rank" in s["pctl_method"]


def test_longseg_stats_use_colab_pctl(tmp_path):
    b, streams = _longseg_bench(tmp_path)
    b.ls_run("k", "s", streams, lambda a, l: ("中文" if l == "zh" else "english", 0.2), _FakeTr(), 6.0, {},
             vad=_EnergyVAD())
    assert "nearest-rank" in b.results["longseg"]["k"]["zh-en"]["stats"]["pctl_method"]


def test_is_access_error_uses_type_and_status_code_not_text():
    class Resp:
        def __init__(self, c):
            self.status_code = c

    class HttpErr(Exception):
        def __init__(self, c):
            super().__init__("boom")
            self.response = Resp(c)

    assert cb.is_access_error(HttpErr(401)) and cb.is_access_error(HttpErr(403))
    assert not cb.is_access_error(HttpErr(500)) and not cb.is_access_error(HttpErr(404))
    assert not cb.is_access_error(RuntimeError("HTTP 401 in the message, 403 too"))
    assert not cb.is_access_error(ValueError("path /tmp/x401y"))
    errors = pytest.importorskip("huggingface_hub.errors")
    for cls in (errors.GatedRepoError, errors.RepositoryNotFoundError):
        assert cb.is_access_error(cls.__new__(cls))


def test_hf_snapshot_patterns_exclude_heavy_files():
    kw = cb.hf_download_kwargs(None)
    for pat in ("*.nemo", "*.py", "*.png", "*.onnx", "original/*"):
        assert pat in kw["ignore_patterns"]
    assert cb.hf_download_kwargs(("a.json",)) == {"allow_patterns": ["a.json"]}


def test_dtype_choice_and_decode_type_check():
    assert cb.pick_dtype_name(7) == "float16" and cb.pick_dtype_name(8) == "bfloat16" \
        and cb.pick_dtype_name(9) == "bfloat16"
    assert cb.as_text("你好") == "你好" and cb.as_text(["a", "b"]) == "a"
    with pytest.raises(TypeError):
        cb.as_text(None)
    with pytest.raises(TypeError):
        cb.as_text(123)


@pytest.mark.parametrize("ver,ok", [("4.9.1", True), ("4.10.0", True), ("5.0", True), ("4.9.0", False),
                                    ("4.5.0", False), (None, False), ("", False)])
def test_ct2_version_ok(ver, ok):
    assert cb.ct2_version_ok(ver) is ok


def test_madlad_sanity_output_checks():
    assert cb.check_sanity_output("Hello", "你好", "zh") is None
    assert cb.check_sanity_output("你好", "Hello", "en") is None
    assert cb.check_sanity_output("Hello", "", "zh") == "輸出為空"
    assert cb.check_sanity_output("Hello", "Hello", "zh") == "輸出與輸入相同"
    assert "不含中文" in cb.check_sanity_output("Hello", "Bonjour", "zh")
    assert "不含英文" in cb.check_sanity_output("你好", "こんにちは", "en")
    assert sum(1 for s, _, _ in cb.MADLAD_SANITY if s == "en") == 3 and len(cb.MADLAD_SANITY) == 6


def _convert_bench(tmp_path, monkeypatch, ver="4.9.1", ram=32.0):
    b = _Items.make(2, tmp_path, ["--cache", str(tmp_path / "cache")])
    b.a.mt_extra = ["madlad400-3b-mt"]
    monkeypatch.setattr(cb, "ct2_version", lambda: ver)
    monkeypatch.setattr(cb, "available_ram_gib", lambda: ram)
    return b


def test_madlad_convert_old_ctranslate2_is_error_with_pr_reference(tmp_path, monkeypatch):
    b = _convert_bench(tmp_path, monkeypatch, ver="4.6.0")
    b.madlad_convert_stage()
    r = b.results["convert"]["madlad400-3b-mt"]
    assert r["status"] == "error" and "2161" in r["reason"] and r["ctranslate2"] == "4.6.0"


def test_madlad_convert_low_ram_is_skipped_with_reason(tmp_path, monkeypatch):
    b = _convert_bench(tmp_path, monkeypatch, ram=12.0)
    monkeypatch.setattr(b, "convert_madlad", lambda *a: pytest.fail("RAM 不足不應轉檔"))
    b.madlad_convert_stage()
    r = b.results["convert"]["madlad400-3b-mt"]
    assert r["status"] == "skipped" and "高 RAM" in r["reason"] and r["available_ram_gib"] == 12.0


def test_madlad_convert_success_and_sanity_failure(tmp_path, monkeypatch):
    b = _convert_bench(tmp_path, monkeypatch)
    calls = {}

    def fake_convert(src, quant, dest):
        calls["quant"] = quant
        dest.mkdir(parents=True)
        (dest / "model.bin").write_bytes(b"x")
        return dest

    monkeypatch.setattr(cb, "hf_snapshot", lambda *a, **k: tmp_path)
    monkeypatch.setattr(b, "convert_madlad", fake_convert)
    monkeypatch.setattr(b, "madlad_sanity", lambda *a: [])
    b.madlad_convert_stage()
    r = b.results["convert"]["madlad400-3b-mt"]
    assert r["status"] == "done" and calls["quant"] == "int8" and (Path(r["ct2_dir"]) / "model.bin").is_file()
    assert len(r["sanity"]) == 6

    b2 = _convert_bench(tmp_path / "second", monkeypatch)
    monkeypatch.setattr(b2, "convert_madlad", fake_convert)
    monkeypatch.setattr(b2, "madlad_sanity", lambda *a: ["en->zh「x」→「」：輸出為空"])
    b2.madlad_convert_stage()
    r2 = b2.results["convert"]["madlad400-3b-mt"]
    assert r2["status"] == "error" and "sanity 不通過" in r2["reason"]
    assert not (Path(r2["ct2_dir"]) / "model.bin").exists()  # 壞的轉檔結果改名，不會被 MT 端載入


def test_madlad_stage_releases_comet_and_requires_converted_dir(tmp_path, monkeypatch):
    b = _convert_bench(tmp_path, monkeypatch)
    released = []
    monkeypatch.setattr(cb, "release_comet", lambda: released.append(1))
    b.madlad_stage()
    m = b.results["mt"]["madlad400-3b-mt"]
    assert released and m["status"] == "skipped" and "madlad-convert" in m["reason"]
    b.results["convert"]["madlad400-3b-mt"] = {"status": "error", "reason": "ctranslate2 太舊"}
    b.results["mt"].clear()
    b.madlad_stage()
    assert "ctranslate2 太舊" in b.results["mt"]["madlad400-3b-mt"]["reason"]


def test_madlad_stage_loads_only_converted_dir(tmp_path, monkeypatch):
    b = _convert_bench(tmp_path, monkeypatch)
    ct2 = tmp_path / "ct2dir"
    ct2.mkdir()
    (ct2 / "model.bin").write_bytes(b"x")
    b.results["convert"]["madlad400-3b-mt"] = {"status": "done", "ct2_dir": str(ct2)}
    seen = {}

    class FakeMadlad:
        name = "madlad400-3b-mt"

        def __init__(self, d, spm, dev, quant):
            seen.update(d=d, spm=spm, quant=quant)

        def close(self):
            pass

    monkeypatch.setattr(cb, "MadladTranslator", FakeMadlad)
    monkeypatch.setattr(cb, "hf_snapshot", lambda *a, **k: pytest.fail("MT 端不該下載"))
    monkeypatch.setattr(b, "mt_system", lambda name, tr: b.results["mt"].__setitem__(name, {"status": "done"}))
    b.madlad_stage()
    assert seen["d"] == ct2 and seen["spm"] == ct2 / "spiece.model"
    assert b.results["mt"]["madlad400-3b-mt"]["status"] == "done"


def test_stage_list_includes_madlad_convert_and_split_requirements():
    a = cb.parse_args(["--stages", "asr2,madlad-convert", "--tiers", "", "--out", "unused"])
    assert a.stages == ["asr2", "madlad-convert"] and a.tiers == []
    assert "madlad-convert" in cb.parse_args(["--out", "unused"]).stages
    root = Path(__file__).resolve().parents[1] / "bench"
    def reqs(name):
        return [l.strip() for l in (root / name).read_text("utf-8").splitlines() if l.strip() and not l.startswith("#")]

    base, comet, asr2 = reqs("requirements-bench.txt"), reqs("requirements-comet.txt"), reqs("requirements-asr2.txt")
    assert "ctranslate2>=4.9.1" in base and not any(r.startswith(("unbabel-comet", "transformers", "torch")) for r in base)
    assert comet == ["unbabel-comet>=2.2.2"]
    assert "transformers>=5.13" in asr2 and not any(r.startswith("unbabel-comet") for r in asr2)


def test_summary_reports_convert_section_and_comet_reason(tmp_path):
    b = _Items.make(2, tmp_path)
    b.results["env"] = {"comet": None, "n": 2}
    b.results["convert"]["madlad400-3b-mt"] = {"status": "skipped", "reason": "轉檔需高 RAM 執行階段",
                                               "quantization": "int8", "ctranslate2": "4.9.1"}
    text = cb.make_summary(b.results, b.spath)
    assert "## M. madlad 轉檔" in text and "高 RAM" in text and "COMET 未計算" in text
