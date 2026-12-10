import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))

import device_speed as D  # noqa: E402
import longseg as L  # noqa: E402

SR = L.SR


def raw(asr, mt, n_empty=0):
    n = len(asr)
    return {"asr_s": asr, "mt_s": mt, "durs": [7.0] * n, "forced": [False] * n, "n_empty": n_empty}


def lang_res(lang, r):
    return {"lang": lang, "tgt": "en" if lang == "zh" else "zh", "stats": D.stats_of(r), "_raw": r, "audio_s": 60.0,
            "doc_error": 0.1, "doc_error_metric": "CER", "repeats": [D.stats_of(r)["total_s"]]}


def host():
    return {"host": "h", "cpu": "c", "physical_cores": 4, "logical_cores": 8, "ram_gb": 16, "gpus": [], "os": "w", "python": "3"}


class Args:
    tier = None
    repeat = 1
    n_streams = 2


class P:
    asr_model, asr_device, max_segment_s, beam_final = "whisper-tiny", "cpu", 8.0, 2
    asr_compute_type, cpu_threads, partial_interval_s, partial_model = "int8", 0, 0.0, ""


def test_overall_requires_both_languages():
    zh = lang_res("zh", raw([0.5] * 10, [0.1] * 10))
    en = lang_res("en", raw([1.4] * 10, [0.3] * 8 + [0.6] * 2))  # 總延遲 p90 1.7 > 1.5
    ov = D.overall_verdict([zh, en], {})
    assert not ov["pass"] and zh["stats"]["pass"] and not en["stats"]["pass"]
    assert any(w.startswith("en：") for w in ov["fail_reasons"])
    assert D.overall_verdict([zh], {})["pass"]
    assert not D.overall_verdict([zh], {"en": "x"})["pass"]


def test_merged_numbers_do_not_hide_slow_language():
    fast = lang_res("zh", raw([0.2] * 90, [0.05] * 90))
    slow = lang_res("en", raw([2.0] * 10, [0.3] * 10))
    pooled = D.stats_of(D.pool_raws([fast["_raw"], slow["_raw"]]))
    assert pooled["pass"]  # 合併後 p90 正好沒事
    assert not D.overall_verdict([fast, slow], {})["pass"]


def test_render_md_handles_none_and_levels():
    r = lang_res("zh", raw([0.5, 0.2], [None, None], n_empty=0))
    res = D.assemble(Args, P, host(), None, "none", [r], {}, {"zh": [1]})
    md = D.render_md(res)
    assert "達標" in md and "嚴格達標" in md and "partial" in md and "-" in md
    cfg = res["config"]
    assert cfg["beam"] == 2 and cfg["compute_type"] == "int8" and "cpu_threads" in cfg and "partial_interval_s" in cfg
    json.dumps(res, ensure_ascii=False)
    empty = D.render_md({"status": "incomplete", "reason": "沒切出段", "host": {}, "config": {}})
    assert "未完成" in empty and "沒切出段" in empty


def test_assemble_incomplete_when_nothing_measured():
    res = D.assemble(Args, P, host(), None, "none", [], {"zh": "湊不出串流"}, {})
    assert res["status"] == "incomplete" and not res["pass"] and "湊不出串流" in res["reason"]
    assert "未完成" in D.render_md(res)


def test_write_outputs_incomplete(tmp_path):
    res = D.assemble(Args, P, host(), None, "none", [], {"zh": "x"}, {})
    D.write_outputs(res, tmp_path)
    assert json.loads((tmp_path / "device_speed.json").read_text("utf-8"))["status"] == "incomplete"
    assert (tmp_path / "device_speed.md").exists()


def test_parse_args_rejects_empty_lang():
    with pytest.raises(SystemExit):
        D.parse_args(["--asr", "whisper-tiny", "--device", "cpu", "--lang", ""])
    with pytest.raises(SystemExit):
        D.parse_args(["--lang", "fr"])
    a = D.parse_args(["--repeat", "3", "--beam", "2"])
    assert a.repeat == 3 and a.beam == 2


class EnergyVAD:
    def probs(self, frames):
        return (np.abs(frames).mean(1) > 0.02).astype(np.float32)


def test_measure_lang_silent_warmup_returns_none_and_repeat():
    silent = L.Stream("zh", np.zeros(SR * 10, np.float32), [])
    assert D.measure_lang("zh", [silent], lambda a: ("x", 0.1), None, P, EnergyVAD(), 1) is None

    t = np.arange(SR * 5) / SR
    tone = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    gap = np.zeros(SR, np.float32)
    st = L.Stream("zh", np.concatenate([gap, tone, gap, tone, gap]), [L.RefSentence(1, 6, "中", "中", "a")] * 2)
    r = D.measure_lang("zh", [st], lambda a: ("中文", 0.2), lambda t: ("en", 0.1), P, EnergyVAD(), 3)
    assert len(r["repeats"]) == 3 and r["stats"]["n_segments"] == 3 * r["_raw"]["asr_s"].__len__() // 3
    assert r["stats"]["pass"]


def test_default_beam_from_profiles():
    assert D.default_beam("whisper-large-v3-turbo") == 3
    assert D.default_beam("ov-whisper-small") == 1
    assert D.default_beam("whisper-tiny") == 1
    assert D.default_beam("breeze-asr-25") == 5


def test_lang_counts():
    assert D.lang_counts(1, ["zh", "en"]) == {"zh": 1, "en": 0}
    assert D.lang_counts(4, ["zh", "en"]) == {"zh": 2, "en": 2}


class FakeResult:
    def __init__(self, language, text="hi", seconds=0.1):
        self.text, self.language, self.seconds = text, language, seconds
        self.no_speech_prob = self.avg_logprob = None


class FakeASR:
    def __init__(self, langs):
        self.langs, self.calls, self.seen = list(langs), 0, []

    def transcribe(self, audio, language=None, prompt=None, final=True):
        self.seen.append((language, final))
        return FakeResult(language or self.langs.pop(0))


def test_make_fns_language_modes_and_stats():
    asr = FakeASR(["zh", "en", "ja"])
    ls = D.new_lang_stats()
    fn, _ = D.make_fns(asr, None, "zh", "en", "auto", ls)
    for _ in range(3):
        fn(np.zeros(10, np.float32))
    assert [x[0] for x in asr.seen] == [None] * 3 and all(x[1] for x in asr.seen)
    assert ls["detected"] == {"zh": 1, "en": 1, "other": 1}
    asr2 = FakeASR([])
    fn2, _ = D.make_fns(asr2, None, "en", "zh", "fixed")
    fn2(np.zeros(10, np.float32))
    assert asr2.seen == [("en", True)]


def test_instrument_engine_calls_counts_reruns():
    class OV:
        def _generate(self, a, lang, prompt):
            return lang

        def transcribe(self, a, language=None, prompt=None, final=True):
            self._generate(a, language, prompt)
            if language is None:
                self._generate(a, "zh", prompt)
            return FakeResult("zh")

    class FW:
        class model:
            @staticmethod
            def transcribe(*a, **k):
                return 1

    ov = OV()
    c = D.instrument_engine_calls(ov)
    ls = D.new_lang_stats()
    fn, _ = D.make_fns(ov, None, "zh", "en", "auto", ls)
    fn(np.zeros(10, np.float32))
    fn(np.zeros(10, np.float32))
    st = D.finish_lang_stats(ls, c, "auto")
    assert st["reruns"] == 2 and st["rerun_ratio"] == 1.0
    fw = FW()
    c2 = D.instrument_engine_calls(fw)
    fw.model.transcribe()
    assert c2["calls"] == 1
    assert D.instrument_engine_calls(object()).get("unsupported")


def test_parse_args_new_options():
    a = D.parse_args([])
    assert a.language == "auto" and not a.with_partial and a.mt_threads == 2 and a.tag == ""
    assert D.seg_overrides(a) == {}
    a = D.parse_args(["--language", "fixed", "--with-partial", "--mt-threads", "4", "--tag", "x",
                      "--seg-cut-search-s", "3.5", "--seg-end-silence-s", "0.3", "--seg-cut-min-gap-frames", "2"])
    assert a.language == "fixed" and a.with_partial and a.mt_threads == 4 and a.tag == "x"
    assert D.seg_overrides(a) == {"cut_search_s": 3.5, "end_silence_s": 0.3, "cut_min_gap_frames": 2}
    with pytest.raises(SystemExit):
        D.parse_args(["--mt-threads", "0"])
    with pytest.raises(SystemExit):
        D.parse_args(["--language", "zh"])
    assert a.partial_device is None and a.partial_interval_s is None
    a = D.parse_args(["--with-partial", "--partial-device", "CPU", "--partial-interval-s", "0.8"])
    assert a.partial_device == "CPU" and a.partial_interval_s == 0.8
    assert D.parse_args(["--partial-model", "ov-whisper-base"]).partial_model == "ov-whisper-base"


def tone_stream():
    t = np.arange(SR * 5) / SR
    tone = (0.3 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    gap = np.zeros(SR, np.float32)
    return L.Stream("zh", np.concatenate([gap, tone, gap, tone, gap]), [L.RefSentence(1, 6, "中", "中", "a")] * 2)


def test_seg_overrides_reach_segmenter_and_config():
    from livesub.core.segmenter import SegmenterConfig

    seen = []

    class SpyVAD(EnergyVAD):
        pass

    cfg = SegmenterConfig(**D.seg_overrides(D.parse_args(["--seg-end-silence-s", "0.2"])))
    segs = L.segment_stream(tone_stream().audio, 8.0, SpyVAD(), cfg)
    assert len(segs) == 2 and cfg.end_silence_s == 0.2
    d = D.seg_config_dict(P, {"end_silence_s": 0.2})
    assert d["end_silence_s"] == 0.2 and d["max_segment_s"] == 8.0 and d["overrides"] == {"end_silence_s": 0.2}


def test_partial_sim_runs_during_final_and_records():
    import time as _t

    calls = []

    def pfn(audio):
        calls.append(len(audio))
        _t.sleep(0.01)
        return "x", 0.01

    sim = D.PartialSim(pfn, interval_s=0.02)
    segs = [L.Seg(np.zeros(1), 0.0, 1.0, False), L.Seg(np.zeros(1), 0.5, 4.0, False)]
    audio = np.zeros(SR * 5, np.float32)
    with sim.during(audio, segs, 0):
        _t.sleep(0.3)
    assert len(sim.latencies) >= 3 and sim.n_overlapped == 1
    assert all(n >= 0.4 * SR for n in calls) and calls == sorted(calls)
    n = len(sim.latencies)
    with sim.during(audio, segs, 1):  # 最後一段沒有下一段
        _t.sleep(0.05)
    assert len(sim.latencies) == n and sim.n_overlapped == 1
    st = sim.stats()
    assert st["n_partials"] == n and st["latency_s"]["p50"] == 0.01


def test_measure_lang_with_partial_and_assemble():
    sim = D.PartialSim(lambda a: ("p", 0.05), interval_s=0.01)
    r = D.measure_lang("zh", [tone_stream()], lambda a: ("中文", 0.2), lambda t: ("en", 0.1), P, EnergyVAD(), 1,
                       partial=sim)
    assert r["partial"]["n_finals_overlapped"] + r["partial"]["n_finals_without_partial"] == 1 and "_partial_s" in r

    class A(Args):
        with_partial = True
        language = "fixed"
        mt_threads = 4
        tag = "t1"
        partial_device = "CPU"

    res = D.assemble(A, P, host(), None, "quickmt@cpu", [r], {}, {"zh": [1]}, None, {"end_silence_s": 0.3})
    cfg = res["config"]
    assert cfg["partial_device"] == "CPU" and "@CPU" in D.render_md(res)
    assert cfg["partial_measured"] is True and cfg["tag"] == "t1" and cfg["mt_threads"] == 4
    assert cfg["language_mode"] == "fixed" and cfg["segmenter"]["overrides"] == {"end_silence_s": 0.3}
    assert "_partial_s" not in res["by_lang"][0]
    md = D.render_md(res)
    assert "partial（模擬）" in md and "近似" in md and "標籤：t1" in md
    json.dumps(res, ensure_ascii=False)


def test_assemble_partial_not_supported_note():
    class A(Args):
        with_partial = True

    r = lang_res("zh", raw([0.5], [None]))
    res = D.assemble(A, P, host(), None, "none", [r], {}, {"zh": [1]}, "共用引擎不模擬")
    assert res["config"]["partial_measured"] is False
    assert "未模擬：共用引擎不模擬" in D.render_md(res)


def test_run_longseg_final_ctx_called_per_segment():
    from contextlib import contextmanager

    log_ = []

    @contextmanager
    def ctx(audio, segs, k):
        log_.append(k)
        yield

    L.run_longseg([tone_stream()], lambda a: ("t", 0.1), None, "zh", "en", vad=EnergyVAD(), final_ctx=ctx,
                  doc_error=lambda *a: 0.0)
    assert log_ == [0, 1]


def _two_segs():
    return [L.Seg(np.zeros(1), 0.0, 1.0, False), L.Seg(np.zeros(1), 0.5, 4.0, False)], np.zeros(SR * 5, np.float32)


def test_partial_sim_error_is_recorded_and_flags_report():
    import time as _t

    def boom(audio):
        raise RuntimeError("oops")

    sim = D.PartialSim(boom, interval_s=0.01)
    segs, audio = _two_segs()
    with sim.during(audio, segs, 0):
        _t.sleep(0.1)
    st = sim.stats()
    assert st["n_errors"] == 1 and "RuntimeError: oops" in st["first_error"] and st["n_finals_overlapped"] == 0
    assert st["n_finals_without_partial"] == 1

    r = lang_res("zh", raw([0.5], [None]))
    r["partial"], r["_partial_s"] = st, []

    class A(Args):
        with_partial = True

    res = D.assemble(A, P, host(), None, "none", [r], {}, {"zh": [1]})
    assert res["config"]["partial_measured"] is False and "oops" in res["config"]["partial_error"]
    assert "partial 模擬有錯誤，本次 final 延遲不可信" in D.render_md(res)


def test_partial_sim_fast_final_counts_without_partial_and_tail():
    sim = D.PartialSim(lambda a: ("x", 0.01), interval_s=0.01)
    segs, audio = _two_segs()
    segs[1].start = 0.95  # final 一開始下一段只累積 0.05s < 0.4s
    with sim.during(audio, segs, 0):
        pass
    segs[1].start = 0.5
    st = sim.stats()
    assert st["n_finals_overlapped"] == 0 and st["n_finals_without_partial"] == 1 and st["n_partials"] == 0

    import time as _t

    def slow(audio):
        _t.sleep(0.2)
        return "x", 0.2

    sim2 = D.PartialSim(slow, interval_s=0.01)
    with sim2.during(audio, segs, 0):
        _t.sleep(0.1)  # partial 還在跑時 final 結束
    s2 = sim2.stats()
    assert s2["n_tail"] == 1 and s2["n_partials"] == 1 and s2["n_finals_overlapped"] == 1


def test_mt_threads_none_when_not_cpu_quickmt():
    class A(Args):
        mt_threads = 4

    r = lang_res("zh", raw([0.5], [None]))
    assert D.assemble(A, P, host(), None, "quickmt@cuda", [r], {}, {"zh": [1]})["config"]["mt_threads"] is None
    assert D.assemble(A, P, host(), None, "quickmt@cpu", [r], {}, {"zh": [1]})["config"]["mt_threads"] == 4
    assert "此設定無效" in D.render_md(D.assemble(A, P, host(), None, "none", [r], {}, {"zh": [1]}))
