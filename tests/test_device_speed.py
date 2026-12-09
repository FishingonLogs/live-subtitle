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
