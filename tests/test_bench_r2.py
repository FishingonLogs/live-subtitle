import hashlib
import sys
import tarfile
from pathlib import Path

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
