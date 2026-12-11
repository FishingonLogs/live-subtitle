"""LatencyGuard：final 延遲偏高時 partial 降載與恢復。"""

from livesub.core.latency_guard import LatencyGuard

FAST, SLOW = 0.8, 2.0


def feed(g, lang, values):
    return [g.add(lang, v) for v in values]


def test_not_enough_samples_does_not_trigger():
    g = LatencyGuard()
    assert feed(g, "zh", [SLOW] * 9) == [None] * 9
    assert g.multiplier == 1.0 and not g.paused


def test_triggers_when_over_ratio_exceeds_ten_percent():
    g = LatencyGuard()
    res = feed(g, "zh", [FAST] * 8 + [SLOW, SLOW])  # 第 10 段：2/10 = 20%
    assert res[-1] == 1 and g.multiplier == 2.0


def test_exactly_ten_percent_does_not_trigger():
    g = LatencyGuard()
    assert feed(g, "zh", [FAST] * 9 + [SLOW]) == [None] * 10


def test_escalates_to_4x_then_pauses_and_stays_paused():
    g = LatencyGuard()
    feed(g, "zh", [SLOW] * 10)
    assert g.multiplier == 2.0
    feed(g, "zh", [SLOW] * 10)
    assert g.multiplier == 4.0 and not g.paused
    feed(g, "zh", [SLOW] * 10)
    assert g.paused
    assert feed(g, "zh", [SLOW] * 10) == [None] * 10 and g.paused


def test_window_cleared_after_switch():
    g = LatencyGuard()
    feed(g, "zh", [SLOW] * 10)
    assert feed(g, "zh", [SLOW] * 9) == [None] * 9  # 重新累積，不會連續觸發


def test_recovers_one_level_at_a_time():
    g = LatencyGuard()
    feed(g, "zh", [SLOW] * 30)
    assert g.paused
    assert feed(g, "zh", [FAST] * 19) == [None] * 19  # 要滿 20 段才判斷恢復
    assert g.add("zh", FAST) == 2 and g.multiplier == 4.0 and not g.paused
    feed(g, "zh", [FAST] * 20)
    assert g.multiplier == 2.0
    res = feed(g, "zh", [FAST] * 20)
    assert res[-1] == 0 and g.multiplier == 1.0


def test_recovery_threshold_is_five_percent():
    g = LatencyGuard()
    feed(g, "zh", [SLOW] * 10)
    assert feed(g, "zh", [FAST] * 18 + [SLOW, FAST])[-1] == 0  # 1/20 = 5% 可恢復
    feed(g, "zh", [SLOW] * 10)
    assert feed(g, "zh", [SLOW] + [FAST] * 18 + [SLOW])[-1] is None and g.multiplier == 2.0  # 2/20 = 10%


def test_languages_are_separate():
    g = LatencyGuard()
    feed(g, "en", [SLOW] * 10)
    assert g.multiplier == 2.0
    feed(g, "zh", [FAST] * 20)  # 中文很快不影響英文的降載
    assert g.multiplier == 2.0
    feed(g, "en", [FAST] * 20)
    assert g.multiplier == 1.0


def test_mixed_languages_do_not_share_window():
    g = LatencyGuard()
    for _ in range(5):
        g.add("zh", SLOW)
        g.add("en", FAST)
    assert g.multiplier == 1.0  # 各只有 5 段（zh 5 段、en 5 段），都不足 10


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_stale_language_resets_and_overall_drops():
    clk = FakeClock()
    g = LatencyGuard(clock=clk)
    feed(g, "zh", [SLOW] * 10)
    assert g.level == 1
    clk.t = 61.0
    assert g.add("en", FAST) == 0
    assert g.level == 0 and g.multiplier == 1.0


def test_language_not_reset_within_60s():
    clk = FakeClock()
    g = LatencyGuard(clock=clk)
    feed(g, "zh", [SLOW] * 10)
    clk.t = 59.0
    for _ in range(400):
        assert g.add("en", FAST) is None
    assert g.level == 1
