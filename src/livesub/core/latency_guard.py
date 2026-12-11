"""執行期降載：final 延遲（句尾 → 出字）偏高時，放慢或暫停 partial，把算力讓給 final。"""

from __future__ import annotations

from collections import deque

LIMIT_S = 1.5  # 「說完到出字幕」的門檻
WINDOW = 20  # 每個語言保留最近幾段
MIN_SAMPLES = 10  # 進入降載至少要有幾段
ENTER_RATIO = 0.10  # 超標比例超過這個值就降一級
EXIT_RATIO = 0.05  # 回到這個值以下就恢復一級
MULTIPLIERS = (1.0, 2.0, 4.0)  # 等級 0–2 的間隔倍率；等級 3 = 暫停 partial
PAUSED = len(MULTIPLIERS)


class LatencyGuard:
    """中、英各自累積 final 延遲，兩個語言中較嚴重的等級決定 partial 間隔。"""

    def __init__(self) -> None:
        self._win: dict[str, deque[float]] = {}
        self._level: dict[str, int] = {}

    @property
    def level(self) -> int:
        return max(self._level.values(), default=0)

    @property
    def paused(self) -> bool:
        return self.level >= PAUSED

    @property
    def multiplier(self) -> float:
        return MULTIPLIERS[min(self.level, PAUSED - 1)]

    def add(self, lang: str, latency_s: float) -> int | None:
        """記錄一段 final 的延遲。等級有變就回傳新的整體等級，沒變回傳 None。"""
        win = self._win.setdefault(lang, deque(maxlen=WINDOW))
        win.append(latency_s)
        lv = self._level.get(lang, 0)
        over = sum(1 for x in win if x > LIMIT_S) / len(win)
        if len(win) >= MIN_SAMPLES and over > ENTER_RATIO and lv < PAUSED:
            new = lv + 1
        elif len(win) >= WINDOW and over <= EXIT_RATIO and lv > 0:
            new = lv - 1
        else:
            return None
        before = self.level
        self._level[lang] = new
        win.clear()  # 重新累積，避免連續觸發
        return self.level if self.level != before else None
