"""執行期降載：final 延遲（句尾 → 出字）偏高時，放慢或暫停 partial，把算力讓給 final。"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable

LIMIT_S = 1.5  # 「說完到出字幕」的門檻
WINDOW = 20  # 每個語言保留最近幾段
MIN_SAMPLES = 10  # 進入降載至少要有幾段
ENTER_RATIO = 0.10  # 超標比例超過這個值就降一級
EXIT_RATIO = 0.05  # 回到這個值以下就恢復一級
MULTIPLIERS = (1.0, 2.0, 4.0)  # 等級 0–2 的間隔倍率；等級 3 = 暫停 partial
PAUSED = len(MULTIPLIERS)
STALE_S = 60.0  # 語言超過這麼久沒有新樣本，降載歸零


class LatencyGuard:
    """中、英各自累積 final 延遲，兩個語言中較嚴重的等級決定 partial 間隔。

    某語言超過 STALE_S 秒沒有新樣本（例如整場只剩另一種語言），該語言的降載就歸零，避免整體等級卡住。
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._win: dict[str, deque[float]] = {}
        self._level: dict[str, int] = {}
        self._seen: dict[str, float] = {}
        self._overall = 0  # 只在 add() 內更新；其他執行緒只讀這個 int

    @property
    def level(self) -> int:
        return self._overall

    @property
    def paused(self) -> bool:
        return self._overall >= PAUSED

    @property
    def multiplier(self) -> float:
        return MULTIPLIERS[min(self._overall, PAUSED - 1)]

    def add(self, lang: str, latency_s: float) -> int | None:
        """記錄一段 final 的延遲。等級有變就回傳新的整體等級，沒變回傳 None。"""
        before = self._overall
        now = self._clock()
        for k, t in self._seen.items():
            if now - t > STALE_S:
                self._level[k] = 0
                self._win[k].clear()
        self._seen[lang] = now
        win = self._win.setdefault(lang, deque(maxlen=WINDOW))
        win.append(latency_s)
        lv = self._level.get(lang, 0)
        over = sum(1 for x in win if x > LIMIT_S) / len(win)
        if len(win) >= MIN_SAMPLES and over > ENTER_RATIO and lv < PAUSED:
            self._level[lang] = lv + 1
            win.clear()  # 重新累積，避免連續觸發
        elif len(win) >= WINDOW and over <= EXIT_RATIO and lv > 0:
            self._level[lang] = lv - 1
            win.clear()
        self._overall = max(self._level.values(), default=0)
        return self._overall if self._overall != before else None
