"""Pipeline：收音 → VAD → 斷句 → ASR → 後處理 → 字幕板 → 翻譯。

每次 start() 建立一個獨立的 _Session：佇列、字幕板、上下文、引擎都屬於該次工作階段，
舊工作階段的執行緒就算晚結束，也碰不到新工作階段的任何狀態。

執行緒（每個工作階段各一組）：
- loader：載入模型（逐級嘗試，必須通過實際推論才採用）、開麥克風
- capture：讀音訊、跑 VAD 與 Segmenter，把請求交給 ASR worker
- asr：partial 只有一個待處理槽（新的覆蓋舊的），引擎一空就拿最新的音訊。兩種模式：
  * 共用引擎：單一 worker，每次推論前先看 final 佇列（final 優先），沒有才跑最新的 partial
  * 獨立引擎（profile.partial_model）：asr-final 與 asr-partial 兩條 worker，各用自己的引擎並行
- mt：有上限的翻譯佇列，滿了丟最舊的
- coordinator：唯一擁有 CaptionBoard 的執行緒；其他執行緒只送事件進來
UI 透過 on_snapshot / on_status callback 收到不可變的快照（在背景執行緒呼叫，UI 端需轉回主執行緒）。
"""

from __future__ import annotations

import copy
import logging
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from .. import models, paths, profiles
from ..config import Settings
from ..profiles import Profile
from . import textproc
from .asr import ZH_PROMPT, AsrResult
from .audio import AudioSource, MicSource
from .captions import EMPTY_SNAPSHOT, BoardSnapshot, CaptionBoard
from .latency_guard import PAUSED, LatencyGuard
from .segmenter import SegEvent, Segmenter, SegmenterConfig
from .status import PipelineState, PipelineStatus
from .vad import Framer, SileroVAD

log = logging.getLogger(__name__)

PROMPT_MAX_CHARS = 120
CONTEXT_RESET_S = 10.0
FINAL_QUEUE_MAX = 4
TRANSLATE_QUEUE_MAX = 6
MAX_MERGED_S = 20.0
MAX_ASR_ERRORS = 3  # 連續推論失敗幾次就判定這次工作失敗
MAX_PARTIAL_ERRORS = 3  # 獨立 partial 引擎連續失敗幾次就停用即時辨識（final 照常）
LANG_HINT_MIN_S = 1.4  # partial 音訊至少這麼長（含 0.4 秒 preroll）才採用它的語言判斷
JOIN_TIMEOUT_S = 15.0


# ---- 事件（送進 coordinator） --------------------------------------------
@dataclass(frozen=True)
class _AsrDone:
    kind: str  # "partial" / "final"
    utt_id: int
    result: AsrResult
    voiced_ratio: float
    emitted_at: float  # segmenter 發出請求的時間
    forced: bool


@dataclass(frozen=True)
class _Cancel:
    utt_id: int


@dataclass(frozen=True)
class _MtDone:
    line_id: int
    tgt: str
    text: str | None  # None = 失敗或被略過
    queued_at: float


@dataclass
class _Req:
    kind: str
    utt_id: int
    audio: np.ndarray
    voiced_ratio: float
    emitted_at: float
    forced: bool = False
    merged_utts: list[int] = field(default_factory=list)


def _new_stats() -> dict:
    return {"finals": 0, "partials": 0, "dropped_partials": 0, "merged_finals": 0, "mt_skipped": 0,
            "filtered": 0, "asr_errors": 0, "partial_errors": 0}


class _Session:
    """一次 start() 到 stop() 的所有狀態。"""

    def __init__(self, sid: int, clock):
        self.id = sid
        self.stop = threading.Event()
        self.events: queue.Queue = queue.Queue()
        self.final_q: deque[_Req] = deque()
        self.partial_slot: _Req | None = None
        self.asr_cv = threading.Condition()
        self.mt_q: deque[tuple] = deque()
        self.mt_cv = threading.Condition()
        self.board = CaptionBoard(clock=clock)
        self.latencies: deque[float] = deque(maxlen=20)
        self.mt_latencies: deque[float] = deque(maxlen=20)
        self.partial_latencies: deque[float] = deque(maxlen=20)
        self.partial_cost = 0.0  # partial 推論耗時的指數平均
        self.guard = LatencyGuard()
        self.prompt_ctx = ""
        self.prompt_lang: str | None = None
        self.last_final_t = 0.0
        self.utt_lang: dict[int, str] = {}
        self.ctx_lock = threading.Lock()  # utt_lang / max_final_utt 由兩條 ASR 執行緒共用
        self.max_final_utt = 0  # 已辨識完 final 的最大段落編號（晚到的 partial 不得再寫語言快取）
        self.ended_utts: set[int] = set()  # 取消、丟棄或 final 失敗的段落（不會有 final，也不得再寫快取）
        self.partial_errors = 0
        self.partials_off = False  # 獨立 partial 引擎壞掉後停用即時辨識
        self.asr_errors = 0
        self.level = 0.0
        self.asr = None
        self.asr_partial = None  # 獨立的 partial 引擎；None = 共用 asr（單一 worker 排程）
        self.mt = None
        self.mt_on_cpu = False
        self.source: AudioSource | None = None  # loader 交付後才設定；之後由 stopper 負責關閉
        self.profile: Profile | None = None
        self.threads: list[threading.Thread] = []
        self.last_snapshot_key = None
        self.stats = _new_stats()

    def alive_threads(self) -> list[threading.Thread]:
        return [t for t in self.threads if t.is_alive()]

    def wake(self) -> None:
        with self.asr_cv:
            self.asr_cv.notify_all()
        with self.mt_cv:
            self.mt_cv.notify_all()


def _cpu_mt(p: Profile) -> Profile:
    return replace(p, mt_device="cpu", mt_compute_type="int8")


def profile_chain(p: Profile) -> list[Profile]:
    chain, seen = [], set()
    while p is not None and p.name not in seen:
        chain.append(p)
        seen.add(p.name)
        p = profiles.downgrade(p)
    return chain


def default_asr_factory(p: Profile):
    from .asr import build_asr

    return build_asr(p)


def default_mt_factory(p: Profile, settings: Settings):
    from .translate import build_translator

    return build_translator(p, settings.runtime, settings.display.taiwan_phrases)


class Pipeline:
    def __init__(
        self,
        settings: Settings,
        profile: Profile,
        on_snapshot: Callable[[BoardSnapshot], None],
        on_status: Callable[[PipelineStatus], None],
        source_factory: Callable[[Settings], AudioSource] | None = None,
        asr_factory: Callable[[Profile], object] | None = None,
        mt_factory: Callable[[Profile, Settings], object] | None = None,
        vad_factory: Callable[[], object] | None = None,
        clock: Callable[[], float] = time.monotonic,
        require_models: bool = True,
    ):
        self.settings = copy.deepcopy(settings)
        self.profile = profile
        self.on_snapshot = on_snapshot
        self.on_status = on_status
        self._source_factory = source_factory or (lambda s: MicSource(s.audio.device))
        self._asr_factory = asr_factory or default_asr_factory
        self._mt_factory = mt_factory or default_mt_factory
        self._vad_factory = vad_factory or SileroVAD
        self._clock = clock
        self._require_models = require_models

        self._lock = threading.RLock()
        self._next_sid = 0
        self._cur: _Session | None = None
        self._lingering: list[threading.Thread] = []  # 停止逾時仍未結束的舊執行緒
        self._stopper: threading.Thread | None = None
        self._state = PipelineState.IDLE
        self._message = ""
        self._active_profile: Profile | None = None
        self._last_status: PipelineStatus | None = None
        self._last_status_t = 0.0
        self._empty_board = CaptionBoard(clock=clock)

    # ---- 對外 API ------------------------------------------------------
    @property
    def state(self) -> PipelineState:
        return self._state

    @property
    def active_profile(self) -> Profile | None:
        return self._active_profile

    @property
    def board(self) -> CaptionBoard:
        s = self._cur
        return s.board if s is not None else self._empty_board

    @property
    def stats(self) -> dict:
        s = self._cur
        return s.stats if s is not None else _new_stats()

    def start(self) -> None:
        with self._lock:
            if self._state not in (PipelineState.IDLE, PipelineState.FAILED):
                return
            self._lingering = [t for t in self._lingering if t.is_alive()]
            if self._lingering:
                # 上一次的推論還卡著：不能開新工作階段，否則兩組執行緒會搶裝置
                self._message = "上一次的辨識還在結束中，請稍候再試"
                self._emit_status(force=True)
                return
            self._next_sid += 1
            s = _Session(self._next_sid, self._clock)
            self._cur = s
            self._set_state(PipelineState.LOADING, "")
            loader = threading.Thread(target=self._load_and_run, args=(s,), name="livesub-loader", daemon=True)
            s.threads.append(loader)
            loader.start()

    def stop(self, wait: bool = False) -> None:
        self._end_session(PipelineState.IDLE, "", wait)

    def update_settings(self, settings: Settings) -> None:
        """顯示相關設定立即生效（在任何執行緒呼叫都可以）。麥克風變更需重新 start。"""
        self.settings = copy.deepcopy(settings)
        s = self._cur
        if s is not None:
            s.events.put(("refresh",))

    def wait_idle(self, timeout: float = 10.0) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self._state in (PipelineState.IDLE, PipelineState.FAILED):
                return True
            time.sleep(0.02)
        return False

    # ---- 結束工作階段 ----------------------------------------------------
    def _end_session(self, final_state: PipelineState, message: str, wait: bool = False,
                     only: _Session | None = None) -> None:
        with self._lock:
            s = self._cur
            if s is None or (only is not None and s is not only):
                return
            if self._state == PipelineState.STOPPING:
                t = self._stopper  # 已經在停：wait=True 時等既有的清理做完
            elif self._state == PipelineState.IDLE or \
                    (self._state == PipelineState.FAILED and final_state == PipelineState.FAILED):
                return
            else:
                self._set_state(PipelineState.STOPPING, "")
                s.stop.set()
                t = threading.Thread(target=self._join, args=(s, final_state, message),
                                     name="livesub-stopper", daemon=True)
                self._stopper = t
                t.start()  # 在鎖內啟動：其他呼叫者拿到時一定已經 start，可以 join
        s.wake()
        if wait and t is not None and t is not threading.current_thread():
            t.join(timeout=JOIN_TIMEOUT_S + 5)

    def _join(self, s: _Session, final_state: PipelineState, message: str) -> None:
        me = threading.current_thread()
        deadline = time.monotonic() + JOIN_TIMEOUT_S
        for t in list(s.threads):
            if t is not me:
                t.join(timeout=max(0.1, deadline - time.monotonic()))
        if s.source is not None:
            try:
                s.source.stop()
            except Exception:
                log.exception("關閉音訊來源失敗")
        if s.latencies or s.partial_latencies:
            log.info("本次統計（最近 20 句）：即時 p50=%s 秒，定稿 p50=%s 秒，譯文 p50=%s 秒，%s",
                     *(f"{self._median(x):.2f}" if x else "-"
                       for x in (s.partial_latencies, s.latencies, s.mt_latencies)), s.stats)
        alive = [t for t in s.alive_threads() if t is not me]
        if alive:
            log.warning("仍有 %d 個執行緒未結束：%s", len(alive), [t.name for t in alive])
        with self._lock:
            self._lingering += alive
            if self._cur is s:
                try:
                    self.on_snapshot(EMPTY_SNAPSHOT)  # 停止後清空字幕
                except Exception:
                    log.exception("on_snapshot callback 失敗")
                if alive and not message:
                    message = "部分背景工作仍在結束中"
                self._set_state(final_state, message)

    def _fail(self, s: _Session, message: str) -> None:
        log.error("工作階段失敗：%s", message)
        self._end_session(PipelineState.FAILED, message, only=s)

    # ---- 載入 ----------------------------------------------------------
    def _load_and_run(self, s: _Session) -> None:
        # 音訊來源在交付給工作階段（s.source）之前都歸 loader 管：取消或失敗時由這裡關閉。
        # 交付與 stop 旗標都在 self._lock 內判斷，所以來源只會由 loader 或 stopper 其中一方關閉。
        source, handed = None, False
        try:
            asr, asr_partial, prof, note = self._build_asr(s)
            if s.stop.is_set():
                return
            mt, mt_note, mt_on_cpu = self._build_mt(prof)
            if mt_note:
                note = (note + "；" if note else "") + mt_note
            vad = self._vad_factory()
            if s.stop.is_set():
                return
            source = self._source_factory(self.settings)
            source.start()
            with self._lock:
                if s.stop.is_set() or self._cur is not s:
                    return
                s.source, handed = source, True
                self._start_workers(s, asr, asr_partial, mt, mt_on_cpu, prof, source, vad, note)
        except Exception as e:
            if not s.stop.is_set():
                log.exception("啟動失敗")
                # 走統一的停止流程：清理期間是 STOPPING，loader 逾時會列入 lingering
                self._fail(s, f"啟動失敗：{e}")
        finally:
            if source is not None and not handed:
                try:
                    source.stop()
                except Exception:
                    log.exception("關閉音訊來源失敗")

    def _start_workers(self, s: _Session, asr, asr_partial, mt, mt_on_cpu: bool, prof: Profile,
                       source: AudioSource, vad, note: str) -> None:
        """呼叫端持有 self._lock。"""
        s.asr, s.asr_partial, s.mt, s.mt_on_cpu, s.profile = asr, asr_partial, mt, mt_on_cpu, prof
        self._active_profile = prof
        seg_cfg = SegmenterConfig(max_segment_s=prof.max_segment_s, partial_interval_s=prof.partial_interval_s)
        workers = [
            threading.Thread(target=self._capture_loop, args=(s, source, vad, seg_cfg),
                             name="livesub-capture", daemon=True),
        ] + ([
            threading.Thread(target=self._final_loop, args=(s,), name="livesub-asr-final", daemon=True),
            threading.Thread(target=self._partial_loop, args=(s,), name="livesub-asr-partial", daemon=True),
        ] if asr_partial is not None else [
            threading.Thread(target=self._asr_loop, args=(s,), name="livesub-asr", daemon=True),
        ]) + [
            threading.Thread(target=self._mt_loop, args=(s,), name="livesub-mt", daemon=True),
            threading.Thread(target=self._coord_loop, args=(s,), name="livesub-coord", daemon=True),
        ]
        s.threads += workers
        for t in workers:
            t.start()
        self._set_state(PipelineState.RUNNING, note)

    def _build_asr(self, s: _Session):
        """沿 fallback 鏈逐級嘗試；必須「載入＋實際推論」都成功才採用。"""
        errors = []
        for p in profile_chain(self.profile):
            if s.stop.is_set():
                raise RuntimeError("已停止")
            if self._require_models and not models.is_downloaded(p.asr_model):
                errors.append(f"{p.label}：模型未下載")
                continue
            try:
                eng = self._asr_factory(p)
                eng.transcribe(np.zeros(16000, np.float32), language="zh", final=False)  # 暖機兼驗證
            except Exception as e:
                log.warning("ASR 等級 %s 無法使用：%s", p.name, e)
                errors.append(f"{p.label}：{e}")
                continue
            note = "" if p.name == self.profile.name else f"已自動退回「{p.label}」（{errors[0]}）"
            if note and any("模型未下載" in e for e in errors):
                note += ("；請重新開啟即時字幕，會自動補下載" if paths.bundle_dir() is not None
                         else "；請重新執行安裝程式（install.ps1）下載新版需要的模型")
            peng, pnote = self._build_partial_asr(p)
            return eng, peng, p, "；".join(x for x in (note, pnote) if x)
        raise RuntimeError("沒有可用的辨識模型：" + "；".join(errors))

    def _build_partial_asr(self, p: Profile):
        """邊講邊出字用的獨立引擎。回傳 (引擎或 None, 提示訊息)；失敗不影響啟動，退回與 final 共用引擎。"""
        if not p.partial_model or p.partial_interval_s <= 0:
            return None, ""
        try:
            if self._require_models and not models.is_downloaded(p.partial_model):
                raise RuntimeError("模型未下載，請重新執行安裝程式")
            eng = self._asr_factory(replace(p, asr_model=p.partial_model))
            eng.transcribe(np.zeros(16000, np.float32), language="zh", final=False)
            return eng, ""
        except Exception as e:
            log.warning("即時辨識模型 %s 無法使用（%s），改與定稿共用引擎", p.partial_model, e)
            return None, f"即時辨識模型無法使用（{e}），改與定稿共用，出字會變慢"

    def _build_mt(self, p: Profile):
        """回傳 (翻譯器, 提示訊息, 是否已在 CPU 上)。"""
        try:
            return self._mt_factory(p, self.settings), "", p.mt_device == "cpu"
        except Exception as e:
            log.warning("翻譯器載入失敗（%s）：%s", p.mt_device, e)
            if p.mt_device != "cpu":  # 顯示卡上載不起來就改用 CPU
                try:
                    return self._mt_factory(_cpu_mt(p), self.settings), "", True
                except Exception as e2:
                    e = e2
            return None, f"翻譯器無法載入（{e}），只顯示原文", True

    # ---- capture -------------------------------------------------------
    def _capture_loop(self, s: _Session, source: AudioSource, vad, seg_cfg) -> None:
        seg = Segmenter(seg_cfg)
        framer = Framer()
        base_interval = seg_cfg.partial_interval_s
        try:
            while not s.stop.is_set():
                chunk = source.read(timeout=0.2)
                if chunk is None:
                    if source.finished:  # 檔案來源播完：收尾後停在 RUNNING，等使用者停止
                        for ev in seg.flush():
                            self._submit(s, ev)
                        s.stop.wait()
                        return
                    continue
                s.level = float(getattr(source, "level", 0.0))
                frames = framer.push(chunk)
                if len(frames) == 0:
                    continue
                probs = vad.probs(frames)
                if base_interval > 0:
                    # 延遲偏高時間隔放大（LatencyGuard）；與 final 共用引擎時，間隔還不得短於近期推論耗時的
                    # 1.3 倍，免得擋住 final，兩者取較大者
                    seg.cfg.partial_interval_s = max(base_interval * s.guard.multiplier,
                                                     1.3 * s.partial_cost if s.asr_partial is None else 0.0)
                for ev in seg.feed(frames, probs):
                    self._submit(s, ev)
            for ev in seg.flush():
                self._submit(s, ev)
        except Exception as e:
            log.exception("收音迴圈錯誤")
            self._fail(s, f"收音錯誤：{e}")

    def _submit(self, s: _Session, ev: SegEvent) -> None:
        now = self._clock()
        if ev.kind == "cancel":
            self._end_utts(s, [ev.utt_id])
            s.events.put(_Cancel(ev.utt_id))
            return
        if ev.kind == "partial" and (s.partials_off or s.guard.paused):
            return
        req = _Req(ev.kind, ev.utt_id, ev.audio, ev.voiced_ratio, now, ev.forced)
        with s.asr_cv:
            if ev.kind == "partial":
                if s.guard.paused:  # 鎖外檢查後才暫停並清槽：不能再把舊 partial 塞回去
                    return
                if s.partial_slot is not None:
                    s.stats["dropped_partials"] += 1
                s.partial_slot = req
            else:
                if s.partial_slot is not None and s.partial_slot.utt_id <= ev.utt_id:
                    s.partial_slot = None
                s.final_q.append(req)
                while len(s.final_q) > FINAL_QUEUE_MAX:
                    self._merge_oldest_finals(s)
            s.asr_cv.notify_all()  # final 與 partial 兩條執行緒都在等

    @staticmethod
    def _merge_oldest_finals(s: _Session) -> None:
        """final 積欠過多：把最舊的兩段合併成一段（太長就丟掉最舊的）。呼叫端持有 asr_cv。"""
        a = s.final_q.popleft()
        b = s.final_q.popleft()
        s.stats["merged_finals"] += 1
        if (len(a.audio) + len(b.audio)) / 16000 > MAX_MERGED_S:
            Pipeline._end_utts(s, a.merged_utts + [a.utt_id])
            for u in a.merged_utts + [a.utt_id]:
                s.events.put(_Cancel(u))
            s.final_q.appendleft(b)
            return
        merged = _Req("final", b.utt_id, np.concatenate([a.audio, b.audio]),
                      min(a.voiced_ratio, b.voiced_ratio), a.emitted_at, b.forced,
                      a.merged_utts + [a.utt_id] + b.merged_utts)
        s.final_q.appendleft(merged)

    # ---- ASR -----------------------------------------------------------
    def _asr_loop(self, s: _Session) -> None:
        """共用引擎：單一 worker。每次推論前才決定跑什麼——final 優先，否則拿槽裡最新的 partial。"""
        while not s.stop.is_set():
            with s.asr_cv:
                while not s.stop.is_set() and not s.final_q and s.partial_slot is None:
                    s.asr_cv.wait(timeout=0.5)
                if s.stop.is_set():
                    return
                if s.final_q:
                    req = s.final_q.popleft()
                else:
                    req, s.partial_slot = s.partial_slot, None
            if req.kind == "partial" and s.guard.paused:
                continue
            if req.kind == "final":
                if not self._do_final(s, req):
                    return
            else:
                self._do_partial(s, req)

    def _final_loop(self, s: _Session) -> None:
        """獨立引擎模式的 final worker。"""
        while not s.stop.is_set():
            with s.asr_cv:
                while not s.stop.is_set() and not s.final_q:
                    s.asr_cv.wait(timeout=0.5)
                if s.stop.is_set():
                    return
                req = s.final_q.popleft()
            if not self._do_final(s, req):
                return

    def _partial_loop(self, s: _Session) -> None:
        """獨立引擎模式的 partial worker：引擎一空就拿最新的音訊。"""
        while not s.stop.is_set() and not s.partials_off:
            with s.asr_cv:
                while not s.stop.is_set() and s.partial_slot is None:
                    s.asr_cv.wait(timeout=0.5)
                if s.stop.is_set():
                    return
                req, s.partial_slot = s.partial_slot, None
            if s.guard.paused:
                continue
            self._do_partial(s, req)

    def _do_final(self, s: _Session, req: _Req) -> bool:
        """跑一次 final。回傳 False 表示這次工作已判定失敗，worker 應結束。"""
        try:
            res = self._run_asr(s, req)
        except Exception as e:
            log.exception("辨識失敗")
            s.stats["asr_errors"] += 1
            s.asr_errors += 1
            for u in req.merged_utts + [req.utt_id]:  # 清掉這段的 partial，避免永遠不淡出
                s.events.put(_Cancel(u))
            self._end_utts(s, req.merged_utts + [req.utt_id])
            if s.asr_errors >= MAX_ASR_ERRORS:
                self._fail(s, f"辨識持續失敗：{e}")
                return False
            s.events.put(("message", f"辨識失敗：{e}"))
            return True
        s.asr_errors = 0  # 只有 final 成功才算恢復（partial 能跑不代表 final 能跑）
        for u in req.merged_utts:
            s.events.put(_Cancel(u))
        s.events.put(_AsrDone(req.kind, req.utt_id, res, req.voiced_ratio, req.emitted_at, req.forced))
        return True

    def _do_partial(self, s: _Session, req: _Req) -> None:
        try:
            res = self._run_asr(s, req)
        except Exception as e:
            # partial 失敗只是少一次預覽：不封鎖這段，也不計入 final 的失敗門檻
            s.stats["partial_errors"] += 1
            s.partial_errors += 1
            if s.partial_errors == 1:
                log.warning("partial 辨識失敗：%s", e)
            if s.asr_partial is not None and s.partial_errors >= MAX_PARTIAL_ERRORS:
                s.partials_off = True  # 獨立引擎壞了：停用即時辨識，定稿照常
                log.error("即時辨識引擎連續失敗 %d 次，停用：%s", s.partial_errors, e)
                s.events.put(("message", f"即時辨識引擎故障（{e}），改為只顯示定稿字幕"))
            return
        s.partial_errors = 0
        s.events.put(_AsrDone(req.kind, req.utt_id, res, req.voiced_ratio, req.emitted_at, req.forced))

    @staticmethod
    def _end_utts(s: _Session, utts: list[int]) -> None:
        """這些段落不會有成功的 final：清掉語言快取，之後晚到的 partial 也不得再寫入。

        只記錄這幾段，不推進 max_final_utt，以免封鎖仍在辨識中的較舊段落。
        """
        with s.ctx_lock:
            for u in utts:
                s.utt_lang.pop(u, None)
                s.ended_utts.add(u)
            if len(s.ended_utts) > 256:
                s.ended_utts = {u for u in s.ended_utts if u > s.max_final_utt}
            if len(s.utt_lang) > 64:
                s.utt_lang.clear()

    def _transcribe(self, s: _Session, req: _Req, **kw) -> AsrResult:
        if req.kind == "partial" and s.asr_partial is not None:
            return s.asr_partial.transcribe(req.audio, final=False, **kw)
        return s.asr.transcribe(req.audio, final=req.kind == "final", **kw)

    def _run_asr(self, s: _Session, req: _Req) -> AsrResult:
        src = self.settings.audio.source_language
        if src != "auto":
            language = hint = src
        else:
            # 自動模式：語言只信「這一句」不帶 prompt 的 partial 偵測結果。
            # 不知道語言時完全不給 prompt——中文提示會把英文句子帶偏（漏字、出現全形字元）。
            with s.ctx_lock:
                hint = s.utt_lang.get(req.utt_id)
            language = hint if req.kind == "partial" else None
        if self._clock() - s.last_final_t > CONTEXT_RESET_S:
            s.prompt_ctx, s.prompt_lang = "", None
        static = ZH_PROMPT if hint == "zh" else ""
        ctx = s.prompt_ctx if hint is not None and hint == s.prompt_lang else ""
        budget = PROMPT_MAX_CHARS - len(static) - 1
        ctx = ctx[-budget:] if budget > 0 else ""  # 固定提示保留，上下文從尾端截
        prompt = " ".join(x for x in (static, ctx) if x) or None
        res = self._transcribe(s, req, language=language, prompt=prompt)
        with s.ctx_lock:
            if req.kind == "partial":
                s.partial_cost = res.seconds if s.partial_cost == 0 else 0.7 * s.partial_cost + 0.3 * res.seconds
                # 太短的音訊語言判斷不可靠；已定稿的段落不再寫入（晚到的 partial）
                if (res.language in ("zh", "en") and len(req.audio) >= LANG_HINT_MIN_S * 16000
                        and req.utt_id > s.max_final_utt and req.utt_id not in s.ended_utts):
                    s.utt_lang.setdefault(req.utt_id, res.language)
            else:
                s.max_final_utt = max(s.max_final_utt, req.utt_id)
                for u in req.merged_utts + [req.utt_id]:
                    s.utt_lang.pop(u, None)
                if len(s.utt_lang) > 64:
                    s.utt_lang.clear()
        return res

    # ---- 翻譯 ----------------------------------------------------------
    def _queue_translation(self, s: _Session, line_id: int, text: str, src: str) -> None:
        tgt = "en" if src == "zh" else "zh"
        now = self._clock()
        if s.mt is None:
            s.events.put(_MtDone(line_id, tgt, None, now))
            return
        ctx = [l.original for l in s.board.lines[-3:-1]]
        with s.mt_cv:
            s.mt_q.append((line_id, text, src, tgt, ctx, now))
            while len(s.mt_q) > TRANSLATE_QUEUE_MAX:
                old = s.mt_q.popleft()
                s.stats["mt_skipped"] += 1
                s.events.put(_MtDone(old[0], old[3], None, old[5]))
            s.mt_cv.notify()

    def _mt_loop(self, s: _Session) -> None:
        while not s.stop.is_set():
            with s.mt_cv:
                while not s.stop.is_set() and not s.mt_q:
                    s.mt_cv.wait(timeout=0.5)
                if s.stop.is_set():
                    return
                line_id, text, src, tgt, ctx, queued = s.mt_q.popleft()
            try:
                out = s.mt.translate(text, src, tgt, ctx) or None
            except Exception as e:
                log.warning("翻譯失敗：%s", e)
                out = self._retry_mt_on_cpu(s, text, src, tgt, ctx)
            s.events.put(_MtDone(line_id, tgt, out, queued))

    def _retry_mt_on_cpu(self, s: _Session, text: str, src: str, tgt: str, ctx) -> str | None:
        """顯示卡上的翻譯推論失敗（例如顯存不足）：改用 CPU 翻譯器並重試這一句。只換一次。"""
        if s.mt_on_cpu or s.profile is None or s.stop.is_set():
            return None
        s.mt_on_cpu = True
        try:
            s.mt = self._mt_factory(_cpu_mt(s.profile), self.settings)
            out = s.mt.translate(text, src, tgt, ctx) or None
        except Exception as e:
            log.warning("CPU 翻譯器也無法使用：%s", e)
            return None
        log.info("翻譯已改用 CPU")
        s.events.put(("message", "翻譯改用 CPU（顯示卡翻譯失敗）"))
        return out

    # ---- coordinator -----------------------------------------------------
    def _coord_loop(self, s: _Session) -> None:
        self._emit_status(force=True)
        while not s.stop.is_set():
            try:
                ev = s.events.get(timeout=0.2)
            except queue.Empty:
                ev = None
            try:
                if ev is not None:
                    self._handle(s, ev)
                self._emit_snapshot(s)
                self._emit_status()
            except Exception:
                log.exception("coordinator 處理事件失敗")

    def _handle(self, s: _Session, ev) -> None:
        if isinstance(ev, tuple):
            if ev[0] == "message" and self._cur is s:
                self._message = ev[1]
                self._emit_status(force=True)
            return
        if isinstance(ev, _Cancel):
            s.board.cancel_partial(ev.utt_id)
        elif isinstance(ev, _AsrDone):
            self._on_asr(s, ev)
        elif isinstance(ev, _MtDone):
            if s.board.set_translation(ev.line_id, ev.tgt, ev.text) and ev.text:
                s.mt_latencies.append(self._clock() - ev.queued_at)

    def _on_asr(self, s: _Session, ev: _AsrDone) -> None:
        r = ev.result
        tw = self.settings.display.taiwan_phrases
        if ev.kind == "partial":
            s.stats["partials"] += 1
            text = textproc.clean(r.text, confident=True, taiwan_phrases=tw)
            if text and s.board.set_partial(ev.utt_id, text, textproc.detect_lang(text, r.language)):
                s.partial_latencies.append(self._clock() - ev.emitted_at)
            return
        s.stats["finals"] += 1
        low_conf = ((r.no_speech_prob is not None and r.no_speech_prob > 0.5)
                    or (r.avg_logprob is not None and r.avg_logprob < -0.8)
                    or ev.voiced_ratio < 0.4)
        text = textproc.clean(r.text, confident=not low_conf, taiwan_phrases=tw)
        if not text and r.text.strip():
            s.stats["filtered"] += 1
            log.debug("丟棄辨識結果（low_conf=%s, voiced=%.2f）%s%r", low_conf, ev.voiced_ratio,
                      textproc.LOG_TEXT_MARK, r.text)
        lang = textproc.detect_lang(text, r.language) if text else (r.language or "zh")
        line = s.board.add_final(ev.utt_id, r.text, text, lang)
        if line is None:
            return
        silence = 0.0 if ev.forced else SegmenterConfig().end_silence_s
        s.latencies.append(self._clock() - ev.emitted_at + silence)
        log.info("final #%d [%s%s] %.2fs asr=%.2fs：%s%s", ev.utt_id, lang, "/切段" if ev.forced else "",
                 s.latencies[-1], r.seconds, textproc.LOG_TEXT_MARK, text)
        if s.profile is not None and s.profile.partial_interval_s > 0 and not s.partials_off:
            self._guard_latency(s, lang, s.latencies[-1])
        self._remember_context(s, text, lang)
        self._queue_translation(s, line.id, text, lang)

    def _guard_latency(self, s: _Session, lang: str, latency: float) -> None:
        level = s.guard.add(lang, latency)
        if level is None:
            return
        log.info("final 延遲（%s）%s：partial 降載等級 %d", lang, "偏高" if level >= 1 else "恢復", level)
        if level >= PAUSED:
            with s.asr_cv:  # 暫停：已排隊的 partial 一併丟掉，算力讓給 final
                s.partial_slot = None
                s.asr_cv.notify_all()
            msg = "延遲偏高，已暫停即時字"
        elif level > 0:
            msg = "延遲偏高，已減少即時字"
        elif self._message.startswith("延遲"):
            msg = ""
        else:
            return
        s.events.put(("message", msg))

    def _remember_context(self, s: _Session, text: str, lang: str) -> None:
        s.prompt_ctx = (s.prompt_ctx + " " + text).strip()[-PROMPT_MAX_CHARS:] \
            if lang == s.prompt_lang else text[-PROMPT_MAX_CHARS:]
        s.prompt_lang = lang
        s.last_final_t = self._clock()

    def _emit_snapshot(self, s: _Session) -> None:
        d = self.settings.display
        snap = s.board.snapshot(d.mode, d.clear_after_s)
        key = (snap.revision, snap.visible, d.mode)
        if key == s.last_snapshot_key:
            return
        s.last_snapshot_key = key
        with self._lock:
            if self._cur is not s or s.stop.is_set():
                return  # 舊工作階段不得再改畫面
            try:
                self.on_snapshot(snap)
            except Exception:
                log.exception("on_snapshot callback 失敗")

    # ---- 狀態 ----------------------------------------------------------
    @staticmethod
    def _median(xs) -> float | None:
        return float(np.median(xs)) if xs else None

    def latency_p50(self) -> float | None:
        s = self._cur
        return self._median(s.latencies) if s else None

    def _status(self) -> PipelineStatus:
        p = self._active_profile or self.profile
        s = self._cur
        return PipelineStatus(
            state=self._state, profile=p.name, profile_label=p.label, cpu_only=p.is_cpu_only,
            asr_model=self._asr_label(s, p),
            latency_s=self._median(s.latencies) if s else None,
            mt_latency_s=self._median(s.mt_latencies) if s else None,
            partial_latency_s=self._median(s.partial_latencies) if s else None,
            level=s.level if s else 0.0,
            overflows=int(getattr(s.source, "overflows", 0) or 0) if s else 0, segmented=p.partial_interval_s == 0 or p.asr_device == "cpu",
            message=self._message,
        )

    @staticmethod
    def _asr_label(s: _Session | None, p: Profile) -> str:
        """實際使用的模型；有獨立 partial 引擎時附上（例如「small＋即時 base」）。"""
        name = getattr(s.asr if s else None, "name", p.asr_model)
        if s is not None and s.asr_partial is not None:
            return f"{name}＋即時 {getattr(s.asr_partial, 'name', p.partial_model)}"
        return name

    def _emit_status(self, force: bool = False) -> None:
        with self._lock:
            now = time.monotonic()
            if not force and now - self._last_status_t < 0.2:
                return
            st = self._status()
            if not force and st == self._last_status:
                return
            self._last_status = st
            self._last_status_t = now
            try:
                self.on_status(st)
            except Exception:
                log.exception("on_status callback 失敗")

    def _set_state(self, state: PipelineState, message: str) -> None:
        with self._lock:
            self._state = state
            self._message = message
            self._emit_status(force=True)
