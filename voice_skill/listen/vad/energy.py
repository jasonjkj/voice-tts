"""能量 VAD（参数全部配置化，单一来源 `resolve_params`）。

移植自 host-app ``vad/core/energy.py``（2026-12-26），判定逻辑逐字保留。

判定：rms > max(thr, noise*3.0)；barge_guard（AI 说话期）换用抬高的阈值。
噪声基线只从「明显低于门槛」的帧学习（见 NOISE_TRACK_RATIO）。

参数不在这里写默认值——一律走 `voice_skill.listen.vad.params.resolve_params()`，
否则会退化成「自检一套、线上另一套」的双源。
"""
from __future__ import annotations

import os
import sys

import numpy as np

from .params import resolve_params

NOISE_FLOOR = 0.001
NOISE_GAIN = 3.0
#: 还原后的「快速向上」倍率：环境真变吵时不能长时间低估噪声
NOISE_FAST_UP_GAIN = 4.0
#: 噪声基线只在 rms ≤ NOISE_TRACK_RATIO × 当前门槛的帧上学习。
#: 不加这条闸时，贴着门槛的小声人声会被当成环境噪声吸进去，阈值反过来被自己的声音顶高。
NOISE_TRACK_RATIO = 0.6

#: 构造期只提示一次（会话可能反复装配 VAD，避免逐连接刷屏）
_ANNOUNCED: set[str] = set()


def _debug_enabled() -> bool:
    """参数出处调试开关：新前缀优先，兼容 host-app 旧环境变量。"""
    return (os.environ.get("ZHIQIU_VOICE_LISTEN_VAD_PARAMS_DEBUG") == "1"
            or os.environ.get("VAD_PARAMS_DEBUG") == "1")


def _announce(resolved) -> None:
    """启动提示：兜底只给一条汇总；逐项出处仅在调试环境变量开启时打印。"""
    if _debug_enabled():
        for line in resolved.lines():
            print(f"[vad] {line}", file=sys.stderr)
    msg = resolved.warning()
    if msg and msg not in _ANNOUNCED:
        _ANNOUNCED.add(msg)
        print(f"[vad] {msg}", file=sys.stderr)


class EnergyVAD:
    def __init__(self, cfg: dict | None = None):
        # cfg = 配置里的 provider 段 → 走②；① entry 层留给调用方显式覆盖
        resolved = resolve_params(None, cfg)
        self.resolved = resolved         # 自检/排障可直接打印出处
        _announce(resolved)
        c = resolved.values

        frame_ms = c["frame_ms"]
        self.frame_ms = frame_ms
        # preroll 必须 ≥ guard 确认窗，否则确认通过时句首（前 200ms+）已被环形缓冲挤掉
        self.preroll_frames = max(c["preroll_ms"] // frame_ms,
                                  c["guard_min_speech_ms"] // frame_ms)
        self.min_speech_frames = max(1, c["min_speech_ms"] // frame_ms)
        self.guard_min_speech_frames = max(1, c["guard_min_speech_ms"] // frame_ms)
        self.silence_frames = max(1, c["silence_ms"] // frame_ms)
        # 判停双窗口：只在「注入语义判据 + mode=off」时生效。
        # 下限给反应速度，上限保证永不卡死；guard 档（AI 出声/思考期）仍用 silence_frames。
        self.endpoint_min_frames = max(1, c["endpoint_min_ms"] // frame_ms)
        self.endpoint_max_frames = max(self.endpoint_min_frames,
                                       c["endpoint_max_ms"] // frame_ms)
        self._judge = None
        # 帧长可变（尾帧可能短），句长上限按采样数计
        self.max_utter_samples = int(c["max_utterance_s"] * 16000)
        self.thr_idle = c["thr_idle"]
        self.thr_guard = c["thr_barge_guard"]
        self.ema = c["noise_ema"]
        # 观测心跳：每 1 秒一条（帧数由 frame_ms 推出，不写死 50）
        self.hb_frames = max(1, 1000 // frame_ms)
        self._frames_since_hb = 0
        self._trace = None
        self.noise = 0.006
        # 「播完还原」：播放期照旧学噪声（靠基线抬高防自激），一停就拉回快照；
        # 随后一段时间允许快速向上自适应。
        self._playback_noise: float | None = None
        self.fast_up_frames = max(1, 1000 // frame_ms)
        self._fast_up_frames = 0
        self.reset()

    def set_playback(self, playing: bool) -> None:
        """AI 外放开始/结束（设备侧 PlaybackGate 契约）。

        开始=快照基线；结束=还原快照 + 开快速自适应窗口。
        没有播放过就收到 False 时什么都不做（不影响任何既有行为）。
        """
        if playing:
            if self._playback_noise is None:
                self._playback_noise = self.noise
            return
        snap = self._playback_noise
        if snap is None:
            return
        self._playback_noise = None
        before = self.noise
        self.noise = snap
        self._fast_up_frames = self.fast_up_frames
        self._trace_ev("noise_restore", before=round(before, 4),
                       after=round(self.noise, 4))

    # ------------------------------------------------------------ 观测（可选注入）
    def set_trace(self, fn) -> None:
        """注入事件级观测回调：`fn(kind, **fields)`，kind ∈ hb/start/end。

        未注入时零开销、行为与改造前完全一致。
        """
        self._trace = fn

    def _trace_ev(self, kind: str, **fields) -> None:
        fn = self._trace
        if fn is None:
            return
        try:
            fn(kind, **fields)
        except Exception:
            pass      # 观测绝不影响音频链路

    def set_endpoint_judge(self, fn) -> None:
        """注入「这句说完了没」的语义判据：`fn() -> bool`，同步、必须便宜。

        VAD 只给物理量（静音多长），文本在调用方手里（session 的 ASR partial）。
        传 None = 撤销 → 回到 `silence_ms` 单窗，行为与改造前完全一致。
        """
        self._judge = fn

    def _mode(self, barge_guard) -> str:
        """guard 分档：soft=AI 播放期（短窗保插话）；hard=AI 思考期（长窗防噪声）。
        兼容 bool：False→off，True→hard。"""
        if barge_guard is True:
            return "hard"
        if not barge_guard or barge_guard == "off":
            return "off"
        return str(barge_guard)

    def _thr(self, mode: str) -> float:
        return max(self.thr_guard if mode != "off" else self.thr_idle,
                   self.noise * NOISE_GAIN)

    def push(self, frame: np.ndarray, barge_guard=False):
        """返回 ('idle'|'start'|'speech'|'end', 整句 pcm 或 None)。"""
        mode = self._mode(barge_guard)
        x = frame.astype(np.float32) / 32768.0
        rms = float(np.sqrt(np.mean(x * x))) if x.size else 0.0
        self.recent_rms = rms
        thr = self._thr(mode)
        ev, pcm = self._step(frame, rms, thr, mode)
        # 每秒一条心跳：把 rms / noise / thr / mode / active 钉进日志
        self._frames_since_hb += 1
        if self._frames_since_hb >= self.hb_frames:
            self._frames_since_hb = 0
            self._trace_ev("hb", rms=round(rms, 4), noise=round(self.noise, 4),
                           thr=round(thr, 4), mode=mode, active=self.active)
        return ev, pcm

    def _step(self, frame: np.ndarray, rms: float, thr: float, mode: str):
        speaking = rms > thr

        if not self.active:
            # 噪声基线只学「明显安静」的帧：贴着门槛的小声人声不参与
            if not speaking and rms <= thr * NOISE_TRACK_RATIO:
                up = self.ema["up"]
                if self._fast_up_frames > 0:
                    self._fast_up_frames -= 1
                    up *= NOISE_FAST_UP_GAIN
                self.noise = min(self.ema["cap"], max(
                    NOISE_FLOOR, self.noise * self.ema["down"] + rms * up))
            self.preroll.append(frame)
            if len(self.preroll) > self.preroll_frames:
                self.preroll.pop(0)
            self.speech_run = self.speech_run + 1 if speaking else 0
            # hard 档走长确认窗，soft/off 走普通窗
            need = self.guard_min_speech_frames if mode == "hard" else self.min_speech_frames
            if self.speech_run >= need:
                self.active = True
                self.frames = list(self.preroll)
                self.total = sum(f.size for f in self.frames)
                self.silence_run = 0
                self._trace_ev("start", rms=round(rms, 4), thr=round(thr, 4),
                               need=need, preroll=len(self.preroll))
                return "start", None
            return "idle", None

        self.frames.append(frame)
        self.total += frame.size
        self.silence_run = 0 if speaking else self.silence_run + 1
        over_max = self.total >= self.max_utter_samples
        # 双窗只认「空闲听」：guard 档（AI 出声/思考期）必须保持 silence_ms 单窗
        judge = self._judge if mode == "off" else None
        if judge is None:
            if self.silence_run >= self.silence_frames or over_max:
                return self._end("silence" if not over_max else "max_utter")
            return "speech", None
        if over_max:
            return self._end("max_utter")
        if self.silence_run >= self.endpoint_max_frames:
            return self._end("max")
        if self.silence_run >= self.endpoint_min_frames:
            verdict = self._judge_verdict(judge)
            if verdict is True:
                return self._end("semantic")
            if verdict is None and self.silence_run >= self.silence_frames:
                # 判据没信息（ASR 还没出字）→ 退回改造前的 silence_ms 窗口
                return self._end("silence")
            if verdict is False and not self._hold_logged:
                self._hold_logged = True
                self._trace_ev("hold", silence_ms=self.silence_run * self.frame_ms,
                               max_ms=self.endpoint_max_frames * self.frame_ms)
        return "speech", None

    def _judge_verdict(self, judge):
        """问一次语义判据。返回 True/False；None 原样透传（= 判据没信息）。

        判据自身抛错 → 认为「已说完」（宁可早收，不许卡到上限）。
        """
        try:
            v = judge()
        except Exception:
            return True
        return None if v is None else bool(v)

    def _end(self, by: str) -> tuple[str, np.ndarray]:
        pcm = np.concatenate(self.frames)
        sil = self.silence_run
        self.reset()
        self._trace_ev("end", ms=int(pcm.size / 16), silence_ms=sil * self.frame_ms, by=by)
        return "end", pcm

    def flush(self) -> np.ndarray | None:
        # demo 阈值：total > SR*0.3（按采样数）；过短的半截直接丢
        pcm = None
        was_active = self.active
        if self.active and self.frames and self.total > 16000 * 0.3:
            pcm = np.concatenate(self.frames)
        sil = self.silence_run
        self.reset()
        if was_active:
            self._trace_ev("end", ms=0 if pcm is None else int(pcm.size / 16),
                           silence_ms=sil * self.frame_ms, flushed=True,
                           by="flushed", dropped=pcm is None)
        return pcm

    def reset(self) -> None:
        self.active = False
        self.frames: list[np.ndarray] = []
        self.preroll: list[np.ndarray] = []
        self.speech_run = 0
        self.silence_run = 0
        self.total = 0
        self.recent_rms = 0.0
        self._hold_logged = False