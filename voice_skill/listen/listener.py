"""听侧统一入口 ``Listener``：串联 VAD / ASR / 回声槽 / 打断判定 / hooks。

- 配置：``None`` = 分层加载（listen.default.yaml + 用户覆盖）；``str/Path`` = 显式文件；
  ``dict`` = 直接作为最高覆盖层传入。
- ``push(frame)`` 接受 int16 ndarray(320) 或 bytes(640)，返回 ``ListenEvent`` 列表：
  ``type ∈ {start, speech, end}``；到 ``end`` 时产出整句文本 ``text`` 与判定
  ``verdict`` / ``detail``（``barge.enabled=false`` 时 verdict/detail 为 None）。
- 开关：顶层 ``enabled``、``echo.enabled``、``barge.enabled``、``asr.enabled``；
  关闭的能力不初始化、不加载重依赖、不 import 自定义槽位；调用被关闭的 API 报明确错误。
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..config import is_enabled, load_listen_config
from ..errors import ConfigError
from ..hooks import Hooks
from ..policy import runlog
from ..slots import instantiate_slot
from .barge import BargeJudge, create_barge
from .echo import ECHO_RECENT_SENTENCES, create_audio_gate, create_text_gate


@dataclass
class ListenEvent:
    type: str                       # "start" | "speech" | "end"
    pcm: object = None
    text: str | None = None
    verdict: str | None = None      # real / echo / backchannel / noise；barge 关闭时 None
    detail: str | None = None


def _run_sync(coro):
    """同步桥接协程：当前线程无运行中 loop → asyncio.run；否则另起线程跑。"""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class _SlotAsrEngine:
    """把自定义 ASR 槽位（AsrProvider 鸭子类型）适配成 Listener 需要的异步引擎面。"""

    def __init__(self, provider: Any, spec: str):
        self.provider = provider
        self.spec = spec

    def state(self) -> str:
        state = getattr(self.provider, "state", None)
        return state() if callable(state) else "ready"

    async def warmup(self) -> None:
        fn = getattr(self.provider, "warmup_sync", None)
        if callable(fn):
            await asyncio.to_thread(fn)
            return
        fn = getattr(self.provider, "warmup", None)
        if callable(fn):
            res = fn()
            if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
                await res

    async def transcribe(self, pcm: bytes, last_text: str | None = None,
                         prompt: str | None = None) -> str:
        fn = getattr(self.provider, "transcribe_sync", None)
        if callable(fn):
            try:
                out = await asyncio.to_thread(fn, pcm, prompt=prompt)
            except TypeError:
                out = await asyncio.to_thread(fn, pcm)
            return str(out or "")
        fn = getattr(self.provider, "transcribe", None)
        if callable(fn):
            res = fn(pcm)
            if asyncio.iscoroutine(res) or hasattr(res, "__await__"):
                res = await res
            return str(res or "")
        raise ConfigError(f"asr 槽位 {self.spec!r} 缺少 transcribe_sync / transcribe 方法")


class Listener:
    """听侧门面：VAD → (echo.audio) → VAD 事件 → ASR → echo.text → barge → hooks。"""

    def __init__(self, config: Any = None):
        self.config = load_listen_config(config)
        if not is_enabled(self.config):
            raise ConfigError("listen.enabled=false，请在 listen.yaml 打开（或去掉该开关）")
        self.listen_enabled = True

        # 回声音频槽（即使 echo 关闭也不 import 自定义槽位）
        self._echo_enabled = is_enabled(self.config, "echo")
        echo_cfg = self.config.get("echo") or {}
        if self._echo_enabled:
            self._audio_gate = create_audio_gate(echo_cfg.get("audio"))
            self._text_gate = create_text_gate(echo_cfg.get("text"))
            recent_cfg = (echo_cfg.get("text") or {}).get("recent_sentences")
            self._recent_capacity = int(recent_cfg or ECHO_RECENT_SENTENCES)
        else:
            self._audio_gate = None
            self._text_gate = None
            self._recent_capacity = ECHO_RECENT_SENTENCES
        self._ai_recent: list[str] = []
        self._reference: bytes | None = None

        # 打断判定（barge.enabled=false 时不初始化、不 import 自定义槽位）
        self._barge_enabled = is_enabled(self.config, "barge")
        self.barge: BargeJudge | None = (
            create_barge(self.config.get("barge") or {}) if self._barge_enabled else None
        )

        # VAD（内置 energy 或 pkg.mod:Class）
        vad_cfg = self.config.get("vad") or {}
        self.vad = self._build_vad(vad_cfg)
        self.vad_provider = str(vad_cfg.get("provider", "energy"))

        # ASR（asr.enabled=false 时不初始化、不 import 重依赖）
        asr_cfg = self.config.get("asr") or {}
        self._asr_enabled = asr_cfg.get("enabled", True) is not False
        if self._asr_enabled:
            self.asr, self.asr_provider = self._build_asr(asr_cfg)
        else:
            self.asr, self.asr_provider = None, None
        self._last_text: str | None = None

        # hooks（同步 Listener：不接受 async hook）
        self.hooks = Hooks(self.config.get("hooks") or {}, allow_async=False, side="listen.")

    # ------------------------------------------------------------------ 装配

    @staticmethod
    def _build_vad(vad_cfg: dict):
        provider_spec = vad_cfg.get("provider", "energy")
        if isinstance(provider_spec, str) and ":" in provider_spec:
            obj = instantiate_slot(provider_spec, expected="vad")
            for method in ("push", "flush", "reset"):
                if not callable(getattr(obj, method, None)):
                    raise ConfigError(
                        f"vad 槽位 {provider_spec!r} 须提供 {method}() 方法"
                    )
            return obj
        from . import create_vad

        return create_vad(vad_cfg)

    @staticmethod
    def _build_asr(asr_cfg: dict):
        provider_spec = asr_cfg.get("provider")
        if isinstance(provider_spec, str) and ":" in provider_spec:
            obj = instantiate_slot(provider_spec, expected="asr")
            return _SlotAsrEngine(obj, provider_spec), provider_spec
        from . import create_asr

        return create_asr(asr_cfg), provider_spec

    # ------------------------------------------------------------------ 推送帧

    def _frame_to_array(self, frame: Any) -> np.ndarray:
        if isinstance(frame, (bytes, bytearray, memoryview)):
            arr = np.frombuffer(bytes(frame), dtype=np.int16)
        else:
            arr = np.asarray(frame)
        if arr.dtype != np.int16:
            arr = arr.astype(np.int16)
        return arr

    def push(self, frame: Any, *, barge_guard: Any = False) -> list[ListenEvent]:
        arr = self._frame_to_array(frame)
        if self._echo_enabled and self._audio_gate is not None:
            processed = self._audio_gate.process(arr.tobytes(), reference=self._reference)
            arr = np.frombuffer(processed, dtype=np.int16)
        ev, pcm = self.vad.push(arr, barge_guard=barge_guard)
        if ev == "idle":
            return []
        self.hooks.emit("on_vad_event", kind=ev, pcm=pcm)
        if ev == "end":
            return [self._finish_utterance(pcm)]
        return [ListenEvent(type=ev)]

    def flush(self) -> list[ListenEvent]:
        pcm = self.vad.flush()
        if pcm is None:
            return []
        self.hooks.emit("on_vad_event", kind="end", pcm=pcm)
        return [self._finish_utterance(pcm)]

    def _finish_utterance(self, pcm) -> ListenEvent:
        voice_ms = int(pcm.size / 16) if hasattr(pcm, "size") else 0
        text = ""
        if self.asr is not None:
            try:
                text = self._transcribe_pcm(pcm.tobytes()) or ""
            except Exception as exc:  # noqa: BLE001 - 识别失败不炸听链路
                runlog.warn(f"[listen] ASR 失败（本句文本为空）: {exc}")
                text = ""
        verdict: str | None = None
        detail: str | None = None

        echo_decided = False
        if self._echo_enabled and self._text_gate is not None and text:
            recent = tuple(self._ai_recent)
            is_echo = False
            try:
                is_echo = bool(self._text_gate.is_echo(text, recent))
            except Exception as exc:  # noqa: BLE001
                runlog.warn(f"[listen] echo.text 判定异常（按非回声放行）: {exc}")
            self.hooks.emit(
                "on_echo_decision", is_echo=is_echo, text=text, ai_recent=recent
            )
            echo_decided = True
            if is_echo:
                verdict, detail = "echo", "echo"

        if verdict is None and self.barge is not None:
            v, d = self.barge.classify(text, lane="barge", voice_ms=voice_ms)
            verdict, detail = v.value if hasattr(v, "value") else str(v), d
        if verdict is not None:
            self.hooks.emit(
                "on_barge_verdict",
                verdict=verdict, detail=detail, text=text, lane="barge", voice_ms=voice_ms,
            )

        event = ListenEvent(type="end", pcm=pcm, text=text, verdict=verdict, detail=detail)
        self.hooks.emit(
            "on_utterance",
            text=text, pcm=pcm, verdict=verdict, detail=detail, voice_ms=voice_ms,
            echo_decided=echo_decided,
        )
        return event

    # ------------------------------------------------------------------ 显式 API

    def reset(self) -> None:
        self.vad.reset()
        if self.barge is not None:
            self.barge.reset()
        self._ai_recent.clear()
        self._last_text = None
        if self._audio_gate is not None:
            self._audio_gate.reset()

    def set_playback(self, playing: bool, *, reference: bytes | None = None) -> None:
        """``PlaybackGate`` 契约：播放开始快照 / 结束还原；同时记录可选回声参考音频。"""
        if playing:
            self._reference = reference
        else:
            self._reference = None
        setter = getattr(self.vad, "set_playback", None)
        if callable(setter):
            setter(playing)

    def note_ai_sentence(self, text: str) -> None:
        """记一句真正下发过音频的 AI 文本（回声基准 + 打断判定共用）。"""
        self._ai_recent.append(text)
        del self._ai_recent[:-self._recent_capacity]
        if self.barge is not None:
            self.barge.note_ai_sentence(text)

    def judge(self, text: str, *, lane: str = "barge", voice_ms: int = 0) -> tuple[str, str]:
        """显式判定一句用户话（barge 关闭时报明确错误）。"""
        if self.barge is None:
            raise ConfigError("barge.enabled=false，请在 listen.yaml 打开（再调用 judge）")
        verdict, detail = self.barge.classify(text, lane=lane, voice_ms=voice_ms)
        value = verdict.value if hasattr(verdict, "value") else str(verdict)
        return value, detail

    def transcribe(self, path: str | Path) -> str:
        """便捷一次性转写 wav 文件（16k / 单声道 / 16bit）。"""
        if self.asr is None:
            raise ConfigError("asr.enabled=false，请在 listen.yaml 打开（再调用 transcribe）")
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(str(p))
        try:
            with wave.open(str(p), "rb") as w:
                if w.getnchannels() != 1 or w.getsampwidth() != 2:
                    raise ConfigError(f"transcribe 仅支持 16bit 单声道 wav: {p}")
                rate = w.getframerate()
                if rate != 16000:
                    raise ConfigError(f"transcribe 需要 16k 采样率，实际 {rate}: {p}")
                pcm = w.readframes(w.getnframes())
        except wave.Error as exc:
            raise ConfigError(f"无法解析 wav {p}: {exc}") from exc
        return self._transcribe_pcm(pcm) or ""

    def _ensure_asr_ready(self) -> None:
        if self.asr is None:
            return
        if self.asr.state() != "ready":
            _run_sync(self.asr.warmup())
        if self.asr.state() != "ready":
            raise RuntimeError(f"asr 未就绪（state={self.asr.state()}）")

    def _transcribe_pcm(self, pcm: bytes) -> str:
        if self.asr is None:
            return ""
        self._ensure_asr_ready()
        text = _run_sync(self.asr.transcribe(pcm, last_text=self._last_text))
        if text:
            self._last_text = text
        return text

    def explain(self) -> dict:
        """配置来源 + 各开关/槽位当前生效值（排障用）。"""
        return {
            "listener_enabled": self.listen_enabled,
            "asr_configured": self._asr_enabled,
            "config": self.config.explain(),
            "enabled": {
                "listen": self.listen_enabled and is_enabled(self.config),
                "asr": self._asr_enabled,
                "echo": self._echo_enabled,
                "barge": self._barge_enabled,
            },
            "providers": {
                "vad": self.vad_provider,
                "asr": self.asr_provider,
                "echo.audio": (self.config.get("echo") or {}).get("audio", {}).get("provider")
                if self._echo_enabled else None,
                "echo.text": (self.config.get("echo") or {}).get("text", {}).get("provider")
                if self._echo_enabled else None,
                "barge": (self.config.get("barge") or {}).get("provider")
                if self._barge_enabled else None,
            },
            "hooks": self.hooks.names(),
        }
