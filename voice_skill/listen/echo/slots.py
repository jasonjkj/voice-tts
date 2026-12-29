"""回声槽位装配：``echo.audio`` / ``echo.text`` 的内置名与 ``pkg.mod:Class`` 替换。"""
from __future__ import annotations

from ...errors import ConfigError
from ...policy import runlog
from ...slots import instantiate_slot
from .audio import NoneEchoCanceller, SafeEchoCanceller
from .text_gate import ECHO_MIN_CHARS, ECHO_RECENT_SENTENCES, TextEchoGate


class _CallableTextGate:
    """把函数式自定义回声闸 ``is_echo(text, ai_recent)`` 适配成对象。"""

    def __init__(self, fn):
        self._fn = fn

    def is_echo(self, text: str, ai_recent) -> bool:
        return bool(self._fn(text, ai_recent))


class SafeTextGate:
    """包装自定义文本回声闸：运行期异常记日志并按「非回声」放行。"""

    def __init__(self, gate):
        self.gate = gate

    def is_echo(self, text: str, ai_recent) -> bool:
        try:
            return bool(self.gate.is_echo(text, ai_recent))
        except Exception as exc:  # noqa: BLE001 - 槽位兜底：异常不炸听链路
            runlog.warn(f"[echo.text] 自定义回声闸异常，按非回声放行: {exc}")
            return False


def create_text_gate(cfg: dict | None = None):
    """按 ``echo.text`` 段装配文本回声闸：内置 ``text`` 或 ``pkg.mod:Class``。"""
    cfg = cfg or {}
    provider = cfg.get("provider", "text")
    min_chars = int(cfg.get("min_chars", ECHO_MIN_CHARS))
    recent = int(cfg.get("recent_sentences", ECHO_RECENT_SENTENCES))
    if provider in ("text", "", None):
        base = TextEchoGate(min_chars=min_chars, recent_sentences=recent)
    else:
        obj = instantiate_slot(provider, expected="echo.text")
        if hasattr(obj, "is_echo"):
            base = obj
        elif callable(obj):
            base = _CallableTextGate(obj)
        else:
            raise ConfigError(
                f"echo.text 槽位 {provider!r} 须提供 is_echo(text, ai_recent) 方法或为可调用对象"
            )
    return SafeTextGate(base)


def create_audio_gate(cfg: dict | None = None):
    """按 ``echo.audio`` 段装配音频回声槽：内置 ``none`` 或 ``pkg.mod:Class``。"""
    cfg = cfg or {}
    provider = cfg.get("provider", "none")
    if provider in ("none", "", None):
        return NoneEchoCanceller()
    inner = instantiate_slot(provider, expected="echo.audio")
    if not (callable(getattr(inner, "process", None)) and callable(getattr(inner, "reset", None))):
        raise ConfigError(
            f"echo.audio 槽位 {provider!r} 须提供 process(frame, reference=None) 与 reset() 方法"
        )
    return SafeEchoCanceller(inner)
