"""listen.echo：回声两层（软件文本闸 + 音频槽）与 ``PlaybackGate`` 协议。

- 设备层 AEC 不在本包；宿主按 ``PlaybackGate`` 对接，或经 ``echo.audio`` 槽注入实现。
- 预置导出：``echo_norm`` / ``echo_hit`` / ``PlaybackGate`` / 两个槽的装配函数。
"""
from __future__ import annotations

from .audio import EchoCanceller, NoneEchoCanceller, SafeEchoCanceller
from .gate import PlaybackGate
from .slots import SafeTextGate, create_audio_gate, create_text_gate
from .text_gate import (
    ECHO_MIN_CHARS,
    ECHO_RECENT_SENTENCES,
    TextEchoGate,
    echo_hit,
    echo_norm,
)

__all__ = [
    "PlaybackGate",
    "EchoCanceller",
    "NoneEchoCanceller",
    "SafeEchoCanceller",
    "TextEchoGate",
    "SafeTextGate",
    "ECHO_MIN_CHARS",
    "ECHO_RECENT_SENTENCES",
    "echo_norm",
    "echo_hit",
    "create_text_gate",
    "create_audio_gate",
]
