"""listen.barge：打断判定（状态持有者 BargeJudge + 纯函数规则 classify + 槽位装配）。"""
from __future__ import annotations

from .judge import BARGE_SR, BargeJudge
from .rules import (
    ECHO_MIN_CHARS,
    ECHO_RECENT_SENTENCES,
    GateContext,
    Verdict,
    classify,
    command_span,
    echo_hit,
    echo_norm,
    is_backchannel,
    keyword_hit,
    real_chars,
)
from .slots import CustomBargeJudge, create_barge

__all__ = [
    "BARGE_SR",
    "BargeJudge",
    "CustomBargeJudge",
    "Verdict",
    "GateContext",
    "ECHO_MIN_CHARS",
    "ECHO_RECENT_SENTENCES",
    "echo_norm",
    "echo_hit",
    "classify",
    "command_span",
    "keyword_hit",
    "is_backchannel",
    "real_chars",
    "create_barge",
]
