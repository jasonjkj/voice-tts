"""voice_skill.listen.asr：ASR 引擎、过滤链、热词与 providers。

移植自 host-app ``asr/bff.py`` + ``asr/core/*``（2026-12-26）。
"""
from __future__ import annotations

from .engine import (
    AsrEngine,
    AsrNotReady,
    import_requirements,
    missing_requirements,
)
from .filters import TextSource

__all__ = [
    "create", "create_asr", "AsrEngine", "AsrNotReady", "TextSource",
    "missing_requirements", "import_requirements",
]


def create(cfg: dict) -> AsrEngine:
    return AsrEngine(cfg)


create_asr = create