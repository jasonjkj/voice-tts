"""Vad 协议与共享类型（``PlaybackGate`` 已归位到 ``listen/echo/gate.py``，这里 re-export 兼容）。"""
from __future__ import annotations

from typing import Protocol

import numpy as np

from ..echo.gate import PlaybackGate  # noqa: F401 - re-export 兼容旧导入路径

Event = str  # "idle" | "start" | "speech" | "end"


class Vad(Protocol):
    def push(self, frame: np.ndarray, barge_guard: bool = False) -> tuple[Event, np.ndarray | None]: ...
    def flush(self) -> np.ndarray | None: ...
    def reset(self) -> None: ...
