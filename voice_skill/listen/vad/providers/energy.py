"""energy provider 的注册入口。

实现仍在 ``listen/vad/energy.py``；这里只做「模块 → create(cfg)」的注册适配。
"""
from __future__ import annotations

from ..energy import EnergyVAD


def create(cfg: dict | None = None) -> EnergyVAD:
    return EnergyVAD(cfg)