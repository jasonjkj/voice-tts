"""vad 子包统一入口：create(cfg) 装配 provider + selftest。

provider 注册与 asr 同构：**插文件即注册**。约定 ``providers/<name>.py``
暴露 ``create(entry)``，返回实现 ``listen/vad/base.py`` 中 ``Vad`` 协议的对象。

参数默认值只有一个来源（``vad/params.py``），selftest 与线上装配走同一条
``resolve_params()`` 路径。
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

__all__ = ["create", "EnergyVAD", "resolve_params", "Vad", "PlaybackGate", "main"]

#: 老硬编码表：仅兼容「provider 名 != 模块名」的历史遗留。
TYPE_MODULES: dict[str, str] = {}


def _discover_provider_modules() -> dict[str, str]:
    """扫描本域 providers/ 目录：文件名即 provider 名（兼容连字符/下划线两种写法）。"""
    out: dict[str, str] = {}
    pdir = Path(__file__).resolve().parent / "providers"
    if not pdir.is_dir():
        return out
    for f in pdir.glob("*.py"):
        stem = f.stem
        if stem.startswith("_") or stem == "__init__":
            continue
        out.setdefault(stem, stem)
        out.setdefault(stem.replace("_", "-"), stem)
    return out


def _resolve_module(name: str) -> str | None:
    """provider 名 → 模块名。先查老表（历史命名），再查目录发现。"""
    if name in TYPE_MODULES:
        return TYPE_MODULES[name]
    discovered = _discover_provider_modules()
    for key in (name, name.replace("-", "_"), name.replace("-", "_") + "_impl"):
        if key in discovered:
            return discovered[key]
    return None


def create(cfg: dict | None = None):
    """cfg = 整个 vad 段（含 provider 指针与 providers 注册表）；fail-closed。"""
    if not cfg:  # 自检便利：无配置时用内置默认能量 VAD
        cfg = {"provider": "energy", "providers": {"energy": {}}}
    name = cfg.get("provider", "energy")
    table = cfg.get("providers") or {}
    if name not in table:
        raise ValueError(f"vad.provider 指向 {name!r}，providers 中没有该项")
    entry = table[name] or {}
    if entry.get("enabled", True) is False:
        raise ValueError(f"vad provider {name!r} 未启用（enabled: false）")
    module = _resolve_module(name)
    if module is None:
        raise ValueError(
            f"vad provider {name!r} 无实现"
            f"（listen/vad/providers/ 里没有 {name.replace('-', '_')}.py）")
    mod = importlib.import_module(f".providers.{module}", __package__)
    factory = getattr(mod, "create", None)
    if not callable(factory):
        raise ValueError(f"vad provider 模块 {module!r} 缺 create(entry) 入口")
    return factory(entry)


def __getattr__(name: str):
    """惰性导出：只在实际访问时 import（import 本包不拉起 numpy）。"""
    if name in ("EnergyVAD",):
        from .energy import EnergyVAD
        return EnergyVAD
    if name in ("resolve_params",):
        from .params import resolve_params
        return resolve_params
    if name in ("Vad", "PlaybackGate"):
        from . import base
        return getattr(base, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# ----------------------------------------------------------------- CLI
def _sine(n_samples: int, amp: float = 0.2, freq: float = 440.0):
    import numpy as np
    t = np.arange(n_samples) / 16000.0
    return (amp * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)


def _selftest() -> int:
    import numpy as np
    vad = create()
    resolved = getattr(vad, "resolved", None)
    if resolved is not None:
        print("[vad] selftest 生效参数（优先级 entry > config > fallback）:")
        for line in resolved.lines():
            print(f"[vad]   {line}")
    frame = 320
    events = []

    def feed(samples, guard=False):
        out = []
        for pos in range(0, len(samples), frame):
            out.append(vad.push(samples[pos:pos + frame], barge_guard=guard))
        return out

    feed(np.zeros(20 * frame, dtype=np.int16))
    r = feed(_sine(20 * frame))
    assert any(e == "start" for e, _ in r), r
    r = feed(np.zeros(40 * frame, dtype=np.int16))
    assert any(e == "end" for e, _ in r), r
    assert any(pcm is not None for _, pcm in r)
    events.append("sine start/end ok")

    vad.reset()
    r = feed(np.zeros(50 * frame, dtype=np.int16))
    assert all(e == "idle" for e, _ in r), r
    events.append("silence all-idle ok")

    vad.reset()
    rng = np.random.default_rng(7)
    noise = (rng.standard_normal(60 * frame) * 0.001 * 32767).astype(np.int16)
    r = feed(noise)
    assert all(e == "idle" for e, _ in r), r
    events.append("low-noise no-trigger ok")

    for guard, expect_start in ((False, True), (True, False)):
        vad.reset()
        feed(np.zeros(200 * frame, dtype=np.int16), guard=guard)
        r = feed(_sine(20 * frame, amp=0.012), guard=guard)
        got = any(e == "start" for e, _ in r)
        assert got == expect_start, (guard, r)
    events.append("barge_guard 双面 ok")

    print("[vad] selftest ok:", "; ".join(events))
    return 0


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] == "selftest":
        return _selftest()
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())