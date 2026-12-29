"""listen：听侧统一入口（VAD / ASR）。

只暴露接口与惰性导出；``import voice_skill.listen`` 不会拉起 numpy / aiohttp /
sherpa_onnx，保证裸安装可 import，重依赖在真正使用某个能力时才加载。

本轮（0.4.0）纳入：
- VAD：EnergyVAD（能量 VAD，回声基线还原 / 判停双窗 / trace）、resolve_params 单一来源、
  Vad / PlaybackGate Protocol；
- ASR：AsrEngine（provider 自动发现、流式策略裁决、热词偏置、过滤链）、
  providers：fake / volc-plan-asr（aiohttp）/ sensevoice / x-asr（sherpa_onnx）。
"""
from __future__ import annotations

__all__ = [
    "Vad", "PlaybackGate", "EnergyVAD", "resolve_params",
    "create_vad", "create_asr",
    "AsrEngine", "AsrNotReady", "TextSource",
    "missing_requirements", "import_requirements",
    "BargeJudge", "Verdict", "GateContext", "classify", "create_barge",
    "echo_norm", "echo_hit", "create_text_gate", "create_audio_gate",
    "Listener", "ListenEvent",
]

_LAZY = {
    "Vad": ("voice_skill.listen.vad.base", "Vad"),
    "PlaybackGate": ("voice_skill.listen.echo.gate", "PlaybackGate"),
    "EnergyVAD": ("voice_skill.listen.vad.energy", "EnergyVAD"),
    "resolve_params": ("voice_skill.listen.vad.params", "resolve_params"),
    "AsrEngine": ("voice_skill.listen.asr.engine", "AsrEngine"),
    "AsrNotReady": ("voice_skill.listen.asr.engine", "AsrNotReady"),
    "TextSource": ("voice_skill.listen.asr.filters", "TextSource"),
    "missing_requirements": ("voice_skill.listen.asr.engine", "missing_requirements"),
    "import_requirements": ("voice_skill.listen.asr.engine", "import_requirements"),
    "BargeJudge": ("voice_skill.listen.barge", "BargeJudge"),
    "Verdict": ("voice_skill.listen.barge", "Verdict"),
    "GateContext": ("voice_skill.listen.barge", "GateContext"),
    "classify": ("voice_skill.listen.barge", "classify"),
    "create_barge": ("voice_skill.listen.barge", "create_barge"),
    "echo_norm": ("voice_skill.listen.echo", "echo_norm"),
    "echo_hit": ("voice_skill.listen.echo", "echo_hit"),
    "create_text_gate": ("voice_skill.listen.echo", "create_text_gate"),
    "create_audio_gate": ("voice_skill.listen.echo", "create_audio_gate"),
    "Listener": ("voice_skill.listen.listener", "Listener"),
    "ListenEvent": ("voice_skill.listen.listener", "ListenEvent"),
}


def create_vad(cfg: dict | None = None):
    """按配置装配 VAD（cfg 结构同原 host-app vad 段：provider + providers）。"""
    from .vad import create
    return create(cfg)


def create_asr(cfg: dict):
    """按配置装配 ASR 引擎（cfg 结构同原 host-app asr 段：provider + providers + context_bias）。"""
    from .asr.engine import AsrEngine
    return AsrEngine(cfg)


def __getattr__(name: str):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    module_name, attr = target
    return getattr(importlib.import_module(module_name), attr)