"""voice-skill：语音包（听 / 通用流式说 / 音色 三模块）。

- 听（VAD / ASR / 音频帧 / 回声 / 打断）：``voice_skill.listen`` / ``voice_skill.audio``，
  按 extras 安装：``voice-skill[listen]``（numpy + aiohttp）、
  ``voice-skill[listen-local]``（numpy + sherpa-onnx）。
- 通用流式说：``voice_skill.tts``，按 extras 安装 ``voice-skill[tts]``。
- 音色（八声线 TTS）：``voice_skill.voice.speak`` / ``voice_skill.speak``（voice-bff CLI），
  按 extras 安装 ``voice-skill[speak]``（openai + edge-tts）。
- 三模块配置：``voice_skill.config``（三条独立链；base 依赖仅 PyYAML）。
- 策略 / 日志：``voice_skill.policy``（纯 stdlib）。

``import voice_skill`` 本身零重依赖；听侧能力通过模块级 ``__getattr__`` 惰性导出。
注意：不在此处把 ``speak`` 绑定成函数，避免遮蔽同名子模块 ``voice_skill.speak``；
说侧入口请用 ``voice_skill.voice.speak`` 或 ``import voice_skill.speak``。
"""
from __future__ import annotations

__version__ = "0.5.0"

__all__ = [
    "__version__",
    "listen",
    "EnergyVAD", "resolve_params", "AsrEngine", "AsrNotReady",
    "create_vad", "create_asr",
    "Listener", "ListenEvent",
    "Voice",
]

_LAZY = {
    "listen": ("voice_skill.listen", None),
    "EnergyVAD": ("voice_skill.listen.vad.energy", "EnergyVAD"),
    "resolve_params": ("voice_skill.listen.vad.params", "resolve_params"),
    "AsrEngine": ("voice_skill.listen.asr.engine", "AsrEngine"),
    "AsrNotReady": ("voice_skill.listen.asr.engine", "AsrNotReady"),
    "create_vad": ("voice_skill.listen", "create_vad"),
    "create_asr": ("voice_skill.listen", "create_asr"),
    "Listener": ("voice_skill.listen", "Listener"),
    "ListenEvent": ("voice_skill.listen", "ListenEvent"),
    "Voice": ("voice_skill.facade", "Voice"),
}


def __getattr__(name: str):
    target = _LAZY.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    module_name, attr = target
    mod = importlib.import_module(module_name)
    return mod if attr is None else getattr(mod, attr)