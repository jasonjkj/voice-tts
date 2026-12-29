"""通用流式说（tts）：按句 lookahead 预取、多 provider 链、情绪映射（迁自 host-app）。

公开入口::

    from voice_skill.tts import speak_stream
    async for chunk, mime in speak_stream("睡吧，我在", mood="tender"):
        play(chunk, mime)

底层可选导出：``TtsEngine`` / ``create`` / ``stream_synth`` / ``clean_for_tts`` /
``SentenceSplitter`` / ``split_sentences``。配置读 ``config/tts.default.yaml`` 的分层链
（见 ``voice_skill.config``），依赖按 extras 安装 ``voice-skill[tts]``。
"""
from __future__ import annotations

import copy
from typing import AsyncIterator

from .clean import clean_for_tts
from .engine import FALLBACK_MIME, TtsEngine
from .pipeline import stream_synth
from .splitter import SentenceSplitter, split_sentences


def create(cfg: dict, **kw) -> TtsEngine:
    """按 tts 配置段装配引擎（底层导出，等价于 ``TtsEngine(cfg, **kw)``）。"""
    return TtsEngine(cfg, **kw)


async def speak_stream(
    text: str,
    *,
    config=None,
    mood: str | None = None,
    role: str | None = None,
    voice: str | None = None,
) -> AsyncIterator[tuple[bytes, str]]:
    """通用流式说：文本 → 按句切分 → 引擎链合成 → 异步产出 ``(chunk, mime)``。

    参数：
    - ``config``：显式配置（路径 / dict）；缺省走 ``config/tts.default.yaml`` 分层链。
    - ``mood``：显式 mood 覆盖（英文 id，如 ``tender``）；缺省交给 emotion 裁决链。
    - ``role``：仅对 voice-skill provider 生效的角色英文 id（默认 default）。
    - ``voice``：按连接覆盖音色（只有声明 SPEAKER 能力的环会吃，如 edge-direct）。
    - hooks（``tts.yaml`` 的 ``hooks``）：``on_sentence`` / ``on_chunk`` /
      ``on_provider_fallback`` / ``on_error``，支持同步与 async 函数；异常只记日志。

    ``mime`` 随数据走（某句落到哪个 provider 就带哪个 mime）。
    """
    from ..config import is_enabled, load_tts_config
    from ..config.loader import OLD_MOOD_KEYS, OLD_ROLE_KEYS
    from ..errors import ConfigError
    from ..hooks import Hooks

    if not text or not text.strip():
        raise ValueError("text 不能为空")
    if isinstance(mood, str) and mood in OLD_MOOD_KEYS:
        raise ConfigError(
            f"旧中文值 mood={mood} → 0.5.0 起为 {OLD_MOOD_KEYS[mood]}（中文仅用于 label；请改英文 id）"
        )
    if isinstance(role, str) and role in OLD_ROLE_KEYS:
        raise ConfigError(
            f"旧中文值 role={role} → 0.5.0 起为 {OLD_ROLE_KEYS[role]}（中文仅用于 label；请改英文 id）"
        )

    cfg = load_tts_config(config)
    if not is_enabled(cfg):
        raise ConfigError("tts.enabled=false，请在 tts.yaml 打开（或去掉该开关）")

    hooks = Hooks(cfg.get("hooks") or {}, allow_async=True, side="tts.")

    engine_cfg = cfg
    if role:
        # 仅影响 voice-skill provider（其他 provider 无 role 概念）；深拷贝避免污染缓存配置
        engine_cfg = copy.deepcopy(dict(cfg))
        vs = (engine_cfg.get("providers") or {}).get("voice-skill")
        if isinstance(vs, dict):
            vs["role"] = role

    engine = create(engine_cfg)
    if hooks.has("on_provider_fallback"):
        engine.on_fallback = lambda ring, active: hooks.emit_async(
            "on_provider_fallback", ring=ring, active=active
        )

    splitter = SentenceSplitter(cfg.get("sentence"))
    sentences = splitter.feed(text) + splitter.final()

    async def _sentence_stream():
        for idx, sentence in enumerate(sentences):
            await hooks.emit_async("on_sentence", text=sentence, index=idx)
            yield idx, sentence

    try:
        async for idx, data, last, mime in stream_synth(
            engine,
            _sentence_stream(),
            lookahead=int(cfg.get("lookahead", 1) or 0),
            base_speaker=voice,
            emotion=mood,
        ):
            if data:
                await hooks.emit_async(
                    "on_chunk", chunk=data, mime=mime, index=idx, last=last
                )
                yield data, mime
            else:
                await hooks.emit_async(
                    "on_error", message=f"第 {idx} 句合成失败（全链无音频）", index=idx
                )
    except Exception as exc:
        await hooks.emit_async("on_error", message=str(exc))
        raise
    finally:
        close = getattr(engine, "close", None)
        if callable(close):
            await close()


__all__ = [
    "speak_stream",
    "TtsEngine",
    "create",
    "stream_synth",
    "clean_for_tts",
    "SentenceSplitter",
    "split_sentences",
    "FALLBACK_MIME",
]
