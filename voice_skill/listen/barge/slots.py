"""打断判定槽位：默认 ``builtin``（迁入的 BargeJudge）；自定义 ``pkg.mod:Class`` 或函数。

自定义契约：
    def judge(text: str, *, lane: str = "barge", voice_ms: int = 0, ctx=None) -> tuple[str, str]:
        # ctx: GateContext（ai_recent / keywords / min_voice_ms / min_text_chars / ai_asked_question）
        return "real", "my_rule"    # (verdict, detail)

运行期异常 → 记日志并按「不打断」放行（返回 noise/provider_error）；启动期导不进 /
签名不对 → fail-closed。
"""
from __future__ import annotations

from ...errors import ConfigError
from ...policy import runlog
from ...slots import instantiate_slot
from .judge import BargeJudge
from .rules import Verdict


#: 与 config/listen.default.yaml 的 barge 段保持一致（无配置时的兜底，禁止第三套默认漂移）
DEFAULT_KEYWORDS = ("打断", "停下", "停一下", "别说了", "闭嘴", "暂停", "stop", "cancel")
DEFAULT_MIN_AUDIO_S = 0.3
DEFAULT_MIN_VOICE_MS = 500
DEFAULT_MIN_TEXT_CHARS = 2


class _CallableJudge:
    """把函数式自定义判定 ``judge(text, *, lane, voice_ms, ctx)`` 适配成对象。"""

    def __init__(self, fn):
        self._fn = fn

    def judge(self, text: str, *, lane: str = "barge", voice_ms: int = 0, ctx=None):
        return self._fn(text, lane=lane, voice_ms=voice_ms, ctx=ctx)


class CustomBargeJudge(BargeJudge):
    """保留回声基准 / 关键词状态，裁决交给自定义槽位；异常按不打断放行。"""

    def __init__(self, *, provider, keywords, min_audio_s, min_voice_ms, min_text_chars):
        super().__init__(
            keywords=keywords,
            min_audio_s=min_audio_s,
            min_voice_ms=min_voice_ms,
            min_text_chars=min_text_chars,
        )
        self.provider = provider
        self.provider_spec = provider

    def classify(self, norm: str, *, lane: str,
                 voice_ms: int = 0) -> tuple[Verdict, str]:
        try:
            raw = self.provider.judge(
                norm, lane=lane, voice_ms=voice_ms, ctx=self.context()
            )
            verdict_raw, detail = raw
            return Verdict(verdict_raw), str(detail)
        except Exception as exc:  # noqa: BLE001 - 槽位兜底：宁可漏停，不可误停
            runlog.warn(f"[barge] 自定义打断判定异常，按不打断放行: {exc}")
            return Verdict.NOISE, "provider_error"


def create_barge(cfg: dict | None = None) -> BargeJudge:
    """按 ``listen.barge`` 段装配打断判定持有者（内置 ``builtin`` 或 ``pkg.mod:Class``）。"""
    cfg = cfg or {}
    keywords = list(cfg.get("keywords") if cfg.get("keywords") is not None else DEFAULT_KEYWORDS)
    min_audio_s = float(cfg.get("min_audio_s", DEFAULT_MIN_AUDIO_S))
    min_voice_ms = int(cfg.get("min_voice_ms", DEFAULT_MIN_VOICE_MS))
    min_text_chars = int(cfg.get("min_text_chars", DEFAULT_MIN_TEXT_CHARS))
    provider_spec = cfg.get("provider", "builtin")
    if provider_spec in ("builtin", "", None):
        return BargeJudge(
            keywords=keywords,
            min_audio_s=min_audio_s,
            min_voice_ms=min_voice_ms,
            min_text_chars=min_text_chars,
        )
    obj = instantiate_slot(provider_spec, expected="barge")
    if not hasattr(obj, "judge"):
        if callable(obj):
            obj = _CallableJudge(obj)
        else:
            raise ConfigError(
                f"barge 槽位 {provider_spec!r} 须提供 judge(text, *, lane, voice_ms, ctx) 方法"
            )
    return CustomBargeJudge(
        provider=obj,
        keywords=keywords,
        min_audio_s=min_audio_s,
        min_voice_ms=min_voice_ms,
        min_text_chars=min_text_chars,
    )
