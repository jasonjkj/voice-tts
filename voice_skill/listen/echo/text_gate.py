"""文本回声闸：判定 ASR 转写是不是 AI 自己外放文本（软件兜底，默认 ``echo.text.provider: text``）。

迁自 host-app ``session/core/turngate.py`` 的回声部分，规则逐字保留：
- 短于 ``ECHO_MIN_CHARS``（4）个字的转写不可能是 AI 整句的子串，一律按真人输入处理
  （否则用户只说「打断」时会被 AI 文本里的同字吞掉关键词）。
- 比对范围只限最近 ``ECHO_RECENT_SENTENCES``（2）句，不拿整轮全文做子串匹配。
- 两侧都先过 ``echo_norm``（展示文本含 emoji，转写是朗读文本无 emoji）。
"""
from __future__ import annotations

import re

ECHO_MIN_CHARS = 4
ECHO_RECENT_SENTENCES = 2


def echo_norm(t: str) -> str:
    """回声比对前的归一化：只留中英数字，emoji / 标点 / 空白一律丢弃。"""
    return re.sub(r"[\W_]+", "", t or "")


def echo_hit(
    text: str,
    recent: tuple[str, ...] | list[str],
    *,
    min_chars: int = ECHO_MIN_CHARS,
) -> bool:
    """``text`` 是不是外放回声：只跟最近句子比，且短转写（< min_chars 字）不算回声。"""
    n = echo_norm(text)
    if len(n) < min_chars or not recent:
        return False
    said = "".join(echo_norm(s) for s in recent)
    return bool(said) and n in said


class TextEchoGate:
    """内置文本回声闸：实现 ``is_echo(text, ai_recent) -> bool`` 槽位契约。"""

    def __init__(
        self,
        *,
        min_chars: int = ECHO_MIN_CHARS,
        recent_sentences: int = ECHO_RECENT_SENTENCES,
    ):
        self.min_chars = int(min_chars)
        self.recent_sentences = int(recent_sentences)

    def is_echo(self, text: str, ai_recent: tuple[str, ...] | list[str]) -> bool:
        recent = tuple(ai_recent or ())[-self.recent_sentences:]
        return echo_hit(text, recent, min_chars=self.min_chars)
