"""听侧打断判定迁入单测（W3）：BargeJudge / rules / 自动档双闸 / barge 槽位。

迁自 host-app ``session/tests/test_barge.py`` 与 ``test_barge_auto.py``（用例一条不放宽），
导入路径改为 ``voice_skill.listen.barge``；另补 ``barge.provider`` 槽位测试。
"""
from __future__ import annotations

import sys

import pytest

from voice_skill.errors import ConfigError, MissingDependencyError
from voice_skill.listen.barge import BARGE_SR, BargeJudge, Verdict, create_barge, echo_norm
from voice_skill.listen.barge.slots import CustomBargeJudge


def make_judge(keywords: list[str] | None = None) -> BargeJudge:
    return BargeJudge(keywords=keywords or ["打断"], min_audio_s=0.3)


def mk(**kw) -> BargeJudge:
    return BargeJudge(keywords=["打断"], min_audio_s=0.3, **kw)


def verdict(norm, *, voice_ms=0, **kw):
    return mk(**kw).classify(norm, lane="barge", voice_ms=voice_ms)


# --------------------------------------------------------------- BargeJudge 契约（迁自 test_barge.py）


def test_min_pcm_bytes_is_min_audio_s_at_16k_mono_16bit():
    assert make_judge().min_pcm_bytes() == int(0.3 * BARGE_SR) * 2 == 9600


def test_echo_wins_over_keyword():
    j = make_judge()
    j.note_ai_sentence("你可以打断我。")
    assert j.classify("你可以打断我", lane="barge", voice_ms=900) == (Verdict.ECHO, "echo")


def test_short_keyword_not_swallowed_by_echo():
    j = make_judge()
    j.note_ai_sentence("你可以打断我。")
    assert j.classify("打断", lane="barge") == (Verdict.REAL, "keyword:打断")


def test_returns_first_matching_keyword_or_none():
    j = make_judge(["打断", "停下"])
    assert j.classify("你好呀", lane="barge")[0] is not Verdict.REAL
    assert j.classify("停下吧，别念了", lane="barge") == (Verdict.REAL, "keyword:停下")


def test_keyword_only_hits_at_sentence_start():
    j = make_judge(["打断", "停下"])
    for said in ("我们停下吧", "你别打断我", "它老是打断我", "这个打断逻辑要改"):
        _, detail = j.classify(said, lane="barge", voice_ms=900)
        assert not detail.startswith("keyword:"), said
    assert j.classify("打断我一下", lane="barge") == (Verdict.REAL, "keyword:打断")
    assert j.classify("停下来", lane="barge") == (Verdict.REAL, "keyword:停下")


def test_keyword_tolerates_one_leading_filler():
    j = make_judge(["打断"])
    assert j.classify("嗯，打断", lane="barge") == (Verdict.REAL, "keyword:打断")
    assert j.classify("那个 打断，讲个笑话", lane="barge") == (Verdict.REAL, "keyword:打断")
    assert j.classify("嗯那个打断", lane="barge")[1] != "keyword:打断"


def test_english_keywords_are_case_insensitive():
    j = make_judge(["stop", "cancel"])
    assert j.classify("Stop，别念了", lane="barge") == (Verdict.REAL, "keyword:stop")
    assert j.classify("CANCEL", lane="barge") == (Verdict.REAL, "keyword:cancel")
    assert j.classify("please stop", lane="barge")[1] != "keyword:stop"


def test_strip_keywords_startswith_branch():
    assert BargeJudge.strip_keywords("打断，帮我讲个笑话", ["打断"]) == "帮我讲个笑话"


def test_strip_keywords_also_drops_leading_filler():
    assert BargeJudge.strip_keywords("嗯，打断，帮我讲个笑话", ["打断"]) == "帮我讲个笑话"


def test_strip_keywords_leaves_mid_sentence_occurrence_alone():
    assert BargeJudge.strip_keywords("帮我讲个笑话，打断打断", ["打断"]) == "帮我讲个笑话，打断打断"


def test_note_ai_sentence_keeps_only_recent_two():
    j = make_judge()
    for sent in ("第一句。", "第二句。", "第三句。"):
        j.note_ai_sentence(sent)
    assert j.ai_recent_sentences == ["第二句。", "第三句。"]


def test_note_hit_dedupes_and_take_hits_clears():
    j = make_judge()
    j.note_hit("打断")
    j.note_hit("打断")
    assert j.hits == ["打断"]
    assert j.take_hits() == ["打断"]
    assert j.hits == []


def test_reset_clears_hits_and_echo_baseline():
    j = make_judge()
    j.note_hit("打断")
    j.note_ai_sentence("你说吧。")
    j.reset()
    assert j.hits == []
    assert j.ai_recent_sentences == []


def test_echo_norm_drops_emoji_punct_and_space():
    assert echo_norm("你可以😊打断我。") == "你可以打断我"
    assert echo_norm("") == ""


# --------------------------------------------------------------- 自动档双闸（迁自 test_barge_auto.py）


def test_keyword_hits_without_waiting_for_voice_duration():
    assert verdict("打断", voice_ms=0) == (Verdict.REAL, "keyword:打断")


def test_keyword_still_blocked_by_echo_gate():
    j = mk()
    j.note_ai_sentence("你可以随时打断我")
    assert j.classify("你可以随时打断我", lane="barge", voice_ms=900) == (Verdict.ECHO, "echo")


def test_short_voice_does_not_barge_even_with_real_text():
    assert verdict("这个回答太长", voice_ms=300) == (Verdict.NOISE, "short")


def test_voice_at_threshold_barges():
    assert verdict("这个回答太长", voice_ms=500) == (Verdict.REAL, "voice:500ms/6字")


def test_filler_only_does_not_barge():
    assert verdict("嗯……啊", voice_ms=900)[0] is Verdict.BACKCHANNEL


def test_backchannel_does_not_barge():
    for text in ("嗯", "对", "好的", "嗯对", "对对"):
        assert verdict(text, voice_ms=900)[0] is not Verdict.REAL, text


def test_single_real_char_is_not_enough():
    assert verdict("嗯咳", voice_ms=900) == (Verdict.NOISE, "few_chars")


def test_two_real_chars_barge():
    assert verdict("不是", voice_ms=900) == (Verdict.REAL, "voice:900ms/2字")


def test_question_context_only_affects_idle_lane():
    j = mk()
    j.note_ai_sentence("你要我继续讲吗？")
    assert j.classify("嗯", lane="idle") == (Verdict.REAL, "answer")
    assert j.classify("嗯", lane="barge", voice_ms=900)[0] is Verdict.BACKCHANNEL


# --------------------------------------------------------------- barge.provider 槽位


def test_create_barge_builtin_uses_config():
    j = create_barge(
        {
            "provider": "builtin",
            "keywords": ["停下"],
            "min_audio_s": 0.5,
            "min_voice_ms": 300,
            "min_text_chars": 3,
        }
    )
    assert isinstance(j, BargeJudge) and not isinstance(j, CustomBargeJudge)
    assert j.keywords == ["停下"]
    assert j.min_audio_s == 0.5
    assert j.min_pcm_bytes() == int(0.5 * BARGE_SR) * 2
    assert j.min_voice_ms == 300 and j.min_text_chars == 3


def test_create_barge_defaults_match_listen_default():
    from voice_skill.config import load_listen_config

    default_barge = load_listen_config(env={})["barge"]
    j = create_barge({})
    assert j.keywords == default_barge["keywords"]
    assert j.min_audio_s == default_barge["min_audio_s"]
    assert j.min_voice_ms == default_barge["min_voice_ms"]
    assert j.min_text_chars == default_barge["min_text_chars"]


def _write_slot_module(tmp_path, monkeypatch, name: str, body: str):
    mod = tmp_path / f"{name}.py"
    mod.write_text(body, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    return name


def test_barge_custom_slot_class(tmp_path, monkeypatch):
    mod_name = _write_slot_module(
        tmp_path, monkeypatch, "my_barge_slot",
        "class Judge:\n"
        "    def judge(self, text, *, lane='barge', voice_ms=0, ctx=None):\n"
        "        return ('real', f'custom:{text}:{lane}:{voice_ms}:{len(ctx.ai_recent)}')\n",
    )
    j = create_barge({"provider": f"{mod_name}:Judge", "keywords": ["打断"]})
    assert isinstance(j, CustomBargeJudge)
    j.note_ai_sentence("上一句。")
    assert j.classify("你好", lane="barge", voice_ms=42) == (
        Verdict.REAL, "custom:你好:barge:42:1"
    )


def test_barge_custom_slot_function_and_exception_fallback(tmp_path, monkeypatch, capsys):
    mod_name = _write_slot_module(
        tmp_path, monkeypatch, "my_barge_fn",
        "def judge(text, *, lane='barge', voice_ms=0, ctx=None):\n"
        "    if text == 'boom':\n"
        "        raise RuntimeError('rule exploded')\n"
        "    return ('backchannel', 'fn')\n",
    )
    j = create_barge({"provider": f"{mod_name}:judge"})
    assert j.classify("哈哈", lane="barge") == (Verdict.BACKCHANNEL, "fn")
    # 运行期异常 → 记日志并按「不打断」放行
    assert j.classify("boom", lane="barge") == (Verdict.NOISE, "provider_error")
    assert "自定义打断判定异常" in capsys.readouterr().err


def test_barge_custom_slot_invalid_verdict_falls_back(tmp_path, monkeypatch):
    mod_name = _write_slot_module(
        tmp_path, monkeypatch, "my_barge_bad",
        "class Judge:\n"
        "    def judge(self, text, *, lane='barge', voice_ms=0, ctx=None):\n"
        "        return ('not_a_verdict', 'x')\n",
    )
    j = create_barge({"provider": f"{mod_name}:Judge"})
    assert j.classify("你好", lane="barge") == (Verdict.NOISE, "provider_error")


def test_barge_slot_fail_closed(tmp_path, monkeypatch):
    with pytest.raises(MissingDependencyError):
        create_barge({"provider": "no_such_module_xyz:Judge"})
    with pytest.raises(ConfigError):
        create_barge({"provider": "no_colon_slot"})
    mod_name = _write_slot_module(tmp_path, monkeypatch, "my_barge_empty", "X = 1\n")
    with pytest.raises(ConfigError):
        create_barge({"provider": f"{mod_name}:Missing"})
