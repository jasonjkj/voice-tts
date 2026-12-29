"""听侧回声与入句闸迁入单测（W3）：rules.classify 规则表 / echo 文本闸 / 两个回声槽 / PlaybackGate。

迁自 host-app ``session/tests/test_turngate.py``（用例一条不放宽），导入路径改为
``voice_skill.listen.barge`` 与 ``voice_skill.listen.echo``。
"""
from __future__ import annotations

import sys

import pytest

from voice_skill.errors import ConfigError, MissingDependencyError
from voice_skill.listen.barge import GateContext, Verdict, classify
from voice_skill.listen.echo import (
    ECHO_MIN_CHARS,
    ECHO_RECENT_SENTENCES,
    NoneEchoCanceller,
    PlaybackGate,
    TextEchoGate,
    create_audio_gate,
    create_text_gate,
    echo_hit,
    echo_norm,
)

KW = ("打断", "停下")


def ctx(**kw) -> GateContext:
    base = dict(
        keywords=KW, ai_recent=(), min_voice_ms=500, min_text_chars=2,
        ai_asked_question=False,
    )
    base.update(kw)
    return GateContext(**base)


def judge(norm, *, lane, voice_ms=0, **kw):
    return classify(norm, lane=lane, voice_ms=voice_ms, ctx=ctx(**kw))


# --------------------------------------------------------------- rules.classify 规则表（迁自 test_turngate.py）


@pytest.mark.parametrize("lane", ["barge", "idle"])
@pytest.mark.parametrize("text", ["", "   ", "…", "！？"])
def test_empty_is_noise(lane, text):
    assert judge(text, lane=lane) == (Verdict.NOISE, "empty")


@pytest.mark.parametrize("lane", ["barge", "idle"])
def test_echo_of_recent_ai_sentence(lane):
    assert judge(
        "你可以随时打断我", lane=lane, ai_recent=("好的，你可以随时打断我。",)
    ) == (Verdict.ECHO, "echo")


def test_echo_normalizes_emoji_and_punctuation():
    assert echo_norm("你可以打断我") == "你可以打断我"
    assert judge("你可以打断我", lane="barge", ai_recent=("你可以😊打断我。",)) == (
        Verdict.ECHO, "echo"
    )


def test_short_word_is_not_echo():
    assert judge("打断", lane="barge", ai_recent=("你可以随时打断我。",)) == (
        Verdict.REAL, "keyword:打断"
    )


@pytest.mark.parametrize("lane", ["barge", "idle"])
def test_keyword_wins_even_without_voice_duration(lane):
    assert judge("打断，别说了", lane=lane, voice_ms=0) == (Verdict.REAL, "keyword:打断")


def test_keyword_still_blocked_by_echo_gate():
    assert judge(
        "你可以随时打断我", lane="barge", voice_ms=900,
        ai_recent=("你可以随时打断我。",),
    ) == (Verdict.ECHO, "echo")


@pytest.mark.parametrize("text", ["嗯", "对", "好的", "嗯对", "对对", "好的好的。"])
def test_backchannel_is_not_barge(text):
    assert judge(text, lane="barge", voice_ms=900)[0] is Verdict.BACKCHANNEL


def test_backchannel_is_not_idle_turn_without_question():
    assert judge("嗯", lane="idle") == (Verdict.BACKCHANNEL, "backchannel")


def test_backchannel_answers_ai_question_in_idle_lane():
    assert judge("嗯", lane="idle", ai_asked_question=True) == (Verdict.REAL, "answer")


def test_question_answer_does_not_apply_to_barge_lane():
    assert judge("嗯", lane="barge", voice_ms=900, ai_asked_question=True)[0] is Verdict.BACKCHANNEL


def test_short_voice_does_not_barge():
    assert judge("这个回答太长", lane="barge", voice_ms=300) == (Verdict.NOISE, "short")


def test_voice_at_threshold_passes():
    assert judge("这个回答太长", lane="barge", voice_ms=500) == (
        Verdict.REAL, "voice:500ms/6字"
    )


def test_single_real_char_does_not_barge():
    assert judge("嗯咳", lane="barge", voice_ms=900) == (Verdict.NOISE, "few_chars")


def test_duration_and_chars_gates_are_barge_only():
    assert judge("走", lane="idle") == (Verdict.REAL, "text")
    assert judge("停", lane="idle") == (Verdict.REAL, "text")


def test_default_real_reports_voice_detail():
    assert judge("这个回答太长了", lane="barge", voice_ms=900) == (
        Verdict.REAL, "voice:900ms/7字"
    )


def test_idle_default_detail_is_text():
    assert judge("帮我查一下天气", lane="idle") == (Verdict.REAL, "text")


from voice_skill.listen.barge import is_backchannel, real_chars  # noqa: E402


def test_real_chars_counts_content_only():
    assert real_chars("嗯…那个") == 2
    assert real_chars("嗯") == 0
    assert real_chars("好") == 1


def test_is_backchannel_requires_short_utterance():
    assert is_backchannel("嗯嗯嗯嗯")
    assert is_backchannel("好的好的")
    assert not is_backchannel("嗯我知道了")
    assert not is_backchannel("好的，帮我查一下。")


# --------------------------------------------------------------- echo 文本闸导出


def test_echo_exports_and_constants():
    from voice_skill.listen import echo_hit as top_echo_hit
    from voice_skill.listen import echo_norm as top_echo_norm

    assert ECHO_MIN_CHARS == 4
    assert ECHO_RECENT_SENTENCES == 2
    assert top_echo_norm is echo_norm and top_echo_hit is echo_hit
    assert echo_hit("你可以随时打断我", ("好的，你可以随时打断我。",))
    assert not echo_hit("打断", ("你可以随时打断我。",))
    assert echo_hit("ABC", ("xxABCxx",), min_chars=2)
    assert not echo_hit("你好", ())


def test_text_gate_builtin_reads_min_chars_and_recent():
    gate = TextEchoGate(min_chars=4, recent_sentences=2)
    assert gate.is_echo("你可以随时打断我", ("你可以随时打断我。",))
    assert not gate.is_echo("打断", ("你可以随时打断我。",))
    # 只看最近两句：第三句（最早）不参与匹配
    recent = ("很久以前说过的一句话。", "第二句。", "第三句。")
    assert not gate.is_echo("很久以前说过的一句话", recent)
    gate1 = TextEchoGate(min_chars=2, recent_sentences=2)
    assert gate1.is_echo("打断", ("请随时打断我",))


def test_create_text_gate_builtin_wrapper():
    gate = create_text_gate({"provider": "text", "min_chars": 4, "recent_sentences": 2})
    assert gate.is_echo("你可以随时打断我", ("你可以随时打断我。",))
    default = create_text_gate()
    assert default.is_echo("一二三四", ("一二三四五",))


def test_echo_audio_none_slot_passthrough():
    gate = create_audio_gate({"provider": "none"})
    assert isinstance(gate, NoneEchoCanceller)
    frame = b"\x01\x02\x03\x04"
    assert gate.process(frame) == frame
    assert gate.process(frame, reference=b"ref") is frame
    assert gate.reset() is None


def _write_slot_module(tmp_path, monkeypatch, name: str, body: str):
    mod = tmp_path / f"{name}.py"
    mod.write_text(body, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    return name


def test_custom_text_gate_slot(tmp_path, monkeypatch):
    mod_name = _write_slot_module(
        tmp_path, monkeypatch, "my_echo_text",
        "class Gate:\n"
        "    def is_echo(self, text, ai_recent):\n"
        "        return text == 'echo!'\n",
    )
    gate = create_text_gate({"provider": f"{mod_name}:Gate"})
    assert gate.is_echo("echo!", ()) is True
    assert gate.is_echo("hi", ()) is False


def test_custom_text_gate_function_and_exception_fallback(tmp_path, monkeypatch, capsys):
    mod_name = _write_slot_module(
        tmp_path, monkeypatch, "my_echo_text_fn",
        "def is_echo(text, ai_recent):\n"
        "    if text == 'boom':\n"
        "        raise RuntimeError('gate exploded')\n"
        "    return False\n",
    )
    gate = create_text_gate({"provider": f"{mod_name}:is_echo"})
    assert gate.is_echo("hi", ()) is False
    assert gate.is_echo("boom", ()) is False  # 异常按非回声放行
    assert "自定义回声闸异常" in capsys.readouterr().err


def test_custom_audio_gate_slot_and_exception_passthrough(tmp_path, monkeypatch, capsys):
    mod_name = _write_slot_module(
        tmp_path, monkeypatch, "my_echo_audio",
        "class Aec:\n"
        "    def __init__(self):\n"
        "        self.resets = 0\n"
        "    def process(self, frame, reference=None):\n"
        "        if frame == b'boom':\n"
        "            raise RuntimeError('aec exploded')\n"
        "        return b'ok' + frame + (reference or b'')\n"
        "    def reset(self):\n"
        "        self.resets += 1\n",
    )
    gate = create_audio_gate({"provider": f"{mod_name}:Aec"})
    assert gate.process(b"x", reference=b"r") == b"okxr"
    assert gate.process(b"boom") == b"boom"  # 异常透传原帧
    assert "自定义回声消除异常" in capsys.readouterr().err
    gate.reset()
    assert gate.inner.resets == 1


def test_echo_slots_fail_closed(tmp_path, monkeypatch):
    with pytest.raises(MissingDependencyError):
        create_text_gate({"provider": "no_such_mod_echo:Gate"})
    with pytest.raises(MissingDependencyError):
        create_audio_gate({"provider": "no_such_mod_echo:Aec"})

    mod_name = _write_slot_module(
        tmp_path, monkeypatch, "my_echo_bad",
        "class Gate:\n    pass\n\nclass Aec:\n    pass\n",
    )
    with pytest.raises(ConfigError):
        create_text_gate({"provider": f"{mod_name}:Gate"})
    with pytest.raises(ConfigError):
        create_audio_gate({"provider": f"{mod_name}:Aec"})


# --------------------------------------------------------------- PlaybackGate 归位 + re-export


def test_playback_gate_relocated_with_reexport(tmp_path, monkeypatch):
    from voice_skill.listen.echo import gate as echo_gate
    from voice_skill.listen.vad import base as vad_base
    from voice_skill.listen import PlaybackGate as top_gate

    assert echo_gate.PlaybackGate is PlaybackGate
    assert vad_base.PlaybackGate is PlaybackGate  # 旧路径 re-export 兼容
    assert top_gate is PlaybackGate

    class Device:
        def __init__(self):
            self.playing = False

        def set_playback(self, playing: bool) -> None:
            self.playing = playing

    dev = Device()
    assert isinstance(dev, PlaybackGate)
    dev.set_playback(True)
    assert dev.playing is True


def test_environment_vad_satisfies_relocated_protocol():
    # EnergyVAD 仍满足归位后的 PlaybackGate 协议（无需 numpy 断言内容，只验形状）
    try:
        from voice_skill.listen import create_vad
    except Exception:  # pragma: no cover - 无 numpy 环境跳过
        pytest.skip("numpy 不可用")
    vad = create_vad()
    assert isinstance(vad, PlaybackGate)
