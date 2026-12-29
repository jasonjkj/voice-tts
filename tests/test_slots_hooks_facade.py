"""W5：门面 Voice / 槽位解析 / hooks 调度（同步+异步规则）/ 回声示例可运行。"""
from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from voice_skill import Voice
from voice_skill.errors import ConfigError, MissingDependencyError
from voice_skill.hooks import Hooks
from voice_skill.slots import import_slot, instantiate_slot

REPO_ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.delenv("VOICE_HOME", raising=False)
    monkeypatch.delenv("VOICE_CONFIG_PATH", raising=False)
    monkeypatch.delenv("ZHIQIU_VOICE_LISTEN_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)


def _write_mod(tmp_path, monkeypatch, name: str, body: str) -> str:
    p = tmp_path / f"{name}.py"
    p.write_text(body, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    return name


# --------------------------------------------------------------------------- 槽位解析


def test_import_and_instantiate_slot(tmp_path, monkeypatch):
    mod = _write_mod(
        tmp_path, monkeypatch, "slot_demo",
        "class Cls:\n"
        "    def __init__(self): self.tag = 'inst'\n"
        "def fn():\n    return 'fn'\n"
        "VALUE = 42\n",
    )
    assert import_slot(f"{mod}:VALUE") == 42
    obj = instantiate_slot(f"{mod}:Cls")
    assert obj.tag == "inst"
    assert instantiate_slot(f"{mod}:fn")() == "fn"
    assert import_slot(f"{mod}:fn") is sys.modules[mod].fn


def test_slot_fail_closed_errors():
    with pytest.raises(ConfigError):
        import_slot("no_colon")
    with pytest.raises(ConfigError):
        import_slot("a.b:")
    with pytest.raises(ConfigError):
        import_slot(":Attr")
    with pytest.raises(MissingDependencyError) as exc:
        import_slot("no_such_module_abc123:Thing")
    msg = str(exc.value)
    assert "no_such_module_abc123" in msg
    assert "pip install" in msg and "voice-skill[all]" in msg
    # 模块存在但属性缺失 → ConfigError
    with pytest.raises(ConfigError):
        import_slot("json:NoSuchAttrXYZ")


# --------------------------------------------------------------------------- hooks 调度


def test_hooks_sync_calls_and_swallows_exception(capsys):
    calls = []

    def ok(**kw):
        calls.append(kw)
        return "ret"

    def boom(**kw):
        raise RuntimeError("kaboom")

    hooks = Hooks({}, allow_async=False)
    # 直接构造用 import 路径；这里用人工注入验证调度逻辑（不依赖测试模块可导入）
    hooks._fns["on_utterance"] = ("test:ok", ok)
    hooks._fns["on_error"] = ("test:boom", boom)
    assert hooks.names() == ["on_error", "on_utterance"]
    assert hooks.emit("on_utterance", text="hi") == "ret"
    assert calls == [{"text": "hi"}]
    assert hooks.emit("on_error", message="x") is None
    assert "kaboom" in capsys.readouterr().err
    assert hooks.emit("on_missing") is None


def test_hooks_async_hook_rejected_when_sync_only(tmp_path, monkeypatch):
    mod = _write_mod(
        tmp_path, monkeypatch, "hook_demo",
        "async def ahook(**kw):\n    return 'a'\n"
        "def shook(**kw):\n    return 's'\n",
    )
    with pytest.raises(ConfigError) as exc:
        Hooks({"on_utterance": f"{mod}:ahook"}, allow_async=False)
    assert "异步" in str(exc.value)
    # 同步函数在 allow_async=False 下正常
    hooks = Hooks({"on_utterance": f"{mod}:shook"}, allow_async=False)
    assert hooks.emit("on_utterance") == "s"


@pytest.mark.asyncio
async def test_hooks_async_dispatch(tmp_path, monkeypatch, capsys):
    mod = _write_mod(
        tmp_path, monkeypatch, "hook_demo_async",
        "seen = []\n"
        "async def ahook(**kw):\n"
        "    seen.append(('async', kw))\n"
        "    return 'a'\n"
        "def shook(**kw):\n"
        "    return 's'\n"
        "async def boom(**kw):\n"
        "    raise RuntimeError('async kaboom')\n",
    )
    hooks = Hooks(
        {
            "on_chunk": f"{mod}:ahook",
            "on_sentence": f"{mod}:shook",
            "on_error": f"{mod}:boom",
        },
        allow_async=True,
        side="tts.",
    )
    assert await hooks.emit_async("on_chunk", chunk=b"x", mime="audio/mpeg") == "a"
    assert sys.modules[mod].seen == [
        ("async", {"chunk": b"x", "mime": "audio/mpeg"}),
    ]
    assert await hooks.emit_async("on_sentence", text="hi") == "s"
    assert await hooks.emit_async("on_error", message="bad") is None
    assert "async kaboom" in capsys.readouterr().err
    assert await hooks.emit_async("on_missing") is None


# --------------------------------------------------------------------------- 门面 Voice


def test_facade_voice_listen(monkeypatch, tmp_path):
    from voice_skill.listen import Listener

    v = Voice()
    listener = v.listen({
        "asr": {"provider": "fake", "providers": {"fake": {"text": "你好"}}},
    })
    assert isinstance(listener, Listener)
    assert listener.asr_provider == "fake"


def test_facade_voice_speak_delegates(monkeypatch):
    calls = {}

    def fake_speak(text, **kwargs):
        calls["text"] = text
        calls["kwargs"] = kwargs
        return "/tmp/out.mp3"

    import voice_skill.voice as voice_mod

    monkeypatch.setattr(voice_mod, "speak", fake_speak)
    v = Voice()
    assert v.speak("睡吧，我在", mood="tender") == "/tmp/out.mp3"
    assert calls == {"text": "睡吧，我在", "kwargs": {"mood": "tender"}}


def test_facade_voice_speak_stream_delegates(monkeypatch):
    calls = {}
    fake_mod = types.ModuleType("voice_skill.tts")

    def fake_speak_stream(text, **kwargs):
        calls["text"] = text
        calls["kwargs"] = kwargs
        return "iter"

    fake_mod.speak_stream = fake_speak_stream
    monkeypatch.setitem(sys.modules, "voice_skill.tts", fake_mod)
    v = Voice(tts={"provider": "fake"})
    assert v.speak_stream("睡吧，我在") == "iter"
    assert calls == {"text": "睡吧，我在", "kwargs": {"config": {"provider": "fake"}}}
    # 显式 config 优先
    calls.clear()
    v.speak_stream("hi", config={"provider": "edge-direct"})
    assert calls["kwargs"]["config"] == {"provider": "edge-direct"}


def test_top_level_lazy_export_voice():
    import voice_skill
    from voice_skill import Voice as TopVoice

    assert TopVoice is Voice
    assert voice_skill.Voice is Voice


# --------------------------------------------------------------------------- 回声示例


def test_echo_provider_example_audio_and_text():
    from importlib.util import module_from_spec, spec_from_file_location

    spec = spec_from_file_location(
        "echo_provider_example", REPO_ROOT / "examples" / "echo_provider_example.py"
    )
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)

    aec = mod.SimpleHighPassEchoCanceller()
    frame = (np.full(640, 1000, dtype=np.int16)).tobytes()
    out1 = aec.process(frame, reference=None)
    assert isinstance(out1, bytes) and len(out1) == len(frame)
    assert out1 != frame  # 高通会衰减直流
    aec.reset()
    out2 = aec.process(frame, reference=b"whatever")
    assert out2 == out1  # reset 后状态一致

    gate = mod.NormalizedEchoGate(min_chars=4, recent_sentences=2)
    assert gate.is_echo("你可以随时打断我", ["好的，你可以随时打断我。"])
    assert not gate.is_echo("打断", ["你可以随时打断我。"])
    assert not gate.is_echo("很久以前说过的一句话", ["很久以前说过的一句话。", "第二句。", "第三句。"])
    assert not gate.is_echo("你好", [])


def test_echo_provider_example_plugs_into_listener(monkeypatch):
    from voice_skill.listen import Listener

    monkeypatch.syspath_prepend(str(REPO_ROOT))
    sys.modules.pop("examples.echo_provider_example", None)
    cfg = {
        "asr": {
            "provider": "fake",
            "providers": {"fake": {"text": "你可以随时打断我", "min_audio_s": 0.2, "min_chars": 1}},
        },
        "echo": {
            "enabled": True,
            "audio": {"provider": "examples.echo_provider_example:SimpleHighPassEchoCanceller"},
            "text": {"provider": "examples.echo_provider_example:NormalizedEchoGate",
                     "min_chars": 4, "recent_sentences": 2},
        },
    }
    listener = Listener(cfg)
    listener.note_ai_sentence("好的，你可以随时打断我。")

    def sine(frames):
        n = frames * 320
        t = np.arange(n) / 16000.0
        return (0.5 * np.sin(2 * np.pi * 440.0 * t) * 32767).astype(np.int16)

    events = []
    for i in range(0, 20 * 320, 320):
        events.extend(listener.push(sine(20)[i:i + 320]))
    for _ in range(45):
        events.extend(listener.push(np.zeros(320, dtype=np.int16)))
    end = [e for e in events if e.type == "end"]
    assert len(end) == 1
    assert end[0].text == "你可以随时打断我"
    assert end[0].verdict == "echo"
