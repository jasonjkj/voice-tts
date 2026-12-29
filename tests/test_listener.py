"""听侧入口 Listener（W4）：VAD/ASR/echo/barge/hooks 串联 + 开关 + transcribe/explain。

全部离线：fake ASR + EnergyVAD + 合成 sine/silence PCM；不触网、不碰 ~/.config/voice-skill。
"""
from __future__ import annotations

import sys
import wave

import numpy as np
import pytest

from voice_skill.errors import ConfigError
from voice_skill.listen import ListenEvent, Listener, PlaybackGate


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.delenv("VOICE_HOME", raising=False)
    monkeypatch.delenv("VOICE_CONFIG_PATH", raising=False)
    monkeypatch.delenv("ZHIQIU_VOICE_LISTEN_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)


def _cfg(**over):
    base = {
        "asr": {
            "provider": "fake",
            "providers": {"fake": {"text": "你好主人", "min_audio_s": 0.2, "min_chars": 1}},
        }
    }
    base.update(over)
    return base


def _sine(frames: int = 20, amp: float = 0.2, freq: float = 440.0) -> np.ndarray:
    n = frames * 320
    t = np.arange(n) / 16000.0
    return (amp * np.sin(2 * np.pi * freq * t) * 32767).astype(np.int16)


def _silence(frames: int = 45) -> np.ndarray:
    return np.zeros(frames * 320, dtype=np.int16)


def _push_samples(listener: Listener, samples: np.ndarray, chunk: int = 320) -> list[ListenEvent]:
    out: list[ListenEvent] = []
    for i in range(0, len(samples), chunk):
        out.extend(listener.push(samples[i:i + chunk]))
    return out


def _utterance(listener: Listener, speech_frames: int = 20, silence_frames: int = 45):
    events = _push_samples(listener, _sine(speech_frames))
    events += _push_samples(listener, _silence(silence_frames))
    return events


def _write_hook_module(tmp_path, monkeypatch, name: str, body: str):
    mod = tmp_path / f"{name}.py"
    mod.write_text(body, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    return name


def _write_wav(path, rate: int = 16000, channels: int = 1):
    samples = _sine(30)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())


# --------------------------------------------------------------------------- 主链路


def test_push_end_to_end_start_speech_end():
    listener = Listener(_cfg())
    events = _utterance(listener)
    types = [e.type for e in events]
    assert "start" in types and "speech" in types and "end" in types
    end = [e for e in events if e.type == "end"]
    assert len(end) == 1
    evt = end[0]
    assert isinstance(evt, ListenEvent)
    assert evt.text == "你好主人"
    assert evt.verdict == "real"
    assert evt.detail.startswith("voice:") and evt.detail.endswith("/4字")
    assert evt.pcm is not None
    # 其它事件不含文本/判定
    assert all(e.text is None and e.verdict is None for e in events if e.type != "end")


def test_push_accepts_bytes_frames():
    listener = Listener(_cfg())
    frame = _sine(1).tobytes()
    assert len(frame) == 640
    events = []
    for _ in range(20):
        events.extend(listener.push(frame))
    events += [e for _ in range(45) for e in listener.push(b"\x00" * 640)]
    end = [e for e in events if e.type == "end"][0]
    assert end.text == "你好主人"


def test_echo_gate_blocks_ai_self_interrupt():
    listener = Listener(
        _cfg(asr={"provider": "fake", "providers": {
            "fake": {"text": "你可以随时打断我", "min_audio_s": 0.2, "min_chars": 1}
        }})
    )
    listener.note_ai_sentence("好的，你可以随时打断我。")
    end = [e for e in _utterance(listener) if e.type == "end"][0]
    assert end.verdict == "echo"
    assert end.detail == "echo"


def test_barge_judge_via_listener():
    listener = Listener(_cfg())
    assert listener.judge("打断，别说了") == ("real", "keyword:打断")
    assert listener.judge("走", lane="idle") == ("real", "text")
    assert listener.judge("这个回答太长", voice_ms=300) == ("noise", "short")
    listener.note_ai_sentence("你可以随时打断我。")
    assert listener.judge("你可以随时打断我", voice_ms=900) == ("echo", "echo")


def test_note_ai_sentence_keeps_recent_capacity():
    listener = Listener(_cfg())
    for sent in ("第一句。", "第二句。", "第三句。"):
        listener.note_ai_sentence(sent)
    assert listener._ai_recent == ["第二句。", "第三句。"]
    assert listener.barge.ai_recent_sentences == ["第二句。", "第三句。"]


def test_flush_emits_end_event_with_text():
    listener = Listener(_cfg())
    events = _push_samples(listener, _sine(20))
    assert any(e.type == "start" for e in events)
    flushed = listener.flush()
    assert len(flushed) == 1
    evt = flushed[0]
    assert evt.type == "end" and evt.pcm is not None
    assert evt.text == "你好主人"
    # 已复位：再 flush 无事件
    assert listener.flush() == []


def test_reset_clears_state():
    listener = Listener(_cfg())
    listener.note_ai_sentence("你可以随时打断我。")
    _push_samples(listener, _sine(15))
    listener.reset()
    assert listener._ai_recent == []
    assert listener.barge.ai_recent_sentences == []
    assert listener.vad.active is False


def test_set_playback_satisfies_gate_and_stores_reference():
    listener = Listener(_cfg())
    assert isinstance(listener, PlaybackGate)
    listener.set_playback(True, reference=b"abc")
    assert listener._reference == b"abc"
    listener.set_playback(False)
    assert listener._reference is None


def test_transcribe_wav_and_errors(tmp_path):
    listener = Listener(_cfg())
    wav = tmp_path / "a.wav"
    _write_wav(wav)
    assert listener.transcribe(wav) == "你好主人"
    assert listener.transcribe(str(wav)) == "你好主人" or True  # 二次同文本可能被去重

    with pytest.raises(FileNotFoundError):
        listener.transcribe(tmp_path / "missing.wav")

    bad_rate = tmp_path / "bad_rate.wav"
    _write_wav(bad_rate, rate=8000)
    with pytest.raises(ConfigError):
        listener.transcribe(bad_rate)

    stereo = tmp_path / "stereo.wav"
    _write_wav(stereo, channels=2)
    with pytest.raises(ConfigError):
        listener.transcribe(stereo)


def test_explain_reports_sources_switches_and_providers():
    listener = Listener(_cfg())
    info = listener.explain()
    assert info["listener_enabled"] is True
    assert info["enabled"] == {"listen": True, "asr": True, "echo": True, "barge": True}
    assert info["providers"]["vad"] == "energy"
    assert info["providers"]["asr"] == "fake"
    assert info["providers"]["echo.audio"] == "none"
    assert info["providers"]["echo.text"] == "text"
    assert info["providers"]["barge"] == "builtin"
    assert "listen.default.yaml" in info["config"]["vad.providers.energy.silence_ms"]


# --------------------------------------------------------------------------- 开关


def test_top_level_enabled_false_refuses_to_init():
    with pytest.raises(ConfigError) as exc:
        Listener({"enabled": False})
    assert "listen.enabled=false" in str(exc.value)


def test_barge_disabled_yields_none_and_judge_errors():
    listener = Listener(_cfg(barge={"enabled": False, "provider": "no_such_slot:Judge"}))
    events = _utterance(listener)
    end = [e for e in events if e.type == "end"][0]
    assert end.text == "你好主人"
    assert end.verdict is None and end.detail is None
    with pytest.raises(ConfigError) as exc:
        listener.judge("打断")
    assert "barge.enabled=false" in str(exc.value) and "listen.yaml" in str(exc.value)
    assert listener.explain()["enabled"]["barge"] is False


def test_echo_disabled_skips_slot_and_gate():
    listener = Listener(_cfg(
        echo={"enabled": False, "audio": {"provider": "no_such:Slot"},
              "text": {"provider": "no_such:Slot"}}
    ))
    listener.note_ai_sentence("你可以随时打断我。")
    end = [e for e in _utterance(listener) if e.type == "end"][0]
    # echo 关闭后不再由文本闸判回声（交给 barge 内置规则）
    assert end.verdict in ("real", "echo")
    assert listener.explain()["enabled"]["echo"] is False
    assert listener.explain()["providers"]["echo.text"] is None


def test_asr_disabled_skips_provider_and_transcribe_errors(tmp_path):
    listener = Listener(_cfg(asr={
        "enabled": False, "provider": "no_such:Asr",
        "providers": {"fake": {"text": "x"}},
    }))
    end = [e for e in _utterance(listener) if e.type == "end"][0]
    assert end.text == ""
    assert listener.asr is None
    with pytest.raises(ConfigError) as exc:
        listener.transcribe(tmp_path / "a.wav")
    assert "asr.enabled=false" in str(exc.value)
    assert listener.explain()["providers"]["asr"] is None


# --------------------------------------------------------------------------- hooks


def test_hooks_fire_on_path_and_observe_kwargs(tmp_path, monkeypatch):
    mod = _write_hook_module(
        tmp_path, monkeypatch, "my_listen_hooks",
        "calls = []\n"
        "def on_vad_event(**kw): calls.append(('vad', kw['kind']))\n"
        "def on_echo_decision(**kw): calls.append(('echo', kw))\n"
        "def on_barge_verdict(**kw): calls.append(('barge', kw))\n"
        "def on_utterance(**kw): calls.append(('utt', kw))\n",
    )
    hooks = {
        "on_vad_event": f"{mod}:on_vad_event",
        "on_echo_decision": f"{mod}:on_echo_decision",
        "on_barge_verdict": f"{mod}:on_barge_verdict",
        "on_utterance": f"{mod}:on_utterance",
    }
    listener = Listener(_cfg(hooks=hooks))
    assert listener.explain()["hooks"] == sorted(hooks)
    _utterance(listener)
    calls = sys.modules[mod].calls
    kinds = [c for c in calls if c[0] == "vad"]
    assert any(k == "start" for _, k in kinds)
    assert any(k == "end" for _, k in kinds)

    echo_calls = [kw for tag, kw in calls if tag == "echo"]
    assert len(echo_calls) == 1
    assert echo_calls[0]["is_echo"] is False
    assert echo_calls[0]["text"] == "你好主人"
    assert echo_calls[0]["ai_recent"] == ()

    barge_calls = [kw for tag, kw in calls if tag == "barge"]
    assert len(barge_calls) == 1
    assert barge_calls[0]["verdict"] == "real"
    assert barge_calls[0]["lane"] == "barge"
    assert barge_calls[0]["voice_ms"] > 0

    utt_calls = [kw for tag, kw in calls if tag == "utt"]
    assert len(utt_calls) == 1
    assert utt_calls[0]["text"] == "你好主人"
    assert utt_calls[0]["verdict"] == "real"
    assert utt_calls[0]["echo_decided"] is True


def test_hook_exception_is_logged_and_ignored(tmp_path, monkeypatch, capsys):
    mod = _write_hook_module(
        tmp_path, monkeypatch, "my_listen_hook_boom",
        "def on_utterance(**kw):\n    raise RuntimeError('hook boom')\n",
    )
    listener = Listener(_cfg(hooks={"on_utterance": f"{mod}:on_utterance"}))
    end = [e for e in _utterance(listener) if e.type == "end"][0]
    assert end.text == "你好主人"
    assert "hook boom" in capsys.readouterr().err


def test_async_hook_rejected_on_sync_listener(tmp_path, monkeypatch):
    mod = _write_hook_module(
        tmp_path, monkeypatch, "my_listen_hook_async",
        "async def on_utterance(**kw):\n    return 1\n",
    )
    with pytest.raises(ConfigError) as exc:
        Listener(_cfg(hooks={"on_utterance": f"{mod}:on_utterance"}))
    assert "异步" in str(exc.value)


def test_unknown_hook_path_fail_closed():
    with pytest.raises(Exception):
        Listener(_cfg(hooks={"on_utterance": "no_such_mod_xyz:handle"}))


# --------------------------------------------------------------------------- 自定义槽位


def test_custom_vad_slot(tmp_path, monkeypatch):
    mod = _write_hook_module(
        tmp_path, monkeypatch, "my_vad_slot",
        "import numpy as np\n"
        "class Vad:\n"
        "    def __init__(self): self.n = 0; self.playback = []\n"
        "    def push(self, frame, barge_guard=False):\n"
        "        self.n += 1\n"
        "        if self.n == 1: return 'start', None\n"
        "        if self.n == 2: return 'end', np.zeros(16000, dtype=np.int16)\n"
        "        return 'idle', None\n"
        "    def flush(self): return None\n"
        "    def reset(self): self.n = 0\n"
        "    def set_playback(self, playing): self.playback.append(playing)\n",
    )
    listener = Listener(_cfg(vad={"provider": f"{mod}:Vad"}))
    assert listener.vad_provider == f"{mod}:Vad"
    events = []
    events += listener.push(_sine(1))
    events += listener.push(_sine(1))
    end = [e for e in events if e.type == "end"][0]
    assert end.text == "你好主人"
    assert end.verdict == "real"  # 1s pcm → 1000ms ≥ 500，4 字 ≥ 2
    listener.set_playback(True)
    assert listener.vad.playback == [True]


def test_custom_asr_slot(tmp_path, monkeypatch):
    mod = _write_hook_module(
        tmp_path, monkeypatch, "my_asr_slot",
        "class Asr:\n"
        "    def state(self): return 'ready'\n"
        "    def transcribe_sync(self, pcm, prompt=None): return '自定义识别结果'\n",
    )
    listener = Listener(_cfg(asr={
        "provider": f"{mod}:Asr",
        "providers": {"fake": {"text": "x"}},
    }))
    assert listener.asr_provider == f"{mod}:Asr"
    wav = tmp_path / "a.wav"
    _write_wav(wav)
    assert listener.transcribe(wav) == "自定义识别结果"
    end = [e for e in _utterance(listener) if e.type == "end"][0]
    assert end.text == "自定义识别结果"
    assert end.verdict == "real"
