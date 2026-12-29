"""asr 域单测（不加载 whisper/模型，不触网）。

移植自 host-app ``asr/tests/test_asr.py``（2026-12-26）：
- import 路径改为 ``voice_skill.listen.asr``；
- 去掉 faster-whisper 相关断言（0.4.0 未纳入该 provider），改为断言已移植的三个
  provider 的 REQUIRES；
- 新增缺可选依赖（aiohttp / sherpa-onnx）fail-closed 的断言。
"""
import re
import sys

import pytest

from voice_skill.errors import MissingDependencyError
from voice_skill.listen.asr import AsrEngine, AsrNotReady, TextSource, create
from voice_skill.listen.asr import filters



def make_engine(text="你好主人", **entry_over):
    entry = {"text": text, "min_audio_s": 0.2, "min_chars": 1}
    entry.update(entry_over)
    return create({"provider": "fake", "providers": {"fake": entry}})


def pcm(seconds: float) -> bytes:
    return b"\x01\x00" * int(16000 * seconds)


@pytest.mark.asyncio
async def test_normal_chinese_sentence_not_killed():
    eng = make_engine("今天天气怎么样")
    await eng.warmup()
    assert await eng.transcribe(pcm(1.0)) == "今天天气怎么样"


@pytest.mark.asyncio
async def test_too_short_audio_returns_empty():
    eng = make_engine("你好")
    await eng.warmup()
    assert await eng.transcribe(pcm(0.1)) == ""   # < 0.2s


@pytest.mark.asyncio
async def test_duplicate_of_last_returns_empty():
    eng = make_engine("同一句")
    await eng.warmup()
    first = await eng.transcribe(pcm(1.0))
    assert first == "同一句"
    assert await eng.transcribe(pcm(1.0), last_text=first) == ""


@pytest.mark.asyncio
async def test_confidence_gate_double_sided():
    eng = make_engine("江仙子白镜城", confidence=-1.5, min_avg_logprob=-0.9)
    await eng.warmup()
    assert await eng.transcribe(pcm(1.0)) == ""

    eng2 = make_engine("正常的话", confidence=-0.3, min_avg_logprob=-0.9)
    await eng2.warmup()
    assert await eng2.transcribe(pcm(1.0)) == "正常的话"

    eng3 = make_engine("低分但关闸", confidence=-1.5)
    await eng3.warmup()
    assert await eng3.transcribe(pcm(1.0)) == "低分但关闸"


def _make_engine_with_bias(bias_cfg):
    import tempfile
    bias = dict(bias_cfg)
    bias.setdefault("word_dir", tempfile.mkdtemp())
    return create({"provider": "fake",
                   "context_bias": bias,
                   "providers": {"fake": {"text": "识别文本", "min_audio_s": 0.2,
                                          "min_chars": 1}}})


HIST = [{"role": "user", "content": "聊聊徐志摩"},
        {"role": "assistant", "content": "他是新月派诗人"},
        {"role": "user", "content": "念一首再别康桥"}]


@pytest.mark.asyncio
async def test_context_bias_prompt_double_sided():
    eng = _make_engine_with_bias({"enabled": True, "max_msgs": 4, "max_chars": 200})
    await eng.warmup()
    prompt = eng.build_bias_prompt(HIST)
    assert prompt and "徐志摩" in prompt and "再别康桥" in prompt
    assert await eng.transcribe(pcm(1.0), prompt=prompt) == "识别文本"
    assert eng.provider.last_prompt == prompt

    eng_off = _make_engine_with_bias({"enabled": False})
    assert eng_off.build_bias_prompt(HIST) is None
    assert eng.build_bias_prompt([]) is None


def test_context_bias_truncation():
    eng = _make_engine_with_bias({"enabled": True, "max_msgs": 4, "max_chars": 10})
    prompt = eng.build_bias_prompt(HIST)
    assert prompt is not None and len(prompt) <= 10 and prompt.endswith("再别康桥")


def test_corpus_context_hotwords_as_json():
    import json
    eng = _make_engine_with_bias({"enabled": True, "hotwords": ["Hermes", "示例"],
                                  "context_max_chars": 100})
    assert json.loads(eng.build_corpus_context()) == {
        "hotwords": [{"word": "Hermes"}, {"word": "示例"}]}
    assert _make_engine_with_bias(
        {"enabled": False, "hotwords": ["Hermes"]}).build_corpus_context() is None
    assert _make_engine_with_bias({"enabled": True}).build_corpus_context() is None


def test_corpus_context_budget_truncates_words_not_json():
    import json
    eng = _make_engine_with_bias({"enabled": True, "hotwords": ["Hermes", "示例", "host-app"],
                                  "context_max_chars": 9})
    assert [w["word"] for w in json.loads(eng.build_corpus_context())["hotwords"]] == ["Hermes"]
    tiny = _make_engine_with_bias({"enabled": True, "hotwords": ["Hermes"],
                                   "context_max_chars": 1})
    assert tiny.build_corpus_context() is None


def test_corpus_context_goes_into_request():
    from voice_skill.listen.asr.providers.volc_plan_asr_impl import build_request_payload
    plain = build_request_payload({"api_key": "k"})
    assert "corpus" not in plain and "corpus" not in plain["request"]
    assert build_request_payload({"api_key": "k"}, context="") == plain
    with_ctx = build_request_payload({"api_key": "k"}, context='{"hotwords":[]}')
    assert with_ctx["request"]["corpus"] == {"context": '{"hotwords":[]}'}
    assert "corpus" not in with_ctx


@pytest.mark.asyncio
async def test_open_stream_context_only_for_capable_provider():
    eng = _make_engine_with_bias({"enabled": True, "hotwords": ["Hermes"]})
    await eng.warmup()
    await eng.open_stream(context="Hermes")
    assert not getattr(eng.provider, "last_open_kws", {})

    class _Capable:
        CONTEXT = True
        last_kws: dict = {}

        async def open_stream(self, context=None):
            self.last_kws = {"context": context}
            return "handle"

    eng.provider = _Capable()
    assert await eng.open_stream(context="Hermes") == "handle"
    assert eng.provider.last_kws == {"context": "Hermes"}


@pytest.mark.asyncio
async def test_engine_is_stateless_without_last_text():
    eng = make_engine("同一句")
    await eng.warmup()
    assert await eng.transcribe(pcm(1.0)) == "同一句"
    assert await eng.transcribe(pcm(1.0)) == "同一句"


@pytest.mark.asyncio
async def test_state_warming_then_ready():
    eng = make_engine()
    assert eng.state() == "warming"
    with pytest.raises(AsrNotReady):
        await eng.transcribe(pcm(1.0))
    await eng.warmup()
    assert eng.state() == "ready"
    await eng.warmup()
    assert eng.state() == "ready"


@pytest.mark.asyncio
async def test_fake_provider_contract():
    eng = make_engine("固定文本")
    await eng.warmup()
    assert eng.provider.name == "fake"
    assert await eng.transcribe(pcm(0.5)) == "固定文本"


def test_unknown_provider_fails_closed():
    with pytest.raises(ValueError, match="nope"):
        create({"provider": "nope", "providers": {"fake": {}}})


def test_disabled_provider_fails_closed():
    with pytest.raises(ValueError, match="未启用"):
        create({"provider": "x", "providers": {"x": {"enabled": False}}})


# ---- 过滤链纯逻辑 ----
def test_min_chars_strips_punct():
    assert filters.min_chars_ok("。，", 1) is False
    assert filters.min_chars_ok("好", 1) is True


def test_former_blocklist_words_no_longer_dropped():
    for s in ("谢谢观看", "请不吝点赞 订阅 转发 打赏",
              "字幕由 Amara.org 社区提供", "我在看订阅"):
        out = filters.apply_filters(s, audio_s=1.0, min_audio_s=0.2, min_chars=1,
                                    last_text=None)
        assert out == re.sub(r"\s+", "", s), s


def test_logprob_gate_still_drops_low_confidence():
    low = filters.apply_filters("噪声幻觉句", audio_s=1.0, min_audio_s=0.2, min_chars=1,
                                last_text=None, logprob=-0.80, min_logprob=-0.65)
    assert low == ""
    ok = filters.apply_filters("我在看订阅", audio_s=1.0, min_audio_s=0.2, min_chars=1,
                               last_text=None, logprob=-0.30, min_logprob=-0.65)
    assert ok == "我在看订阅"


def test_apply_filters_whitespace_collapsed():
    out = filters.apply_filters("你 好\n 主人", audio_s=1.0, min_audio_s=0.2,
                                min_chars=1, last_text=None)
    assert out == "你好主人"


def test_filter_text_source_decides_which_gate():
    eng = make_engine("订阅")
    assert eng.filter_text("订阅", source=TextSource.TYPED) == "订阅"
    assert eng.filter_text("订阅", source=TextSource.ASR) == "订阅"
    assert eng.filter_text("同一句", source=TextSource.TYPED, last_text="同一句") == "同一句"
    assert eng.filter_text("同一句", source=TextSource.ASR, last_text="同一句") == ""
    assert eng.filter_text("hello world", source=TextSource.TYPED) == "hello world"
    with pytest.raises(TypeError):
        eng.filter_text("在吗")


# ---------------------------------------------------------------- 火山协议
def test_volc_plan_asr_frame_builders():
    import struct

    from voice_skill.listen.asr.providers import volc_plan_asr_impl as m

    frame = m.build_audio_request(b"\x00\x01", last=True)
    assert frame[0] == (0x01 << 4 | 0x01)
    assert frame[1] == (m.MSG_AUDIO_ONLY << 4 | m.FLAG_LAST)
    assert frame[2] == 0x00
    assert struct.unpack(">I", frame[4:8])[0] == 2
    assert frame[8:] == b"\x00\x01"


def test_volc_plan_asr_config_request_is_gzipped_json():
    import gzip
    import json
    import struct

    from voice_skill.listen.asr.providers import volc_plan_asr_impl as m

    frame = m.build_config_request({"user": {"uid": "u"}, "audio": {"rate": 16000}})
    assert frame[1] >> 4 == m.MSG_FULL_CLIENT and frame[2] == 0x11
    body = frame[8:8 + struct.unpack(">I", frame[4:8])[0]]
    assert json.loads(gzip.decompress(body).decode())["user"]["uid"] == "u"


def test_volc_plan_asr_parse_response_frame():
    import gzip
    import json
    import struct

    from voice_skill.listen.asr.providers import volc_plan_asr_impl as m

    payload = gzip.compress(json.dumps({"result": {"text": "你好主人"}}).encode())
    frame = (bytes([0x11, m.MSG_FULL_SERVER << 4 | m.FLAG_LAST, 0x01, 0x00])
             + struct.pack(">I", 1) + struct.pack(">I", len(payload)) + payload)
    msg_type, flags, obj = m.parse_response_frame(frame)
    assert msg_type == m.MSG_FULL_SERVER and flags == m.FLAG_LAST
    assert m.extract_text(obj) == "你好主人"


def test_volc_plan_asr_provider_is_ready_without_model():
    from voice_skill.listen.asr.providers.volc_plan_asr_impl import create as create_volc

    assert create_volc({}).state() == "ready"


# ---------------------------------------------------------------- 可选依赖缺失要可见
def _block_import(monkeypatch, exc: BaseException):
    import builtins

    real_import = builtins.__import__

    def fake(name, *a, **kw):
        if name == "sherpa_onnx":
            raise exc
        return real_import(name, *a, **kw)

    monkeypatch.setattr(builtins, "__import__", fake)


def test_sensevoice_missing_dependency_has_actionable_message(monkeypatch):
    from voice_skill.listen.asr.providers.sensevoice_impl import create as create_sensevoice

    _block_import(monkeypatch, ModuleNotFoundError("No module named 'sherpa_onnx'",
                                                  name="sherpa_onnx"))
    prov = create_sensevoice({"model": "m.onnx", "tokens": "tokens.txt"})
    with pytest.raises(MissingDependencyError) as ei:
        prov._load()
    msg = str(ei.value)
    assert "未安装 sherpa-onnx" in msg
    assert "pip install" in msg
    assert "voice-skill[listen-local]" in msg
    assert "兜底" in msg
    assert prov.state() != "ready"


def test_sensevoice_dll_load_failure_reports_real_cause(monkeypatch):
    from voice_skill.listen.asr.providers.sensevoice_impl import create as create_sensevoice

    _block_import(monkeypatch, ImportError(
        "DLL load failed while importing _sherpa_onnx: %1 不是有效的 Win32 应用程序"))
    # 先确保 find_spec 不会因环境未装 sherpa 而提前返回「未安装」分支
    import importlib.util
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec",
                        lambda name, *a, **kw: object() if name == "sherpa_onnx"
                        else real_find_spec(name, *a, **kw))
    prov = create_sensevoice({"model": "m.onnx", "tokens": "tokens.txt"})
    with pytest.raises(RuntimeError) as ei:
        prov._load()
    msg = str(ei.value)
    assert "已安装但原生库加载失败" in msg
    assert "DLL load failed" in msg
    assert "未安装 sherpa-onnx" not in msg
    assert "兜底" in msg


def test_sensevoice_preload_native_contract():
    import importlib.util as u

    from voice_skill.listen.asr.providers import sensevoice_impl as impl

    path = impl.preload_native()
    if sys.platform != "win32":
        assert path is None
        return
    if u.find_spec("sherpa_onnx") is None:
        assert path is None
        return
    assert path and path.lower().endswith("onnxruntime.dll")
    assert "sherpa_onnx" in path.lower()


def test_x_asr_missing_dependency_fails_closed(monkeypatch):
    from voice_skill.listen.asr.providers.x_asr import create as create_x

    _block_import(monkeypatch, ModuleNotFoundError("No module named 'sherpa_onnx'",
                                                  name="sherpa_onnx"))
    prov = create_x({"model_dir": "m"})
    with pytest.raises(MissingDependencyError) as ei:
        prov._load()
    msg = str(ei.value)
    assert "未安装 sherpa-onnx" in msg
    assert "voice-skill[listen-local]" in msg
    assert prov.state() != "ready"


def test_volc_missing_aiohttp_fails_closed(monkeypatch):
    from voice_skill.listen.asr.providers import volc_plan_asr_impl as m

    monkeypatch.setattr(m, "aiohttp", None)
    with pytest.raises(MissingDependencyError) as ei:
        m.create({"api_key": "k"})
    assert "aiohttp" in str(ei.value)
    assert "voice-skill[listen]" in str(ei.value)


# ---------------------------------------------------------------- 情绪/音频事件旁路
class _FakeResult:
    def __init__(self, **kw):
        for k, v in kw.items():
            setattr(self, k, v)


class _FakeSenseStream:
    def __init__(self, result):
        self.result = result

    def accept_waveform(self, *_a):
        pass


class _FakeSenseRec:
    def __init__(self, result):
        self._result = result

    def create_stream(self):
        return _FakeSenseStream(self._result)

    def decode_stream(self, _stream):
        pass


def _sense_with_result(result):
    from voice_skill.listen.asr.providers.sensevoice_impl import create as create_sensevoice

    prov = create_sensevoice({"model": "m.onnx", "tokens": "tokens.txt"})
    prov._state = "ready"
    prov._rec = _FakeSenseRec(result)
    return prov


@pytest.mark.parametrize("result, want_text, want_emo, want_event", [
    (_FakeResult(text="今天真开心", emotion="<|HAPPY|>", event="<|Speech|>"),
     "今天真开心", "HAPPY", "Speech"),
    (_FakeResult(text="嗯", emotion="<|EMO_UNKNOWN|>", event="<|Speech|>"),
     "嗯", None, "Speech"),
    (_FakeResult(text="在吗"), "在吗", None, None),
])
def test_sensevoice_meta_extraction(result, want_text, want_emo, want_event):
    prov = _sense_with_result(result)
    text, logprob, meta = prov.transcribe_meta_sync(b"\x00\x00" * 1600)
    assert text == want_text
    assert logprob is None
    assert meta == {"emotion": want_emo, "event": want_event}


def test_sensevoice_detail_contract_unchanged():
    prov = _sense_with_result(_FakeResult(text="你好", emotion="<|HAPPY|>"))
    out = prov.transcribe_detail_sync(b"\x00\x00" * 1600)
    assert out == ("你好", None)
    assert prov.transcribe_sync(b"\x00\x00" * 1600) == "你好"


@pytest.mark.asyncio
async def test_engine_meta_is_additive_and_defaults_empty():
    eng = make_engine("在呢", emotion="HAPPY", event="Speech")
    await eng.warmup()
    assert await eng.transcribe(pcm(1.0)) == "在呢"
    text, meta = await eng.transcribe_with_meta(pcm(1.0))
    assert text == "在呢" and meta == {"emotion": "HAPPY", "event": "Speech"}

    eng2 = make_engine("在呢")
    await eng2.warmup()
    text2, meta2 = await eng2.transcribe_with_meta(pcm(1.0))
    assert text2 == "在呢" and meta2 == {"emotion": None, "event": None}


def test_volc_raw_dump_is_env_gated_and_one_shot(monkeypatch, capsys):
    from voice_skill.listen.asr.providers.volc_plan_asr_impl import create as create_volc

    monkeypatch.delenv("ASR_DEBUG_RAW", raising=False)
    monkeypatch.delenv("ZHIQIU_VOICE_LISTEN_ASR_DEBUG_RAW", raising=False)
    prov = create_volc({})
    prov._dump_raw_once({"result": {"text": "不该被打印"}, "reqid": "r"})
    assert capsys.readouterr().out == ""

    monkeypatch.setenv("ASR_DEBUG_RAW", "1")
    prov._dump_raw_once({"result": {"text": "不该被打印", "emotions": []}, "reqid": "r"})
    out = capsys.readouterr().out
    assert "top=" in out and "result=" in out and "emotions" in out
    assert "不该被打印" not in out

    prov._dump_raw_once({"result": {"text": "第二次"}, "reqid": "r2"})
    assert capsys.readouterr().out == ""


def test_volc_raw_dump_new_env_prefix(monkeypatch, capsys):
    from voice_skill.listen.asr.providers.volc_plan_asr_impl import create as create_volc

    monkeypatch.delenv("ASR_DEBUG_RAW", raising=False)
    monkeypatch.setenv("ZHIQIU_VOICE_LISTEN_ASR_DEBUG_RAW", "1")
    prov = create_volc({})
    prov._dump_raw_once({"result": {"text": "秘密"}, "reqid": "r"})
    out = capsys.readouterr().out
    assert "top=" in out and "秘密" not in out


# ---------------------------------------------------------------- 火山情绪：请求体 + 解析
def _volc_server_frame(obj: dict, last: bool = True) -> bytes:
    import gzip
    import json
    import struct

    from voice_skill.listen.asr.providers import volc_plan_asr_impl as m

    payload = gzip.compress(json.dumps(obj, ensure_ascii=False).encode("utf-8"))
    flags = m.FLAG_LAST if last else 0
    return (bytes([0x11, m.MSG_FULL_SERVER << 4 | flags, 0x01, 0x00])
            + struct.pack(">I", 1) + struct.pack(">I", len(payload)) + payload)


def _fake_volc_ws(monkeypatch, responses: list, stream: bool = False):
    from voice_skill.listen.asr.providers import volc_plan_asr_impl as m

    class _Msg:
        type = m.aiohttp.WSMsgType.BINARY
        data = None

    class _Ws:
        def __init__(self):
            self.sent = []
            self.closed = False

        async def send_bytes(self, data):
            self.sent.append(data)

        async def receive(self):
            msg = _Msg()
            if not responses:
                msg.type = m.aiohttp.WSMsgType.CLOSE
            else:
                msg.data = responses.pop(0)
            return msg

        async def close(self):
            self.closed = True

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

    ws = _Ws()

    class _Session:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        def ws_connect(self, endpoint, headers=None):
            if stream:
                async def _connect():
                    return ws
                return _connect()
            return ws

    monkeypatch.setattr(m.aiohttp, "ClientSession", _Session)
    return ws


def test_volc_both_endpoints_enable_emotion_detection():
    from voice_skill.listen.asr.providers.volc_plan_asr_impl import (
        build_request_payload, create as create_volc,
    )

    bodies = {
        "nostream": build_request_payload({"api_key": "k"}),
        "async": create_volc({"api_key": "k"})._stream_request(),
    }
    for label, body in bodies.items():
        req = body["request"]
        assert req["enable_emotion_detection"] is True, label
        assert req["show_utterances"] is True, label


def test_volc_nostream_sends_flags_on_wire_and_returns_meta(monkeypatch):
    import gzip
    import json
    import struct

    from voice_skill.listen.asr.providers import volc_plan_asr_impl as m

    obj = {"result": {"text": "今天真开心",
                      "utterances": [{"definite": True,
                                      "additions": {"emotion": "happy",
                                                    "emotion_score": "0.955"}}]}}
    ws = _fake_volc_ws(monkeypatch, [_volc_server_frame(obj)])
    prov = m.create({"api_key": "k"})

    text, logprob, meta = prov.transcribe_meta_sync(b"\x00\x00" * 3200)

    assert text == "今天真开心"
    assert logprob is None
    assert meta == {"emotion": "happy", "event": None, "emotion_score": 0.955}

    frame = ws.sent[0]
    assert frame[1] >> 4 == m.MSG_FULL_CLIENT
    size = struct.unpack(">I", frame[4:8])[0]
    body = json.loads(gzip.decompress(frame[8:8 + size]).decode("utf-8"))
    assert body["request"]["enable_emotion_detection"] is True
    assert body["request"]["show_utterances"] is True


def test_volc_extract_definite_uses_last_utterance():
    from voice_skill.listen.asr.providers.volc_plan_asr_impl import extract_definite

    assert extract_definite({"result": {"utterances": [
        {"definite": True, "text": "我想想那个"}]}}) is True
    assert extract_definite({"result": {"utterances": [
        {"definite": False, "text": "我想"}]}}) is False
    assert extract_definite({"result": {"utterances": [
        {"definite": True, "text": "你好，"}, {"definite": False, "text": "我想"}]}}) is False
    assert extract_definite({"result": {"text": "没有分句"}}) is None
    assert extract_definite({}) is None


def test_volc_without_utterances_keeps_meta_empty(monkeypatch):
    from voice_skill.listen.asr.providers import volc_plan_asr_impl as m

    _fake_volc_ws(monkeypatch, [_volc_server_frame({"result": {"text": "在吗"}})])
    text, logprob, meta = m.create({"api_key": "k"}).transcribe_meta_sync(b"\x00\x00" * 3200)
    assert (text, logprob, meta) == ("在吗", None, None)


def test_volc_detail_contract_unchanged(monkeypatch):
    from voice_skill.listen.asr.providers import volc_plan_asr_impl as m

    _fake_volc_ws(monkeypatch, [_volc_server_frame({"result": {"text": "你好"}}),
                                _volc_server_frame({"result": {"text": "你好"}})])
    prov = m.create({"api_key": "k"})
    assert prov.transcribe_detail_sync(b"\x00\x00" * 3200) == ("你好", None)
    assert prov.transcribe_sync(b"\x00\x00" * 3200) == "你好"


@pytest.mark.parametrize("obj, want", [
    ({"result": {"utterances": [
        {"definite": True, "additions": {"emotion": "happy", "emotion_score": "0.955"}}]}},
     ("happy", 0.955)),
    ({"result": {"utterances": [
        {"definite": True, "additions": {"emotion": "neutral", "emotion_score": "0.99"}}]}},
     (None, None)),
    ({"result": {"utterances": [{"definite": True, "text": "嗯"}]}}, (None, None)),
    ({"result": {"utterances": [
        {"definite": True, "additions": {"emotion": "bored"}}]}}, (None, None)),
    ({"result": {"utterances": [
        {"definite": True, "additions": {"emotion": 1}}]}}, (None, None)),
    ({"result": {"text": "你好"}}, (None, None)),
    ({"result": {"utterances": [
        {"definite": False, "additions": {"emotion": "happy"}}]}}, (None, None)),
])
def test_volc_extract_emotion(obj, want):
    from voice_skill.listen.asr.providers.volc_plan_asr_impl import extract_emotion

    assert extract_emotion(obj) == want


def test_volc_extract_emotion_takes_last_definite():
    from voice_skill.listen.asr.providers.volc_plan_asr_impl import extract_emotion

    obj = {"result": {"utterances": [
        {"definite": True, "additions": {"emotion": "happy", "emotion_score": "0.9"}},
        {"definite": False, "additions": {"emotion": "sad", "emotion_score": "0.99"}},
        {"definite": True, "additions": {"emotion": "angry", "emotion_score": "0.8"}},
    ]}}
    assert extract_emotion(obj) == ("angry", 0.8)


@pytest.mark.asyncio
async def test_volc_stream_meta_takes_last_definite_of_last_frame(monkeypatch):
    from voice_skill.listen.asr.providers import volc_plan_asr_impl as m

    f1 = _volc_server_frame({"result": {"text": "今天真开心", "utterances": [
        {"definite": True, "additions": {"emotion": "happy", "emotion_score": "0.9"}}]}},
        last=False)
    f2 = _volc_server_frame({"result": {"text": "今天真开心啊", "utterances": [
        {"definite": True, "additions": {"emotion": "happy", "emotion_score": "0.9"}},
        {"definite": True, "additions": {"emotion": "angry", "emotion_score": "0.8"}}]}})
    _fake_volc_ws(monkeypatch, [f1, f2], stream=True)
    prov = m.create({"api_key": "k"})

    s = await prov.open_stream()
    text, meta = await prov.finish_stream_with_meta(s)

    assert text == "今天真开心啊"
    assert meta == {"emotion": "angry", "event": None, "emotion_score": 0.8}


@pytest.mark.parametrize("obj, want", [
    ({"result": {"text": "嗯", "utterances": [
        {"definite": True, "additions": {"emotion": "neutral", "emotion_score": "0.99"}}]}},
     {"emotion": None, "event": None, "emotion_score": None}),
    ({"result": {"text": "嗯", "utterances": [{"definite": True, "text": "嗯"}]}},
     {"emotion": None, "event": None, "emotion_score": None}),
    ({"result": {"text": "嗯"}}, None),
])
@pytest.mark.asyncio
async def test_volc_stream_meta_neutral_or_missing(monkeypatch, obj, want):
    from voice_skill.listen.asr.providers import volc_plan_asr_impl as m

    _fake_volc_ws(monkeypatch, [_volc_server_frame(obj)], stream=True)
    prov = m.create({"api_key": "k"})
    text, meta = await prov.finish_stream_with_meta(await prov.open_stream())
    assert text == obj["result"]["text"]
    assert meta == want


@pytest.mark.asyncio
async def test_volc_stream_keeps_meta_when_later_frame_has_no_utterances(monkeypatch):
    from voice_skill.listen.asr.providers import volc_plan_asr_impl as m

    f1 = _volc_server_frame({"result": {"text": "开心", "utterances": [
        {"definite": True, "additions": {"emotion": "happy", "emotion_score": "0.9"}}]}},
        last=False)
    f2 = _volc_server_frame({"result": {"text": "开心啊"}})
    _fake_volc_ws(monkeypatch, [f1, f2], stream=True)
    prov = m.create({"api_key": "k"})

    text, meta = await prov.finish_stream_with_meta(await prov.open_stream())

    assert text == "开心啊"
    assert meta == {"emotion": "happy", "event": None, "emotion_score": 0.9}


@pytest.mark.asyncio
async def test_engine_finish_stream_with_meta_carries_provider_meta():
    eng = create({"provider": "fake", "providers": {"fake": {
        "text": "在呢", "streaming": True, "emotion": "HAPPY"}}})
    h = await eng.open_stream()
    await eng.feed_stream(h, b"\x00\x00" * 320)

    text, meta = await eng.finish_stream_with_meta(h)

    assert text == "在呢"
    assert meta == {"emotion": "HAPPY", "event": None}

    h2 = await eng.open_stream()
    assert await eng.finish_stream(h2) == "在呢"


@pytest.mark.asyncio
async def test_engine_finish_stream_with_meta_falls_back_for_old_provider():
    class _OldProvider:
        async def finish_stream(self, handle):
            return "老文本"

    eng = create({"provider": "fake", "providers": {"fake": {"text": "在呢"}}})
    eng.provider = _OldProvider()

    assert await eng.finish_stream_with_meta(object()) == ("老文本", None)
    assert await eng.finish_stream(object()) == "老文本"


# ---------------------------------------------------------------- 启动体检：REQUIRES 声明
@pytest.mark.asyncio
async def test_missing_requirements_detects_declared_deps(monkeypatch):
    from voice_skill.listen.asr import engine as eng_mod
    from voice_skill.listen.asr.providers import fake as fake_mod

    assert eng_mod.missing_requirements("fake") == []
    monkeypatch.setattr(fake_mod, "REQUIRES", ("definitely_not_installed_xyz",),
                        raising=False)
    assert eng_mod.missing_requirements("fake") == ["definitely_not_installed_xyz"]


@pytest.mark.asyncio
async def test_asr_providers_declare_third_party_deps():
    from voice_skill.listen.asr import engine as eng_mod
    from voice_skill.listen.asr.providers import (
        sensevoice_impl, volc_plan_asr_impl, x_asr,
    )

    assert sensevoice_impl.REQUIRES == ("sherpa_onnx",)
    assert x_asr.REQUIRES == ("sherpa_onnx",)
    assert volc_plan_asr_impl.REQUIRES == ("aiohttp",)
    assert eng_mod.missing_requirements("no-such-provider") == []


def test_create_returns_engine_instance():
    eng = create({"provider": "fake", "providers": {"fake": {"text": "x"}}})
    assert isinstance(eng, AsrEngine)


def test_default_word_dir_resolves_package_hotwords(tmp_path, monkeypatch):
    from voice_skill.config import load_listen_config

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("VOICE_HOME", raising=False)
    cfg = load_listen_config(env={}, cwd=tmp_path)
    assert cfg["asr"]["context_bias"]["word_dir"] == "asr/hotwords"
    words = AsrEngine(cfg["asr"])._word_list()
    assert len(words) == 10
    assert "Hermes" in words and "示例" in words


def test_relative_word_dir_prefers_existing_cwd_then_absolute(tmp_path, monkeypatch):
    from voice_skill.config import load_listen_config

    d = tmp_path / "asr" / "hotwords"
    d.mkdir(parents=True)
    (d / "custom.txt").write_text("自定义词\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    cfg = load_listen_config(
        {"asr": {"context_bias": {"hotwords": [], "word_dir": "asr/hotwords"}}},
        env={}, cwd=tmp_path,
    )
    assert AsrEngine(cfg["asr"])._word_list() == ["自定义词"]

    abs_dir = tmp_path / "other"
    abs_dir.mkdir()
    (abs_dir / "a.txt").write_text("绝对词\n", encoding="utf-8")
    eng = AsrEngine({
        "provider": "fake", "providers": {"fake": {"text": "x"}},
        "context_bias": {"enabled": True, "words_enabled": True,
                         "hotwords": [], "word_dir": str(abs_dir)},
    })
    assert eng._word_list() == ["绝对词"]
