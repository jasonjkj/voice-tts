"""audio 单测：重切片含尾帧 / pack-unpack 往返 / header 字段 / mp3→pcm 解码。

移植自 host-app ``audio/tests/test_audio.py``（2026-12-26），仅改 import。
"""
from voice_skill.audio import audio_header, pack_audio, slice_frames, unpack_audio
from voice_skill.audio import decode_mp3_to_pcm, pcm_mime
from voice_skill.audio.frames import FRAME_BYTES, FrameSlicer


def test_slice_exact_frames():
    data = b"\x01\x00" * 320 * 3
    parts = list(slice_frames(data))
    assert len(parts) == 3 and all(len(p) == FRAME_BYTES for p in parts)
    assert b"".join(parts) == data


def test_slice_with_tail_frame():
    data = b"\x00" * (FRAME_BYTES * 2 + 100)
    parts = list(slice_frames(data))
    assert [len(p) for p in parts] == [FRAME_BYTES, FRAME_BYTES, 100]


def test_slice_shorter_than_one_frame():
    parts = list(slice_frames(b"\x00" * 10))
    assert parts == [b"\x00" * 10]


def test_frame_slicer_keeps_remainder_across_pushes():
    s = FrameSlicer()
    assert list(s.push(b"a" * 300)) == []
    out = list(s.push(b"b" * 400))
    assert len(out) == 1 and out[0] == b"a" * 300 + b"b" * 340
    assert s.flush() == b"b" * 60
    assert s.flush() == b""


def test_pack_unpack_roundtrip():
    hdr = audio_header(gen=7, seq=42, sentence=3)
    payload = bytes(range(255)) * 4
    frame = pack_audio(hdr, payload)
    h2, p2 = unpack_audio(frame)
    assert h2["gen"] == 7 and h2["seq"] == 42
    assert h2["sentence"] == 3 and h2["mime"] == "audio/mpeg"
    assert h2["type"] == "audio"
    assert p2 == payload


def test_header_carries_gen_seq_sentence_mime():
    hdr = audio_header(1, 2, 3)
    for k in ("gen", "seq", "sentence", "mime"):
        assert k in hdr


def _make_mp3(sr=24000, dur_s=0.2):
    import av
    import io
    import numpy as np
    n = int(sr * dur_s)
    t = np.linspace(0, dur_s, n, endpoint=False)
    pcm = (np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)
    arr = pcm.reshape(1, -1)
    out = io.BytesIO()
    o = av.open(out, "w", format="mp3")
    st = o.add_stream("mp3", rate=sr)
    f = av.AudioFrame.from_ndarray(arr, format="s16p", layout="mono")
    f.sample_rate = sr
    for p in st.encode(f):
        o.mux(p)
    for p in st.encode():
        o.mux(p)
    o.close()
    return out.getvalue()


def test_decode_mp3_to_pcm_returns_s16le_mono():
    try:
        import av  # noqa
    except Exception:
        import pytest
        pytest.skip("PyAV 不可用，跳过 mp3→pcm 解码测试")
    mp3 = _make_mp3()
    res = decode_mp3_to_pcm(mp3, target_rate=24000)
    assert res is not None
    pcm, rate = res
    assert rate == 24000
    assert 0 < len(pcm) <= 24000 * 240 * 2
    assert len(pcm) % 2 == 0


def test_decode_non_mp3_or_empty_returns_none():
    assert decode_mp3_to_pcm(b"") is None
    assert decode_mp3_to_pcm(b"\xff\xfb garbage-not-mp3") is None


def test_pcm_mime_format():
    assert pcm_mime(24000) == "audio/pcm;rate=24000;bits=16;ch=1"
    assert pcm_mime(16000) == "audio/pcm;rate=16000;bits=16;ch=1"