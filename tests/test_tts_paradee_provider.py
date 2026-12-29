import asyncio
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".local/paradee-venv/bin/python"
MODEL = ROOT / ".local/models/paradee"
HAS_ENV = VENV.exists() and (MODEL / "paradee_int8.onnx").exists()


def _fake_worker(tmp_path, body: str) -> Path:
    f = tmp_path / "fake_paradee_worker.py"
    f.write_text(body, encoding="utf-8")
    return f


def test_close_is_awaitable():
    from voice_skill.tts.providers.paradee import create

    p = create({"venv_python": "/no/such/python", "model_dir": str(MODEL)})
    asyncio.run(p.close())
    asyncio.run(p.close())


def test_worker_eof_fails_fast(tmp_path, monkeypatch):
    import voice_skill.tts.providers.paradee as mod

    script = _fake_worker(tmp_path, (
        "import sys, json\n"
        'print(json.dumps({"type":"ready","sr":24000}), flush=True)\n'
        "for line in sys.stdin:\n"
        "    break\n"
    ))
    monkeypatch.setattr(mod, "WORKER", script)
    p = mod.create({"venv_python": sys.executable, "model_dir": str(tmp_path),
                    "timeout_s": 1.5})
    t = time.time()
    with pytest.raises(RuntimeError, match="退出|EOF"):
        p.synthesize_sync("你好", None)
    assert time.time() - t < 1.0
    asyncio.run(p.close())


def test_worker_timeout_is_enforced(tmp_path, monkeypatch):
    import voice_skill.tts.providers.paradee as mod

    script = _fake_worker(tmp_path, (
        "import sys, json, time\n"
        'print(json.dumps({"type":"ready","sr":24000}), flush=True)\n'
        "for line in sys.stdin:\n"
        "    time.sleep(1.0)\n"
        '    print(json.dumps({"id":0,"ok":True,"sr":24000,"pcm":""}), flush=True)\n'
    ))
    monkeypatch.setattr(mod, "WORKER", script)
    p = mod.create({"venv_python": sys.executable, "model_dir": str(tmp_path),
                    "timeout_s": 0.2})
    t = time.time()
    with pytest.raises(RuntimeError):
        p.synthesize_sync("你好", None)
    assert time.time() - t < 1.5
    asyncio.run(p.close())


def test_worker_stderr_flood_does_not_deadlock(tmp_path, monkeypatch):
    import voice_skill.tts.providers.paradee as mod

    script = _fake_worker(tmp_path, (
        "import sys, json\n"
        "sys.stderr.write('noise ' * 40000)\n"
        "sys.stderr.flush()\n"
        'print(json.dumps({"type":"ready","sr":24000}), flush=True)\n'
        "for line in sys.stdin:\n"
        '    print(json.dumps({"id":0,"ok":True,"sr":24000,"pcm":""}), flush=True)\n'
    ))
    monkeypatch.setattr(mod, "WORKER", script)
    p = mod.create({"venv_python": sys.executable, "model_dir": str(tmp_path),
                    "timeout_s": 3})
    try:
        assert p.synthesize_sync("你好", None) == b""
    finally:
        asyncio.run(p.close())


def test_declares_pcm_mime_and_no_streaming():
    from voice_skill.tts.providers.paradee import ParadeeProvider as P

    assert P.MIME == "audio/pcm;rate=24000;bits=16;ch=1"
    assert P.STREAMING is False and not hasattr(P, "stream_sentence")
    assert not getattr(P, "EMOTION", False)
    assert not getattr(P, "SPEAKER", False)
    assert not getattr(P, "SECTION", False)


def test_missing_venv_raises_on_call_not_create():
    from voice_skill.tts.providers.paradee import create

    p = create({"venv_python": "/no/such/python", "model_dir": str(MODEL), "voice": "zh"})
    with pytest.raises(RuntimeError) as e:
        p.synthesize_sync("你好", None)
    assert "venv" in str(e.value).lower() or "paradee" in str(e.value).lower()


@pytest.mark.skipif(not HAS_ENV, reason="缺 paradee venv/模型")
def test_synthesize_pcm_nonempty():
    from voice_skill.tts.providers.paradee import create

    p = create({"venv_python": str(VENV), "model_dir": str(MODEL), "voice": "zh",
                "timeout_s": 20})
    try:
        pcm = p.synthesize_sync("这个 PR 我下午再 review 一下。", None)
        assert isinstance(pcm, bytes) and len(pcm) > 1000 and len(pcm) % 2 == 0
    finally:
        asyncio.run(p.close())
