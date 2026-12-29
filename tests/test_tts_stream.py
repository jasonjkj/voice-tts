"""W7：通用流式说公开入口 speak_stream + hooks + 懒加载/缺依赖 fail-closed 单测。"""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest

from voice_skill.errors import ConfigError, MissingDependencyError
from voice_skill.hooks import Hooks
from voice_skill.tts import create, speak_stream

REPO_ROOT = Path(__file__).resolve().parents[1]

# 关闭默认链上的其他 provider，避免测试里触发真实网络
DISABLE_DEFAULTS = {
    "edge-direct": {"enabled": False},
    "volc-plan-tts": {"enabled": False},
    "mimo_tts": {"enabled": False},
    "paradee": {"enabled": False},
    "voice-skill": {"enabled": False},
    "openai_speech": {"enabled": False},
}


@pytest.fixture(autouse=True)
def _isolate(tmp_path, monkeypatch):
    monkeypatch.delenv("VOICE_HOME", raising=False)
    monkeypatch.delenv("VOICE_CONFIG_PATH", raising=False)
    monkeypatch.delenv("ZHIQIU_VOICE_TTS_CONFIG", raising=False)
    monkeypatch.chdir(tmp_path)


def _write_mod(tmp_path, monkeypatch, name: str, body: str) -> str:
    p = tmp_path / f"{name}.py"
    p.write_text(body, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop(name, None)
    return name


async def _collect(agen):
    out = []
    async for item in agen:
        out.append(item)
    return out


# --------------------------------------------------------------------------- 主链路


def test_speak_stream_fake_provider_yields_chunks_and_mime():
    cfg = {"provider": "fake", "providers": dict(DISABLE_DEFAULTS)}
    items = asyncio.run(_collect(speak_stream("第一句足够长。第二句也够长！", config=cfg)))
    assert items
    for chunk, mime in items:
        assert isinstance(chunk, bytes) and chunk
        assert mime == "audio/mpeg"
    assert all(chunk.startswith(b"\xff\xfb") for chunk, _ in items)


def test_speak_stream_voice_none_and_mood_override():
    # 不指定 mood（None）：fake 无语气能力 → 平念但仍出声
    cfg = {"provider": "fake", "providers": dict(DISABLE_DEFAULTS), "emotion": {"enabled": "off"}}
    items = asyncio.run(_collect(speak_stream("你好。", config=cfg)))
    assert items and items[0][1] == "audio/mpeg"
    # 指定英文 mood 可透传到 emotion 裁决（fake 无能力 → 丢弃平念，不抛）
    items2 = asyncio.run(_collect(speak_stream("你好。", config=cfg, mood="tender")))
    assert items2


def test_speak_stream_validation_errors():
    with pytest.raises(ValueError):
        asyncio.run(_collect(speak_stream("   ", config={"provider": "fake"})))
    with pytest.raises(ConfigError) as exc:
        asyncio.run(_collect(speak_stream("你好", config={"provider": "fake"}, mood="温柔")))
    msg = str(exc.value)
    assert "温柔" in msg and "tender" in msg and "0.5.0" in msg
    with pytest.raises(ConfigError) as exc:
        asyncio.run(_collect(speak_stream("你好", config={"provider": "fake"}, role="示例")))
    assert "default" in str(exc.value) and "0.5.0" in str(exc.value)
    with pytest.raises(ConfigError) as exc:
        asyncio.run(_collect(speak_stream("你好", config={"enabled": False})))
    assert "tts.enabled=false" in str(exc.value) and "tts.yaml" in str(exc.value)


# --------------------------------------------------------------------------- 自定义 provider


def test_tts_providers_extra_dict_and_list_runtime():
    cfg_dict = {
        "provider": "my-tts",
        "providers": dict(DISABLE_DEFAULTS),
        "providers_extra": {"my-tts": {"type": "fake"}},
    }
    items = asyncio.run(_collect(speak_stream("你好。", config=cfg_dict)))
    assert items and items[0][1] == "audio/mpeg"

    cfg_list = {
        "provider": "my-list",
        "providers": dict(DISABLE_DEFAULTS),
        "providers_extra": [{"name": "my-list", "type": "fake"}],
    }
    eng = create(cfg_list)
    assert eng.active_name == "my-list"
    data = asyncio.run(eng.synthesize("你好"))
    assert data.startswith(b"\xff\xfb")


def test_tts_provider_slot_colon_type_and_direct_provider(tmp_path, monkeypatch):
    mod = _write_mod(
        tmp_path, monkeypatch, "my_tts_provider",
        "class CustomProvider:\n"
        "    STREAMING = False\n"
        "    MIME = 'audio/mpeg'\n"
        "    def __init__(self, cfg):\n"
        "        self.cfg = cfg\n"
        "    async def synthesize(self, text, emotion=None, speaker=None):\n"
        "        tag = str(self.cfg.get('tag', ''))\n"
        "        return b'\\xff\\xfb\\x90\\x00CUSTOM:' + tag.encode() + text.encode()\n",
    )
    spec = f"{mod}:CustomProvider"
    eng = create({"provider": "c", "providers": {"c": {"type": spec, "tag": "T"}}})
    out = asyncio.run(eng.synthesize("你好"))
    assert out.startswith(b"\xff\xfb") and b"CUSTOM:T" in out

    eng2 = create({"provider": spec})
    assert eng2.active_name == spec
    out2 = asyncio.run(eng2.synthesize("你好"))
    assert b"CUSTOM:" in out2


def test_tts_provider_slot_fail_closed(tmp_path, monkeypatch):
    with pytest.raises(MissingDependencyError):
        create({"provider": "no_such_mod_xyz:Provider"})
    mod = _write_mod(
        tmp_path, monkeypatch, "my_tts_bad_provider",
        "class Empty:\n    def __init__(self, cfg):\n        pass\n",
    )
    with pytest.raises(ConfigError):
        create({"provider": f"{mod}:Empty"})


def test_loader_validates_providers_extra_shape(tmp_path):
    from voice_skill.config import load_tts_config

    with pytest.raises(ConfigError):
        load_tts_config({"providers_extra": "bad"}, env={}, cwd=tmp_path)
    with pytest.raises(ConfigError):
        load_tts_config({"providers_extra": {"x": "bad"}}, env={}, cwd=tmp_path)
    with pytest.raises(ConfigError):
        load_tts_config({"providers_extra": [{"type": "fake"}]}, env={}, cwd=tmp_path)


# --------------------------------------------------------------------------- hooks


def test_speak_stream_hooks_sync_and_async(tmp_path, monkeypatch):
    mod = _write_mod(
        tmp_path, monkeypatch, "my_tts_hooks",
        "seen = []\n"
        "async def on_sentence(**kw):\n"
        "    seen.append(('sentence', kw))\n"
        "def on_chunk(**kw):\n"
        "    seen.append(('chunk', kw))\n"
        "async def on_error(**kw):\n"
        "    seen.append(('error', kw))\n",
    )
    hooks = {
        "on_sentence": f"{mod}:on_sentence",
        "on_chunk": f"{mod}:on_chunk",
        "on_error": f"{mod}:on_error",
    }
    cfg = {"provider": "fake", "providers": dict(DISABLE_DEFAULTS), "hooks": hooks}
    items = asyncio.run(_collect(speak_stream("第一句足够长。第二句也够长！", config=cfg)))
    assert items
    seen = sys.modules[mod].seen
    sentences = [kw for tag, kw in seen if tag == "sentence"]
    chunks = [kw for tag, kw in seen if tag == "chunk"]
    errors = [kw for tag, kw in seen if tag == "error"]
    assert len(sentences) >= 2 and sentences[0]["index"] == 0
    assert len(chunks) == len(items)
    assert chunks[0]["mime"] == "audio/mpeg" and chunks[0]["last"] is True
    assert errors == []


def test_speak_stream_on_error_hook_when_all_rings_fail(tmp_path, monkeypatch):
    mod = _write_mod(
        tmp_path, monkeypatch, "my_tts_err_hook",
        "seen = []\n"
        "def on_error(**kw):\n"
        "    seen.append(kw)\n",
    )
    cfg = {
        "provider": "fake",
        "providers": {**DISABLE_DEFAULTS, "fake": {"type": "fake", "fail": True}},
        "hooks": {"on_error": f"{mod}:on_error"},
    }
    items = asyncio.run(_collect(speak_stream("你好。", config=cfg)))
    assert items == []
    seen = sys.modules[mod].seen
    assert seen and "合成失败" in seen[0]["message"]


def test_speak_stream_on_provider_fallback_hook(tmp_path, monkeypatch):
    mod = _write_mod(
        tmp_path, monkeypatch, "my_tts_fb_hook",
        "seen = []\n"
        "async def on_provider_fallback(**kw):\n"
        "    seen.append(kw)\n",
    )
    cfg = {
        "provider": "bad",
        "providers": {
            **DISABLE_DEFAULTS,
            "bad": {"type": "fake", "fail": True},
            "good": {"type": "fake"},
        },
        "hooks": {"on_provider_fallback": f"{mod}:on_provider_fallback"},
    }
    items = asyncio.run(_collect(speak_stream("你好。", config=cfg)))
    assert items and items[0][1] == "audio/mpeg"
    seen = sys.modules[mod].seen
    assert seen == [{"ring": "good", "active": "bad"}]


def test_speak_stream_hook_exception_does_not_break_stream(tmp_path, monkeypatch, capsys):
    mod = _write_mod(
        tmp_path, monkeypatch, "my_tts_hook_boom",
        "async def on_chunk(**kw):\n    raise RuntimeError('chunk hook boom')\n",
    )
    cfg = {
        "provider": "fake",
        "providers": dict(DISABLE_DEFAULTS),
        "hooks": {"on_chunk": f"{mod}:on_chunk"},
    }
    items = asyncio.run(_collect(speak_stream("你好。", config=cfg)))
    assert items and items[0][1] == "audio/mpeg"
    assert "chunk hook boom" in capsys.readouterr().err


# --------------------------------------------------------------------------- 门面 + 默认配置


def test_voice_facade_speak_stream_with_real_module():
    from voice_skill import Voice

    cfg = {"provider": "fake", "providers": dict(DISABLE_DEFAULTS)}
    v = Voice(tts=cfg)

    async def run():
        return [item async for item in v.speak_stream("你好。")]

    items = asyncio.run(run())
    assert items and items[0][1] == "audio/mpeg"


def test_default_tts_config_builds_engine_offline():
    from voice_skill.config import load_tts_config

    cfg = load_tts_config(env={})
    eng = create(cfg)
    assert eng.active_name == "edge-direct"
    st = eng.chain_status()
    assert st["active"] == "edge-direct"
    # 缺 MIMO key 的备用环被跳过并说明原因（不泄任何真实密钥）
    assert "mimo_tts" in st["skipped"]
    assert "sk-" not in str(st)


# --------------------------------------------------------------------------- 依赖懒加载与 fail-closed


def test_import_tts_and_providers_do_not_import_heavy_deps():
    code = (
        "import sys\n"
        "import voice_skill.tts\n"
        "import voice_skill.tts.providers.openai_speech\n"
        "import voice_skill.tts.providers.mimo_tts\n"
        "import voice_skill.tts.providers.volc_plan_tts\n"
        "import voice_skill.tts.providers.edge_direct\n"
        "import voice_skill.tts.providers.paradee\n"
        "import voice_skill.tts.providers.voice_skill_impl\n"
        "import voice_skill.tts.providers.fake\n"
        "bad = [m for m in ('aiohttp', 'edge_tts', 'openai') if m in sys.modules]\n"
        "assert not bad, bad\n"
        "print('LAZY OK')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    r = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, env=env,
        capture_output=True, text=True,
    )
    assert r.returncode == 0, r.stderr
    assert "LAZY OK" in r.stdout


@pytest.mark.asyncio
async def test_missing_aiohttp_fails_closed_with_install_hint(monkeypatch):
    import voice_skill.tts.providers.volc_plan_tts as volc
    import voice_skill.tts.providers.openai_speech as oai
    import voice_skill.tts.providers.mimo_tts as mimo

    monkeypatch.setitem(sys.modules, "aiohttp", None)
    with pytest.raises(MissingDependencyError) as exc:
        volc._require_aiohttp()
    assert "voice-skill[tts]" in str(exc.value)

    with pytest.raises(MissingDependencyError) as exc:
        await oai.create({"api_key": "k", "base_url": "https://x"})._post({})
    assert "aiohttp" in str(exc.value) and "voice-skill[tts]" in str(exc.value)

    with pytest.raises(MissingDependencyError) as exc:
        await mimo.create({"api_key": "k", "base_url": "https://x"})._request({})
    assert "aiohttp" in str(exc.value) and "voice-skill[tts]" in str(exc.value)


@pytest.mark.asyncio
async def test_missing_edge_tts_fails_closed_with_install_hint(monkeypatch):
    import voice_skill.tts.providers.edge_direct as edge

    monkeypatch.setitem(sys.modules, "edge_tts", None)
    prov = edge.create({"voice": "zh-CN-XiaoxiaoNeural"})
    with pytest.raises(MissingDependencyError) as exc:
        await prov.synthesize("你好")
    assert "edge-tts" in str(exc.value) and "voice-skill[tts]" in str(exc.value)


def test_hooks_module_allow_async_rejects_nothing_here():
    # 补充：tts 异步入口 allow_async=True 接受同步/异步混配（具体调用见上方 stream 测试）
    assert Hooks({}, allow_async=True).names() == []
