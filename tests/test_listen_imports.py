"""听侧接口、惰性导入与裸安装零重依赖契约。

验收点（顾问方案 0.4.0）：
1. ``import voice_skill`` / ``import voice_skill.listen`` 不拉起
   numpy / aiohttp / sherpa_onnx / av；
2. 顶层与 listen 的惰性导出可用；
3. PlaybackGate 协议是设备侧 AEC/播放状态机接缝，EnergyVAD 满足它；
4. 旧 ``voice_skill.speak`` 子模块语义不被顶层导出遮蔽。
"""
from __future__ import annotations

import os
import subprocess
import sys
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_VERSION = tomllib.loads(
    (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]

_HEAVY = ("numpy", "aiohttp", "sherpa_onnx", "av")


def _run_isolated(code: str) -> subprocess.CompletedProcess:
    env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": str(REPO_ROOT),
        "PYTHONIOENCODING": "utf-8",
    }
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=60,
    )


def test_bare_import_pulls_no_heavy_deps():
    code = (
        "import sys\n"
        "import voice_skill\n"
        f"assert voice_skill.__version__ == {EXPECTED_VERSION!r}\n"
        "assert 'voice_skill.voice' not in sys.modules\n"
        "assert 'voice_skill.config' not in sys.modules\n"
        "bad = [m for m in ('numpy', 'aiohttp', 'sherpa_onnx', 'av', 'yaml') if m in sys.modules]\n"
        "assert not bad, bad\n"
        "print('bare-ok')\n"
    )
    res = _run_isolated(code)
    assert res.returncode == 0, res.stderr
    assert "bare-ok" in res.stdout


def test_listen_package_import_pulls_no_heavy_deps():
    code = (
        "import sys\n"
        "import voice_skill.listen\n"
        "import voice_skill.policy.stream_policy\n"
        "import voice_skill.policy.runlog\n"
        "bad = [m for m in ('numpy', 'aiohttp', 'sherpa_onnx', 'av') if m in sys.modules]\n"
        "assert not bad, bad\n"
        "print('listen-ok')\n"
    )
    res = _run_isolated(code)
    assert res.returncode == 0, res.stderr
    assert "listen-ok" in res.stdout


def test_lazy_exports_and_playback_gate():
    import voice_skill
    from voice_skill import (
        AsrEngine, AsrNotReady, EnergyVAD, create_asr, create_vad, resolve_params,
    )
    from voice_skill.listen import TextSource, Vad, PlaybackGate
    from voice_skill.listen.vad import create as create_vad_direct

    assert voice_skill.__version__ == EXPECTED_VERSION
    assert isinstance(voice_skill.listen, type(sys))
    vad = create_vad()
    assert isinstance(vad, EnergyVAD)
    assert isinstance(vad, PlaybackGate)  # runtime_checkable：有 set_playback 即满足
    assert callable(vad.set_playback)
    assert isinstance(vad, Vad) if getattr(Vad, "_is_runtime_protocol", False) else True
    assert resolve_params is not None
    vad2 = create_vad_direct()
    assert isinstance(vad2, EnergyVAD)
    assert TextSource.ASR.value == "asr"
    assert issubclass(AsrNotReady, RuntimeError)
    eng = create_asr({"provider": "fake", "providers": {"fake": {"text": "在"}}})
    assert isinstance(eng, AsrEngine)
    assert eng.provider.name == "fake"


def test_old_speak_submodule_not_shadowed():
    import voice_skill
    import voice_skill.speak as speak_mod

    assert isinstance(speak_mod, type(sys))
    assert callable(speak_mod.main)
    assert voice_skill.speak is speak_mod
    # 说侧公开面保持原位
    import voice_skill.voice as voice_mod
    assert callable(voice_mod.speak)


def test_audio_public_exports():
    import voice_skill.audio as audio

    for name in ("slice_frames", "FrameSlicer", "pack_audio", "unpack_audio",
                 "audio_header", "decode_mp3_to_pcm", "pcm_mime",
                 "FRAME_BYTES", "SAMPLE_RATE", "MIME_MP3", "MIME_PCM"):
        assert hasattr(audio, name), name