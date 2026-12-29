"""0.5.0 packaging / extras 契约：pyproject 声明 + wheel 内容。

验收点（0.5.0 三模块三配置）：
- base dependencies 只留 PyYAML；各模块依赖按 extras 拆开：
  speak / tts / listen / listen-local / all（含 sherpa-onnx）/ asr-whisper；
- packages.find 自动纳入全部子包；wheel 含 config/*.yaml 与 hotwords txt 等 package data。
- 版本断言与 `__version__` 一致（实现期沿用当前版本号，bump 时同步改）。
"""
from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
from voice_skill import __version__ as PKG_VERSION  # noqa: E402


def test_version_and_base_dependencies():
    project = PYPROJECT["project"]
    assert project["version"] == PKG_VERSION
    # 0.5.0：base 只留 YAML 解析，不再自带 openai / edge-tts
    assert project["dependencies"] == ["PyYAML>=6"]
    assert project["requires-python"] == ">=3.10"
    assert project["scripts"]["voice-bff"] == "voice_skill.speak:main"


def test_optional_dependency_groups():
    extras = PYPROJECT["project"]["optional-dependencies"]
    assert {"listen", "listen-local", "speak", "tts", "all", "asr-whisper"} <= set(extras)
    assert "yaml" not in extras  # PyYAML 已并入 base
    assert any(d.startswith("numpy") for d in extras["listen"])
    assert any(d.startswith("aiohttp") for d in extras["listen"])
    assert any(d.startswith("sherpa-onnx") for d in extras["listen-local"])
    assert extras["speak"] == ["openai", "edge-tts"]
    assert any(d.startswith("aiohttp") for d in extras["tts"])
    assert "edge-tts" in extras["tts"]
    # all 为展平写法：三模块全部（含 sherpa-onnx）
    assert "numpy>=1.24" in extras["all"] and "aiohttp>=3.9" in extras["all"]
    assert any(d.startswith("sherpa-onnx") for d in extras["all"])
    assert "openai" in extras["all"] and "edge-tts" in extras["all"]


def test_package_find_and_data_config():
    tool = PYPROJECT["tool"]["setuptools"]
    assert tool["packages"]["find"]["include"] == ["voice_skill*"]
    assert "tests*" in tool["packages"]["find"]["exclude"]
    data = tool["package-data"]
    assert "refs/*.mp3" in data["voice_skill"]
    assert "voice-config.json" not in data["voice_skill"]
    assert "voice-modes.md" not in data["voice_skill"]
    assert "config/*.yaml" in data["voice_skill"]
    assert "hotwords/*.txt" in data["voice_skill.listen.asr"]


def test_wheel_contains_new_subpackages_and_data(tmp_path):
    if importlib.util.find_spec("pip") is None:
        pytest.skip("pip 不可用，跳过 wheel 内容校验")
    # 从临时副本构建，避免 setuptools 在本仓留下 build/ 或 egg-info 副作用。
    src = tmp_path / "src"
    shutil.copytree(
        REPO_ROOT,
        src,
        ignore=shutil.ignore_patterns(
            ".git", "build", "dist", "__pycache__", ".pytest_cache",
            "*.egg-info", ".venv",
        ),
    )
    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    res = subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation",
         "--wheel-dir", str(wheel_dir), str(src)],
        cwd=tmp_path, capture_output=True, text=True, timeout=180,
    )
    assert res.returncode == 0, (res.stdout[-1500:] + "\n" + res.stderr[-1500:])
    wheels = list(wheel_dir.glob(f"voice_skill-{PKG_VERSION}-*.whl"))
    assert wheels, list(wheel_dir.iterdir())
    with zipfile.ZipFile(wheels[0]) as zf:
        names = set(zf.namelist())
        required = {
            "voice_skill/__init__.py",
            "voice_skill/errors.py",
            "voice_skill/voice.py",
            "voice_skill/speak.py",
            "voice_skill/config/__init__.py",
            "voice_skill/config/loader.py",
            "voice_skill/config/listen.default.yaml",
            "voice_skill/config/tts.default.yaml",
            "voice_skill/config/voice.default.yaml",
            "voice_skill/slots.py",
            "voice_skill/hooks.py",
            "voice_skill/facade.py",
            "voice_skill/policy/stream_policy.py",
            "voice_skill/policy/emotion_policy.py",
            "voice_skill/policy/runlog.py",
            "voice_skill/tts/__init__.py",
            "voice_skill/tts/engine.py",
            "voice_skill/tts/pipeline.py",
            "voice_skill/tts/splitter.py",
            "voice_skill/tts/clean.py",
            "voice_skill/tts/emotion.py",
            "voice_skill/tts/providers/__init__.py",
            "voice_skill/tts/providers/fake.py",
            "voice_skill/tts/providers/edge_direct.py",
            "voice_skill/tts/providers/openai_speech.py",
            "voice_skill/tts/providers/volc_plan_tts.py",
            "voice_skill/tts/providers/mimo_tts.py",
            "voice_skill/tts/providers/paradee.py",
            "voice_skill/tts/providers/voice_skill_impl.py",
            "voice_skill/tts/workers/__init__.py",
            "voice_skill/tts/workers/paradee_worker.py",
            "voice_skill/audio/__init__.py",
            "voice_skill/audio/frames.py",
            "voice_skill/audio/codec.py",
            "voice_skill/audio/decode.py",
            "voice_skill/listen/__init__.py",
            "voice_skill/listen/vad/__init__.py",
            "voice_skill/listen/vad/base.py",
            "voice_skill/listen/vad/params.py",
            "voice_skill/listen/vad/energy.py",
            "voice_skill/listen/vad/providers/energy.py",
            "voice_skill/listen/asr/__init__.py",
            "voice_skill/listen/asr/engine.py",
            "voice_skill/listen/asr/filters.py",
            "voice_skill/listen/asr/hotwords.py",
            "voice_skill/listen/asr/providers/fake.py",
            "voice_skill/listen/asr/providers/volc_plan_asr_impl.py",
            "voice_skill/listen/asr/providers/sensevoice_impl.py",
            "voice_skill/listen/asr/providers/x_asr.py",
            "voice_skill/listen/asr/hotwords/projects.txt",
            "voice_skill/listen/echo/__init__.py",
            "voice_skill/listen/echo/gate.py",
            "voice_skill/listen/echo/text_gate.py",
            "voice_skill/listen/echo/audio.py",
            "voice_skill/listen/echo/slots.py",
            "voice_skill/listen/barge/__init__.py",
            "voice_skill/listen/barge/judge.py",
            "voice_skill/listen/barge/rules.py",
            "voice_skill/listen/barge/slots.py",
            "voice_skill/listen/listener.py",
            "voice_skill/refs/example-reference.mp3",
            
        }
        missing = sorted(required - names)
        assert not missing, missing
        assert not any(n.startswith("tests/") for n in names)
        assert "voice_skill/voice-config.json" not in names
        meta_name = next(n for n in names if n.endswith(".dist-info/METADATA"))
        meta = zf.read(meta_name).decode("utf-8")
        assert f"Version: {PKG_VERSION}" in meta
        for extra in ("listen", "listen-local", "speak", "tts", "all"):
            assert f"Provides-Extra: {extra}" in meta
        assert "Requires-Dist: PyYAML>=6" in meta
        assert "Requires-Dist: numpy>=1.24; extra == \"listen\"" in meta
        assert "Requires-Dist: openai; extra == \"speak\"" in meta
        assert "Requires-Dist: edge-tts; extra == \"tts\"" in meta
        assert "Requires-Dist: sherpa-onnx>=2.0.1; extra == \"all\"" in meta