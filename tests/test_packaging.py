#!/usr/bin/env python3
"""包化骨架单测：voice_skill 可 import、基准/配置为 package data、voice-bff 入口存在。

运行：python3 -m pytest tests/ -q
"""
import importlib.resources as res


def test_package_importable():
    import voice_skill.voice as v

    assert hasattr(v, "speak")


def test_baseline_is_package_data():
    p = res.files("voice_skill") / "refs" / "example-reference.mp3"
    assert p.is_file()


def test_default_config_is_package_data():
    p = res.files("voice_skill") / "config" / "voice.default.yaml"
    assert p.is_file()
    # 旧中文 schema 的 voice-config.json 不再随包分发（兼容输入走 $VOICE_HOME，须 0.5.0 英文 schema）
    assert not (res.files("voice_skill") / "voice-config.json").is_file()


def test_console_entry_exists():
    import voice_skill.speak as s

    assert callable(s.main)