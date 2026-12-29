"""热词表模块：词源可插拔（目录文件）+ 手填合并 + 两种投喂格式。

移植自 host-app ``asr/tests/test_hotwords.py``（2026-12-26），仅改 import。
"""
from __future__ import annotations

import json

from voice_skill.listen.asr import hotwords as hw


def test_load_dir_parses_comments_and_skips_blank(tmp_path):
    (tmp_path / "a.txt").write_text("# 注释\nHermes\n\n  示例  \n", encoding="utf-8")
    (tmp_path / "b.txt").write_text("Trae\n", encoding="utf-8")
    assert hw.load_dir(tmp_path) == ["Hermes", "示例", "Trae"]


def test_load_dir_missing_is_empty_not_error():
    from pathlib import Path
    assert hw.load_dir(Path("不存在的目录")) == []


def test_load_dir_reloads_on_mtime(tmp_path):
    hw.clear_cache()
    f = tmp_path / "x.txt"
    f.write_text("Hermes\n", encoding="utf-8")
    assert hw.load_dir(tmp_path) == ["Hermes"]
    f.write_text("Hermes\n示例\n", encoding="utf-8")
    assert hw.load_dir(tmp_path) == ["Hermes", "示例"]


def test_load_dir_strips_utf8_bom(tmp_path):
    (tmp_path / "bom.txt").write_bytes("\ufeff霞鹜文楷\nHermes\n".encode("utf-8"))
    assert hw.load_dir(tmp_path) == ["霞鹜文楷", "Hermes"]


def test_load_dir_bad_file_is_skipped(tmp_path):
    (tmp_path / "ok.txt").write_text("Hermes\n", encoding="utf-8")
    (tmp_path / "bad.txt").write_bytes(b"\xff\xfe\x00bad")
    assert hw.load_dir(tmp_path) == ["Hermes"]


def test_merge_priority_and_dedup():
    assert hw.merge(["Hermes", "示例"], ["示例", "Trae"]) == ["Hermes", "示例", "Trae"]


def test_trim_drops_from_tail_only():
    assert hw.trim(["Hermes", "示例", "host-app"], 9) == ["Hermes"]
    assert hw.trim(["Hermes"], 1) == []


def test_to_volc_context_is_json_string(tmp_path):
    ctx = hw.to_volc_context(["Hermes", "示例"], 100)
    assert isinstance(ctx, str)
    assert json.loads(ctx) == {"hotwords": [{"word": "Hermes"}, {"word": "示例"}]}
    assert hw.to_volc_context([], 100) is None


def test_to_prompt_words_is_plain_text():
    assert hw.to_prompt_words(["Hermes", "示例"], 100) == "Hermes、示例"


def test_bundled_projects_hotwords_packaged():
    """预置词表随包分发并可被默认目录加载。"""
    assert hw.HOTWORD_DIR.is_dir()
    words = hw.load_dir()
    assert "Hermes" in words and "示例" in words