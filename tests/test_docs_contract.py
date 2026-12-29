#!/usr/bin/env python3
"""文档契约测试（0.5.0）：把标准 API / voice 配置 schema / 八声线英文 id 钉成可执行断言。

覆盖（README 记录的内容）：
1. 公开 API 签名（`voice_skill.voice.speak` 等）——role 默认英文 id `default`。
2. console 入口 `voice-bff` == `voice_skill.speak:main`（pyproject 声明 + 已装元数据）。
3. 八声线英文 id（8 个）在配置真实存在、`resolve_voice_mode` 全命中、`list_voice_modes` 出 8 行。
4. 八档 emotion_id → 声线直连映射（冷面补 cold）。
5. `config/voice.default.yaml` schema（顶层键 / active / providers / roles / moods /
   voice_modes / clone_styles / voices / retry / hooks / providers_extra）。
6. 配置链优先级（0.5.0 分层）：VOICE_CONFIG_PATH > … > 包内默认；旧中文 key 报错提示。
7. `speak()` 文档化行为：默认 role=default；旧中文取值报错提示新名。

运行：python3 -m pytest tests/ -q
"""
import contextlib
import importlib.metadata
import inspect
import io
import tomllib
from pathlib import Path

import pytest

import voice_skill.speak as speak
import voice_skill.voice as voice
from voice_skill.errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[1]

# 八声线规范英文 id（顺序即配置 `voice_modes` 顺序）
VOICE_MODES = ["tender", "teasing", "sharp", "cold", "fierce", "playful", "deep", "lazy"]
# 八档情绪直连（README）
EMOTION_MAP = {
    "tender": "tender",
    "teasing": "teasing",
    "sharp": "sharp",
    "cold": "cold",
    "fierce": "fierce",
    "playful": "playful",
    "deep": "deep",
    "lazy": "lazy",
}
MOODS = [
    "default", "festive", "happy", "tender", "teasing", "sharp", "cold", "fierce",
    "tsundere", "unhinged", "lazy", "serious", "playful", "deep", "midnight",
]


@pytest.fixture(autouse=True)
def _isolate_config_env(monkeypatch, tmp_path):
    """默认读包内配置：清掉 VOICE_HOME / VOICE_CONFIG_PATH 并隔离 cwd。"""
    monkeypatch.delenv("VOICE_HOME", raising=False)
    monkeypatch.delenv("VOICE_CONFIG_PATH", raising=False)
    monkeypatch.delenv("ZHIQIU_VOICE_ROOT", raising=False)
    monkeypatch.delenv("VOICE_SKILL_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def cfg():
    return voice.load_config()


def _params(fn):
    return inspect.signature(fn).parameters


# ---------------------------------------------------------------------------
# 1. 公开 API 签名
# ---------------------------------------------------------------------------

class TestPublicApiSignatures:
    def test_speak_signature_matches_docs(self):
        p = _params(voice.speak)
        assert list(p) == [
            "text", "role", "provider", "preset", "voice",
            "mood", "auto_mood", "style", "speed", "out",
        ]
        assert p["text"].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert p["text"].default is inspect.Parameter.empty
        for name in ("role", "provider", "preset", "voice", "mood", "auto_mood", "style", "speed", "out"):
            assert p[name].kind is inspect.Parameter.KEYWORD_ONLY, name
        assert p["role"].default == "default"
        assert p["auto_mood"].default is False
        assert p["speed"].default == 1.0
        assert p["out"].default is None

    def test_speak_return_annotation_str(self):
        ann = inspect.signature(voice.speak).return_annotation
        assert ann in ("str", str)

    def test_documented_functions_exist_and_callable(self):
        for name in (
            "speak", "load_config", "mood_from_file", "voice_mode_for_emotion",
            "build_clone_style", "mimo_clone_tts", "mimo_tts", "edge_tts",
            "default_out_path", "resolve_voice", "_provider_order",
        ):
            assert callable(getattr(voice, name)), name

    def test_edge_tts_defaults(self):
        p = _params(voice.edge_tts)
        assert p["rate"].default == "+0%"
        assert p["pitch"].default == "+0Hz"
        assert p["voice"].default == "zh-CN-XiaoxiaoNeural"

    def test_build_clone_style_default_style_text_empty(self):
        p = _params(voice.build_clone_style)
        assert list(p) == ["cfg", "mood_name", "style_text"]
        assert p["style_text"].default == ""

    def test_mood_from_file_default_path_none(self):
        p = _params(voice.mood_from_file)
        assert list(p) == ["path"]
        assert p["path"].default is None

    def test_speak_module_public_api(self):
        assert callable(speak.main)
        assert callable(speak.list_voice_modes)
        assert callable(speak.resolve_voice_mode)
        assert list(_params(speak.resolve_voice_mode)) == ["cfg", "name"]


# ---------------------------------------------------------------------------
# 2. CLI 入口
# ---------------------------------------------------------------------------

class TestCliEntry:
    def test_pyproject_declares_voice_bff(self):
        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        assert data["project"]["scripts"]["voice-bff"] == "voice_skill.speak:main"

    def test_installed_metadata_entry(self):
        eps = importlib.metadata.entry_points(group="console_scripts")
        vals = {e.name: e.value for e in eps}
        if "voice-bff" not in vals:
            pytest.skip("voice-bff 未安装（无 dist-info/egg-info），仅校验 pyproject 声明")
        assert vals["voice-bff"] == "voice_skill.speak:main"


# ---------------------------------------------------------------------------
# 3. 八声线契约（英文 id）
# ---------------------------------------------------------------------------

class TestVoiceModesContract:
    def test_exactly_eight_modes_in_order(self, cfg):
        assert list(cfg["voice_modes"]) == VOICE_MODES

    def test_each_mode_has_documented_fields(self, cfg):
        for name, m in cfg["voice_modes"].items():
            assert {"mood", "emotion_id", "label", "desc", "rate", "pitch"} <= set(m), name
            assert m["label"].strip(), name
            assert m["desc"].strip(), name
            assert m["emotion_id"] == name

    def test_resolve_voice_mode_maps_all(self, cfg):
        for name in VOICE_MODES:
            assert speak.resolve_voice_mode(cfg, name) == cfg["voice_modes"][name]["mood"]

    def test_resolve_voice_mode_unknown_none(self, cfg):
        assert speak.resolve_voice_mode(cfg, "不存在") is None
        assert speak.resolve_voice_mode(cfg, "nope") is None

    def test_list_voice_modes_prints_eight_lines(self, cfg):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            speak.list_voice_modes(cfg)
        body = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
        assert len(body) == 8
        for name in VOICE_MODES:
            assert cfg["voice_modes"][name]["label"] in buf.getvalue(), name
            assert name in buf.getvalue(), name


# ---------------------------------------------------------------------------
# 4. 情绪直连契约
# ---------------------------------------------------------------------------

class TestEmotionContract:
    def test_eight_emotion_ids_map_to_modes(self, cfg):
        for mode, hid in EMOTION_MAP.items():
            name, m = voice.voice_mode_for_emotion(cfg, {"mood_id": hid})
            assert name == mode, hid
            assert m["emotion_id"] == hid

    def test_cold_mode_has_emotion_id_cold(self, cfg):
        # 0.5.0：冷面补 cold，八档一致直连
        assert cfg["voice_modes"]["cold"]["emotion_id"] == "cold"
        name, m = voice.voice_mode_for_emotion(cfg, {"mood_id": "cold"})
        assert name == "cold" and m["mood"] == "cold"

    def test_unknown_or_empty_emotion_returns_none(self, cfg):
        assert voice.voice_mode_for_emotion(cfg, {"mood_id": "nope"}) is None
        assert voice.voice_mode_for_emotion(cfg, None) is None
        assert voice.voice_mode_for_emotion(cfg, {}) is None


# ---------------------------------------------------------------------------
# 5. voice 配置 schema
# ---------------------------------------------------------------------------

class TestVoiceConfigSchema:
    def test_top_level_keys(self, cfg):
        required = {
            "enabled", "default_role", "active", "providers", "providers_extra",
            "roles", "moods", "mood_pool", "voice_modes", "clone_styles",
            "voices", "role_voices", "retry", "hooks",
        }
        assert required <= set(cfg)

    def test_active_schema_references_real_providers(self, cfg):
        act = cfg["active"]
        assert act["mode"] in ("auto", "primary")
        names = {p["name"] for p in cfg["providers"]}
        assert act["primary"] in names
        assert act["secondary"] in names

    def test_providers_schema(self, cfg):
        assert cfg["providers"]
        for p in cfg["providers"]:
            assert {"name", "priority", "status", "type", "desc"} <= set(p)

    def test_roles_schema(self, cfg):
        assert cfg["default_role"] == "default"
        default = cfg["roles"]["default"]
        for key in ("voice_primary", "voice_secondary"):
            assert "provider" in default[key], key

    def test_moods_schema(self, cfg):
        assert list(cfg["moods"]) == MOODS
        for name, m in cfg["moods"].items():
            assert {"rate", "pitch", "label"} <= set(m), name

    def test_every_voice_mode_mood_exists_in_moods(self, cfg):
        for name, m in cfg["voice_modes"].items():
            assert m["mood"] in cfg["moods"], name

    def test_clone_styles_cover_all_modes(self, cfg):
        assert set(cfg["clone_styles"]) == set(VOICE_MODES)

    def test_mood_pool_entries_are_valid_moods(self, cfg):
        assert cfg["mood_pool"]
        for name in cfg["mood_pool"]:
            assert name in cfg["moods"], name

    def test_voices_schema_and_presets_non_real_names(self, cfg):
        assert cfg["voices"]
        for vid, v in cfg["voices"].items():
            assert {"id", "mode", "label", "voice_desc", "style", "notes"} <= set(v), vid
            assert v["id"] == vid
            for forbidden in ("旧学者女声", "旧市井男声", "旧说书学者", "旧知识男声", "中性女声"):
                assert forbidden not in vid and forbidden not in v["label"]

    def test_retry_schema(self, cfg):
        assert {"max_attempts", "delay_seconds"} <= set(cfg["retry"])

    def test_no_chinese_schema_keys(self, cfg):
        for group in ("roles", "moods", "voice_modes", "clone_styles", "role_voices", "voices"):
            for key in cfg[group]:
                assert key.isascii(), (group, key)


# ---------------------------------------------------------------------------
# 6. 配置链优先级（0.5.0 分层）与旧中文 key 报错
# ---------------------------------------------------------------------------

class TestConfigPrecedence:
    def test_voice_config_path_beats_voice_home(self, monkeypatch, tmp_path):
        (tmp_path / "voice-config.json").write_text(
            '{"retry": {"max_attempts": 5}}', encoding="utf-8"
        )
        explicit = tmp_path / "explicit.json"
        explicit.write_text('{"retry": {"max_attempts": 9}}', encoding="utf-8")
        monkeypatch.setenv("VOICE_HOME", str(tmp_path))
        monkeypatch.setenv("VOICE_CONFIG_PATH", str(explicit))
        assert voice.load_config()["retry"]["max_attempts"] == 9

    def test_voice_config_path_accepts_yaml_by_suffix(self, monkeypatch, tmp_path):
        explicit = tmp_path / "explicit.yaml"
        explicit.write_text("retry:\n  max_attempts: 7\n", encoding="utf-8")
        monkeypatch.setenv("VOICE_HOME", str(tmp_path))
        monkeypatch.setenv("VOICE_CONFIG_PATH", str(explicit))
        assert voice.load_config()["retry"]["max_attempts"] == 7

    def test_voice_home_beats_package_default(self, monkeypatch, tmp_path):
        (tmp_path / "voice-config.json").write_text(
            '{"retry": {"max_attempts": 4}}', encoding="utf-8"
        )
        monkeypatch.setenv("VOICE_HOME", str(tmp_path))
        assert voice.load_config()["retry"]["max_attempts"] == 4

    def test_voice_yaml_chain_beats_legacy_json(self, monkeypatch, tmp_path):
        (tmp_path / "voice-config.json").write_text(
            '{"retry": {"max_attempts": 4}}', encoding="utf-8"
        )
        (tmp_path / "voice.yaml").write_text("retry:\n  max_attempts: 6\n", encoding="utf-8")
        (tmp_path / "voice.local.yaml").write_text(
            "retry:\n  delay_seconds: 3\n", encoding="utf-8"
        )
        monkeypatch.setenv("VOICE_HOME", str(tmp_path))
        cfg = voice.load_config()
        assert cfg["retry"]["max_attempts"] == 6
        assert cfg["retry"]["delay_seconds"] == 3  # 深合并保留其余键

    def test_package_default_when_unset(self, cfg):
        assert cfg["active"]["primary"] == "mimo-clone"

    def test_old_chinese_config_rejected_with_hint(self, monkeypatch, tmp_path):
        (tmp_path / "voice-config.json").write_text(
            '{"roles": {"示例": {"voice_primary": {}}}}', encoding="utf-8"
        )
        monkeypatch.setenv("VOICE_HOME", str(tmp_path))
        with pytest.raises(ConfigError) as exc:
            voice.load_config()
        assert "roles.示例" in str(exc.value)
        assert "roles.default" in str(exc.value)


# ---------------------------------------------------------------------------
# 7. speak() 文档化行为
# ---------------------------------------------------------------------------

class TestSpeakDocumentedBehavior:
    def test_empty_text_raises_valueerror(self):
        with pytest.raises(ValueError):
            voice.speak("   ")

    def test_returns_out_path_string(self, monkeypatch, tmp_path):
        out = tmp_path / "o.mp3"
        monkeypatch.setattr(voice, "_speak_mimo_clone", lambda *a, **k: True)
        assert voice.speak("你好", out=out) == str(out)

    def test_all_providers_fail_raises_runtimeerror(self, monkeypatch, tmp_path):
        monkeypatch.setattr(voice, "_speak_mimo_clone", lambda *a, **k: False)
        monkeypatch.setattr(voice, "_speak_edge", lambda *a, **k: False)
        with pytest.raises(RuntimeError):
            voice.speak("你好", out=tmp_path / "o.mp3")

    def test_old_chinese_values_rejected_with_hint(self, tmp_path):
        with pytest.raises(ConfigError) as exc:
            voice.speak("你好", role="示例", out=tmp_path / "o.mp3")
        assert "default" in str(exc.value)
        with pytest.raises(ConfigError) as exc:
            voice.speak("你好", mood="温柔", out=tmp_path / "o.mp3")
        assert "tender" in str(exc.value)

    def test_default_role_is_default_english(self, monkeypatch, tmp_path):
        seen = {}

        def fake_clone(text, out, speed, role_cfg, cfg, mood_name=None, style_text=None):
            seen["role_cfg"] = role_cfg
            return True

        monkeypatch.setattr(voice, "_speak_mimo_clone", fake_clone)
        voice.speak("你好", out=tmp_path / "o.mp3")
        assert "voice_primary" in seen["role_cfg"]  # 默认 role=default 命中新 schema


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
