"""0.5.0 W1 配置层单测：三份默认 YAML + 三条独立链 loader。

覆盖：
1. 默认值 golden（listen / tts / voice 逐字段照搬现网；与 host-app 迁出源对账）。
2. 英文 key 契约（旧中文 key 报错并提示新名；预置改非真人名、notes 原样保留）。
3. 三条独立链：合并规则 / 优先级 / ${ENV} 展开 / 来源 explain / 开关 / 校验。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml

from voice_skill.config import (
    is_enabled,
    load_listen_config,
    load_tts_config,
    load_voice_config,
)
from voice_skill.config import loader as loader_mod
from voice_skill.errors import ConfigError

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "voice_skill" / "config"
VOICE_GOLDEN = REPO_ROOT / "tests" / "fixtures" / "voice_golden.json"
HOST_APP_CONFIG = REPO_ROOT.parent / "host-app" / "config.yaml"

VOICE_MODES = ["tender", "teasing", "sharp", "cold", "fierce", "playful", "deep", "lazy"]
MOODS = [
    "default", "festive", "happy", "tender", "teasing", "sharp", "cold", "fierce",
    "tsundere", "unhinged", "lazy", "serious", "playful", "deep", "midnight",
]
PRESETS = [
    "female_scholar", "male_deep", "male_storyteller", "default",
    "male_knowledge", "female_neutral", "female_neutral_anchor", "female_companion",
]
IDENT = re.compile(r"^[a-z][a-z0-9_]*$")
CJK = re.compile(r"[\u4e00-\u9fff]")


def _raw(kind: str) -> dict:
    """未展开、未合并的包内默认 YAML 原文。"""
    return yaml.safe_load((CONFIG_DIR / f"{kind}.default.yaml").read_text(encoding="utf-8"))


def _raw_text(kind: str) -> str:
    return (CONFIG_DIR / f"{kind}.default.yaml").read_text(encoding="utf-8")


def _all_keys(node) -> list[str]:
    out: list[str] = []
    if isinstance(node, dict):
        for k, v in node.items():
            out.append(str(k))
            out.extend(_all_keys(v))
    elif isinstance(node, list):
        for item in node:
            out.extend(_all_keys(item))
    return out


def _fresh(tmp_path: Path):
    """隔离环境：无 VOICE_HOME / 无 cwd 覆盖文件。"""
    return {"env": {}, "cwd": tmp_path}


# ---------------------------------------------------------------------------
# 1. 默认值 golden：listen
# ---------------------------------------------------------------------------

class TestListenDefaults:
    def test_vad_energy_golden(self):
        raw = _raw("listen")
        assert raw["enabled"] is True
        assert raw["vad"]["provider"] == "energy"
        energy = raw["vad"]["providers"]["energy"]
        assert energy == {
            "frame_ms": 20,
            "preroll_ms": 300,
            "min_speech_ms": 240,
            "guard_min_speech_ms": 350,
            "silence_ms": 800,
            "endpoint_min_ms": 500,
            "endpoint_max_ms": 3000,
            "max_utterance_s": 12,
            "thr_idle": 0.0035,
            "thr_barge_guard": 0.008,
            "noise_ema": {"up": 0.02, "down": 0.98, "cap": 0.05},
        }
        assert raw["vad"]["providers"]["silero"] == {"enabled": False}

    def test_asr_golden(self):
        asr = _raw("listen")["asr"]
        assert asr["provider"] == "volc-plan-asr"
        assert asr["warmup_on_boot"] is True
        assert asr["context_bias"] == {
            "enabled": True,
            "max_msgs": 4,
            "max_chars": 200,
            "context_max_chars": 100,
            "words_enabled": True,
            "word_dir": "asr/hotwords",
            "hotwords": [],
        }
        assert set(asr["providers"]) == {"faster-whisper", "sensevoice", "volc-plan-asr", "x-asr", "fake"}
        volc = asr["providers"]["volc-plan-asr"]
        assert volc["enabled"] is True
        assert volc["stream"] == "auto"
        assert volc["endpoint"] == "wss://openspeech.bytedance.com/api/v3/plan/sauc/bigmodel_nostream"
        assert volc["stream_endpoint"] == "wss://openspeech.bytedance.com/api/v3/plan/sauc/bigmodel_async"
        assert volc["api_key"] == "${ARK_AGENTPLAN_API_KEY:-}"
        assert volc["resource_id"] == "volc.seedasr.sauc.duration"
        assert volc["language"] == "zh-CN"
        assert volc["model_name"] == "bigmodel"
        assert volc["timeout_s"] == 20
        assert asr["providers"]["fake"] == {"text": "测试识别"}

    def test_echo_and_barge_golden(self):
        raw = _raw("listen")
        assert raw["echo"] == {
            "enabled": True,
            "audio": {"provider": "none"},
            "text": {"provider": "text", "min_chars": 4, "recent_sentences": 2},
        }
        assert raw["barge"] == {
            "enabled": True,
            "provider": "builtin",
            "mode": "auto",
            "keywords": ["打断", "停下", "停一下", "别说了", "闭嘴", "暂停", "stop", "cancel"],
            "min_audio_s": 0.3,
            "min_voice_ms": 500,
            "min_text_chars": 2,
        }
        for host_key in ("false_interruption_ms", "resume_after_cut_ms", "resume_retain_ms"):
            assert host_key not in raw["barge"]
        assert raw["hooks"] == {}

    def test_listen_loads_clean_without_env(self, tmp_path):
        cfg = load_listen_config(**_fresh(tmp_path))
        assert cfg.enabled() is True
        assert cfg["asr"]["providers"]["volc-plan-asr"]["api_key"] == ""
        assert cfg["vad"]["providers"]["energy"]["silence_ms"] == 800
        assert cfg["asr"]["provider"] == "volc-plan-asr"
        assert cfg.explain()["asr.provider"].startswith("default:")


# ---------------------------------------------------------------------------
# 2. 默认值 golden：tts
# ---------------------------------------------------------------------------

class TestTtsDefaults:
    def test_top_level_golden(self):
        raw = _raw("tts")
        assert raw["enabled"] is True
        assert raw["provider"] == "edge-direct"
        assert raw["concurrency"] == 1
        assert raw["lookahead"] == 1
        assert raw["sentence"] == {
            "delimiters": "。！？!?；;…\n",
            "min_chars": 3,
            "hard_wrap_chars": 26,
            "comma": "，,",
        }
        assert raw["providers_extra"] == []
        assert raw["hooks"] == {}

    def test_emotion_golden(self):
        emo = _raw("tts")["emotion"]
        assert emo["enabled"] == "auto"
        assert emo["base_mood"] == "tender"
        assert emo["sources"] == {"explicit_tag": False, "context": True, "base": True}
        assert emo["rules"] == [
            {"match": "哈哈|嘿嘿|嘻嘻", "mood": "playful"},
            {"match": "[？?]\\s*$", "mood": "tender"},
            {"match": "^.{40,}$", "mood": "deep"},
        ]
        assert emo["aliases"] == {
            "开心": "playful", "俏皮": "playful", "温柔": "tender",
            "撒娇": "tender", "生气": "fierce",
        }
        assert emo["maps"]["volc-plan-tts"] == {
            "tender": "用温柔宠溺的语气说话",
            "playful": "用俏皮轻快的语气说话",
            "fierce": "用带着责备和不满的语气说话",
            "deep": "用低沉缓慢的语气说话",
        }
        # 0.5.0：voice-skill 引用改英文 mood id
        assert emo["maps"]["voice-skill"] == {
            "tender": "tender", "playful": "playful", "fierce": "fierce", "deep": "deep",
        }
        assert emo["maps"]["edge-direct"] == {
            "tender": {"rate": "+0%", "pitch": "+5Hz"},
            "playful": {"rate": "+20%", "pitch": "+15Hz"},
            "fierce": {"rate": "+15%", "pitch": "+8Hz"},
            "deep": {"rate": "-10%", "pitch": "-10Hz"},
        }

    def test_providers_golden(self):
        providers = _raw("tts")["providers"]
        assert set(providers) == {
            "voice-skill", "edge-direct", "volc-plan-tts", "fake",
            "openai_speech", "mimo_tts", "paradee",
        }
        vs = providers["voice-skill"]
        assert vs["enabled"] is False
        assert vs["type"] == "voice_skill"
        assert vs["role"] == "default"
        assert vs["mood"] == "default"
        assert vs["provider"] is None
        assert vs["timeout_s"] == 8

        edge = providers["edge-direct"]
        assert edge["voice"] == "zh-CN-XiaoxiaoNeural"
        assert len(edge["speakers"]) == 4
        assert edge["timeout_s"] == 15

        volc = providers["volc-plan-tts"]
        assert volc["enabled"] is True
        assert volc["type"] == "volc_plan_tts"
        assert volc["api_key"] == "${ARK_AGENTPLAN_API_KEY:-}"
        assert volc["resource_id"] == "seed-tts-2.0"
        assert volc["speaker"] == "${VOLC_PLAN_TTS_SPEAKER:-zh_female_kefunvsheng_uranus_bigtts}"
        assert volc["format"] == "pcm"
        assert volc["sample_rate"] == 24000
        assert volc["additions"] == {"disable_markdown_filter": True, "max_length_to_filter_parenthesis": 0}

        openai_speech = providers["openai_speech"]
        assert openai_speech["enabled"] is False
        assert openai_speech["api_key"] == "${OPENAI_API_KEY:-}"
        assert openai_speech["response_format"] == "mp3"

        mimo = providers["mimo_tts"]
        assert mimo["enabled"] is True
        assert mimo["api_key"] == "${MIMO_API_KEY:-}"
        assert len(mimo["speakers"]) == 9
        assert mimo["timeout_s"] == 100

        paradee = providers["paradee"]
        assert paradee["model_dir"] == ""
        assert paradee["venv_python"] == ""
        assert providers["fake"] == {"type": "fake"}

    def test_tts_loads_clean_without_env(self, tmp_path):
        cfg = load_tts_config(**_fresh(tmp_path))
        assert cfg.enabled() is True
        assert cfg["emotion"]["enabled"] == "auto"
        assert cfg["providers"]["volc-plan-tts"]["api_key"] == ""
        assert cfg["providers"]["volc-plan-tts"]["speaker"] == "zh_female_kefunvsheng_uranus_bigtts"


# ---------------------------------------------------------------------------
# 3. 默认值 golden：voice（英文 key + 预置非真人名 + notes 原样）
# ---------------------------------------------------------------------------

class TestVoiceDefaults:
    def test_top_level_schema_and_active(self, tmp_path):
        cfg = load_voice_config(**_fresh(tmp_path))
        assert cfg.enabled() is True
        assert cfg["default_role"] == "default"
        assert cfg["active"] == {"mode": "auto", "primary": "mimo-clone", "secondary": "edge"}
        assert [p["name"] for p in cfg["providers"]] == ["mimo-clone", "mimo", "edge"]
        assert cfg["providers_extra"] == []
        assert set(cfg["roles"]) == {"default"}
        zp = cfg["roles"]["default"]["voice_primary"]
        zs = cfg["roles"]["default"]["voice_secondary"]
        assert zp == {
            "provider": "mimo-clone",
            "ref": "refs/example-reference.mp3",
            "speed": 1.3,
            "label": "默认·广播基准声线（voiceclone 参考复刻）",
        }
        assert zs == {
            "provider": "edge",
            "voice": "zh-CN-XiaoxiaoNeural",
            "rate": "+0%",
            "pitch": "+0Hz",
            "label": "晓晓edge（兜底 · 微软）",
        }
        assert cfg["role_voices"] == {"default": "zh-CN-XiaoxiaoNeural"}
        assert cfg["retry"] == {"max_attempts": 2, "delay_seconds": 1}
        assert cfg["hooks"] == {}

    def test_moods_and_modes_golden(self, tmp_path):
        cfg = load_voice_config(**_fresh(tmp_path))
        assert list(cfg["moods"]) == MOODS
        assert cfg["moods"]["tender"] == {"rate": "+0%", "pitch": "+5Hz", "label": "温柔"}
        assert cfg["moods"]["unhinged"] == {"rate": "+50%", "pitch": "-20Hz", "label": "疯批压迫"}
        assert cfg["moods"]["midnight"] == {"rate": "-10%", "pitch": "-5Hz", "label": "深夜轻语"}
        for name, m in cfg["moods"].items():
            assert {"rate", "pitch", "label"} <= set(m), name

        assert list(cfg["voice_modes"]) == VOICE_MODES
        for mode_id, mode in cfg["voice_modes"].items():
            assert {"mood", "emotion_id", "label", "desc", "rate", "pitch"} <= set(mode), mode_id
            assert IDENT.match(mode["mood"])
            assert mode["mood"] in cfg["moods"]
            assert mode["emotion_id"] == mode_id, mode_id
        assert cfg["voice_modes"]["cold"]["emotion_id"] == "cold"
        assert cfg["voice_modes"]["tender"]["label"] == "🌙 温柔"
        assert cfg["voice_modes"]["lazy"]["rate"] == "-20%"

        assert list(cfg["clone_styles"]) == VOICE_MODES
        assert cfg["clone_styles"]["tender"].startswith("请用温柔柔和")
        assert cfg["clone_styles"]["deep"] == "低沉稳重，语速偏慢，话少但每句都有分量。"

        assert cfg["mood_pool"] == [
            "festive", "happy", "tender", "tsundere", "unhinged", "lazy", "playful", "midnight",
        ]

    def test_voice_presets_renamed_and_notes_preserved(self, tmp_path):
        cfg = load_voice_config(**_fresh(tmp_path))
        assert list(cfg["voices"]) == PRESETS
        for vid, voice in cfg["voices"].items():
            assert voice["id"] == vid
            assert voice["mode"] == "voicedesign"
            assert {"label", "voice_desc", "style", "notes"} <= set(voice)
            for forbidden in ("旧学者女声", "旧市井男声", "旧说书学者", "旧知识男声", "中性女声"):
                assert forbidden not in vid
                assert forbidden not in voice["label"], (vid, voice["label"])

    def test_voice_presets_match_golden_values(self, tmp_path):
        golden = json.loads(VOICE_GOLDEN.read_text(encoding="utf-8"))
        cfg = load_voice_config(**_fresh(tmp_path))
        for new_id, expected in golden["voices"].items():
            new_v = cfg["voices"][new_id]
            for field in ("mode", "voice_desc", "style", "notes"):
                assert new_v[field] == expected[field], (new_id, field)
        # 八声线 / clone_styles 值逐项一致（只改 key 与引用）
        for new_id, expected in golden["voice_modes"].items():
            for field in ("label", "desc", "rate", "pitch"):
                assert cfg["voice_modes"][new_id][field] == expected[field], (new_id, field)
            assert cfg["clone_styles"][new_id] == golden["clone_styles"][new_id]

    def test_all_voice_schema_keys_english(self):
        raw = _raw("voice")
        for key in _all_keys(raw):
            assert not CJK.search(key), key
            # 预置 key / 字段名等结构 key 均须英文（voices 的 label 等值不受限）
        assert IDENT.match(raw["default_role"])
        for group in ("roles", "moods", "voice_modes", "clone_styles", "role_voices", "voices"):
            for key in raw[group]:
                assert IDENT.match(key), (group, key)


# ---------------------------------------------------------------------------
# 4. 与 host-app 迁出源逐字段对账（本机有迁出源时才跑）
# ---------------------------------------------------------------------------

def _same_value(src_val, our_val):
    if isinstance(src_val, dict) and isinstance(our_val, dict):
        return set(src_val) == set(our_val) and all(
            _same_value(src_val[k], our_val[k]) for k in src_val
        )
    if isinstance(src_val, str):
        if ".local/" in src_val:
            return our_val == ""
        if src_val.startswith("${"):
            var = src_val.split("}", 1)[0].lstrip("${").split(":-")[0]
            return isinstance(our_val, str) and our_val.startswith("${" + var)
        if src_val == "示例":
            return our_val == "default"
    return src_val == our_val


class TestHostAppGolden:
    @pytest.mark.skipif(not HOST_APP_CONFIG.is_file(), reason="迁出源 host-app/config.yaml 不在本机")
    def test_listen_sections_match_source(self):
        src = yaml.safe_load(HOST_APP_CONFIG.read_text(encoding="utf-8"))
        raw = _raw("listen")
        assert raw["vad"]["provider"] == src["vad"]["provider"]
        assert raw["vad"]["providers"]["energy"] == src["vad"]["providers"]["energy"]
        assert raw["asr"]["provider"] == src["asr"]["provider"]
        assert raw["asr"]["warmup_on_boot"] == src["asr"]["warmup_on_boot"]
        assert raw["asr"]["context_bias"] == src["asr"]["context_bias"]
        assert set(raw["asr"]["providers"]) == set(src["asr"]["providers"])
        for name, spec in src["asr"]["providers"].items():
            ours = raw["asr"]["providers"][name]
            assert set(ours) == set(spec), name
            for key, val in spec.items():
                assert _same_value(val, ours[key]), (name, key, val, ours[key])
        for key in ("mode", "keywords", "min_audio_s", "min_voice_ms", "min_text_chars"):
            assert raw["barge"][key] == src["barge"][key], key

    @pytest.mark.skipif(not HOST_APP_CONFIG.is_file(), reason="迁出源 host-app/config.yaml 不在本机")
    def test_tts_sections_match_source(self):
        src = yaml.safe_load(HOST_APP_CONFIG.read_text(encoding="utf-8"))
        tsrc = src["tts"]
        rawt = _raw("tts")
        for key in ("provider", "concurrency", "lookahead", "sentence"):
            assert rawt[key] == tsrc[key], key
        assert rawt["emotion"]["enabled"] == tsrc["emotion"]["enabled"]
        assert rawt["emotion"]["base_mood"] == tsrc["emotion"]["base_mood"]
        assert rawt["emotion"]["sources"] == tsrc["emotion"]["sources"]
        assert rawt["emotion"]["rules"] == tsrc["emotion"]["rules"]
        assert rawt["emotion"]["aliases"] == tsrc["emotion"]["aliases"]
        assert rawt["emotion"]["maps"]["volc-plan-tts"] == tsrc["emotion"]["maps"]["volc-plan-tts"]
        assert rawt["emotion"]["maps"]["edge-direct"] == tsrc["emotion"]["maps"]["edge-direct"]
        assert rawt["emotion"]["maps"]["voice-skill"] == {
            "tender": "tender", "playful": "playful", "fierce": "fierce", "deep": "deep",
        }
        assert set(rawt["providers"]) == set(tsrc["providers"])
        for name, spec in tsrc["providers"].items():
            ours = rawt["providers"][name]
            assert set(ours) == set(spec), name
            for key, val in spec.items():
                assert _same_value(val, ours[key]), (name, key, val, ours[key])


# ---------------------------------------------------------------------------
# 5. 三条独立链：优先级 / 合并 / 来源
# ---------------------------------------------------------------------------

class TestChains:
    def test_listen_precedence_home_cwd_local_explicit(self, tmp_path):
        home = tmp_path / "home"
        cwd = tmp_path / "work"
        home.mkdir()
        cwd.mkdir()
        (home / "listen.yaml").write_text("asr:\n  provider: fake\n", encoding="utf-8")
        (cwd / "listen.yaml").write_text("asr:\n  provider: sensevoice\n", encoding="utf-8")
        (cwd / "listen.local.yaml").write_text(
            "barge:\n  min_voice_ms: 700\n", encoding="utf-8"
        )
        env = {"VOICE_HOME": str(home)}
        cfg = load_listen_config(env=env, cwd=cwd)
        assert cfg["asr"]["provider"] == "sensevoice"
        assert cfg["barge"]["min_voice_ms"] == 700
        # 深合并：只改一个键，其他默认保留
        assert cfg["barge"]["min_audio_s"] == 0.3
        assert cfg["vad"]["providers"]["energy"]["silence_ms"] == 800
        # 来源追踪
        assert str(cwd / "listen.yaml") in cfg.explain()["asr.provider"]
        assert "listen.local.yaml" in cfg.explain()["barge.min_voice_ms"]
        assert "listen.default.yaml" in cfg.explain()["vad.providers.energy.silence_ms"]

        (cwd / "listen.local.yaml").write_text("asr:\n  provider: x-asr\n", encoding="utf-8")
        assert load_listen_config(env=env, cwd=cwd)["asr"]["provider"] == "x-asr"

        # 显式 env 文件最高（高于 cwd.local）
        explicit_env_file = tmp_path / "env-listen.yaml"
        explicit_env_file.write_text("asr:\n  provider: fake\n", encoding="utf-8")
        cfg = load_listen_config(
            env={**env, "ZHIQIU_VOICE_LISTEN_CONFIG": str(explicit_env_file)}, cwd=cwd
        )
        assert cfg["asr"]["provider"] == "fake"

        # 显式 dict 最高
        cfg = load_listen_config(
            {"asr": {"provider": "volc-plan-asr"}},
            env={**env, "ZHIQIU_VOICE_LISTEN_CONFIG": str(explicit_env_file)},
            cwd=cwd,
        )
        assert cfg["asr"]["provider"] == "volc-plan-asr"
        assert cfg.explain()["asr.provider"] == "explicit"

    def test_list_replaces_whole_table_and_null_closes(self, tmp_path):
        cfg = load_listen_config(
            {"barge": {"keywords": ["停"]}, "hooks": None}, env={}, cwd=tmp_path
        )
        assert cfg["barge"]["keywords"] == ["停"]
        assert cfg["hooks"] is None

    def test_tts_precedence_and_providers_extra(self, tmp_path):
        cwd = tmp_path / "work"
        cwd.mkdir()
        (cwd / "tts.yaml").write_text(
            "provider: fake\nproviders:\n  fake:\n    type: fake\n",
            encoding="utf-8",
        )
        cfg = load_tts_config(env={}, cwd=cwd)
        assert cfg["provider"] == "fake"
        # 默认 providers 仍在（深合并）
        assert "edge-direct" in cfg["providers"]
        # providers_extra 追加槽（自定义 provider 不动内置链）
        cfg2 = load_tts_config(
            {"providers_extra": {"my-tts": {"type": "pkg.mod:MyProvider"}}}, env={}, cwd=tmp_path
        )
        assert cfg2["providers_extra"]["my-tts"]["type"] == "pkg.mod:MyProvider"
        assert cfg2["providers"]["edge-direct"]["type"] == "edge_tts"

    def test_voice_legacy_json_and_new_yaml_chain(self, tmp_path):
        home = tmp_path / "home"
        cwd = tmp_path / "work"
        home.mkdir()
        cwd.mkdir()
        # 旧 JSON 作为兼容覆盖层（英文 schema）
        (home / "voice-config.json").write_text(
            json.dumps({"retry": {"max_attempts": 5}}), encoding="utf-8"
        )
        # 新链 voice.yaml 覆盖它
        (home / "voice.yaml").write_text("retry:\n  max_attempts: 3\n", encoding="utf-8")
        cfg = load_voice_config(env={"VOICE_HOME": str(home)}, cwd=cwd)
        assert cfg["retry"]["max_attempts"] == 3
        assert cfg["retry"]["delay_seconds"] == 1
        assert "voice.yaml" in cfg.explain()["retry.max_attempts"]
        assert "voice-config.json" in cfg.explain()["retry.delay_seconds"] or (
            "voice.default.yaml" in cfg.explain()["retry.delay_seconds"]
        )

        # cwd voice.yaml → voice.local.yaml
        (cwd / "voice.yaml").write_text("default_role: default\nmoods:\n  tender:\n    rate: +5%\n", encoding="utf-8")
        (cwd / "voice.local.yaml").write_text("moods:\n  tender:\n    pitch: +9Hz\n", encoding="utf-8")
        cfg = load_voice_config(env={"VOICE_HOME": str(home)}, cwd=cwd)
        assert cfg["moods"]["tender"]["rate"] == "+5%"
        assert cfg["moods"]["tender"]["pitch"] == "+9Hz"
        assert cfg["moods"]["tender"]["label"] == "温柔"

        # 旧 config.yaml 覆盖层（VOICE_HOME）
        (home / "config.yaml").write_text("retry:\n  max_attempts: 9\n", encoding="utf-8")
        cfg = load_voice_config(env={"VOICE_HOME": str(home)}, cwd=cwd)
        assert cfg["retry"]["max_attempts"] == 9

        # VOICE_CONFIG_PATH 最高显式（高于 home/voice.yaml 与旧 yaml）
        explicit = tmp_path / "explicit.json"
        explicit.write_text(json.dumps({"retry": {"max_attempts": 7}}), encoding="utf-8")
        cfg = load_voice_config(
            env={"VOICE_HOME": str(home), "VOICE_CONFIG_PATH": str(explicit)}, cwd=cwd
        )
        assert cfg["retry"]["max_attempts"] == 7

    def test_three_chains_are_independent(self, tmp_path):
        home = tmp_path / "home"
        home.mkdir()
        # 坏掉的 tts.yaml 不影响 listen / voice，反之亦然
        (home / "tts.yaml").write_text("bogus_key: 1\n", encoding="utf-8")
        (home / "listen.yaml").write_text("asr:\n  provider: fake\n", encoding="utf-8")
        env = {"VOICE_HOME": str(home)}
        cfg = load_listen_config(env=env, cwd=tmp_path)
        assert cfg["asr"]["provider"] == "fake"
        v = load_voice_config(env=env, cwd=tmp_path)
        assert v["default_role"] == "default"
        with pytest.raises(ConfigError):
            load_tts_config(env=env, cwd=tmp_path)

        (home / "tts.yaml").write_text("provider: edge-direct\n", encoding="utf-8")
        (home / "listen.yaml").write_text("bogus: 1\n", encoding="utf-8")
        assert load_tts_config(env=env, cwd=tmp_path)["provider"] == "edge-direct"
        with pytest.raises(ConfigError):
            load_listen_config(env=env, cwd=tmp_path)

    def test_explain_and_debug_env(self, tmp_path, capsys):
        cfg = load_listen_config(env={}, cwd=tmp_path)
        lines = cfg.explain_lines()
        assert any("asr.provider ← default:" in ln for ln in lines)
        assert cfg.explain()["asr.provider"].startswith("default:")
        assert is_enabled(cfg)

        load_listen_config(env={"VOICE_DEBUG_CONFIG": "1"}, cwd=tmp_path)
        err = capsys.readouterr().err
        assert "[config listen]" in err
        assert "asr.provider" in err


# ---------------------------------------------------------------------------
# 6. `${ENV}` 展开与开关
# ---------------------------------------------------------------------------

class TestExpansionAndEnabled:
    def test_expansion_forms(self, tmp_path):
        cfg = load_tts_config(
            {"providers": {"volc-plan-tts": {"api_key": "${MY_KEY}", "speaker": "${MY_SPK:-default_spk}"}}},
            env={"MY_KEY": "secret-value"},
            cwd=tmp_path,
        )
        assert cfg["providers"]["volc-plan-tts"]["api_key"] == "secret-value"
        assert cfg["providers"]["volc-plan-tts"]["speaker"] == "default_spk"

    def test_missing_env_fail_closed_with_path(self, tmp_path):
        with pytest.raises(ConfigError) as exc:
            load_tts_config(
                {"providers": {"volc-plan-tts": {"api_key": "${NO_SUCH_VAR_XYZ}"}}},
                env={},
                cwd=tmp_path,
            )
        msg = str(exc.value)
        assert "NO_SUCH_VAR_XYZ" in msg
        assert "providers.volc-plan-tts.api_key" in msg
        assert "${NO_SUCH_VAR_XYZ:-}" in msg

    def test_disabled_block_skips_env_expansion(self, tmp_path):
        cfg = load_tts_config(
            {"providers": {"volc-plan-tts": {"enabled": False, "api_key": "${NO_SUCH_KEY_XYZ}"}}},
            env={},
            cwd=tmp_path,
        )
        assert cfg["providers"]["volc-plan-tts"]["enabled"] is False
        # 顶层关闭：整模块不校验密钥
        cfg2 = load_tts_config(
            {"enabled": False, "provider": "nope-not-validated", "providers": {"x": {"api_key": "${NOPE_XYZ}"}}},
            env={},
            cwd=tmp_path,
        )
        assert cfg2.enabled() is False

    def test_enabled_flags_and_is_enabled(self, tmp_path):
        cfg = load_listen_config(**_fresh(tmp_path))
        assert cfg.enabled() is True
        assert cfg.enabled("echo") is True
        assert cfg.enabled("barge") is True
        assert cfg.enabled("echo", "audio") is True

        cfg_off = load_listen_config(
            {"echo": {"enabled": False}, "barge": {"enabled": False}}, env={}, cwd=tmp_path
        )
        assert cfg_off.enabled("echo") is False
        assert cfg_off.enabled("barge") is False
        assert cfg_off.enabled("vad") is True

        # 直接调用 is_enabled（非 bool 报错）
        assert is_enabled({"enabled": False}) is False
        assert is_enabled({}) is True
        assert is_enabled({"echo": {"enabled": False}}, "echo") is False
        assert is_enabled({"echo": True}, "echo") is True
        with pytest.raises(ConfigError):
            is_enabled({"enabled": "yes"})

    def test_enabled_type_validation(self, tmp_path):
        with pytest.raises(ConfigError):
            load_listen_config({"enabled": "yes"}, env={}, cwd=tmp_path)
        with pytest.raises(ConfigError):
            load_listen_config({"barge": {"enabled": 1}}, env={}, cwd=tmp_path)
        with pytest.raises(ConfigError):
            load_tts_config({"emotion": {"enabled": "bogus"}}, env={}, cwd=tmp_path)
        # emotion.enabled 接受 auto/on/off
        for val in ("auto", "on", "off", True, False):
            cfg = load_tts_config({"emotion": {"enabled": val}}, env={}, cwd=tmp_path)
            assert cfg["emotion"]["enabled"] == val


# ---------------------------------------------------------------------------
# 7. 校验：未知键 / 旧中文 key / 槽位 / 隐私
# ---------------------------------------------------------------------------

class TestValidation:
    def test_unknown_top_and_nested_keys_error_with_source(self, tmp_path):
        with pytest.raises(ConfigError) as exc:
            load_listen_config({"bogus": 1}, env={}, cwd=tmp_path)
        assert "bogus" in str(exc.value) and "explicit" in str(exc.value)

        with pytest.raises(ConfigError) as exc:
            load_listen_config({"barge": {"nope": 1}}, env={}, cwd=tmp_path)
        assert "barge.nope" in str(exc.value)

        with pytest.raises(ConfigError) as exc:
            load_tts_config({"sentence": {"nope": 1}}, env={}, cwd=tmp_path)
        assert "sentence.nope" in str(exc.value)

        with pytest.raises(ConfigError) as exc:
            load_voice_config({"active": {"nope": 1}}, env={}, cwd=tmp_path)
        assert "active.nope" in str(exc.value)

        with pytest.raises(ConfigError) as exc:
            load_listen_config({"hooks": {"on_bogus": "a.b:c"}}, env={}, cwd=tmp_path)
        assert "on_bogus" in str(exc.value)

        # 来自文件时错误消息带文件路径
        overlay = tmp_path / "listen.yaml"
        overlay.write_text("bad_top: 1\n", encoding="utf-8")
        with pytest.raises(ConfigError) as exc:
            load_listen_config(env={}, cwd=tmp_path)
        assert str(overlay.resolve()) in str(exc.value)

    @pytest.mark.parametrize(
        "overlay, old, new",
        [
            ({"roles": {"示例": {}}}, "roles.示例", "roles.default"),
            ({"moods": {"温柔": {"rate": "+0%", "pitch": "+0Hz", "label": "温柔"}}}, "moods.温柔", "moods.tender"),
            ({"voice_modes": {"温柔": {"mood": "tender"}}}, "voice_modes.温柔", "voice_modes.tender"),
            ({"clone_styles": {"温柔": "x"}}, "clone_styles.温柔", "clone_styles.tender"),
            ({"role_voices": {"示例": "zh-CN-XiaoxiaoNeural"}}, "role_voices.示例", "role_voices.default"),
            ({"voices": {"旧学者女声": {"id": "旧学者女声"}}}, "voices.旧学者女声", "voices.female_scholar"),
            ({"default_role": "示例"}, "default_role=示例", "default"),
            ({"mood_pool": ["温柔"]}, "温柔", "tender"),
        ],
    )
    def test_old_chinese_keys_error_with_rename_hint(self, tmp_path, overlay, old, new):
        with pytest.raises(ConfigError) as exc:
            load_voice_config(overlay, env={}, cwd=tmp_path)
        msg = str(exc.value)
        assert old in msg
        assert new in msg
        assert "0.5.0" in msg

    def test_old_chinese_values_error_with_hint(self, tmp_path):
        with pytest.raises(ConfigError) as exc:
            load_voice_config({"voice_modes": {"tender": {"mood": "温柔"}}}, env={}, cwd=tmp_path)
        assert "温柔" in str(exc.value) and "tender" in str(exc.value)

        with pytest.raises(ConfigError) as exc:
            load_tts_config({"emotion": {"aliases": {"温柔": "温柔"}}}, env={}, cwd=tmp_path)
        msg = str(exc.value)
        assert "温柔" in msg and "tender" in msg

        with pytest.raises(ConfigError) as exc:
            load_tts_config(
                {"emotion": {"maps": {"voice-skill": {"tender": "温柔"}}}}, env={}, cwd=tmp_path
            )
        msg = str(exc.value)
        assert "voice-skill" in msg and "温柔" in msg and "tender" in msg

    def test_old_voice_config_json_as_overlay_errors(self, tmp_path):
        home = tmp_path / "home"
        home.mkdir()
        (home / "voice-config.json").write_text(
            json.dumps({"roles": {"示例": {}}}, ensure_ascii=False), encoding="utf-8"
        )
        with pytest.raises(ConfigError) as exc:
            load_voice_config(env={"VOICE_HOME": str(home)}, cwd=tmp_path)
        assert "roles.示例" in str(exc.value) and "roles.default" in str(exc.value)

    def test_preset_forbidden_name_and_id_consistency(self, tmp_path):
        with pytest.raises(ConfigError) as exc:
            load_voice_config(
                {"voices": {"legit": {"id": "legit", "mode": "voicedesign", "label": "旧说书学者风格"}}},
                env={}, cwd=tmp_path,
            )
        assert "旧说书学者" in str(exc.value)

        with pytest.raises(ConfigError) as exc:
            load_voice_config(
                {"voices": {"legit": {"id": "other", "mode": "voicedesign", "label": "正常"}}},
                env={}, cwd=tmp_path,
            )
        assert "legit" in str(exc.value)

    def test_slot_provider_validation(self, tmp_path):
        with pytest.raises(ConfigError):
            load_listen_config({"barge": {"provider": "nope"}}, env={}, cwd=tmp_path)
        with pytest.raises(ConfigError):
            load_listen_config({"echo": {"audio": {"provider": "nope"}}}, env={}, cwd=tmp_path)
        with pytest.raises(ConfigError):
            load_listen_config({"echo": {"text": {"provider": "nope"}}}, env={}, cwd=tmp_path)
        with pytest.raises(ConfigError):
            load_listen_config({"vad": {"provider": "nope"}}, env={}, cwd=tmp_path)
        with pytest.raises(ConfigError):
            load_tts_config({"provider": "nope"}, env={}, cwd=tmp_path)
        with pytest.raises(ConfigError):
            load_voice_config({"active": {"primary": "nope"}}, env={}, cwd=tmp_path)

        # pkg.mod:Class 槽位被接受
        cfg = load_listen_config(
            {
                "barge": {"provider": "my_pkg.rules:Judge"},
                "echo": {"audio": {"provider": "my_pkg.aec:Gate"}, "text": {"provider": "my_pkg.echo:Is"}},
                "vad": {"provider": "my_pkg.vad:V"},
                "asr": {"provider": "my_pkg.asr:A"},
            },
            env={}, cwd=tmp_path,
        )
        assert cfg["barge"]["provider"] == "my_pkg.rules:Judge"
        c2 = load_tts_config(
            {"provider": "my_pkg.tts:T", "providers_extra": {"my-tts": {"type": "x"}}},
            env={}, cwd=tmp_path,
        )
        assert c2["provider"] == "my_pkg.tts:T"

        with pytest.raises(ConfigError):
            load_listen_config({"barge": {"provider": "bad-no-colon"}}, env={}, cwd=tmp_path)

    def test_misc_value_validation(self, tmp_path):
        with pytest.raises(ConfigError):
            load_listen_config({"barge": {"mode": "energy"}}, env={}, cwd=tmp_path)
        with pytest.raises(ConfigError):
            load_listen_config({"barge": {"keywords": "打断"}}, env={}, cwd=tmp_path)
        with pytest.raises(ConfigError):
            load_tts_config({"concurrency": 0}, env={}, cwd=tmp_path)
        with pytest.raises(ConfigError):
            load_tts_config({"emotion": {"rules": [{"mood": "tender"}]}}, env={}, cwd=tmp_path)
        with pytest.raises(ConfigError):
            load_voice_config({"voice_modes": {"tender": {"mood": "nope"}}}, env={}, cwd=tmp_path)
        with pytest.raises(ConfigError):
            load_listen_config({"hooks": {"on_utterance": "bad"}}, env={}, cwd=tmp_path)

    def test_defaults_privacy_no_secrets_or_private_paths(self):
        for kind in ("listen", "tts", "voice"):
            text = _raw_text(kind)
            assert ".local/" not in text, kind
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith("#") or ":" not in stripped:
                    continue
                key, _, value = stripped.partition(":")
                if key.strip() in ("api_key", "token", "secret"):
                    assert value.strip().startswith("${"), (kind, line)

    def test_structure_keys_english(self):
        # listen 默认：全部 dict key 无中文
        for key in _all_keys(_raw("listen")):
            assert not CJK.search(key), key

        # tts 默认：结构键无中文（数据表允许中文 key：emotion.aliases / providers.*.speakers / speaker_labels）
        raw_t = _raw("tts")
        for key in raw_t:
            assert not CJK.search(key), key
        for group in ("sentence", "providers_extra"):
            if isinstance(raw_t[group], dict):
                for key in raw_t[group]:
                    assert not CJK.search(key), key
        for key in raw_t["emotion"]:
            assert not CJK.search(key), key
        for key in raw_t["emotion"]["sources"]:
            assert not CJK.search(key), key
        for name in raw_t["providers"]:
            assert not CJK.search(name), name
        for name, spec in raw_t["providers"].items():
            for key in spec:
                assert not CJK.search(key), (name, key)
        for name in raw_t["providers"]["fake"]:
            assert not CJK.search(name)

    def test_package_data_includes_config_yaml(self):
        import tomllib

        data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        assert "config/*.yaml" in data["tool"]["setuptools"]["package-data"]["voice_skill"]
        for kind in ("listen", "tts", "voice"):
            assert (CONFIG_DIR / f"{kind}.default.yaml").is_file()


def test_loader_exports_old_key_maps():
    assert loader_mod.OLD_ROLE_KEYS["示例"] == "default"
    assert loader_mod.OLD_VOICE_MODE_KEYS["冷面"] == "cold"
    assert loader_mod.OLD_MOOD_KEYS["疯批"] == "unhinged"
    assert loader_mod.OLD_PRESET_KEYS["中性口播"] == "female_neutral_anchor"


#: params.FALLBACKS 与 listen.default.yaml 的显式差异清单（禁止第三套默认静默漂移）
_W8_FALLBACK_DIFF = {
    "min_speech_ms": (60, 240),
    "guard_min_speech_ms": (500, 350),
    "silence_ms": (600, 800),
    "thr_idle": (0.007, 0.0035),
    "thr_barge_guard": (0.010, 0.008),
}


def test_vad_params_fallback_diff_vs_listen_default_is_explicit():
    from voice_skill.listen.vad.params import FALLBACKS, resolve_params

    energy = _raw("listen")["vad"]["providers"]["energy"]
    assert set(FALLBACKS) <= set(energy)
    for key, fallback_val in FALLBACKS.items():
        if key in _W8_FALLBACK_DIFF:
            fb, default_val = _W8_FALLBACK_DIFF[key]
            assert fallback_val == fb, key
            assert energy[key] == default_val, key
        else:
            assert fallback_val == energy[key], key
    # 走配置段时全部命中 config（不落兜底）
    resolved = resolve_params(section=energy)
    assert resolved.fallback_keys() == []
    assert resolved.values["silence_ms"] == 800

