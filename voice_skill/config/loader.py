"""三模块配置加载器：listen / tts / voice 三条独立链，互不读取对方配置。

优先级（低 → 高）：
- listen: ``config/listen.default.yaml`` → ``$VOICE_HOME/listen.yaml`` → ``./listen.yaml``
  → ``./listen.local.yaml`` → ``ZHIQIU_VOICE_LISTEN_CONFIG`` → 显式 ``config``
- tts:    同上（tts.yaml / tts.local.yaml / ``ZHIQIU_VOICE_TTS_CONFIG``）
- voice:  ``config/voice.default.yaml`` → ``$VOICE_HOME/voice-config.json``（JSON 覆盖层，兼容旧路径名；
  须 0.5.0 英文 schema，旧中文 schema 报错并提示新 id）
  → ``$VOICE_HOME/voice.yaml`` → ``./voice.yaml`` → ``./voice.local.yaml``
  → 旧 ``config.yaml`` / ``config.local.yaml`` / ``config.override.yaml``
  → ``VOICE_CONFIG_PATH``（最高显式，JSON/YAML 按后缀；兼容）→ 显式 ``config``

合并规则：dict 递归深合并；list 整表替换；标量覆盖；``null`` 覆盖为 None（关闭该键）。
插值规则：``${VAR}``（未设/空即 fail-closed 报错）/ ``${VAR:-默认值}``；
          某块 ``enabled: false`` 时整棵子树跳过展开与校验（关闭的能力不校验密钥）。
校验规则：未知键 / 旧中文 key 一律报错（消息带键路径、来源文件与改名提示），不静默忽略。
"""
from __future__ import annotations

import copy
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from ..errors import ConfigError

KINDS = ("listen", "tts", "voice")
_DEFAULT_DIR = Path(__file__).resolve().parent

_ENV_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_IDENT_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")

# ── 旧中文 key → 新英文 id（0.5.0 破坏性变更：不保留别名，出现即报错并提示新名）──
OLD_ROLE_KEYS = {"示例": "default"}
OLD_VOICE_MODE_KEYS = {
    "温柔": "tender",
    "魅惑": "teasing",
    "清醒": "sharp",
    "冷面": "cold",
    "热烈": "fierce",
    "俏皮": "playful",
    "深沉": "deep",
    "慵懒": "lazy",
}
OLD_MOOD_KEYS = {
    "喜庆": "festive",
    "开心": "happy",
    "温柔": "tender",
    "魅惑": "teasing",
    "清醒": "sharp",
    "冷面": "cold",
    "热烈": "fierce",
    "傲娇": "tsundere",
    "疯批": "unhinged",
    "慵懒": "lazy",
    "严肃": "serious",
    "俏皮": "playful",
    "深沉": "deep",
    "深夜": "midnight",
}
OLD_PRESET_KEYS = {
    "旧学者女声": "female_scholar",
    "厚实男声": "male_deep",
    "旧说书学者": "male_storyteller",
    "示例": "default",
    "知识男声": "male_knowledge",
    "中性女声": "female_neutral",
    "中性口播": "female_neutral_anchor",
    "陪伴女声": "female_companion",
}
#: 音色预置的 key / id / label 不得出现的名字（notes 等内部记录不受限）
FORBIDDEN_PRESET_NAMES = ("旧学者女声", "旧市井男声", "旧说书学者", "旧知识男声", "中性女声")

_LEGACY_YAML_NAMES = (
    "config.yaml",
    "config.yml",
    "config.local.yaml",
    "config.local.yml",
    "config.override.yaml",
    "config.override.yml",
)

_TOP_KEYS = {
    "listen": {"enabled", "vad", "asr", "echo", "barge", "hooks"},
    "tts": {
        "enabled", "provider", "concurrency", "lookahead",
        "sentence", "emotion", "providers", "providers_extra", "hooks",
    },
    "voice": {
        "enabled", "default_role", "active", "providers", "providers_extra",
        "roles", "moods", "voice_modes", "clone_styles", "mood_pool",
        "role_voices", "retry", "hooks", "voices",
    },
}

_BLOCK_KEYS = {
    ("listen", "vad"): {"provider", "providers", "enabled"},
    ("listen", "asr"): {"provider", "warmup_on_boot", "context_bias", "providers", "enabled"},
    ("listen", "asr.context_bias"): {
        "enabled", "max_msgs", "max_chars", "context_max_chars",
        "words_enabled", "word_dir", "hotwords",
    },
    ("listen", "echo"): {"enabled", "audio", "text"},
    ("listen", "echo.audio"): {"provider"},
    ("listen", "echo.text"): {"provider", "min_chars", "recent_sentences"},
    ("listen", "barge"): {
        "enabled", "provider", "mode", "keywords",
        "min_audio_s", "min_voice_ms", "min_text_chars",
    },
    ("tts", "sentence"): {"delimiters", "min_chars", "hard_wrap_chars", "comma"},
    ("tts", "emotion"): {"enabled", "base_mood", "sources", "rules", "aliases", "maps"},
    ("tts", "emotion.sources"): {"explicit_tag", "context", "base"},
    ("voice", "active"): {"mode", "primary", "secondary", "fallback"},
    ("voice", "retry"): {"max_attempts", "delay_seconds"},
}

_HOOK_KEYS = {
    "listen": {"on_vad_event", "on_utterance", "on_barge_verdict", "on_echo_decision"},
    "tts": {"on_sentence", "on_chunk", "on_provider_fallback", "on_error"},
    "voice": set(),
}


@dataclass(frozen=True)
class Layer:
    """一层配置：层名 + 来源文件（dict 显式传入时为 None）+ 原始数据。"""

    name: str
    path: Path | None
    data: dict

    @property
    def label(self) -> str:
        return f"{self.name}:{self.path}" if self.path is not None else self.name


class LoadedConfig(dict):
    """合并后的配置 + 逐键来源（``explain()``）。"""

    def __init__(self, data: dict, sources: dict[str, str], kind: str):
        super().__init__(data)
        self.sources = dict(sources)
        self.kind = kind

    def explain(self) -> dict[str, str]:
        """``{键路径: 来源层:文件}``；只记录生效的叶子键。"""
        return dict(self.sources)

    def explain_lines(self) -> list[str]:
        return [f"{key} ← {src}" for key, src in sorted(self.sources.items())]

    def enabled(self, *blocks: str) -> bool:
        return is_enabled(self, *blocks)


# ---------------------------------------------------------------------------
# 读文件
# ---------------------------------------------------------------------------

def _read_yaml(path: Path) -> dict:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"读取配置失败 {path}: {exc}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML 解析失败 {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"配置顶层必须是 mapping: {path}")
    return data


def _read_json(path: Path) -> dict:
    import json

    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigError(f"读取配置失败 {path}: {exc}") from exc
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise ConfigError(f"JSON 解析失败 {path}: {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"配置顶层必须是 mapping: {path}")
    return data


def _read_config_file(path: Path) -> dict:
    """按后缀读配置：``.json`` 走 JSON，其余走 YAML（兼容 JSON 语法）。"""
    return _read_json(path) if path.suffix.lower() == ".json" else _read_yaml(path)


def _skill_root(env: Mapping[str, str]) -> Path | None:
    explicit = env.get("ZHIQIU_VOICE_ROOT") or env.get("VOICE_SKILL_ROOT")
    if explicit:
        return Path(explicit).expanduser().resolve()
    cur = Path(__file__).resolve().parent
    for _ in range(7):
        if (cur / "SKILL.md").is_file():
            return cur
        if cur.parent == cur:
            break
        cur = cur.parent
    return None


def _explicit_layer(config: Any, *, label: str = "explicit") -> Layer | None:
    if config is None:
        return None
    if isinstance(config, Mapping):
        return Layer(label, None, copy.deepcopy(dict(config)))
    path = Path(config).expanduser()
    if not path.is_file():
        raise ConfigError(f"显式配置不存在: {path}")
    return Layer(label, path.resolve(), _read_config_file(path))


def _build_layers(kind: str, env: Mapping[str, str], cwd: Path, config: Any) -> list[Layer]:
    default_path = _DEFAULT_DIR / f"{kind}.default.yaml"
    if not default_path.is_file():
        raise ConfigError(f"缺少包内默认配置: {default_path}")
    layers: list[Layer] = [Layer("default", default_path, _read_yaml(default_path))]

    home_raw = env.get("VOICE_HOME")
    home = Path(home_raw).expanduser() if home_raw else None

    def add_file(name: str, path: Path) -> None:
        if path.is_file():
            layers.append(Layer(name, path.resolve(), _read_yaml(path)))

    if kind == "voice":
        if home is not None:
            legacy_json = home / "voice-config.json"
            if legacy_json.is_file():
                layers.append(
                    Layer("legacy-json", legacy_json.resolve(), _read_json(legacy_json))
                )
            add_file("home", home / "voice.yaml")
        add_file("cwd", cwd / "voice.yaml")
        add_file("cwd-local", cwd / "voice.local.yaml")
        bases: list[Path] = []
        root = _skill_root(env)
        if root is not None:
            bases.append(root)
        if home is not None and home not in bases:
            bases.append(home)
        for base in bases:
            for name in _LEGACY_YAML_NAMES:
                add_file("legacy-yaml", base / name)
        cfg_path = env.get("VOICE_CONFIG_PATH")
        if cfg_path:
            p = Path(cfg_path).expanduser()
            if not p.is_file():
                raise ConfigError(f"VOICE_CONFIG_PATH 指向的配置不存在: {p}")
            layers.append(Layer("voice-config-path", p.resolve(), _read_config_file(p)))
        explicit = _explicit_layer(config)
        if explicit is not None:
            layers.append(explicit)
    else:
        if home is not None:
            add_file("home", home / f"{kind}.yaml")
        add_file("cwd", cwd / f"{kind}.yaml")
        add_file("cwd-local", cwd / f"{kind}.local.yaml")
        env_var = f"ZHIQIU_VOICE_{kind.upper()}_CONFIG"
        env_cfg = env.get(env_var)
        if env_cfg:
            p = Path(env_cfg).expanduser()
            if not p.is_file():
                raise ConfigError(f"{env_var} 指向的配置不存在: {p}")
            add_file("explicit-env", p)
        explicit = _explicit_layer(config)
        if explicit is not None:
            layers.append(explicit)
    return layers


# ---------------------------------------------------------------------------
# 合并 + 来源追踪
# ---------------------------------------------------------------------------

def _clear_sources(sources: dict[str, str], prefix: str) -> None:
    if not prefix:
        sources.clear()
        return
    for key in [k for k in sources if k == prefix or k.startswith(prefix + ".") or k.startswith(prefix + "[")]:
        sources.pop(key, None)


def _record_sources(sources: dict[str, str], value: Any, path: str, label: str) -> None:
    if isinstance(value, dict) and value:
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            _record_sources(sources, child, child_path, label)
    else:
        sources[path] = label


def _merge_into(dst: dict, src: dict, path: str, label: str, sources: dict[str, str]) -> None:
    for key, value in src.items():
        child_path = f"{path}.{key}" if path else str(key)
        if key in dst and isinstance(dst[key], dict) and isinstance(value, dict):
            _merge_into(dst[key], value, child_path, label, sources)
        else:
            _clear_sources(sources, child_path)
            dst[key] = copy.deepcopy(value)
            _record_sources(sources, dst[key], child_path, label)


def _merge_layers(layers: list[Layer]) -> tuple[dict, dict[str, str]]:
    merged: dict = {}
    sources: dict[str, str] = {}
    for layer in layers:
        if not layer.data:
            continue
        _merge_into(merged, layer.data, "", layer.label, sources)
    return merged, sources


# ---------------------------------------------------------------------------
# `${ENV}` 展开
# ---------------------------------------------------------------------------

def _source_of(sources: dict[str, str], path: str) -> str:
    if not path:
        return "?"
    if path in sources:
        return sources[path]
    base = re.sub(r"\[\d+\]", "", path)
    # 子键来源（如查询 moods.温柔，来源记在 moods.温柔.rate 上）
    for prefix in (path, base):
        for key, src in sources.items():
            if key.startswith(prefix + ".") or key.startswith(prefix + "["):
                return src
    while base:
        if base in sources:
            return sources[base]
        for key, src in sources.items():
            if key.startswith(base + ".") or key.startswith(base + "["):
                return src
        if "." not in base:
            break
        base = base.rsplit(".", 1)[0]
    return "?"


def _expand_node(node: Any, path: str, sources: dict[str, str], env: Mapping[str, str]) -> Any:
    if isinstance(node, dict):
        # 块关闭：整棵子树不展开、不校验其密钥
        if node.get("enabled") is False:
            return copy.deepcopy(node)
        return {
            key: _expand_node(value, f"{path}.{key}" if path else str(key), sources, env)
            for key, value in node.items()
        }
    if isinstance(node, list):
        return [
            _expand_node(value, f"{path}[{idx}]", sources, env)
            for idx, value in enumerate(node)
        ]
    if isinstance(node, str):
        return _expand_str(node, path, sources, env)
    return node


def _expand_str(value: str, path: str, sources: dict[str, str], env: Mapping[str, str]) -> str:
    if "${" not in value:
        return value

    def _replace(match: re.Match) -> str:
        var, default = match.group(1), match.group(2)
        actual = env.get(var)
        if actual:
            return actual
        if default is not None:
            return default
        raise ConfigError(
            f"缺少环境变量 {var}（配置键 {path}，来自 {_source_of(sources, path)}）；"
            f"可写成 ${{{var}:-}} 允许为空"
        )

    return _ENV_RE.sub(_replace, value)


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------

def _fail(message: str) -> None:
    raise ConfigError(f"配置校验失败：{message}")


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _check_bool(path: str, value: Any, sources: dict[str, str]) -> None:
    if not _is_bool(value):
        _fail(f"{path} 必须是 true/false，实际 {value!r}（来自 {_source_of(sources, path)}）")


def _check_block(kind: str, cfg: dict, path: str, key: str, sources: dict[str, str]) -> dict:
    node = cfg.get(key)
    if node is None:
        return {}
    if not isinstance(node, dict):
        _fail(f"{path} 必须是 mapping（来自 {_source_of(sources, path)}）")
    allowed = _BLOCK_KEYS.get((kind, path))
    if allowed is not None:
        for sub in node:
            if sub not in allowed:
                sub_path = f"{path}.{sub}"
                _fail(f"未知键 {sub_path}（来自 {_source_of(sources, sub_path)}）")
    return node


def _check_enabled_flags(kind: str, cfg: dict, sources: dict[str, str]) -> None:
    if "enabled" in cfg:
        _check_bool("enabled", cfg["enabled"], sources)
    for path, node in _iter_named_blocks(kind, cfg):
        if isinstance(node, dict) and "enabled" in node:
            flag_path = f"{path}.enabled" if path else "enabled"
            value = node["enabled"]
            if kind == "tts" and path == "emotion":
                if not (
                    isinstance(value, bool)
                    or (isinstance(value, str) and value in ("auto", "on", "off"))
                ):
                    _fail(
                        f"{flag_path} 必须是 auto/on/off 或 true/false，实际 {value!r}"
                        f"（来自 {_source_of(sources, flag_path)}）"
                    )
            else:
                _check_bool(flag_path, value, sources)


def _iter_named_blocks(kind: str, cfg: dict):
    if kind == "listen":
        yield "asr", cfg.get("asr")
        yield "echo", cfg.get("echo")
        yield "barge", cfg.get("barge")
        asr = cfg.get("asr")
        if isinstance(asr, dict):
            yield "asr.context_bias", asr.get("context_bias")
        vad = cfg.get("vad")
        if isinstance(vad, dict):
            yield "vad", vad
    elif kind == "tts":
        yield "emotion", cfg.get("emotion")


def _check_slot_provider(path: str, value: Any, builtins: set[str], sources: dict[str, str]) -> None:
    if not isinstance(value, str) or not value.strip():
        _fail(f"{path} 必须是非空字符串（内置名或 pkg.mod:Class），来自 {_source_of(sources, path)}")
    if ":" in value:
        pkg, sep, attr = value.partition(":")
        if not pkg.strip() or not attr.strip():
            _fail(f"{path}={value!r} 不是合法槽位值（应为 pkg.mod:Class）")
        return
    if value not in builtins:
        _fail(
            f"{path}={value!r} 未注册；内置可选 {sorted(builtins)}，"
            f"或写 pkg.mod:Class（来自 {_source_of(sources, path)}）"
        )


def _check_providers_mapping(path: str, node: Any, sources: dict[str, str]) -> dict:
    if node is None:
        return {}
    if not isinstance(node, dict):
        _fail(f"{path} 必须是 mapping: provider 名 → 配置（来自 {_source_of(sources, path)}）")
    for name, spec in node.items():
        if not isinstance(spec, dict):
            _fail(f"{path}.{name} 必须是 mapping（来自 {_source_of(sources, f'{path}.{name}')}）")
    return node


def _validate_hooks(kind: str, cfg: dict, sources: dict[str, str]) -> None:
    hooks = cfg.get("hooks")
    if hooks is None:
        return
    if not isinstance(hooks, dict):
        _fail(f"hooks 必须是 mapping（来自 {_source_of(sources, 'hooks')}）")
    allowed = _HOOK_KEYS[kind]
    for name, value in hooks.items():
        if name not in allowed:
            allowed_txt = sorted(allowed) if allowed else "（此侧暂无可用 hook）"
            _fail(f"未知 hook {name}（来自 {_source_of(sources, f'hooks.{name}')}）；可用: {allowed_txt}")
        if not isinstance(value, str) or ":" not in value:
            _fail(f"hooks.{name} 必须是字符串 pkg.mod:函数（来自 {_source_of(sources, f'hooks.{name}')}）")


def _validate_listen(cfg: dict, sources: dict[str, str]) -> None:
    for key in cfg:
        if key not in _TOP_KEYS["listen"]:
            _fail(f"listen 未知键 {key}（来自 {_source_of(sources, str(key))}）")
    if cfg.get("enabled") is False:
        return  # 模块关闭：不校验密钥 / 槽位等内容

    vad = _check_block("listen", cfg, "vad", "vad", sources)
    vad_providers = _check_providers_mapping("vad.providers", vad.get("providers"), sources)
    if "provider" in vad:
        _check_slot_provider("vad.provider", vad["provider"], set(vad_providers), sources)

    asr = _check_block("listen", cfg, "asr", "asr", sources)
    asr_providers = _check_providers_mapping("asr.providers", asr.get("providers"), sources)
    if "provider" in asr:
        _check_slot_provider("asr.provider", asr["provider"], set(asr_providers), sources)
    bias = _check_block("listen", asr, "asr.context_bias", "context_bias", sources)
    if bias:
        if "hotwords" in bias and not isinstance(bias["hotwords"], list):
            _fail(f"asr.context_bias.hotwords 必须是 list（来自 {_source_of(sources, 'asr.context_bias.hotwords')}）")

    echo = _check_block("listen", cfg, "echo", "echo", sources)
    if echo.get("enabled") is not False:
        audio = _check_block("listen", echo, "echo.audio", "audio", sources)
        if "provider" in audio:
            _check_slot_provider("echo.audio.provider", audio["provider"], {"none"}, sources)
        text = _check_block("listen", echo, "echo.text", "text", sources)
        if "provider" in text:
            _check_slot_provider("echo.text.provider", text["provider"], {"text"}, sources)
        if "min_chars" in text and not (isinstance(text["min_chars"], int) and text["min_chars"] >= 1):
            _fail(f"echo.text.min_chars 必须是 >=1 的整数（来自 {_source_of(sources, 'echo.text.min_chars')}）")
        if "recent_sentences" in text and not (
            isinstance(text["recent_sentences"], int) and text["recent_sentences"] >= 1
        ):
            _fail(
                f"echo.text.recent_sentences 必须是 >=1 的整数"
                f"（来自 {_source_of(sources, 'echo.text.recent_sentences')}）"
            )

    barge = _check_block("listen", cfg, "barge", "barge", sources)
    if barge.get("enabled") is not False:
        if "provider" in barge:
            _check_slot_provider("barge.provider", barge["provider"], {"builtin"}, sources)
        if "mode" in barge and barge["mode"] not in ("auto", "keyword", "off"):
            _fail(f"barge.mode 必须是 auto/keyword/off（来自 {_source_of(sources, 'barge.mode')}）")
        if "keywords" in barge:
            kws = barge["keywords"]
            if not isinstance(kws, list) or not all(isinstance(x, str) for x in kws):
                _fail(f"barge.keywords 必须是字符串列表（来自 {_source_of(sources, 'barge.keywords')}）")

    _check_enabled_flags("listen", cfg, sources)
    _validate_hooks("listen", cfg, sources)


def _tts_provider_names(cfg: dict) -> set[str]:
    names: set[str] = set()
    providers = cfg.get("providers")
    if isinstance(providers, dict):
        names |= set(providers)
    extra = cfg.get("providers_extra")
    if isinstance(extra, dict):
        names |= set(extra)
    elif isinstance(extra, list):
        for item in extra:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                names.add(item["name"])
    return names


def _validate_tts(cfg: dict, sources: dict[str, str]) -> None:
    for key in cfg:
        if key not in _TOP_KEYS["tts"]:
            _fail(f"tts 未知键 {key}（来自 {_source_of(sources, str(key))}）")
    if cfg.get("enabled") is False:
        return  # 模块关闭：不校验密钥 / 槽位等内容

    providers = _check_providers_mapping("providers", cfg.get("providers"), sources)
    extra = cfg.get("providers_extra")
    if extra is not None:
        if isinstance(extra, dict):
            for name, spec in extra.items():
                if not isinstance(spec, dict):
                    _fail(
                        f"tts.providers_extra.{name} 必须是 mapping"
                        f"（来自 {_source_of(sources, 'providers_extra')}）"
                    )
        elif isinstance(extra, list):
            for idx, item in enumerate(extra):
                if not (isinstance(item, dict) and isinstance(item.get("name"), str)
                        and item["name"].strip()):
                    _fail(
                        f"tts.providers_extra[{idx}] 须为含非空 name 的 mapping"
                        f"（来自 {_source_of(sources, 'providers_extra')}）"
                    )
        else:
            _fail(
                f"tts.providers_extra 须为 mapping 或带 name 的 list"
                f"（来自 {_source_of(sources, 'providers_extra')}）"
            )
    if "provider" in cfg:
        _check_slot_provider("tts.provider", cfg["provider"], _tts_provider_names(cfg), sources)
    if "concurrency" in cfg and not (isinstance(cfg["concurrency"], int) and cfg["concurrency"] >= 1):
        _fail(f"concurrency 必须是 >=1 的整数（来自 {_source_of(sources, 'concurrency')}）")
    if "lookahead" in cfg and not (isinstance(cfg["lookahead"], int) and cfg["lookahead"] >= 0):
        _fail(f"lookahead 必须是 >=0 的整数（来自 {_source_of(sources, 'lookahead')}）")

    _check_block("tts", cfg, "sentence", "sentence", sources)

    emotion = _check_block("tts", cfg, "emotion", "emotion", sources)
    _check_block("tts", emotion, "emotion.sources", "sources", sources)
    if "base_mood" in emotion and not isinstance(emotion["base_mood"], str):
        _fail(f"emotion.base_mood 必须是字符串（来自 {_source_of(sources, 'emotion.base_mood')}）")
    aliases = emotion.get("aliases") or {}
    if not isinstance(aliases, dict):
        _fail(f"emotion.aliases 必须是 mapping（来自 {_source_of(sources, 'emotion.aliases')}）")
    for alias, mood in aliases.items():
        if isinstance(mood, str) and _CJK_RE.search(mood):
            hint = OLD_MOOD_KEYS.get(mood)
            suffix = f" → 0.5.0 起为 {hint}" if hint else "（mood 值须为英文 id）"
            _fail(f"emotion.aliases.{alias}={mood!r}{suffix}（来自 {_source_of(sources, 'emotion.aliases')}）")
        if not isinstance(mood, str) or not _IDENT_RE.match(mood):
            _fail(f"emotion.aliases.{alias} 须为英文 mood id（来自 {_source_of(sources, 'emotion.aliases')}）")
    rules = emotion.get("rules") or []
    if not isinstance(rules, list):
        _fail(f"emotion.rules 必须是 list（来自 {_source_of(sources, 'emotion.rules')}）")
    for idx, rule in enumerate(rules):
        if not isinstance(rule, dict) or "match" not in rule or "mood" not in rule:
            _fail(f"emotion.rules[{idx}] 须含 match 与 mood（来自 {_source_of(sources, 'emotion.rules')}）")
        mood = rule["mood"]
        if isinstance(mood, str) and _CJK_RE.search(mood):
            hint = OLD_MOOD_KEYS.get(mood)
            suffix = f" → 0.5.0 起为 {hint}" if hint else "（mood 值须为英文 id）"
            _fail(f"emotion.rules[{idx}].mood={mood!r}{suffix}")
    maps = emotion.get("maps") or {}
    if not isinstance(maps, dict):
        _fail(f"emotion.maps 必须是 mapping（来自 {_source_of(sources, 'emotion.maps')}）")
    for provider_name, table in maps.items():
        if not isinstance(table, dict):
            _fail(f"emotion.maps.{provider_name} 必须是 mapping")
        for mood, mapped in table.items():
            if _CJK_RE.search(str(mood)):
                hint = OLD_MOOD_KEYS.get(mood)
                suffix = f" → 0.5.0 起为 {hint}" if hint else "（mood id 须为英文）"
                _fail(f"emotion.maps.{provider_name}.{mood}{suffix}")
            if provider_name == "voice-skill" and isinstance(mapped, str) and _CJK_RE.search(mapped):
                hint = OLD_MOOD_KEYS.get(mapped) or OLD_VOICE_MODE_KEYS.get(mapped)
                suffix = f" → 0.5.0 起为 {hint}" if hint else "（须为英文 mood id）"
                _fail(f"emotion.maps.voice-skill.{mood}={mapped!r}{suffix}")

    _check_enabled_flags("tts", cfg, sources)
    _validate_hooks("tts", cfg, sources)


def _voice_check_key(prefix: str, key: str, old_map: dict[str, str], sources: dict[str, str]) -> None:
    path = f"{prefix}.{key}" if prefix else key
    if key in old_map:
        _fail(
            f"旧中文键 {path} → 0.5.0 起为 {prefix}.{old_map[key]}"
            f"（来自 {_source_of(sources, path)}）"
        )
    if not _IDENT_RE.match(key):
        _fail(f"键 {path} 须为英文小写标识（a-z 开头，仅 a-z0-9_）（来自 {_source_of(sources, path)}）")


def _voice_provider_names(cfg: dict) -> set[str]:
    names: set[str] = set()
    providers = cfg.get("providers")
    if isinstance(providers, list):
        for item in providers:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                names.add(item["name"])
    elif isinstance(providers, dict):
        names |= set(providers)
    extra = cfg.get("providers_extra")
    if isinstance(extra, dict):
        names |= set(extra)
    elif isinstance(extra, list):
        for item in extra:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                names.add(item["name"])
    return names


def _validate_voice(cfg: dict, sources: dict[str, str]) -> None:
    for key in cfg:
        if key not in _TOP_KEYS["voice"]:
            _fail(f"voice 未知键 {key}（来自 {_source_of(sources, str(key))}）")
    if cfg.get("enabled") is False:
        return  # 模块关闭：不校验密钥 / 槽位等内容

    role = cfg.get("default_role")
    if isinstance(role, str) and role in OLD_ROLE_KEYS:
        _fail(
            f"旧中文值 default_role={role} → 0.5.0 起为 {OLD_ROLE_KEYS[role]}"
            f"（来自 {_source_of(sources, 'default_role')}）"
        )

    roles = cfg.get("roles") or {}
    if not isinstance(roles, dict):
        _fail(f"roles 必须是 mapping（来自 {_source_of(sources, 'roles')}）")
    for rid in roles:
        _voice_check_key("roles", rid, OLD_ROLE_KEYS, sources)
    if roles and role is not None and role not in roles:
        _fail(
            f"default_role={role!r} 不在 roles 中（可选 {sorted(roles)}）；"
            f"来自 {_source_of(sources, 'default_role')}"
        )

    moods = cfg.get("moods") or {}
    if not isinstance(moods, dict):
        _fail(f"moods 必须是 mapping（来自 {_source_of(sources, 'moods')}）")
    for mid in moods:
        _voice_check_key("moods", mid, OLD_MOOD_KEYS, sources)
    if "default" not in moods and moods:
        _fail(f"moods 必须包含 default（来自 {_source_of(sources, 'moods')}）")

    modes = cfg.get("voice_modes") or {}
    if not isinstance(modes, dict):
        _fail(f"voice_modes 必须是 mapping（来自 {_source_of(sources, 'voice_modes')}）")
    for mode_id, mode in modes.items():
        _voice_check_key("voice_modes", mode_id, OLD_VOICE_MODE_KEYS, sources)
        if not isinstance(mode, dict):
            _fail(f"voice_modes.{mode_id} 必须是 mapping（来自 {_source_of(sources, f'voice_modes.{mode_id}')}）")
        mood_value = mode.get("mood")
        if isinstance(mood_value, str) and _CJK_RE.search(mood_value):
            hint = OLD_MOOD_KEYS.get(mood_value)
            suffix = f" → 0.5.0 起为 {hint}" if hint else "（mood 值须为英文 id）"
            _fail(f"旧中文值 voice_modes.{mode_id}.mood={mood_value!r}{suffix}")
        if mood_value is not None and mood_value not in moods:
            _fail(f"voice_modes.{mode_id}.mood={mood_value!r} 不在 moods 中")
        hid = mode.get("emotion_id")
        if isinstance(hid, str) and _CJK_RE.search(hid):
            hint = OLD_ROLE_KEYS.get(hid) or OLD_VOICE_MODE_KEYS.get(hid) or OLD_MOOD_KEYS.get(hid)
            suffix = f" → 0.5.0 起为 {hint}" if hint else "（emotion_id 须为英文 id）"
            _fail(f"旧中文值 voice_modes.{mode_id}.emotion_id={hid!r}{suffix}")

    styles = cfg.get("clone_styles") or {}
    if not isinstance(styles, dict):
        _fail(f"clone_styles 必须是 mapping（来自 {_source_of(sources, 'clone_styles')}）")
    for sid in styles:
        _voice_check_key("clone_styles", sid, OLD_VOICE_MODE_KEYS, sources)
        if modes and sid not in modes:
            _fail(f"clone_styles.{sid} 不在 voice_modes 中（来自 {_source_of(sources, f'clone_styles.{sid}')}）")

    pool = cfg.get("mood_pool") or []
    if not isinstance(pool, list):
        _fail(f"mood_pool 必须是 list（来自 {_source_of(sources, 'mood_pool')}）")
    for item in pool:
        if isinstance(item, str) and _CJK_RE.search(item):
            hint = OLD_MOOD_KEYS.get(item)
            suffix = f" → 0.5.0 起为 {hint}" if hint else "（须为英文 mood id）"
            _fail(f"旧中文值 mood_pool 条目 {item!r}{suffix}（来自 {_source_of(sources, 'mood_pool')}）")
        if item not in moods:
            _fail(f"mood_pool 条目 {item!r} 不在 moods 中（来自 {_source_of(sources, 'mood_pool')}）")

    role_voices = cfg.get("role_voices") or {}
    if not isinstance(role_voices, dict):
        _fail(f"role_voices 必须是 mapping（来自 {_source_of(sources, 'role_voices')}）")
    for rid in role_voices:
        _voice_check_key("role_voices", rid, OLD_ROLE_KEYS, sources)

    voices = cfg.get("voices") or {}
    if not isinstance(voices, dict):
        _fail(f"voices 必须是 mapping（来自 {_source_of(sources, 'voices')}）")
    for vid, voice in voices.items():
        _voice_check_key("voices", vid, OLD_PRESET_KEYS, sources)
        if not isinstance(voice, dict):
            _fail(f"voices.{vid} 必须是 mapping（来自 {_source_of(sources, f'voices.{vid}')}）")
        if voice.get("id") != vid:
            _fail(
                f"voices.{vid}.id={voice.get('id')!r} 应与 key 一致（{vid}）"
                f"（来自 {_source_of(sources, f'voices.{vid}.id')}）"
            )
        label = voice.get("label")
        for forbidden in FORBIDDEN_PRESET_NAMES:
            if forbidden in vid or (isinstance(label, str) and forbidden in label):
                _fail(
                    f"voices.{vid} 的 key/label 不得使用真人名或旧预置名 {forbidden!r}"
                    f"（notes 可原样保留）；来自 {_source_of(sources, f'voices.{vid}')}"
                )

    _check_block("voice", cfg, "retry", "retry", sources)
    active = _check_block("voice", cfg, "active", "active", sources)
    if active:
        names = _voice_provider_names(cfg)
        mode = active.get("mode", "auto")
        if mode not in ("auto", "primary"):
            _fail(f"active.mode 必须是 auto/primary（来自 {_source_of(sources, 'active.mode')}）")
        for slot in ("primary", "secondary"):
            if slot in active and names and active[slot] not in names:
                _fail(
                    f"active.{slot}={active[slot]!r} 不在 providers 中（可选 {sorted(names)}）"
                    f"（来自 {_source_of(sources, f'active.{slot}')}）"
                )

    _check_enabled_flags("voice", cfg, sources)
    _validate_hooks("voice", cfg, sources)


def _validate(kind: str, cfg: dict, sources: dict[str, str]) -> None:
    if kind == "listen":
        _validate_listen(cfg, sources)
    elif kind == "tts":
        _validate_tts(cfg, sources)
    else:
        _validate_voice(cfg, sources)


# ---------------------------------------------------------------------------
# enabled 解析
# ---------------------------------------------------------------------------

def is_enabled(cfg: Mapping[str, Any], *blocks: str) -> bool:
    """读开关：``is_enabled(cfg)`` 顶层；``is_enabled(cfg, "echo")`` 子块；缺省 True。

    子块若直接写 bool（如 ``echo.text.enabled: false``）也接受；非 bool 抛 ConfigError。
    """
    node: Any = cfg
    label_parts = ["<root>"]
    for block in blocks:
        if not isinstance(node, Mapping) or block not in node:
            return True
        node = node[block]
        label_parts.append(block)
    if isinstance(node, Mapping):
        if "enabled" not in node:
            return True
        node = node["enabled"]
    if isinstance(node, bool):
        return node
    _fail(f"enabled 必须是 true/false（配置块 {'.'.join(label_parts)}）: {node!r}")


# ---------------------------------------------------------------------------
# 加载入口
# ---------------------------------------------------------------------------

def load_config(
    kind: str,
    *,
    config: Any = None,
    env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
) -> LoadedConfig:
    if kind not in KINDS:
        raise ConfigError(f"未知配置类型 {kind!r}（可选 {KINDS}）")
    env = os.environ if env is None else env
    cwd_path = Path.cwd() if cwd is None else Path(cwd).expanduser().resolve()

    layers = _build_layers(kind, env, cwd_path, config)
    merged, sources = _merge_layers(layers)
    expanded = _expand_node(merged, "", sources, env)
    _validate(kind, expanded, sources)

    loaded = LoadedConfig(expanded, sources, kind)
    if str(env.get("VOICE_DEBUG_CONFIG", "")).lower() in ("1", "true", "yes", "on"):
        for line in loaded.explain_lines():
            print(f"[config {kind}] {line}", file=sys.stderr)
    return loaded


def load_listen_config(
    config: Any = None,
    *,
    env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
) -> LoadedConfig:
    return load_config("listen", config=config, env=env, cwd=cwd)


def load_tts_config(
    config: Any = None,
    *,
    env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
) -> LoadedConfig:
    return load_config("tts", config=config, env=env, cwd=cwd)


def load_voice_config(
    config: Any = None,
    *,
    env: Mapping[str, str] | None = None,
    cwd: Path | str | None = None,
) -> LoadedConfig:
    return load_config("voice", config=config, env=env, cwd=cwd)
