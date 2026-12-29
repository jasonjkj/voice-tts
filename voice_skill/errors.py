"""voice-skill 公共异常与脱敏工具（零依赖，可在裸安装下 import）。"""
from __future__ import annotations

import re


class ConfigError(ValueError):
    """配置错误：未知键 / 旧中文 key / 缺环境变量 / schema 校验失败（消息带键路径与来源文件）。"""


class MissingDependencyError(RuntimeError):
    """可选依赖缺失（extras 未安装）。

    约定：消息必须同时说明「缺什么」「怎么装（对应 extras）」「后果」，
    便于上层 fail-closed 直接把原因透给用户。
    """


#: 上游错误体里常见的密钥形态：OpenAI 系 `sk-...`、Bearer 头、`api_key: xxx` 键值。
_SECRET_PATTERNS = (
    re.compile(r"sk-[A-Za-z0-9_-]{6,}"),
    re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{6,}", re.IGNORECASE),
    re.compile(r"((?:api[_-]?key|token|secret)\s*[:=]\s*)[^\s,;}]+", re.IGNORECASE),
)


def redact_secrets(text: str, secrets=()) -> str:
    """抹掉文本里的密钥：先按调用方给的字面值替换，再按常见形态兜底。

    供应商的 4xx/5xx 响应体偶尔回显自己的 key，这段文本要进异常与日志，
    所以统一在这里脱敏，绝不原样拼出去。
    """
    out = str(text)
    for s in secrets:
        s = str(s or "")
        if len(s) >= 6:
            out = out.replace(s, "***")
    for pat in _SECRET_PATTERNS:
        out = pat.sub(lambda m: (m.group(1) + "***") if m.groups() else "***", out)
    return out
