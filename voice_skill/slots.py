"""槽位解析（``pkg.mod:Class``）：三模块 provider / hook 槽共用，fail-closed。"""
from __future__ import annotations

import importlib
from typing import Any

from .errors import ConfigError, MissingDependencyError


def import_slot(spec: str, *, expected: str = "槽位") -> Any:
    """按 ``pkg.mod:Attr`` 导入槽位对象；模块/属性缺失 fail-closed 报错。"""
    if not isinstance(spec, str) or ":" not in spec:
        raise ConfigError(f"{expected} 槽位值 {spec!r} 应为 pkg.mod:Class")
    module_name, _, attr = spec.partition(":")
    module_name, attr = module_name.strip(), attr.strip()
    if not module_name or not attr:
        raise ConfigError(f"{expected} 槽位值 {spec!r} 应为 pkg.mod:Class")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        missing = getattr(exc, "name", None) or module_name
        raise MissingDependencyError(
            f"{expected} 槽位 {spec!r} 加载失败：缺少模块或依赖 {missing!r}（{exc}）。"
            f"请安装对应依赖（如 pip install 'voice-skill[all]'）或改回内置 provider。"
        ) from exc
    if not hasattr(module, attr):
        raise ConfigError(f"{expected} 槽位 {spec!r}：模块 {module_name} 没有属性 {attr}")
    return getattr(module, attr)


def instantiate_slot(spec: str, *, expected: str = "槽位", **kwargs: Any) -> Any:
    """导入槽位；若是类则无参（或 kwargs）实例化，否则原样返回（函数/实例）。"""
    obj = import_slot(spec, expected=expected)
    if isinstance(obj, type):
        return obj(**(kwargs or {}))
    return obj
