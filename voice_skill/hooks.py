"""生命周期 hook 调度（默认纯观察）。

约定：
- 配置 ``hooks: {on_utterance: "my_pkg.my_hooks:handle"}``；未配置零开销。
- hook 调用 ``fn(**kwargs)``；运行期异常记日志并继续（不破坏主链路）。
- 同步入口只接受同步 hook（配了 ``async def`` 初始化即报错）；异步入口可 await。
"""
from __future__ import annotations

import inspect
from typing import Any, Mapping

from .errors import ConfigError
from .policy import runlog
from .slots import import_slot


class Hooks:
    """按名分发的 hook 集合（只装载配置里出现的 key）。"""

    def __init__(self, mapping: Mapping[str, str] | None = None, *,
                 allow_async: bool = False, side: str = ""):
        self.allow_async = allow_async
        self.side = side
        self._fns: dict[str, tuple[str, Any]] = {}
        for name, spec in (mapping or {}).items():
            fn = import_slot(spec, expected=f"hook {name}")
            if not callable(fn):
                raise ConfigError(f"hook {name}={spec!r} 不可调用")
            if inspect.iscoroutinefunction(fn) and not allow_async:
                raise ConfigError(
                    f"hook {name}={spec!r} 是异步函数；同步入口不支持异步 hook"
                    f"（请改为同步函数，或使用异步入口）"
                )
            self._fns[name] = (spec, fn)

    def has(self, name: str) -> bool:
        return name in self._fns

    def names(self) -> list[str]:
        return sorted(self._fns)

    def emit(self, name: str, **kwargs: Any) -> Any:
        entry = self._fns.get(name)
        if entry is None:
            return None
        spec, fn = entry
        try:
            result = fn(**kwargs)
        except Exception as exc:  # noqa: BLE001 - hook 异常不破坏主链路
            runlog.warn(f"[hooks] {self.side}{name}（{spec}）异常（忽略，继续主链路）: {exc}")
            return None
        if inspect.isawaitable(result):
            # 同步 emit 不等异步结果（仅在 allow_async 路径应走 emit_async）
            close = getattr(result, "close", None)
            if close is not None:
                close()
            runlog.warn(f"[hooks] {self.side}{name} 返回了 awaitable；同步路径已忽略（请用异步入口）")
            return None
        return result

    async def emit_async(self, name: str, **kwargs: Any) -> Any:
        entry = self._fns.get(name)
        if entry is None:
            return None
        spec, fn = entry
        try:
            result = fn(**kwargs)
            if inspect.isawaitable(result):
                return await result
            return result
        except Exception as exc:  # noqa: BLE001 - hook 异常不破坏主链路
            runlog.warn(f"[hooks] {self.side}{name}（{spec}）异常（忽略，继续主链路）: {exc}")
            return None
