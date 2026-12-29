"""音频域回声槽：帧进 VAD/ASR 前的可选音频后处理（默认 ``none`` 直通）。

设备层 AEC（安卓 ``AcousticEchoCanceler`` / WebRTC 等）由客户端负责；本包只留槽位与
契约，允许宿主接入自研/封装的 AEC 实现：

    class EchoCanceller:          # 协议（鸭子类型）
        def process(self, frame: bytes, *, reference: bytes | None = None) -> bytes: ...
        def reset(self) -> None: ...

默认 ``none`` 直通；自定义实现检查异常并透传原帧（不炸听链路）。
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable

from ...policy import runlog


@runtime_checkable
class EchoCanceller(Protocol):
    def process(self, frame: bytes, *, reference: bytes | None = None) -> bytes: ...
    def reset(self) -> None: ...


class NoneEchoCanceller:
    """内置 ``none`` 槽：直通原帧。"""

    def process(self, frame: bytes, *, reference: bytes | None = None) -> bytes:
        return frame

    def reset(self) -> None:
        return None


class SafeEchoCanceller:
    """包装自定义 AEC：运行期异常记日志并透传原帧（不炸听链路）。"""

    def __init__(self, inner):
        self.inner = inner

    def process(self, frame: bytes, *, reference: bytes | None = None) -> bytes:
        try:
            out = self.inner.process(frame, reference=reference)
        except Exception as exc:  # noqa: BLE001 - 槽位兜底：任何异常都不能炸听链路
            runlog.warn(f"[echo.audio] 自定义回声消除异常，透传原帧: {exc}")
            return frame
        if out is None:
            return frame
        return bytes(out)

    def reset(self) -> None:
        try:
            self.inner.reset()
        except Exception as exc:  # noqa: BLE001
            runlog.warn(f"[echo.audio] 自定义回声消除 reset 异常: {exc}")
