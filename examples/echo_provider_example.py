"""回声槽可照抄示例：``echo.audio`` 与 ``echo.text`` 两个自定义槽位。

设备层 AEC（安卓 ``AcousticEchoCanceler`` / WebRTC 等）由客户端负责；本文件演示如何把
纯 Python 实现（或对宿主封装的适配器）挂到 ``listen.yaml`` 的两个槽位上。

``listen.yaml`` 片段（放在项目根或 ``$VOICE_HOME/listen.yaml``）::

    echo:
      enabled: true
      audio:
        provider: examples.echo_provider_example:SimpleHighPassEchoCanceller
      text:
        provider: examples.echo_provider_example:NormalizedEchoGate

说明：
- ``examples`` 目录需在 ``sys.path``（仓库根 / 你的项目根）；也可把这两个类复制到自己的模块，
  改成 ``my_pkg.my_echo:MyEchoCanceller`` / ``my_pkg.my_echo:MyEchoGate``。
- 长时间真实的音频 AEC 建议在客户端/原生层完成；这里的 ``SimpleHighPassEchoCanceller``
  只是一个可运行、可测的纯 Python 示例（一阶高通，抑制低频外放残留）。
"""
from __future__ import annotations

import array
import re
from typing import Iterable


class SimpleHighPassEchoCanceller:
    """示例 ``echo.audio`` 槽：一阶高通滤波（逐帧 int16 小端 PCM）。

    契约：``process(frame, *, reference=None) -> bytes`` / ``reset() -> None``。
    ``reference`` 是当前播放中的 TTS 音频（可为 None）；真实实现（如 WebRTC APM）
    会用它做自适应回声消除，这里只演示接口形状与状态复位。
    """

    def __init__(self, alpha: float = 0.9):
        self.alpha = float(alpha)
        self._prev_in = 0.0
        self._prev_out = 0.0

    def process(self, frame: bytes, *, reference: bytes | None = None) -> bytes:
        if not frame:
            return frame
        samples = array.array("h")
        samples.frombytes(frame[: len(frame) // 2 * 2])
        out = array.array("h")
        alpha = self.alpha
        prev_in, prev_out = self._prev_in, self._prev_out
        for sample in samples:
            y = alpha * (prev_out + sample - prev_in)
            if y > 32767:
                y = 32767
            elif y < -32768:
                y = -32768
            prev_in = sample
            prev_out = y
            out.append(int(y))
        self._prev_in, self._prev_out = prev_in, prev_out
        return out.tobytes()

    def reset(self) -> None:
        self._prev_in = 0.0
        self._prev_out = 0.0


class NormalizedEchoGate:
    """示例 ``echo.text`` 槽：归一化后子串匹配（自定义最短字数 / 最近句数）。

    契约：``is_echo(text, ai_recent) -> bool``。
    """

    def __init__(self, min_chars: int = 4, recent_sentences: int = 2):
        self.min_chars = int(min_chars)
        self.recent_sentences = int(recent_sentences)

    @staticmethod
    def _norm(text: str) -> str:
        return re.sub(r"[\W_]+", "", text or "")

    def is_echo(self, text: str, ai_recent: Iterable[str]) -> bool:
        norm = self._norm(text)
        recent = list(ai_recent or ())[-self.recent_sentences:]
        if len(norm) < self.min_chars or not recent:
            return False
        said = "".join(self._norm(s) for s in recent)
        return bool(said) and norm in said
