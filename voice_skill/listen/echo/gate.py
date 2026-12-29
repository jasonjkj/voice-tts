"""``PlaybackGate`` 协议：设备侧播放/回声门控 → 听链路的边沿通知。

设备层回声消除（安卓 ``AcousticEchoCanceler``、WebRTC APM 等）**不在本包**，由客户端负责。
宿主/设备适配层实现本协议即可：播放开始 ``set_playback(True)``、播放结束
``set_playback(False)``；EnergyVAD 据此做噪声基线快照/还原与快速自适应。

原位于 ``listen/vad/base.py``（0.4.0），0.5.0 归位到 ``listen/echo``；``vad.base`` 路径
继续 re-export 兼容。
"""
from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class PlaybackGate(Protocol):
    """回声门控接缝：设备侧播放/AEC 状态机 → 听侧的边沿通知。

    - ``set_playback(True)``（attach / 开始外放）：VAD 快照当前噪声基线；
    - ``set_playback(False)``（detach / 结束外放）：还原快照并开启快速向上自适应窗。
    """

    def set_playback(self, playing: bool) -> None: ...
