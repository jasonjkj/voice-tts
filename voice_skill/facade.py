"""可选糖门面 ``Voice``：三模块（听 / 通用流式说 / 音色）的统一轻量入口。

非必经入口：三模块各自的独立入口（``voice_skill.listen.Listener`` /
``voice_skill.tts.speak_stream`` / ``voice_skill.voice.speak``）仍是主入口。
本模块只在方法调用时惰性 import 对应模块，保持三侧互不引用。
"""
from __future__ import annotations


class Voice:
    """三模块糖门面。``Voice()`` 即可；也可预置 ``listen=`` / ``tts=`` 覆盖配置。

    示例::

        v = Voice()
        listener = v.listen()                      # voice_skill.listen.Listener
        path = v.speak("睡吧，我在", mood="tender")
        async for chunk, mime in v.speak_stream("睡吧，我在"):
            ...
    """

    def __init__(self, *, listen=None, tts=None):
        self._listen_config = listen
        self._tts_config = tts

    def listen(self, config=None):
        """装配听侧 ``Listener``（惰性 import，不拉起说侧依赖）。"""
        from .listen import Listener

        return Listener(self._listen_config if config is None else config)

    def speak(self, text: str, **kwargs):
        """音色同步合成（出 mp3 路径）；参数同 ``voice_skill.voice.speak``。"""
        from .voice import speak

        return speak(text, **kwargs)

    def speak_stream(self, text: str, **kwargs):
        """通用流式说：返回异步迭代器 ``(chunk, mime)``；参数同 ``tts.speak_stream``。"""
        from .tts import speak_stream

        if self._tts_config is not None:
            kwargs.setdefault("config", self._tts_config)
        return speak_stream(text, **kwargs)
