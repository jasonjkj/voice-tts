"""voice-skill provider（一期现役）：voice-skill 包 `voice_skill.voice.speak` 延迟加载。

包内自动主备 mimo-clone → edge（provider: null = 交给包内自动链）。
同步阻塞接口，引擎侧放 asyncio.to_thread 调用。
"""
from __future__ import annotations

import time
from pathlib import Path


class VoiceSkillProvider:
    type = "voice_skill"

    #: 能力声明（框架读取）：voice_skill 是同步阻塞整句接口，无流式分片。
    STREAMING = False

    #: 语气能力声明（框架读取）：**接受 emotion 形参**（0.5.0 起为英文 mood id，如 tender/playful）。
    #: 值域以其 `voice.default.yaml` 的 15 项 moods 为准；
    #: 这里只列本仓 config `emotion.maps.voice-skill` 会用到的几个作白名单，
    #: 映射出白名单外的值 → 裁决层直接丢弃平念，不会把脏 mood 传进包里。
    EMOTION = {"mode": "param", "values": ["default", "tender", "playful", "fierce", "deep"]}

    #: 产出格式声明（框架读取）：voice_skill 固定落 .mp3 文件。
    MIME = "audio/mpeg"

    def __init__(self, cfg: dict):
        self.role = cfg.get("role", "default")
        # 构造期读的 mood 是**静态基调**（config `mood:`）；每句动态情绪走 synthesize 的
        # emotion 形参，两者关系：emotion 优先，没给就回落到这个静态值（向后兼容）。
        self.mood = cfg.get("mood", "default")
        self.provider = cfg.get("provider")  # null = 包内自动主备
        self.speed = float(cfg.get("speed", 1.0))
        self._counter = 0

    def synthesize_sync(self, text: str, tmpdir=None, emotion=None) -> bytes:
        from voice_skill.voice import speak  # 装配期后首次调用时延迟加载
        tmpdir.mkdir(parents=True, exist_ok=True)
        self._counter += 1
        out = tmpdir / f"tts_{int(time.time() * 1000)}_{self._counter}.mp3"
        t = time.time()
        speak(text, role=self.role, provider=self.provider,
              mood=(emotion or self.mood), speed=self.speed, out=out)
        data = Path(out).read_bytes()
        print(f"[tts] voice-skill {text[:18]!r}… {len(data)}B ({time.time() - t:.2f}s)",
              flush=True)
        try:
            Path(out).unlink()
        except OSError:
            pass
        return data


def create(cfg: dict) -> VoiceSkillProvider:
    return VoiceSkillProvider(cfg)
