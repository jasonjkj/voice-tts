"""audio：听说共用的 PCM 帧切片 / 下行封包 / mp3→pcm 解码。

移植自 host-app ``audio/bff.py`` + ``audio/core/*``（2026-12-26）。
依赖：``numpy``（``pip install "voice-skill[listen]"``）；``av`` 可选（缺失则
``decode_mp3_to_pcm`` 返回 None，调用方回退 mp3）。
"""
from __future__ import annotations

from . import codec, decode, frames
from .codec import MIME_MP3, MIME_PCM
from .frames import (
    CHANNELS,
    FRAME_BYTES,
    FRAME_MS,
    FRAME_SAMPLES,
    SAMPLE_RATE,
    FrameSlicer,
)

__all__ = [
    "CHANNELS", "FRAME_BYTES", "FRAME_MS", "FRAME_SAMPLES", "SAMPLE_RATE",
    "FrameSlicer", "MIME_MP3", "MIME_PCM",
    "slice_frames", "decode_mp3_to_pcm", "pcm_mime", "make_slicer",
    "pack_audio", "unpack_audio", "audio_header", "to_int16",
]


def slice_frames(data: bytes, frame_bytes: int = frames.FRAME_BYTES):
    return frames.slice_frames(data, frame_bytes)


def decode_mp3_to_pcm(mp3: bytes, target_rate: int = decode.DEFAULT_RATE):
    """mp3 → (s16le 单声道 pcm, 采样率)；失败/不可用 → None（调用方回退 mp3）。"""
    return decode.mp3_to_pcm16_mono(mp3, target_rate=target_rate)


def pcm_mime(rate: int) -> str:
    """拼 pcm 下行 mime（与 codec.MIME_PCM 同源约定）。"""
    return f"{codec.MIME_PCM};rate={rate};bits=16;ch=1"


def make_slicer(frame_bytes: int = frames.FRAME_BYTES) -> frames.FrameSlicer:
    return frames.FrameSlicer(frame_bytes)


def pack_audio(header: dict, payload: bytes) -> bytes:
    return codec.pack_audio(header, payload)


def unpack_audio(frame: bytes):
    return codec.unpack_audio(frame)


def audio_header(gen: int, seq: int, sentence: int, mime: str = codec.MIME_MP3,
                 last: bool | None = None) -> dict:
    return codec.audio_header(gen, seq, sentence, mime, last)


def to_int16(frame: bytes):
    return frames.to_int16(frame)