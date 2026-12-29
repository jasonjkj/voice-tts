"""mp3 → 裸 PCM 解码（可选 av 依赖，不可用/失败 → 返回 None，调用方回退 mp3）。

纪律：
- `av`（PyAV）不可用 → 原样返回 mp3（老行为，不崩不炸）。
- 解码失败 / 不是 mp3 / 产出空 → 原样返回 mp3（宁可退到老路径，也不丢这一句）。
- 强制单声道、目标采样率：mp3 解码器常报 2ch（即使源是 mono），必须归一。
- 返回值带解码后采样率，调用方据此改写 mime。

移植自 host-app ``audio/core/decode.py``（2026-12-26）。
"""
from __future__ import annotations

import io

#: 目标输出：s16le 单声道裸采样。常用 24kHz mono。
DEFAULT_RATE = 24000


def _av_importable() -> bool:
    try:
        import av  # noqa
        return True
    except Exception:
        return False


def mp3_to_pcm16_mono(mp3: bytes, *, target_rate: int = DEFAULT_RATE) -> tuple[bytes, int] | None:
    """mp3 bytes → (s16le 单声道 pcm, 采样率)。失败返回 None（调用方回退 mp3）。"""
    if not mp3:
        return None
    if not _av_importable():
        return None
    try:
        import av
    except Exception:
        return None

    try:
        container = av.open(io.BytesIO(mp3))
        stream = container.streams.audio[0]
        # 统一重采样到 s16p 单声道 + 目标采样率。不能信任解码器原生格式。
        resample = av.audio.resampler.AudioResampler(
            format="s16p", layout="mono", rate=target_rate)
        chunks: list[bytes] = []
        for frame in container.decode(stream):
            if frame is None:
                continue
            for out in resample.resample(frame):
                chunks.append(_planar_to_s16le(out.to_ndarray()))
        # flush：重采样器内部缓冲的尾段采样要显式取出，否则句尾被截掉
        for out in resample.resample(None):
            chunks.append(_planar_to_s16le(out.to_ndarray()))
        container.close()
        if not chunks:
            return None
        data = b"".join(chunks)
        if not data:
            return None
        return data, target_rate
    except Exception:
        return None


def _planar_to_s16le(arr) -> bytes:
    """PyAV 的 `to_ndarray()` 返回 planar (channels, frames)，转 s16le 单声道字节。"""
    import numpy as np
    if arr.dtype.kind == "f":
        arr = (np.clip(arr, -1.0, 1.0) * 32767.0).astype(np.int16)
    else:
        arr = arr.astype(np.int16, copy=False)
    if arr.ndim == 1:
        return arr.tobytes()
    return arr[0].tobytes()