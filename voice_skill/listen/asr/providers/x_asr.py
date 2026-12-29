"""X-ASR 本地流式识别 provider（可选档）。

移植自 host-app ``asr/providers/x_asr.py``（2026-12-26），逻辑逐字保留，
差异：日志/相对路径基准/缺依赖报错同 sensevoice_impl（``voice-skill[listen-local]``）。

模型权重永不随包分发、不自动下载（缺失时预热失败并如实报错）。
"""
from __future__ import annotations

import asyncio
import importlib.util
import os
import threading
import time
from pathlib import Path

import numpy as np

from voice_skill.errors import MissingDependencyError
from voice_skill.policy.runlog import log as _log

SAMPLE_RATE = 16000

REQUIRES = ("sherpa_onnx",)


def _base_dir(cfg: dict) -> Path:
    raw = cfg.get("root") or os.environ.get("ZHIQIU_VOICE_LISTEN_MODEL_ROOT") or os.getcwd()
    return Path(str(raw)).expanduser()


def _path(p: str, base: Path) -> str:
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = base / path
    return str(path)


class XAsrProvider:
    name = "x-asr"

    STREAMING = True

    WARM_ETA_MS = 2500

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._rec = None
        self._state = "warming"
        self._loaded_once = False
        self._lock = threading.Lock()

    def state(self) -> str:
        return self._state

    def _load(self):
        if importlib.util.find_spec("sherpa_onnx") is None:
            raise MissingDependencyError(
                "未安装 sherpa-onnx（可选依赖，X-ASR 流式识别需要）："
                "pip install \"voice-skill[listen-local]\""
                "（或 pip install 'sherpa-onnx>=2.0.1'）；"
                "本次预热失败，该档不改动，请手动切换"
            )
        try:
            import sherpa_onnx
        except ModuleNotFoundError as e:
            raise MissingDependencyError(
                "未安装 sherpa-onnx（可选依赖，X-ASR 流式识别需要）："
                "pip install \"voice-skill[listen-local]\""
                "（或 pip install 'sherpa-onnx>=2.0.1'）；"
                "本次预热失败，该档不改动，请手动切换"
            ) from e

        model_dir = _path(self.cfg["model_dir"], _base_dir(self.cfg))
        t = time.time()
        self._rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=self.cfg.get("tokens") or f"{model_dir}/tokens.txt",
            encoder=self.cfg.get("encoder") or f"{model_dir}/encoder.int8.onnx",
            decoder=self.cfg.get("decoder") or f"{model_dir}/decoder.onnx",
            joiner=self.cfg.get("joiner") or f"{model_dir}/joiner.int8.onnx",
            num_threads=int(self.cfg.get("num_threads", 4)),
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            decoding_method="greedy_search",
            enable_endpoint_detection=False,
        )
        _log(f"[asr] x-asr 模型已加载 {model_dir} 用时 {time.time() - t:.1f}s")

    def _new_stream(self):
        if self._rec is None:
            raise RuntimeError("x-asr 未 ready")
        return self._rec.create_stream()

    def _feed(self, stream, pcm: bytes):
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        stream.accept_waveform(SAMPLE_RATE, audio)
        with self._lock:
            while self._rec.is_ready(stream):
                self._rec.decode_stream(stream)

    def _finish(self, stream) -> str:
        t = time.time()
        stream.input_finished()
        with self._lock:
            while self._rec.is_ready(stream):
                self._rec.decode_stream(stream)
            text = (self._rec.get_result(stream) or "").strip()
        _log(f"[asr] x-asr -> {text!r} (收尾 {time.time() - t:.2f}s)")
        return text

    def warmup_sync(self):
        """同步预热（调用方负责放线程）；幂等。"""
        if self._loaded_once:
            return
        try:
            self._load()
            stream = self._new_stream()
            with self._lock:
                stream.accept_waveform(
                    SAMPLE_RATE, np.zeros(SAMPLE_RATE // 2, dtype=np.float32))
                while self._rec.is_ready(stream):
                    self._rec.decode_stream(stream)
                stream.input_finished()
                while self._rec.is_ready(stream):
                    self._rec.decode_stream(stream)
            self._loaded_once = True
            self._state = "ready"
            _log("[asr] x-asr 热身推理完成，asr ready")
        except Exception as e:
            self._state = "failed"
            _log(f"[asr] x-asr 预热失败: {type(e).__name__}: {e}")
            raise

    async def open_stream(self):
        return self._new_stream()

    async def feed_stream(self, handle, pcm: bytes):
        await asyncio.to_thread(self._feed, handle, pcm)

    async def drain_stream(self, handle) -> str:
        return await asyncio.to_thread(
            lambda: (self._rec.get_result(handle) or "").strip())

    async def finish_stream(self, handle) -> str:
        return await asyncio.to_thread(self._finish, handle)

    async def abort_stream(self, handle):
        pass

    def transcribe_sync(self, pcm: bytes, prompt: str | None = None) -> str:
        if self._state != "ready" or self._rec is None:
            raise RuntimeError("x-asr 未 ready")
        stream = self._new_stream()
        self._feed(stream, pcm)
        return self._finish(stream)


def create(cfg: dict) -> XAsrProvider:
    if not cfg.get("model_dir"):
        raise ValueError(
            "x-asr 配置缺 model_dir（模型权重不随包分发，不自动下载；"
            "请显式给绝对路径或 root/ZHIQIU_VOICE_LISTEN_MODEL_ROOT）")
    return XAsrProvider(cfg)