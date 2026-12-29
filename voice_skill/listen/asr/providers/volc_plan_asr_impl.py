"""volc_plan_asr provider（火山方舟 Agent Plan 流式语音识别）。

移植自 host-app ``asr/providers/volc_plan_asr_impl.py``（2026-12-26），协议与
解析逻辑逐字保留，差异：
- 日志改走 ``voice_skill.policy.runlog``；
- ``aiohttp`` 改为可选依赖：模块导入不因缺包失败，``create()``/调用时抛
  ``MissingDependencyError``（文案含 ``voice-skill[listen]`` 安装指令）；
- 调试环境变量新前缀 ``ZHIQIU_VOICE_LISTEN_ASR_DEBUG_RAW``，兼容旧 ``ASR_DEBUG_RAW``。

接口：wss://openspeech.bytedance.com/api/v3/plan/sauc/bigmodel_nostream
（单流模式：流式发送音频，发送结束后统一返回高精度结果——正好包成本包
「整句 PCM → 文本」的同步契约。）
鉴权：X-Api-Key = Agent Plan 专属 Key；X-Api-Resource-Id = volc.seedasr.sauc.duration。

注意：这是 WebSocket 二进制协议（自定义 4 字节头），不是 SSE。
"""
from __future__ import annotations

import asyncio
import gzip
import json
import os
import struct
import time
import uuid
from typing import Iterator

from voice_skill.errors import MissingDependencyError
from voice_skill.policy.runlog import log as _log

try:  # 可选依赖：aiohttp 属 [listen] extra
    import aiohttp
except ModuleNotFoundError:  # pragma: no cover - 只有裸环境才走到
    aiohttp = None  # type: ignore[assignment]

DEFAULT_ENDPOINT = "wss://openspeech.bytedance.com/api/v3/plan/sauc/bigmodel_nostream"
# 异步流式端点：边推音频边收 partial（bigmodel 双向流式端点本套餐 404，用 async）
DEFAULT_STREAM_ENDPOINT = "wss://openspeech.bytedance.com/api/v3/plan/sauc/bigmodel_async"
DEFAULT_RESOURCE_ID = "volc.seedasr.sauc.duration"
SAMPLE_RATE = 16000

#: 第三方依赖（启动体检 `listen.asr.engine.missing_requirements` 读它）。
REQUIRES = ("aiohttp",)
FRAME_BYTES = 640  # 20ms pcm16
STREAM_FEED_FRAMES = 5  # 攒 5 帧（100ms）发一包，别把 20ms 小包刷给服务端

PROTOCOL_VERSION = 0b0001
HEADER_SIZE_UNITS = 1
MSG_FULL_CLIENT = 0b0001
MSG_AUDIO_ONLY = 0b0010
MSG_FULL_SERVER = 0b1001
MSG_AUDIO_SERVER = 0b1011
MSG_ERROR = 0b1111
FLAG_LAST = 0b0010

#: 情绪标签白名单（实测取值：angry/happy/neutral/sad/surprise）。
#: neutral 不是「情绪」→ 与缺失同等对待（归一为 None，见 `extract_emotion`）。
EMOTION_LABELS = frozenset({"angry", "happy", "sad", "surprise"})


def _require_aiohttp():
    """缺可选依赖时 fail-closed：报出「缺什么 + 怎么装」。"""
    if aiohttp is None:
        raise MissingDependencyError(
            "缺少 aiohttp（可选依赖，火山云 ASR 需要）："
            "pip install \"voice-skill[listen]\""
        )
    return aiohttp


def _debug_raw_enabled() -> bool:
    """原始响应键名 dump 开关：新前缀优先，兼容 host-app 旧环境变量。"""
    return (os.environ.get("ZHIQIU_VOICE_LISTEN_ASR_DEBUG_RAW") == "1"
            or os.environ.get("ASR_DEBUG_RAW") == "1")


def _header(msg_type: int, flags: int, serialization: int, compression: int) -> bytes:
    return bytes([
        (PROTOCOL_VERSION << 4) | HEADER_SIZE_UNITS,
        (msg_type << 4) | flags,
        (serialization << 4) | compression,
        0x00,
    ])


def build_request_payload(cfg: dict, context: str | None = None) -> dict:
    """两个端点（nostream / async 流式）共用的请求体——参数只写这一处，避免漏配。

    `enable_emotion_detection` 与 `show_utterances` 必须成对：前者开关情绪检测，
    后者让服务端返回分句 `result.utterances`（情绪挂在分句的 additions 上）。

    **刻意不配 `end_window_size`**：官方口径是「配置该值，不使用语义分句，根据静音时长
    来分句」——配了就等于关掉火山的语义判停（`definite` 由语义决定，最长
    `vad_segment_duration`（默认 3000ms）兜底）。

    `context` = `request.corpus.context`（专名热词）：
    只影响识别偏向，不影响判停。**None / 空串不发该字段**；
    超 100 tokens 会被服务端截断，预算由 `listen/asr/engine.py::build_corpus_context` 控。

    **两个实测约束（勿改回去）**：
    1. 必须放在 `request.corpus` 里（放顶层被静默忽略，识别结果无变化）；
    2. `context` 必须是**转义后的 JSON 字符串**（`{"hotwords":[{"word":"…"}]}`）——
       传纯文本 `Hermes、示例` 服务端直接回 `internal error`。
    """
    req = {
        "model_name": str(cfg.get("model_name", "bigmodel")),
        "enable_itn": True,
        "enable_punc": True,
        "result_type": "full",
        "show_utterances": True,
        "enable_emotion_detection": True,
    }
    if context:
        req["corpus"] = {"context": str(context)}
    return {
        "user": {"uid": str(cfg.get("uid", "doubao-voice"))},
        "audio": {
            "format": str(cfg.get("format", "pcm")),
            "codec": "raw",
            "rate": SAMPLE_RATE,
            "bits": 16,
            "channel": 1,
            "language": str(cfg.get("language", "zh-CN")),
        },
        "request": req,
    }


def build_config_request(payload: dict) -> bytes:
    """full client request：JSON 序列化 + gzip。"""
    body = gzip.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"))
    return _header(MSG_FULL_CLIENT, 0, 1, 1) + struct.pack(">I", len(body)) + body


def build_audio_request(pcm: bytes, last: bool = False) -> bytes:
    """audio-only request：raw PCM；last=True 表示最后一包。"""
    return (_header(MSG_AUDIO_ONLY, FLAG_LAST if last else 0, 0, 0)
            + struct.pack(">I", len(pcm)) + pcm)


def slice_audio(pcm: bytes, frame_bytes: int = FRAME_BYTES) -> Iterator[bytes]:
    for pos in range(0, len(pcm), frame_bytes):
        yield pcm[pos:pos + frame_bytes]


def parse_response_frame(frame: bytes) -> tuple[int, int, dict]:
    """解析服务端帧 → (消息类型, flags, JSON 载荷)。"""
    if len(frame) < 4:
        return 0, 0, {}
    header_size = (frame[0] & 0x0F) * 4
    msg_type = frame[1] >> 4
    flags = frame[1] & 0x0F
    compression = frame[2] & 0x0F
    pos = header_size
    if msg_type in (MSG_FULL_SERVER, MSG_AUDIO_SERVER, MSG_ERROR):
        if len(frame) < pos + 8:
            return msg_type, flags, {}
        # 服务端响应带 sequence + payload_size 两个 u32
        pos += 8
    raw = frame[pos:]
    if not raw:
        return msg_type, flags, {}
    if compression == 1:
        try:
            raw = gzip.decompress(raw)
        except OSError:
            return msg_type, flags, {}
    try:
        obj = json.loads(raw.decode("utf-8", errors="ignore"))
    except (ValueError, UnicodeDecodeError):
        return msg_type, flags, {}
    return msg_type, flags, obj if isinstance(obj, dict) else {}


def extract_text(obj: dict) -> str:
    """从响应 JSON 里取识别文本（兼容 result.text / text 两种落点）。"""
    result = obj.get("result")
    if isinstance(result, dict):
        text = result.get("text")
        if isinstance(text, str) and text:
            return text
    text = obj.get("text")
    return text if isinstance(text, str) else ""


def _utterances(obj: dict) -> list | None:
    """`result.utterances`（分句列表）；没有该字段 → None（区别于「有但为空」）。"""
    result = obj.get("result")
    if isinstance(result, dict):
        utterances = result.get("utterances")
        if isinstance(utterances, list):
            return utterances
    return None


def _emotion_score(raw) -> float | None:
    """emotion_score 是字符串小数；非数字/缺失 → None（分数只是旁路，不参与判定）。"""
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def extract_emotion(obj: dict) -> tuple[str | None, float | None]:
    """从 `result.utterances[].additions` 取情绪 → (标签, 置信度分数)。

    聚合规则（实测：情绪只出现在 `definite: true` 的分句）：
    取**最后一个** definite 分句的 emotion；neutral / 缺失 / 非字符串 / 未知标签
    一律 None（拿不到就空，不猜、不沿用上一轮）。纯函数，复用同一次响应。
    """
    utterances = _utterances(obj)
    if not utterances:
        return None, None
    last = None
    for utt in utterances:
        if isinstance(utt, dict) and utt.get("definite"):
            last = utt  # 后写覆盖前写：循环结束即最后一个 definite 分句
    if last is None:
        return None, None
    additions = last.get("additions")
    if not isinstance(additions, dict):
        return None, None
    raw = additions.get("emotion")
    if not isinstance(raw, str):
        return None, None
    label = raw.strip().lower()
    if label not in EMOTION_LABELS:  # 含 neutral / 空串 / 未知标签
        return None, None
    return label, _emotion_score(additions.get("emotion_score"))


def extract_definite(obj: dict) -> bool | None:
    """本帧最后一个分句是否**语义定稿**（`definite: true`）→ True / False / None。

    None = 本帧没有分句字段（未开 `show_utterances` / 老响应）→ 不覆盖已攒的值。
    纯函数、零 IO，与情绪复用同一帧，不额外请求。
    """
    utterances = _utterances(obj)
    if not utterances:
        return None
    last = utterances[-1]
    if not isinstance(last, dict):
        return None
    return bool(last.get("definite"))


def _meta_from_frame(obj: dict) -> dict | None:
    """一帧响应 → 元信息 dict；该帧没有分句字段 → None（不改动已攒的 meta）。"""
    if _utterances(obj) is None:
        return None
    emotion, score = extract_emotion(obj)
    return {"emotion": emotion, "event": None, "emotion_score": score}


class Stream:
    """一条流式识别会话（边推边收）。

    text 是服务端给的「累积 partial」；`meta` 是流式过程中攒下的情绪元信息
    （最后一帧有分句就覆盖），收尾由 `finish_stream_with_meta` 带出；拿不到就是 None。
    """

    def __init__(self, ws, endpoint: str):
        self.ws = ws
        self.endpoint = endpoint
        self.text = ""
        self.meta: dict | None = None
        # 服务端语义判停：本帧最后一个分句是否已定稿（None = 还没收到过分句字段）。
        self.definite: bool | None = None
        self.error: str | None = None
        self.done = asyncio.Event()
        self.t0 = time.time()
        self.nbytes = 0
        self._buf: list[bytes] = []
        self._n = 0

    def push(self, pcm: bytes) -> list[bytes]:
        """攒够 STREAM_FEED_FRAMES 帧吐一包（返回待发包列表）。"""
        self.nbytes += len(pcm)
        self._buf.append(pcm)
        self._n += 1
        if self._n >= STREAM_FEED_FRAMES:
            return self.take()
        return []

    def take(self) -> list[bytes]:
        """取出当前攒的音频（整段发出，一包一段）。"""
        if not self._buf:
            return []
        data = b"".join(self._buf)
        self._buf, self._n = [], 0
        return [data]


class VolcPlanAsrProvider:
    name = "volc-plan-asr"

    #: 能力声明（框架读取）：本 provider **实现了**边说边识别（bigmodel_async 流式端点）。
    #: 「要不要用」由 config `stream: auto/on/off` 决定，声明 True 不等于默认就走流式。
    STREAMING = True

    #: 上下文偏置能力声明（框架读取）：本 provider 支持 `corpus.context`
    #: （`open_stream(context=...)`）。不声明的环按老签名调用，不会被塞 kw。
    CONTEXT = True

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._session: aiohttp.ClientSession | None = None
        self._raw_dumped = False  # ASR_DEBUG_RAW 一次性键名 dump 已打过的标记

    def _dump_raw_once(self, obj: dict) -> None:
        """调试开关打开时只打一次响应 JSON 的键名（默认关；不含音频/密钥）。

        只输出键名、不输出值：用途仅是判定服务端有没有情绪这类旁路字段。
        每个 provider 实例一次，不参与任何业务分支。
        """
        if self._raw_dumped or not _debug_raw_enabled():
            return
        self._raw_dumped = True
        top = sorted(str(k) for k in list(obj.keys())[:16])
        result = obj.get("result")
        sub = sorted(str(k) for k in list(result.keys())[:16]) if isinstance(result, dict) else []
        _log(f"[asr] volc 原始响应键（ASR_DEBUG_RAW=1，只打一次）: top={top} result={sub}")

    def state(self) -> str:
        # 云端无本地模型，无需预热
        return "ready"

    def warmup_sync(self):
        return None

    # ------------------------------------------------------------ 流式识别
    def can_stream(self) -> bool:
        """**老接口，保留兼容**：只反映能力，不再读 config 开关。

        现在「要不要」由策略层裁决（见 `listen/asr/engine.py` 的 stream_resolution）。
        """
        return True

    async def _get_session(self):
        _require_aiohttp()
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        return self._session

    def _stream_headers(self) -> dict:
        cfg = self.cfg
        return {
            "X-Api-Key": cfg.get("api_key") or "",
            "X-Api-Resource-Id": str(cfg.get("resource_id") or DEFAULT_RESOURCE_ID),
            "X-Api-Request-Id": str(uuid.uuid4()),
        }

    def _stream_request(self, context: str | None = None) -> dict:
        """async 流式端点的请求体（与 nostream 共用同一个构造函数）。"""
        return build_request_payload(self.cfg, context=context)

    async def open_stream(self, context: str | None = None) -> Stream:
        _require_aiohttp()
        cfg = self.cfg
        api_key = cfg.get("api_key") or ""
        if not api_key:
            raise RuntimeError("volc_plan_asr 缺 api_key（检查 ${ARK_AGENTPLAN_API_KEY} 是否注入）")
        endpoint = str(cfg.get("stream_endpoint") or DEFAULT_STREAM_ENDPOINT)
        session = await self._get_session()
        ws = await session.ws_connect(endpoint, headers=self._stream_headers())
        await ws.send_bytes(build_config_request(self._stream_request(context)))
        s = Stream(ws, endpoint)
        s.reader = asyncio.create_task(self._read_loop(s))  # type: ignore[attr-defined]
        return s

    async def _read_loop(self, s: Stream):
        try:
            while True:
                msg = await s.ws.receive()
                if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED,
                                aiohttp.WSMsgType.ERROR):
                    break
                if msg.type != aiohttp.WSMsgType.BINARY:
                    continue
                msg_type, flags, obj = parse_response_frame(msg.data)
                if msg_type == MSG_ERROR:
                    s.error = f"volc asr 错误帧: {obj or msg.data[:120]!r}"
                    break
                self._dump_raw_once(obj)
                piece = extract_text(obj)
                if piece:
                    s.text = piece
                frame_meta = _meta_from_frame(obj)
                if frame_meta is not None:
                    s.meta = frame_meta
                frame_def = extract_definite(obj)
                if frame_def is not None:   # 本帧没分句字段 → 保留上次的值（不倒退）
                    s.definite = frame_def
                if flags & FLAG_LAST:
                    break
        except Exception as e:
            s.error = f"{type(e).__name__}: {e}"
        finally:
            s.done.set()

    async def feed_stream(self, s: Stream, pcm: bytes):
        """推一帧 20ms 音频（内部攒够 100ms 才真正发包）。"""
        for data in s.push(pcm):
            await s.ws.send_bytes(build_audio_request(data))

    async def drain_stream(self, s: Stream) -> str:
        """非阻塞取当前累积 partial（不等待）。"""
        return s.text

    async def finish_stream(self, s: Stream) -> str:
        """既有契约不变：只返回最终文本（元信息走 `finish_stream_with_meta`）。"""
        return (await self.finish_stream_with_meta(s))[0]

    async def finish_stream_with_meta(self, s: Stream) -> tuple[str, dict | None]:
        """发完余下音频 + 最后一包，等服务端收尾 → (最终文本, 流内攒下的情绪元信息)。

        **加法接口**：情绪复用同一路流响应（`_read_loop` 边收边攒），不额外发请求、
        不额外等待；拿不到就是 None。
        """
        t = time.time()
        try:
            for data in s.take():
                await s.ws.send_bytes(build_audio_request(data))
            await s.ws.send_bytes(build_audio_request(b"", last=True))
            timeout = float(self.cfg.get("timeout_s", 20))
            await asyncio.wait_for(s.done.wait(), timeout)
            if s.error:
                raise RuntimeError(s.error)
            text = s.text.strip()
            _log(f"[asr] volc-stream {s.nbytes / 2 / SAMPLE_RATE:.1f}s -> {text!r} "
                 f"(收尾 {time.time() - t:.2f}s, 会话 {time.time() - s.t0:.2f}s)")
            return text, s.meta
        finally:
            await self._close_stream(s)

    async def abort_stream(self, s: Stream):
        await self._close_stream(s)

    async def _close_stream(self, s: Stream):
        try:
            reader = getattr(s, "reader", None)
            if reader and not reader.done():
                reader.cancel()
            if not s.ws.closed:
                await s.ws.close()
        except Exception:
            pass

    def transcribe_sync(self, pcm: bytes, prompt: str | None = None) -> str:
        return self.transcribe_detail_sync(pcm, prompt=prompt)[0]

    def transcribe_detail_sync(self, pcm: bytes,
                               prompt: str | None = None) -> tuple[str, float | None]:
        """既有契约不变：(文本, None)。元信息走 `transcribe_meta_sync`。"""
        text, _logprob, _meta = self.transcribe_meta_sync(pcm, prompt=prompt)
        return text, None

    def transcribe_meta_sync(self, pcm: bytes, prompt: str | None = None
                             ) -> tuple[str, float | None, dict | None]:
        """返回 (文本, None, 元信息)。元信息 = 分句级情绪；event 火山这路不接 → None。"""
        text, meta = asyncio.run(self._transcribe_with_meta(pcm))
        return text, None, meta

    async def _transcribe_with_meta(self, pcm: bytes) -> tuple[str, dict | None]:
        _require_aiohttp()
        cfg = self.cfg
        api_key = cfg.get("api_key") or ""
        if not api_key:
            raise RuntimeError("volc_plan_asr 缺 api_key（检查 ${VOLC_PLAN_API_KEY} 是否注入）")
        endpoint = str(cfg.get("endpoint") or DEFAULT_ENDPOINT)
        headers = {
            "X-Api-Key": api_key,
            "X-Api-Resource-Id": str(cfg.get("resource_id") or DEFAULT_RESOURCE_ID),
            "X-Api-Request-Id": str(uuid.uuid4()),
        }
        req = build_request_payload(cfg)
        timeout = aiohttp.ClientTimeout(total=float(cfg.get("timeout_s", 20)))
        t = time.time()
        text = ""
        meta = None
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.ws_connect(endpoint, headers=headers) as ws:
                await ws.send_bytes(build_config_request(req))
                for chunk in slice_audio(pcm):
                    await ws.send_bytes(build_audio_request(chunk))
                await ws.send_bytes(build_audio_request(b"", last=True))
                while True:
                    msg = await ws.receive()
                    if msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSED,
                                    aiohttp.WSMsgType.ERROR):
                        break
                    if msg.type != aiohttp.WSMsgType.BINARY:
                        continue
                    msg_type, flags, obj = parse_response_frame(msg.data)
                    if msg_type == MSG_ERROR:
                        raise RuntimeError(f"volc asr 错误帧: {obj or msg.data[:120]!r}")
                    self._dump_raw_once(obj)
                    piece = extract_text(obj)
                    if piece:
                        text = piece  # nostream 模式返回完整结果；多次返回取最后一次
                    frame_meta = _meta_from_frame(obj)
                    if frame_meta is not None:
                        meta = frame_meta  # 有分句就以本帧为准，最后一帧定情绪
                    if flags & FLAG_LAST:
                        break
        text = text.strip()
        _log(f"[asr] volc-plan {len(pcm) / 2 / SAMPLE_RATE:.1f}s -> {text!r} "
             f"({time.time() - t:.2f}s)")
        return text, meta

    async def aclose(self):
        if self._session and not self._session.closed:
            await self._session.close()


def create(cfg: dict) -> VolcPlanAsrProvider:
    _require_aiohttp()
    return VolcPlanAsrProvider(cfg)