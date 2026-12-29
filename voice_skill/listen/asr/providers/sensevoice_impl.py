"""SenseVoice provider（本地免费识别，批处理模型，永远整句）。

移植自 host-app ``asr/providers/sensevoice_impl.py``（2026-12-26），逻辑逐字保留，
差异：
- 日志改走 ``voice_skill.policy.runlog``；
- 相对模型路径的基准改为：配置 ``root`` → 环境变量
  ``ZHIQIU_VOICE_LISTEN_MODEL_ROOT`` → 当前工作目录（不再假设仓库根）；
- 缺 sherpa-onnx 抛 ``MissingDependencyError``（RuntimeError 子类），文案带上
  ``voice-skill[listen-local]`` 安装指令；
- 模型权重永不随包分发、不自动下载，路径必须由配置/环境显式给出。
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

from voice_skill.errors import MissingDependencyError
from voice_skill.policy.runlog import log as _log

SAMPLE_RATE = 16000

#: 第三方依赖（启动体检 `listen.asr.engine.missing_requirements` 读它）。
REQUIRES = ("sherpa_onnx",)


def _base_dir(cfg: dict) -> Path:
    raw = cfg.get("root") or os.environ.get("ZHIQIU_VOICE_LISTEN_MODEL_ROOT") or os.getcwd()
    return Path(str(raw)).expanduser()


def _path(p: str, base: Path) -> str:
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = base / path
    return str(path)


def _sherpa_lib_dir() -> Path | None:
    """不 import 就定位 sherpa_onnx 的 `lib/`（find_spec 只读元数据，不会拉起原生库）。"""
    try:
        spec = importlib.util.find_spec("sherpa_onnx")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.origin:
        return None
    lib = Path(spec.origin).parent / "lib"
    return lib if lib.is_dir() else None


def _loaded_onnxruntime_path() -> str | None:
    """取**当前进程里已加载**的 `onnxruntime.dll` 实际路径（只查句柄，不新增加载）。"""
    if sys.platform != "win32":
        return None
    try:
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
        k32.GetModuleHandleW.restype = ctypes.c_void_p
        k32.GetModuleFileNameW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint]
        k32.GetModuleFileNameW.restype = ctypes.c_uint
        handle = k32.GetModuleHandleW("onnxruntime.dll")
        if not handle:
            return None
        buf = ctypes.create_unicode_buffer(32768)
        n = k32.GetModuleFileNameW(handle, buf, len(buf))
        return buf.value if n else None
    except (OSError, AttributeError):
        return None


def preload_native() -> str | None:
    """Windows：按绝对路径先把 sherpa 自带的 `onnxruntime.dll` 锁进进程。

    返回实际加载路径（用于日志与排错）；非 Windows / 未安装 sherpa 返回 None。
    """
    if sys.platform != "win32":
        return None
    lib = _sherpa_lib_dir()
    if lib is None:
        return None
    try:
        os.add_dll_directory(str(lib))
    except OSError:
        pass  # 已被移除/权限不足：不影响后续按绝对路径加载
    dll = lib / "onnxruntime.dll"
    if dll.is_file():
        try:
            ctypes.WinDLL(str(dll))
        except OSError as e:  # 预载失败不抛：让 _load 走正常的报错路径
            _log(f"[asr] sherpa 自带 onnxruntime.dll 预载失败: {e}")
            return None
    return _loaded_onnxruntime_path()


#: 模块导入即预载（provider 模块总在 `import sherpa_onnx` 之前被导入）。
_NATIVE_DLL = preload_native()
if _NATIVE_DLL:
    _log(f"[asr] 已锁定 onnxruntime.dll = {_NATIVE_DLL}")


#: 模型「没给出有效标签」的占位：SenseVoice 静音时就是 `<|EMO_UNKNOWN|>`，
#: 它不等于用户情绪，一律按「没给」处理（返回 None）。
_TAG_UNKNOWN = {"EMO_UNKNOWN", "UNKNOWN", "NONE"}


def _clean_tag(raw) -> str | None:
    """`<|HAPPY|>` → `HAPPY`；未知/空/非字符串 → None（拿不到就置空，不猜）。"""
    if not isinstance(raw, str):
        return None
    tag = raw.strip()
    if tag.startswith("<|") and tag.endswith("|>"):
        tag = tag[2:-2].strip()
    if not tag or tag.upper() in _TAG_UNKNOWN:
        return None
    return tag


def _read_result(result) -> tuple[str, dict]:
    """从识别结果取 (文本, {"emotion", "event"})。

    只读模型自带字段，不额外调模型、不发网络请求；属性缺失或取值异常一律给 None。
    """
    try:
        text = getattr(result, "text", "") or ""
        return text, {"emotion": _clean_tag(getattr(result, "emotion", None)),
                      "event": _clean_tag(getattr(result, "event", None))}
    except Exception:  # 属性可能是异常抛出的 property：旁路信息失败不影响转写
        return "", {"emotion": None, "event": None}


def _dll_failure_message(err: BaseException) -> str:
    """「装了但加载不了」的报错：带出真错误 + 进程里实际绑定的 DLL 路径 + 该怎么办。"""
    actual = _loaded_onnxruntime_path()
    if actual and "sherpa_onnx" not in actual.lower():
        return (f"sherpa-onnx 已安装但原生库加载失败：{err}；"
                f"当前进程绑定的是 {actual}（不是 sherpa 自带的）——"
                "同名 DLL 顶替，重启服务后重试；本次预热失败，该档落回兜底链")
    return (f"sherpa-onnx 已安装但原生库加载失败：{err}；"
            f"当前 onnxruntime.dll = {actual or '（未能确定）'}；"
            "本次预热失败，该档落回兜底链")


class SenseVoiceProvider:
    name = "sensevoice"

    #: 能力声明（框架读取）：SenseVoice 是批处理模型，必须整段音频收完才能转写。
    STREAMING = False

    #: 预热经验耗时：本机实测模型加载 2.6s + 热身 0.1s。
    WARM_ETA_MS = 3000

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self._rec = None
        self._state = "warming"
        self._loaded_once = False
        # 并发进场会互相抢核，串行解码。
        self._lock = threading.Lock()

    def state(self) -> str:
        return self._state

    def _load(self):
        if importlib.util.find_spec("sherpa_onnx") is None:
            raise MissingDependencyError(
                "未安装 sherpa-onnx（可选依赖，SenseVoice 识别需要）："
                "pip install \"voice-skill[listen-local]\""
                "（或 pip install 'sherpa-onnx>=2.0.1'）；"
                "本次预热失败，该档落回兜底链（见 README 可选 extras 说明）"
            )
        for attempt in (1, 2):
            try:
                import sherpa_onnx
                break
            except ModuleNotFoundError as e:
                # 可选依赖缺失不许静默：把「缺什么、怎么装、会怎样」一次说清。
                raise MissingDependencyError(
                    "未安装 sherpa-onnx（可选依赖，SenseVoice 识别需要）："
                    "pip install \"voice-skill[listen-local]\""
                    "（或 pip install 'sherpa-onnx>=2.0.1'）；"
                    "本次预热失败，该档落回兜底链（见 README 可选 extras 说明）"
                ) from e
            except ImportError as e:
                # 包在、但原生库加载不了（同名 onnxruntime.dll 顶替）。间歇失败先重试一次。
                if attempt == 1:
                    time.sleep(0.3)
                    continue
                raise RuntimeError(_dll_failure_message(e)) from e
        base = _base_dir(self.cfg)
        t = time.time()
        self._rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=_path(self.cfg["model"], base),
            tokens=_path(self.cfg["tokens"], base),
            num_threads=int(self.cfg.get("num_threads", 4)),
            use_itn=bool(self.cfg.get("use_itn", True)),
            language=self.cfg.get("language", "zh"),
        )
        _log(f"[asr] sensevoice 模型已加载 {self.cfg['model']} 用时 {time.time() - t:.1f}s")

    def _decode(self, audio: np.ndarray):
        stream = self._rec.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio)
        self._rec.decode_stream(stream)
        return stream.result

    def warmup_sync(self):
        """同步预热（调用方负责放线程）；幂等。"""
        if self._loaded_once:
            return
        try:
            self._load()
            self._decode(np.zeros(SAMPLE_RATE // 2, dtype=np.float32))  # 0.5s 静音热身
            self._loaded_once = True
            self._state = "ready"
            _log("[asr] sensevoice 热身推理完成，asr ready")
        except Exception as e:
            self._state = "failed"
            _log(f"[asr] 预热失败: {type(e).__name__}: {e}")
            raise

    def transcribe_meta_sync(self, pcm: bytes, prompt: str | None = None
                             ) -> tuple[str, float | None, dict | None]:
        """返回 (文本, None, 元信息)。元信息 = 模型自带的情绪 / 音频事件标签。

        **加法接口**：既有 `transcribe_detail_sync` 的 (文本, avg_logprob) 契约原样保留，
        引擎按 `hasattr` 探测本方法；不支持元信息的 provider 压根没有它，调用方行为不变。
        SenseVoice 不吐 avg_logprob → 置信度闸自动关闭；prompt 不支持（收到即忽略）。
        """
        if self._state != "ready" or self._rec is None:
            raise RuntimeError("sensevoice 未 ready")
        audio = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        t = time.time()
        with self._lock:
            result = self._decode(audio)
        raw_text, meta = _read_result(result)
        text = (raw_text or "").strip()
        _log(f"[asr] {audio.size / SAMPLE_RATE:.1f}s -> {text!r} ({time.time() - t:.2f}s)")
        return text, None, meta

    def transcribe_detail_sync(self, pcm: bytes, prompt: str | None = None) -> tuple[str, float | None]:
        """既有契约不变：(文本, None)。元信息走 `transcribe_meta_sync`。"""
        text, logprob, _meta = self.transcribe_meta_sync(pcm, prompt=prompt)
        return text, logprob

    def transcribe_sync(self, pcm: bytes, prompt: str | None = None) -> str:
        return self.transcribe_detail_sync(pcm, prompt=prompt)[0]


def create(cfg: dict) -> SenseVoiceProvider:
    for key in ("model", "tokens"):
        if not cfg.get(key):
            raise ValueError(
                f"sensevoice 配置缺 {key}（模型权重不随包分发，不自动下载；"
                "请显式给绝对路径或 root/ZHIQIU_VOICE_LISTEN_MODEL_ROOT）")
    return SenseVoiceProvider(cfg)