"""Paradee 本地 TTS provider（可选档；常驻 py3.12 worker，stdio 行式 JSON）。

模型只有 8MB、中英混读、离线；宿主 3.13 与 Paradee 依赖（misaki/espeak）的 3.12
环境隔离，worker 首次加载约 1.2s，之后每句约 50ms。输出 pcm16 / 24k / mono，
复用现役火山 pcm 下行播放路径，客户端无需改。
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import queue
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).resolve().parents[1] / "workers" / "paradee_worker.py"


def _base_dir() -> Path:
    """相对路径基准：VOICE_HOME > 当前工作目录（不绑包内目录）。"""
    home = os.environ.get("VOICE_HOME")
    return Path(home).expanduser() if home else Path.cwd()


def _abs(p: str) -> str:
    path = Path(p).expanduser()
    if not path.is_absolute():
        path = _base_dir() / path
    return str(path)


class ParadeeProvider:
    name = "paradee"

    STREAMING = False
    EMOTION = False
    SPEAKER = False
    SECTION = False
    MIME = "audio/pcm;rate=24000;bits=16;ch=1"
    REQUIRES = ()

    def __init__(self, cfg: dict):
        self.model_dir = _abs(str(cfg.get("model_dir", ".local/models/paradee")))
        self.venv_python = _abs(str(cfg.get("venv_python", ".local/paradee-venv/bin/python")))
        self.voice = str(cfg.get("voice", "zh"))
        self.timeout_s = float(cfg.get("timeout_s", 10))
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._seq = 0
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._stderr_tail: deque[str] = deque(maxlen=50)
        self._readers: list[threading.Thread] = []

    @staticmethod
    def _pump(stream, sink, on_eof=None) -> None:
        """后台把子进程输出搬进内存，避免 PIPE 写满导致子进程卡死。"""
        try:
            for line in stream:
                sink(line)
        except Exception:
            pass
        finally:
            if on_eof is not None:
                on_eof()

    def _stderr_text(self) -> str:
        return " | ".join(self._stderr_tail)[-800:]

    def _kill_proc(self, proc: subprocess.Popen | None) -> None:
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    proc.kill()
        except Exception:
            pass
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if pipe is not None:
                    pipe.close()
            except Exception:
                pass

    def _fail(self, msg: str):
        proc = self._proc
        detail = self._stderr_text()
        self._proc = None
        self._kill_proc(proc)
        self._readers = []
        raise RuntimeError(msg + (f"；stderr: {detail}" if detail else ""))

    def _ensure_worker(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        if not Path(self.venv_python).exists():
            raise RuntimeError(
                f"paradee venv 不存在: {self.venv_python}"
                "（需 uv venv --python 3.12 .local/paradee-venv 并安装依赖）")
        env = {**os.environ, "PARADEE_ZH_EN_BACKEND": "espeak"}
        q: queue.Queue[str | None] = queue.Queue()
        tail: deque[str] = deque(maxlen=50)
        self._lines, self._stderr_tail = q, tail
        try:
            proc = subprocess.Popen(
                [self.venv_python, str(WORKER), "--model-dir", self.model_dir,
                 "--voice", self.voice],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                text=True, bufsize=1, env=env)
            self._proc = proc
            if proc.stdout is None or proc.stderr is None:
                self._fail("paradee worker 管道不可用")
            self._readers = []
            stdout_pump = threading.Thread(
                target=self._pump, args=(proc.stdout, q.put, lambda: q.put(None)),
                daemon=True)
            stderr_pump = threading.Thread(
                target=self._pump, args=(proc.stderr, tail.append), daemon=True)
            for t in (stdout_pump, stderr_pump):
                t.start()
                self._readers.append(t)
            deadline = time.monotonic() + self.timeout_s
            ready = None
            last = ""
            for _ in range(50):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"paradee worker {self.timeout_s:g}s 未响应")
                last = self._read_line(remaining)
                try:
                    obj = json.loads(last)
                except json.JSONDecodeError:
                    continue
                if obj.get("type") == "ready":
                    ready = obj
                    break
            if ready is None:
                self._fail(f"paradee worker 未就绪（末行={last[:200]!r}）")
        except RuntimeError:
            self._kill()
            raise
        except Exception as e:
            self._fail(f"paradee worker 启动失败: {type(e).__name__}: {e}")

    def _read_line(self, timeout: float) -> str:
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty as e:
            raise TimeoutError(f"paradee worker {timeout:g}s 未响应") from e
        if line is None:
            raise RuntimeError("paradee worker 已退出（stdout EOF）")
        return line.strip()

    def _kill(self):
        proc, self._proc = self._proc, None
        self._kill_proc(proc)
        self._readers = []

    def _roundtrip(self, text: str) -> bytes:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError("paradee worker 未启动")
        self._seq += 1
        req = {"id": self._seq, "text": text, "voice": self.voice}
        proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        deadline = time.monotonic() + self.timeout_s
        payload = None
        for _ in range(50):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"paradee worker {self.timeout_s:g}s 未响应")
            line = self._read_line(remaining)
            try:
                payload = json.loads(line)
                break
            except json.JSONDecodeError:
                continue
        if payload is None:
            raise RuntimeError("paradee worker 返回过多非 JSON 行")
        if not payload.get("ok"):
            raise RuntimeError(payload.get("error") or "未知错误")
        return base64.b64decode(payload.get("pcm") or "")

    def synthesize_sync(self, text: str, cache_dir=None) -> bytes:
        if not (text or "").strip():
            return b""
        with self._lock:
            last: Exception = RuntimeError("未启动")
            detail = ""
            for _attempt in (1, 2):
                try:
                    self._ensure_worker()
                    return self._roundtrip(text)
                except Exception as e:
                    last = e
                    detail = self._stderr_text()
                    self._kill()
            raise RuntimeError(
                f"paradee 合成失败: {type(last).__name__}: {last}"
                + (f"；stderr: {detail}" if detail else "")) from last

    def _close_sync(self):
        with self._lock:
            self._kill()

    async def close(self):
        await asyncio.to_thread(self._close_sync)


def create(cfg: dict) -> ParadeeProvider:
    return ParadeeProvider(cfg)
