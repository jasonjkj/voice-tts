"""运行期日志的统一落点：控制台 + 可选滚动文件。

移植自 host-app ``common/runlog.py``（2026-12-26），差异：
- 不再硬编码 ``.local/logs/voice.log``：``setup(log_dir=None)`` 默认只装控制台；
  要落盘时显式传目录，或设置环境变量 ``ZHIQIU_VOICE_LOG_FILE`` 指定完整文件路径。
- 其余契约不变：同一 logger（``voice_skill``）、重启只追加不清空、按大小滚动、
  ``warn`` 控制台走 stderr 且同时进文件、``log`` / ``warn`` 薄函数供移植代码直接调用。
"""
from __future__ import annotations

import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

#: 文件名固定：看日志的人不用猜本次是哪个端口/哪次构建。
FILENAME = "voice.log"
#: 单文件上限 10MB、保留 5 份（≈ 60MB 封顶），够排一次完整故障又不撑爆磁盘。
MAX_BYTES = 10 * 1024 * 1024
BACKUPS = 5

#: 环境变量：不传 log_dir 时用它指定完整日志文件路径（未设置 = 只控制台）。
LOG_FILE_ENV = "ZHIQIU_VOICE_LOG_FILE"

_LOGGER_NAME = "voice_skill"
_FMT = logging.Formatter("%(asctime)s.%(msecs)03d %(message)s", "%H:%M:%S")

_logger = logging.getLogger(_LOGGER_NAME)
#: 警告专用：控制台保持既有 stderr 裸行，同时写进日志文件（不进 stdout 副本）。
_warn_logger = logging.getLogger(_LOGGER_NAME + ".warn")
_file_path: Path | None = None


class _StdoutHandler(logging.StreamHandler):
    """始终写**当前** `sys.stdout`（不在创建时绑死）。

    这样启动脚本重定向、pytest `capsys` 都还能抓到控制台输出；日志文件另走
    RotatingFileHandler，两者互不影响。
    """

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, _value):   # StreamHandler.__init__ 会赋值，忽略即可
        pass


def _ensure_console() -> None:
    """控制台 handler 只装一次（保留脚本重定向到 .log 的既有用法）。"""
    if _logger.handlers:
        return
    _logger.setLevel(logging.INFO)
    _logger.propagate = False
    sh = _StdoutHandler()
    sh.setFormatter(_FMT)
    _logger.addHandler(sh)


def _resolve_log_path(log_dir: Path | str | None) -> Path | None:
    """落盘路径：显式 log_dir（目录 + voice.log）优先；否则看 ZHIQIU_VOICE_LOG_FILE。"""
    if log_dir is not None:
        return Path(log_dir).expanduser() / FILENAME
    env_file = os.environ.get(LOG_FILE_ENV, "").strip()
    if env_file:
        return Path(env_file).expanduser()
    return None


def setup(log_dir: Path | str | None = None, *,
          max_bytes: int = MAX_BYTES, backups: int = BACKUPS) -> Path | None:
    """装好日志落点（幂等）。`log_dir=None` 且未设置 ZHIQIU_VOICE_LOG_FILE = 只控制台。

    同一路径重复调用不重复挂 handler，也不会清空文件 —— 这正是「重启不丢现场」。
    返回实际日志文件路径（只落控制台时为 None）。
    """
    _ensure_console()
    path = _resolve_log_path(log_dir)
    if path is None:
        return None

    if _file_path == path and any(isinstance(h, RotatingFileHandler)
                                  for h in _logger.handlers):
        return path

    # 换目录（或首次）：摘掉旧的文件 handler，避免一份日志写两处。
    for h in list(_logger.handlers):
        if isinstance(h, RotatingFileHandler):
            _logger.removeHandler(h)
            h.close()
    for h in list(_warn_logger.handlers):
        _warn_logger.removeHandler(h)
        h.close()

    path.parent.mkdir(parents=True, exist_ok=True)
    fh = RotatingFileHandler(path, maxBytes=max_bytes, backupCount=backups,
                             encoding="utf-8")
    fh.setFormatter(_FMT)
    _logger.addHandler(fh)
    # 警告同一份文件（同一 handler 实例可挂多个 logger），控制台仍走 stderr。
    _warn_logger.setLevel(logging.INFO)
    _warn_logger.propagate = False
    _warn_logger.addHandler(fh)
    globals()["_file_path"] = path

    # 重启边界：这条每进程一条，读日志的人据此知道上下文从哪开始。
    _logger.info("=== 进程启动 pid=%d  日志 %s（上限 %dMB × %d 份，追加写）===",
                 os.getpid(), path, max_bytes // (1024 * 1024), backups)
    return path


def log(*a) -> None:
    """写一行运行期日志（各域 `_log` 的统一实现）。"""
    _ensure_console()
    _logger.info("%s", " ".join(str(x) for x in a))


def warn(*a) -> None:
    """警告一行：控制台保持既有 `stderr` 裸行，同时写进日志文件。

    `setup()` 之前（还没定落点）只打 stderr，不炸。
    """
    msg = " ".join(str(x) for x in a)
    print(msg, file=sys.stderr, flush=True)
    if _file_path is not None:
        _warn_logger.warning("%s", msg)