"""运行期日志落盘契约：控制台 + 可选滚动文件。

移植自 host-app ``common/tests/test_runlog.py``（2026-12-26），并新增
``ZHIQIU_VOICE_LOG_FILE`` 环境变量落点测试。
"""
import logging

import pytest

from voice_skill.policy import runlog


@pytest.fixture(autouse=True)
def _no_env_log_file(monkeypatch):
    monkeypatch.delenv(runlog.LOG_FILE_ENV, raising=False)


def _read(path):
    return path.read_text(encoding="utf-8")


def test_log_lands_in_file(tmp_path):
    path = runlog.setup(tmp_path)
    runlog.log("[test] hello", 42)
    text = _read(path)
    assert "[test] hello 42" in text
    assert path.name == "voice.log"


def test_restart_appends_not_truncates(tmp_path):
    path = runlog.setup(tmp_path)
    runlog.log("[test] 第一轮")
    assert runlog.setup(tmp_path) == path
    runlog.log("[test] 第二轮")
    text = _read(path)
    assert "第一轮" in text and "第二轮" in text


def test_setup_is_idempotent_no_duplicate_handlers(tmp_path):
    runlog.setup(tmp_path)
    runlog.setup(tmp_path)
    runlog.log("[test] once")
    assert _read(tmp_path / runlog.FILENAME).count("[test] once") == 1


def test_rotates_by_size(tmp_path):
    path = runlog.setup(tmp_path, max_bytes=256, backups=2)
    for i in range(40):
        runlog.log(f"[test] 滚动行 {i:03d}", "x" * 20)
    assert path.exists()
    assert (tmp_path / (runlog.FILENAME + ".1")).exists()


def test_startup_boundary_is_logged_once_per_setup(tmp_path):
    path = runlog.setup(tmp_path)
    text = _read(path)
    assert "进程启动" in text
    assert text.count("进程启动") == 1


def test_warning_lands_in_file_too(tmp_path, capsys):
    path = runlog.setup(tmp_path)
    runlog.warn("WARN env: 冲突示例")
    assert "WARN env: 冲突示例" in capsys.readouterr().err
    assert "WARN env: 冲突示例" in _read(path)


def test_console_only_without_dir():
    assert runlog.setup(None) is None
    runlog.log("[test] console only")
    assert isinstance(runlog._logger, logging.Logger)


def test_env_log_file_sets_file_destination(tmp_path, monkeypatch):
    target = tmp_path / "custom" / "voice-run.log"
    monkeypatch.setenv(runlog.LOG_FILE_ENV, str(target))
    assert runlog.setup() == target
    runlog.log("[test] env hello")
    text = _read(target)
    assert "[test] env hello" in text
    assert "进程启动" in text


def test_explicit_dir_wins_over_env(tmp_path, monkeypatch):
    other = tmp_path / "env.log"
    monkeypatch.setenv(runlog.LOG_FILE_ENV, str(other))
    path = runlog.setup(tmp_path / "dir")
    assert path == tmp_path / "dir" / runlog.FILENAME
    assert not other.exists()