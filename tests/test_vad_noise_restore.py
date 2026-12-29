"""「播完还原」：外放回声把噪声基线顶高，AI 一停就拉回播放前快照。

移植自 host-app ``vad/tests/test_noise_restore.py``（2026-12-26），仅改 import。
"""
import numpy as np
import pytest

from voice_skill.listen.vad import create

FRAME = 320  # 20ms @16k


def frame_at(rms: float):
    """构造一帧目标 RMS 的方波（RMS 可精确算，便于断言 EMA 变化量）。"""
    amp = rms * 32767.0
    return np.where(np.arange(FRAME) % 2 == 0, amp, -amp).astype(np.int16)


@pytest.fixture()
def vad():
    return create({"provider": "energy", "providers": {"energy": {}}})


def test_restore_pulls_back_to_snapshot(vad):
    before = vad.noise
    vad.set_playback(True)
    vad.noise = before * 3.0
    vad.set_playback(False)
    assert vad.noise == pytest.approx(before)


def test_restore_emits_trace(vad):
    events = []
    vad.set_trace(lambda kind, **f: events.append((kind, f)))
    vad.set_playback(True)
    vad.noise = 0.03
    vad.set_playback(False)
    kinds = [k for k, _ in events]
    assert "noise_restore" in kinds
    _, fields = next((k, f) for k, f in events if k == "noise_restore")
    assert fields["before"] == pytest.approx(0.03)
    assert fields["after"] == pytest.approx(0.006)


def test_no_restore_without_playback(vad):
    vad.noise = 0.02
    vad.set_playback(False)
    assert vad.noise == pytest.approx(0.02)


def test_repeated_playback_true_keeps_first_snapshot(vad):
    vad.set_playback(True)
    vad.noise = 0.02
    vad.set_playback(True)
    vad.noise = 0.03
    vad.set_playback(False)
    assert vad.noise == pytest.approx(0.006)


def test_fast_up_after_restore(vad):
    vad.set_playback(True)
    vad.set_playback(False)
    vad.push(frame_at(0.010))
    assert vad.noise > 0.0063


def test_near_threshold_quiet_speech_not_absorbed():
    vad = create({"provider": "energy", "providers": {"energy": {"thr_idle": 0.0035}}})
    for _ in range(200):
        vad.push(frame_at(0.0))
    floor = vad.noise
    for _ in range(50):
        vad.push(frame_at(0.0031))
    assert vad.noise == pytest.approx(floor)


def test_fast_up_window_expires(vad):
    vad.set_playback(True)
    vad.set_playback(False)
    for _ in range(vad.fast_up_frames):
        vad.push(frame_at(0.010))
    settled = vad.noise
    vad.push(frame_at(0.010))
    assert vad.noise == pytest.approx(
        settled * vad.ema["down"] + 0.010 * vad.ema["up"], rel=1e-4)