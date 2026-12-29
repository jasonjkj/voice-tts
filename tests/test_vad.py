"""vad 单测：事件序列 / 静音反面 / 低噪反面 / 基线跟随 / preroll /
silence_ms / max_utterance / barge_guard 双面 / 参数单源 / trace。

移植自 host-app ``vad/tests/test_vad.py``（2026-12-26），仅改 import 路径。
"""
import numpy as np
import pytest

from voice_skill.listen.vad import create
from voice_skill.listen.vad.params import resolve_params

FRAME = 320  # 20ms @16k


def sine(n, amp=0.2):
    t = np.arange(n) / 16000.0
    return (amp * np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)


def silence(n):
    return np.zeros(n, dtype=np.int16)


def feed(vad, samples, guard=False):
    out = []
    for pos in range(0, len(samples), FRAME):
        out.append(vad.push(samples[pos:pos + FRAME], barge_guard=guard))
    return out


@pytest.fixture()
def vad():
    return create({"provider": "energy", "providers": {"energy": {}}})


def test_sine_produces_start_end(vad):
    feed(vad, silence(20 * FRAME))
    r = feed(vad, sine(20 * FRAME))
    assert any(e == "start" for e, _ in r)
    r = feed(vad, silence(40 * FRAME))
    assert any(e == "end" for e, _ in r)
    pcm = next(p for _, p in r if p is not None)
    assert pcm.size > 0


def test_pure_silence_stays_idle(vad):
    r = feed(vad, silence(100 * FRAME))
    assert all(e == "idle" for e, _ in r)


def test_low_white_noise_no_trigger(vad):
    rng = np.random.default_rng(3)
    noise = (rng.standard_normal(80 * FRAME) * 0.001 * 32767).astype(np.int16)
    r = feed(vad, noise)
    assert all(e == "idle" for e, _ in r)


def test_noise_baseline_follows_slowly(vad):
    before = vad.noise
    rng = np.random.default_rng(11)
    loud_noise = (rng.standard_normal(400 * FRAME) * 0.010 * 32767).astype(np.int16)
    feed(vad, loud_noise)
    assert vad.noise > before
    assert vad.noise <= 0.05  # cap


def test_preroll_keeps_head(vad):
    head = sine(15 * FRAME, amp=0.005)  # 低于阈值的句首气息段
    feed(vad, head)
    r = feed(vad, sine(10 * FRAME))
    assert any(e == "start" for e, _ in r)
    r = feed(vad, silence(40 * FRAME))
    pcm = next(p for _, p in r if p is not None)
    assert pcm.size >= (15 + 10) * FRAME


def test_silence_ms_controls_end(vad):
    feed(vad, sine(20 * FRAME))
    short = feed(vad, silence(20 * FRAME))  # 400ms < 600ms → 未判停
    assert all(e in ("speech", "idle") or e == "start" for e, _ in short)
    assert not any(e == "end" for e, _ in short)
    more = feed(vad, silence(20 * FRAME))   # 累计 800ms → 判停
    assert any(e == "end" for e, _ in more)


def test_max_utterance_force_cut(vad):
    r = feed(vad, sine(21 * 50 * FRAME))  # 21s > 20s 上限
    assert any(e == "end" for e, _ in r)


@pytest.mark.parametrize("guard,expect_start", [(False, True), (True, False)])
def test_barge_guard_threshold_double_sided(vad, guard, expect_start):
    feed(vad, silence(200 * FRAME), guard=guard)
    r = feed(vad, sine(20 * FRAME, amp=0.012), guard=guard)
    assert any(e == "start" for e, _ in r) == expect_start


def test_unknown_provider_fails_closed():
    with pytest.raises(ValueError, match="nope"):
        create({"provider": "nope", "providers": {"energy": {}}})


def test_flush_returns_partial(vad):
    feed(vad, sine(20 * FRAME))
    pcm = vad.flush()
    assert pcm is not None and pcm.size > 0
    assert vad.flush() is None


def test_short_noise_burst_no_start():
    vad = create({"provider": "energy", "providers": {"energy": {"min_speech_ms": 240}}})
    feed(vad, silence(200 * FRAME))
    r = feed(vad, sine(5 * FRAME))
    assert not any(e == "start" for e, _ in r)
    vad.reset()
    feed(vad, silence(200 * FRAME))
    r = feed(vad, sine(15 * FRAME))
    assert any(e == "start" for e, _ in r)


def test_guard_confirm_window_double_sided():
    vad = create({"provider": "energy", "providers": {"energy": {
        "min_speech_ms": 240, "guard_min_speech_ms": 500}}})
    feed(vad, silence(200 * FRAME), guard=True)
    r = feed(vad, sine(20 * FRAME), guard=True)
    assert not any(e == "start" for e, _ in r)
    r = feed(vad, sine(10 * FRAME), guard=True)
    assert any(e == "start" for e, _ in r)


def test_soft_guard_short_window():
    cfg = {"provider": "energy", "providers": {"energy": {
        "min_speech_ms": 240, "guard_min_speech_ms": 500}}}
    vad_soft = create(cfg)
    feed(vad_soft, silence(200 * FRAME), guard="soft")
    r = feed(vad_soft, sine(15 * FRAME), guard="soft")
    assert any(e == "start" for e, _ in r)

    vad_hard = create(cfg)
    feed(vad_hard, silence(200 * FRAME), guard="hard")
    r = feed(vad_hard, sine(15 * FRAME), guard="hard")
    assert not any(e == "start" for e, _ in r)


def test_preroll_covers_guard_window():
    vad = create({"provider": "energy", "providers": {"energy": {
        "preroll_ms": 300, "guard_min_speech_ms": 500}}})
    assert vad.preroll_frames >= 25
    feed(vad, silence(200 * FRAME), guard="hard")
    feed(vad, sine(25 * FRAME), guard="hard")
    r = feed(vad, silence(40 * FRAME), guard="hard")
    pcm = next((p for e, p in r if e == "end"), None)
    assert pcm is not None and pcm.size >= (25 + 25) * FRAME


# ------------------------------------------------- 参数单源
def test_resolve_params_priority_and_source_labels():
    entry = {"silence_ms": 300, "noise_ema": {"up": 0.05}}
    section = {"silence_ms": 450, "preroll_ms": 300,
               "noise_ema": {"up": 0.02, "down": 0.90}}
    r = resolve_params(entry, section)
    assert r.values["silence_ms"] == 300 and r.sources["silence_ms"] == "entry"
    assert r.values["preroll_ms"] == 300 and r.sources["preroll_ms"] == "config"
    assert r.values["noise_ema"]["up"] == 0.05 and r.sources["noise_ema.up"] == "entry"
    assert r.values["noise_ema"]["down"] == 0.90 and r.sources["noise_ema.down"] == "config"
    assert r.sources["noise_ema.cap"] == "fallback"
    assert "barge_guard" not in r.values


def test_no_config_path_keeps_effective_values():
    vad = create()
    assert (vad.preroll_frames, vad.min_speech_frames,
            vad.guard_min_speech_frames, vad.silence_frames) == (25, 3, 25, 30)
    assert (vad.thr_idle, vad.thr_guard) == (0.007, 0.010)
    assert vad.resolved.sources["silence_ms"] == "fallback"


def test_configured_path_keeps_effective_values():
    cfg = {"frame_ms": 20, "preroll_ms": 300, "min_speech_ms": 240,
           "guard_min_speech_ms": 350, "silence_ms": 450, "max_utterance_s": 12,
           "endpoint_min_ms": 500, "endpoint_max_ms": 3000,
           "thr_idle": 0.007, "thr_barge_guard": 0.010,
           "noise_ema": {"up": 0.02, "down": 0.98, "cap": 0.05}}
    vad = create({"provider": "energy", "providers": {"energy": cfg}})
    assert (vad.preroll_frames, vad.min_speech_frames,
            vad.guard_min_speech_frames, vad.silence_frames) == (17, 12, 17, 22)
    assert vad.resolved.fallback_keys() == []


def test_missing_keys_fall_back_with_single_warning():
    r = resolve_params(None, {"frame_ms": 20})
    assert r.sources["frame_ms"] == "config"
    assert r.sources["min_speech_ms"] == "fallback"
    msg = r.warning()
    assert msg is not None and "min_speech_ms" in msg and "\n" not in msg


# ------------------------------------------------- 观测（事件级 trace）
def test_trace_heartbeat_and_events():
    vad = create()
    events = []
    vad.set_trace(lambda kind, **f: events.append((kind, f)))
    frames = 60
    for _ in range(frames):
        vad.push(np.zeros(FRAME, dtype=np.int16))
    assert [k for k, _ in events].count("hb") == 1, "1.2s 内必须恰好一条心跳"
    hb = next(f for k, f in events if k == "hb")
    assert {"rms", "noise", "thr", "mode", "active"} <= set(hb)

    loud = np.ones(FRAME, dtype=np.int16) * 12000
    for _ in range(5):
        vad.push(loud)
    assert any(k == "start" for k, _ in events), "起句必须打点"
    for _ in range(60):
        vad.push(np.zeros(FRAME, dtype=np.int16))
    assert any(k == "end" for k, _ in events), "收句必须打点"


def test_trace_absent_keeps_behavior():
    vad = create()
    assert vad._trace is None
    r = feed(vad, silence(10 * FRAME))
    assert all(e == "idle" for e, _ in r)