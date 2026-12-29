"""判停双窗口单测：VAD 只管物理量，语义判据由外部注入。

移植自 host-app ``vad/tests/test_endpoint_window.py``（2026-12-26），仅改 import。
"""
import numpy as np

from voice_skill.listen.vad import create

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


def _make(**over):
    cfg = {"endpoint_min_ms": 500, "endpoint_max_ms": 3000, "silence_ms": 800}
    cfg.update(over)
    return create({"provider": "energy", "providers": {"energy": cfg}})


def _end_index(result):
    return next((i for i, (e, _) in enumerate(result) if e == "end"), None)


def test_judge_true_ends_at_min_window():
    vad = _make()
    vad.set_endpoint_judge(lambda: True)
    feed(vad, silence(200 * FRAME))
    feed(vad, sine(20 * FRAME))
    r = feed(vad, silence(30 * FRAME))
    assert _end_index(r) == 24


def test_judge_false_holds_until_max_window():
    vad = _make()
    vad.set_endpoint_judge(lambda: False)
    feed(vad, silence(200 * FRAME))
    feed(vad, sine(20 * FRAME))
    r = feed(vad, silence(100 * FRAME))
    assert _end_index(r) is None
    r = feed(vad, silence(60 * FRAME))
    assert _end_index(r) is not None


def test_judge_exception_degrades_to_min_window():
    def boom():
        raise RuntimeError("judge bug")

    vad = _make()
    vad.set_endpoint_judge(boom)
    feed(vad, silence(200 * FRAME))
    feed(vad, sine(20 * FRAME))
    r = feed(vad, silence(30 * FRAME))
    assert _end_index(r) == 24


def test_judge_without_information_falls_back_to_silence_ms():
    vad = _make()
    vad.set_endpoint_judge(lambda: None)
    feed(vad, silence(200 * FRAME))
    feed(vad, sine(20 * FRAME))
    r = feed(vad, silence(30 * FRAME))
    assert _end_index(r) is None
    r = feed(vad, silence(10 * FRAME))
    assert _end_index(r) == 9


def test_no_judge_keeps_silence_ms_window():
    vad = _make()
    feed(vad, silence(200 * FRAME))
    feed(vad, sine(20 * FRAME))
    r = feed(vad, silence(30 * FRAME))
    assert _end_index(r) is None
    r = feed(vad, silence(10 * FRAME))
    assert _end_index(r) == 9


def test_guard_mode_ignores_double_window():
    vad = _make()
    vad.set_endpoint_judge(lambda: True)
    feed(vad, silence(200 * FRAME), guard="soft")
    feed(vad, sine(20 * FRAME), guard="soft")
    r = feed(vad, silence(30 * FRAME), guard="soft")
    assert _end_index(r) is None
    r = feed(vad, silence(10 * FRAME), guard="soft")
    assert _end_index(r) == 9


def test_trace_records_reason_and_hold():
    vad = _make()
    events = []
    vad.set_trace(lambda kind, **f: events.append((kind, f)))
    calls = {"n": 0}

    def judge():
        calls["n"] += 1
        return False

    vad.set_endpoint_judge(judge)
    feed(vad, sine(20 * FRAME))
    feed(vad, silence(40 * FRAME))
    kinds = [k for k, _ in events]
    assert kinds.count("hold") == 1, "同一句只打一条 hold，不逐帧刷屏"
    hold = next(f for k, f in events if k == "hold")
    assert {"silence_ms", "max_ms"} <= set(hold)
    feed(vad, silence(120 * FRAME))
    end = next(f for k, f in events if k == "end")
    assert end["by"] == "max"


def test_endpoint_reset_between_utterances():
    vad = _make()
    events = []
    vad.set_trace(lambda kind, **f: events.append((kind, f)))
    vad.set_endpoint_judge(lambda: False)
    for _ in range(2):
        feed(vad, sine(20 * FRAME))
        feed(vad, silence(160 * FRAME))
    assert [k for k, _ in events].count("hold") == 2