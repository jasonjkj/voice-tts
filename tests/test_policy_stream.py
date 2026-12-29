"""policy/stream_policy 单测：能力 × 策略 → 裁决。

移植自 host-app ``common/tests/test_stream_policy.py``（2026-12-26），仅改 import。
"""
from __future__ import annotations

import pytest

from voice_skill.policy.stream_policy import (
    Capability, Policy, Resolution, describe_capability, detect_capability,
    parse_policy, resolve_stream,
)


@pytest.mark.parametrize("raw,expect", [
    (None, Policy.AUTO),
    ("", Policy.AUTO),
    ("auto", Policy.AUTO),
    ("AUTO", Policy.AUTO),
    ("on", Policy.ON),
    ("off", Policy.OFF),
    (True, Policy.ON),
    (False, Policy.OFF),
    ("true", Policy.ON),
    ("false", Policy.OFF),
    (1, Policy.ON),
    (0, Policy.OFF),
    ("yes", Policy.ON),
    ("no", Policy.OFF),
    ("想不出来的值", Policy.AUTO),
])
def test_parse_policy_table(raw, expect):
    assert parse_policy(raw) is expect


def test_default_policy_is_auto_so_streaming_is_opt_out_not_opt_in():
    assert parse_policy(None) is Policy.AUTO
    assert parse_policy({}.get("stream")) is Policy.AUTO


class _ByAttr:
    STREAMING = True


class _ByAttrFalse:
    STREAMING = False


class _ByMethod:
    def streaming_capable(self) -> bool:
        return True


class _ByLegacy:
    def can_stream(self) -> bool:
        return True


class _Nothing:
    pass


class _Broken:
    def streaming_capable(self):
        raise RuntimeError("boom")


def test_detect_capability_prefers_declarative_attribute():
    assert detect_capability(_ByAttr()) is Capability.STREAM
    assert detect_capability(_ByAttrFalse()) is Capability.WHOLE


def test_detect_capability_supports_three_declaration_styles():
    assert detect_capability(_ByMethod()) is Capability.STREAM
    assert detect_capability(_ByLegacy()) is Capability.STREAM


def test_detect_capability_unknown_and_broken_are_safe():
    assert detect_capability(_Nothing()) is Capability.UNKNOWN
    assert detect_capability(_Broken()) is Capability.WHOLE
    assert detect_capability(None) is Capability.UNKNOWN


class _Dynamic:
    STREAMING = None

    def __init__(self, on: bool):
        self._on = on

    def streaming_capable(self) -> bool:
        return self._on


def test_STREAMING_none_means_ask_the_method_not_absent():
    assert detect_capability(_Dynamic(True)) is Capability.STREAM
    assert detect_capability(_Dynamic(False)) is Capability.WHOLE
    assert detect_capability(_ByAttrFalse()) is Capability.WHOLE


def test_false_attribute_wins_over_method():
    class Both:
        STREAMING = False

        def streaming_capable(self):
            return True

    assert detect_capability(Both()) is Capability.WHOLE


def test_dynamic_capability_switchable_without_touching_code():
    assert resolve_stream({"stream": "auto"}, _Dynamic(True)).use_stream is True
    assert resolve_stream({"stream": "auto"}, _Dynamic(False)).use_stream is False


def test_describe_capability_reports_how_it_was_declared():
    d = describe_capability(_ByAttr())
    assert d["streaming"] is True and d["declared_by"] == "STREAMING"
    d = describe_capability(_ByMethod())
    assert d["declared_by"] == "streaming_capable()"
    d = describe_capability(_ByLegacy())
    assert d["declared_by"] == "can_stream() (legacy)"


def test_auto_uses_streaming_when_capable():
    r = resolve_stream({"stream": "auto"}, _ByAttr())
    assert r.use_stream is True
    assert r.policy is Policy.AUTO and r.capability is Capability.STREAM
    assert r.mismatch is False


def test_auto_falls_back_silently_when_incapable():
    r = resolve_stream({"stream": "auto"}, _ByAttrFalse())
    assert r.use_stream is False
    assert r.mismatch is False
    assert "无流式能力" in r.reason


def test_missing_stream_key_behaves_like_auto():
    assert resolve_stream({}, _ByAttr()).use_stream is True
    assert resolve_stream(None, _ByAttr()).use_stream is True


def test_off_forces_whole_even_when_capable():
    r = resolve_stream({"stream": "off"}, _ByAttr())
    assert r.use_stream is False
    assert r.policy is Policy.OFF
    assert "off" in r.reason


def test_on_with_capable_uses_streaming():
    r = resolve_stream({"stream": "on"}, _ByAttr())
    assert r.use_stream is True and r.mismatch is False


def test_on_without_capability_degrades_and_flags_mismatch():
    r = resolve_stream({"stream": "on"}, _ByAttrFalse())
    assert r.use_stream is False
    assert r.mismatch is True
    assert "未实现流式" in r.reason


def test_legacy_true_false_still_work():
    assert resolve_stream({"stream": True}, _ByAttr()).use_stream is True
    r = resolve_stream({"stream": False}, _ByAttr())
    assert r.use_stream is False and r.mismatch is False


def test_policy_and_capability_are_independent_concepts():
    prov = _ByAttr()
    assert resolve_stream({"stream": "auto"}, prov).use_stream is True
    assert resolve_stream({"stream": "off"}, prov).use_stream is False
    assert resolve_stream({"stream": "on"}, prov).use_stream is True


def test_resolution_is_serializable_for_health():
    r = resolve_stream({"stream": "on"}, _ByAttrFalse())
    d = r.as_dict()
    assert set(d) == {"use_stream", "capability", "policy", "reason", "mismatch"}
    assert isinstance(d["use_stream"], bool)
    assert isinstance(d["reason"], str)
    assert "api_key" not in str(d).lower()
    assert isinstance(r, Resolution)