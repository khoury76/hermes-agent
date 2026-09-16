"""Invariant tests: the compression.hygiene_threshold_pct knob drives the hygiene plan threshold.

Behavior contract: ``GatewayTurnMixin._hmwa_hygiene_read_config`` reads
``compression.hygiene_threshold_pct`` from the gateway config; valid values
(float or numeric string) are clamped to [0.1, 0.95] and set on
``hs.threshold_pct`` (which ``_hmwa_hygiene_plan`` consumes as
``int(context_length * hs.threshold_pct)``); absent, non-numeric, or
non-finite values keep the 0.85 default.
"""

from types import SimpleNamespace

import pytest

from gateway.run_turn import GatewayTurnMixin


def _make_hs(threshold_pct=0.85):
    # Mirrors the defaults in _hmwa_hygiene_settings.
    return SimpleNamespace(
        model="anthropic/claude-sonnet-4.6",
        threshold_pct=threshold_pct,
        compression_enabled=True,
        hard_msg_limit=5000,
        timeout_seconds=30.0,
        total_ceiling_seconds=600.0,
        max_turn_hold_seconds=10.0,
        failure_cooldown_seconds=300.0,
        config_context_length=None,
        provider=None,
        base_url=None,
        api_key=None,
        data={},
    )


def _read(hs, compression_cfg):
    data = {"model": {}, "compression": compression_cfg}
    GatewayTurnMixin._hmwa_hygiene_read_config(hs, data)
    return hs.threshold_pct


def test_threshold_knob_parses_and_drives_plan_threshold():
    # 0.7 of a 200k context = 140k-token compress threshold: the config value,
    # not the hardcoded default, must reach hs.threshold_pct.
    assert _read(_make_hs(), {"enabled": True, "hygiene_threshold_pct": 0.7}) == 0.7


def test_threshold_knob_accepts_numeric_string():
    assert _read(_make_hs(), {"hygiene_threshold_pct": "0.9"}) == pytest.approx(0.9)


def test_threshold_knob_absent_keeps_default():
    assert _read(_make_hs(), {"enabled": True}) == 0.85
    assert _read(_make_hs(), {}) == 0.85


def test_threshold_knob_invalid_values_fall_back_to_default():
    assert _read(_make_hs(), {"hygiene_threshold_pct": "banana"}) == 0.85
    assert _read(_make_hs(), {"hygiene_threshold_pct": [0.5]}) == 0.85
    assert _read(_make_hs(), {"hygiene_threshold_pct": float("nan")}) == 0.85


def test_threshold_knob_clamped_to_range():
    assert _read(_make_hs(), {"hygiene_threshold_pct": 0.02}) == 0.1
    assert _read(_make_hs(), {"hygiene_threshold_pct": 0.0}) == 0.1
    assert _read(_make_hs(), {"hygiene_threshold_pct": 1.5}) == 0.95
    assert _read(_make_hs(), {"hygiene_threshold_pct": 0.1}) == 0.1
    assert _read(_make_hs(), {"hygiene_threshold_pct": 0.95}) == 0.95
