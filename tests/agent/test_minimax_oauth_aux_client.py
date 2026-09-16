"""Invariant tests: minimax-oauth resolves through the aux client router (not the OAuth dead-end).

Behavior contract: ``resolve_provider_client("minimax-oauth", <model>)`` must return a
configured Anthropic-compatible client built from the MiniMax OAuth token provider when
credentials exist, and must warn + return (None, None) when they do not. Without the
explicit branch, minimax-oauth fell to the generic oauth arm and every aux task silently
re-routed to the Step-2 fallback.
"""

import logging

import pytest

import agent.auxiliary_client as ac
from agent.auxiliary_client import resolve_provider_client

_MODEL = "MiniMax-M3"
_BASE_URL = "https://api.minimax.io/anthropic"


class _FakeAnthropicClient:
    def __init__(self, api_key, base_url):
        self.api_key = api_key
        self.base_url = base_url


def _patch_credentials(monkeypatch, token_provider=None, base_url=_BASE_URL):
    """Patch where production reads: hermes_cli.auth_minimax (late import inside the builder)."""
    import hermes_cli.auth_minimax as auth_minimax

    def _fake_credentials(*, as_token_provider=False):
        assert as_token_provider is True
        return {
            "provider": "minimax-oauth",
            "api_key": token_provider if token_provider is not None else (lambda: "fresh-token"),
            "base_url": base_url,
            "source": "oauth",
        }

    monkeypatch.setattr(auth_minimax, "resolve_minimax_oauth_runtime_credentials", _fake_credentials)


def test_minimax_oauth_returns_anthropic_aux_client(monkeypatch):
    _patch_credentials(monkeypatch)
    import agent.anthropic_adapter as anthropic_adapter

    monkeypatch.setattr(anthropic_adapter, "build_anthropic_client", _FakeAnthropicClient)

    client, model = resolve_provider_client("minimax-oauth", _MODEL)

    assert client is not None
    assert isinstance(client, ac.AnthropicAuxiliaryClient)
    assert model == _MODEL
    # The real client was built with the per-request token provider (callable, not a static
    # bearer that would expire ~15 min in) and the region's /anthropic inference base.
    assert callable(client._real_client.api_key)
    assert client._real_client.base_url == _BASE_URL
    assert client.base_url == _BASE_URL


def test_minimax_oauth_missing_credentials_warns_and_falls_back(monkeypatch, caplog):
    import hermes_cli.auth_minimax as auth_minimax

    def _boom(*, as_token_provider=False):
        raise RuntimeError("not logged into MiniMax OAuth")

    monkeypatch.setattr(auth_minimax, "resolve_minimax_oauth_runtime_credentials", _boom)

    with caplog.at_level(logging.WARNING, logger="agent.auxiliary_client"):
        client, model = resolve_provider_client("minimax-oauth", _MODEL)

    assert (client, model) == (None, None)
    recs = [r for r in caplog.records if "minimax-oauth" in r.getMessage()]
    assert len(recs) == 1
    assert recs[0].levelno == logging.WARNING


def test_minimax_oauth_requires_explicit_model(monkeypatch, caplog):
    _patch_credentials(monkeypatch)
    import agent.anthropic_adapter as anthropic_adapter

    monkeypatch.setattr(anthropic_adapter, "build_anthropic_client", _FakeAnthropicClient)
    # The router backfills an omitted model from the provider catalog / main model by design;
    # neutralize both so the branch's own missing-model guard is what gets exercised.
    monkeypatch.setattr(ac, "_get_aux_model_for_provider", lambda provider: None)
    monkeypatch.setattr(ac, "_read_main_model_for_aux", lambda: None)

    with caplog.at_level(logging.WARNING, logger="agent.auxiliary_client"):
        client, model = resolve_provider_client("minimax-oauth")  # model omitted → warns, no client

    assert (client, model) == (None, None)
    assert any("without a model" in r.getMessage() for r in caplog.records)
