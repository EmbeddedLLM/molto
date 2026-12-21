"""Safety checks of the rerank recording driver that run without a proxy or provider."""

import sys

import pytest
from pydantic import SecretStr

from molto.configs import ENV_CONFIG
from scripts import record_rerank_cassettes


def test_engine_recording_needs_its_url_before_any_request(monkeypatch):
    """Ensures a missing engine URL stops the run before any proxy starts or key is read."""
    monkeypatch.setattr(
        record_rerank_cassettes, "record_provider", lambda **kwargs: pytest.fail("recorded")
    )
    monkeypatch.setattr(ENV_CONFIG, "cohere_api_key", SecretStr("cohere-key"))
    monkeypatch.setattr(sys, "argv", ["record", "--providers", "cohere", "vllm"])
    with pytest.raises(SystemExit, match="--vllm-url"):
        record_rerank_cassettes.main()


def test_missing_hosted_key_stops_the_run_before_any_recording(monkeypatch):
    """Ensures a missing key of a later provider stops the run before earlier ones record."""
    monkeypatch.setattr(
        record_rerank_cassettes, "record_provider", lambda **kwargs: pytest.fail("recorded")
    )
    monkeypatch.setattr(ENV_CONFIG, "cohere_api_key", SecretStr("cohere-key"))
    monkeypatch.setattr(ENV_CONFIG, "jina_api_key", SecretStr(""))
    monkeypatch.setattr(sys, "argv", ["record", "--providers", "cohere", "jina"])
    with pytest.raises(SystemExit, match="JINA_API_KEY"):
        record_rerank_cassettes.main()


def test_invalid_key_scenarios_never_send_a_real_key(monkeypatch):
    """Ensures only the placeholder key is sent where an authentication failure is recorded."""
    monkeypatch.setattr(record_rerank_cassettes, "post", lambda path, key, body: key)
    planned = record_rerank_cassettes.calls(
        "cohere", "/v2/rerank", record_rerank_cassettes.COHERE_RECORDED, "real-key"
    )
    keys = {path.parent.name: key for path, key in planned.items()}
    assert keys.pop("invalid_api_key") == record_rerank_cassettes.PLACEHOLDER_KEY
    assert set(keys.values()) == {"real-key"}
