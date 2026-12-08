from collections.abc import AsyncIterator
from dataclasses import FrozenInstanceError

import httpx
import pytest

from molto import Molto
from molto.providers import (
    DEFAULT_PROVIDER_BY_ENDPOINT,
    ClientCapabilities,
    model_reasoning_representation,
)
from molto.types.normalized import ModelResponseStreamEvent, NormalizedRequest
from molto.upstream.anthropic import AnthropicMessagesClient
from molto.upstream.openai import OpenAIResponsesClient
from molto.upstream.registry import CLIENTS


def test_registered_clients_declare_reasoning_classification() -> None:
    """Ensures each client classifies unlabeled reasoning as agreed for its provider.

    Closed-model vendors expose summaries and open-weight hosts expose raw text.
    OpenRouter and Bedrock's OpenAI-compatible protocols serve both kinds, so they
    classify by model name (`None`). Bedrock's Messages API serves only Claude.
    """
    assert {pair: client.THINKING for pair, client in CLIENTS.items()} == {
        ("openai", "responses"): "summary",
        ("openai", "chat/completions"): "summary",
        ("anthropic", "messages"): "summary",
        ("gemini", "chat/completions"): "summary",
        ("vllm", "responses"): "raw",
        ("vllm", "chat/completions"): "raw",
        ("vllm", "messages"): "raw",
        ("fireworks", "responses"): "raw",
        ("fireworks", "chat/completions"): "raw",
        ("togetherai", "responses"): "raw",
        ("togetherai", "chat/completions"): "raw",
        ("openrouter", "responses"): None,
        ("bedrock", "responses"): None,
        ("bedrock", "chat/completions"): None,
        ("bedrock", "messages"): "summary",
    }


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        ("gpt-5.5", "summary"),
        ("global.openai.gpt-5.6-luna", "summary"),
        ("o3", "summary"),
        ("openai/o4-mini", "summary"),
        ("us.openai.o3", "summary"),
        ("openai:o3", "summary"),
        ("openai:o4-mini", "summary"),
        ("o3-2025-04-16", "summary"),
        ("o1-preview", "summary"),
        # OpenRouter variants select providers for the same model.
        ("openai/o3:nitro", "summary"),
        ("openai/o3:floor", "summary"),
        ("openai/o3-mini:free", "summary"),
        ("claude-sonnet-4-6", "summary"),
        ("global.anthropic.claude-haiku-4-5-20251001-v1:0", "summary"),
        ("anthropic/claude-opus-4.5", "summary"),
        ("gemini-2.5-pro", "summary"),
        ("google/gemini-3-flash", "summary"),
        ("openai/gpt-oss-120b", "raw"),
        ("openai.gpt-oss-20b", "raw"),
        ("openai/gpt-oss-120b:nitro", "raw"),
        ("qwen3-coder", "raw"),
        ("deepseek-r1", "raw"),
        ("nvidia/nemotron-3.5-lightning:free", "raw"),
        ("arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/abc123", "raw"),
        ("arn:aws:bedrock:us-west-2:123456789012:application-inference-profile/o7x2kq", "raw"),
        ("", "raw"),
    ],
)
def test_model_name_classifies_mixed_host_reasoning(model: str, expected: str) -> None:
    """Ensures closed GPT, o-series, Claude, and Gemini names are summaries and others raw.

    `gpt-oss` is open-weight despite its `gpt` prefix. Names without a closed model
    family, such as a Bedrock application inference profile ARN, fall back to raw.
    """
    assert model_reasoning_representation(model) == expected


@pytest.mark.parametrize(
    ("thinking", "model", "expected"),
    [
        ("raw", "claude-sonnet-4-6", "raw"),
        ("summary", "qwen3-coder", "summary"),
        (None, "claude-sonnet-4-6", "summary"),
        (None, "openai.gpt-oss-20b", "raw"),
        (None, None, "raw"),
    ],
)
def test_declared_classification_overrides_model_name(
    thinking: str | None, model: str | None, expected: str
) -> None:
    """Ensures a declared classification wins and only `None` falls back to the model name."""
    capabilities = ClientCapabilities(
        thinking=thinking,  # type: ignore[arg-type]
        chat_reasoning_field="reasoning_content",
        extra_content_namespace=None,
    )
    assert capabilities.reasoning_representation(model) == expected


def test_client_capabilities_are_immutable() -> None:
    """Ensures resolved capabilities cannot be mutated after a client builds them."""
    with pytest.raises(FrozenInstanceError):
        OpenAIResponsesClient._build_capabilities().thinking = "raw"  # type: ignore[misc]


def test_default_provider_is_separate_from_endpoint_selection() -> None:
    assert DEFAULT_PROVIDER_BY_ENDPOINT == {
        "responses": "openai",
        "chat/completions": "openai",
        "messages": "anthropic",
    }


@pytest.mark.parametrize(
    ("provider", "base_url"),
    [
        ("anthropic", "https://vllm.example"),
        ("vllm", "https://api.anthropic.com"),
    ],
)
async def test_provider_selects_capabilities_independently_of_endpoint_and_base_url(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    base_url: str,
) -> None:
    """Ensures a supported provider selects capabilities independently of the destination."""
    captured: dict[str, object] = {}

    def stub_events(
        client: AnthropicMessagesClient,
        request: NormalizedRequest,
    ) -> AsyncIterator[ModelResponseStreamEvent]:
        captured["capabilities"] = client._capabilities
        captured["base_url"] = client._base_url

        async def empty_stream() -> AsyncIterator[ModelResponseStreamEvent]:
            if False:
                yield

        return empty_stream()

    monkeypatch.setattr(AnthropicMessagesClient, "events", stub_events)
    client = Molto(http_client=httpx.AsyncClient())
    await client.responses(
        body={"input": "Question", "model": "m", "stream": True},
        endpoint="messages",
        provider=provider,
        base_url=base_url,
    )

    thinking = captured.pop("capabilities").thinking
    assert (thinking, captured) == (
        "summary" if provider == "anthropic" else "raw",
        {"base_url": base_url},
    )
    await client.aclose()


_STREAMING_BODIES = {
    "responses": {"input": "Hi", "model": "m", "stream": True},
    "chat_completions": {
        "messages": [{"role": "user", "content": "Hi"}],
        "model": "m",
        "stream": True,
    },
    "messages": {
        "max_tokens": 10,
        "messages": [{"role": "user", "content": "Hi"}],
        "model": "m",
        "stream": True,
    },
}


@pytest.mark.parametrize("provider", [None, "openai"])
@pytest.mark.parametrize("coordinator", ["responses", "chat_completions", "messages"])
async def test_coordinators_reject_unsupported_endpoints(
    provider: str | None,
    coordinator: str,
) -> None:
    # The endpoint Literal is not enforced at runtime; an unknown endpoint must
    # fail explicitly instead of falling through to a default client or provider.
    client = Molto(http_client=httpx.AsyncClient())
    with pytest.raises(ValueError, match="Unsupported endpoint: 'bogus'"):
        await getattr(client, coordinator)(
            body=_STREAMING_BODIES[coordinator],
            endpoint="bogus",
            provider=provider,
        )
    await client.aclose()


async def test_coordinators_validate_endpoint_before_request_normalization() -> None:
    # The body below fails adapter normalization (namespaced function call), but
    # the unsupported endpoint must be reported first, not the translation error.
    client = Molto(http_client=httpx.AsyncClient())
    with pytest.raises(ValueError, match="Unsupported endpoint: 'bogus'"):
        await client.responses(
            body={
                "input": [
                    {
                        "type": "function_call",
                        "call_id": "call_123",
                        "name": "lookup",
                        "arguments": "{}",
                        "namespace": "tools",
                    }
                ],
                "model": "m",
                "stream": True,
            },
            endpoint="bogus",
            provider="openai",
        )
    await client.aclose()
