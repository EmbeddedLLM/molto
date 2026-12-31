from collections.abc import AsyncIterator
from dataclasses import FrozenInstanceError

import httpx
import pytest
from anthropic import AuthenticationError as AnthropicAuthenticationError
from openai import AuthenticationError as OpenAIAuthenticationError
from pydantic import SecretStr

from molto import Molto
from molto.configs import ENV_CONFIG, EnvConfig
from molto.core import DUMMY_KEY
from molto.providers import (
    DEFAULT_LLM_PROVIDER,
    ClientCapabilities,
    model_reasoning_representation,
)
from molto.types.normalized import ModelResponseStreamEvent, NormalizedRequest
from molto.upstream.anthropic import MessagesClient
from molto.upstream.openai import OpenAIResponsesClient
from molto.upstream.registry import LLM_CLIENTS
from tests.destinations import VLLM_ORIGIN, base_url_for
from tests.http_client import no_http


def test_registered_clients_declare_reasoning_classification() -> None:
    """Ensures each client classifies unlabeled reasoning as agreed for its provider.

    Closed-model vendors expose summaries and open-weight hosts expose raw text.
    OpenRouter and Bedrock's OpenAI-compatible protocols serve both kinds, so they
    classify by model name (`None`). Bedrock's Messages API serves only Claude.
    """
    assert {pair: client.THINKING for pair, client in LLM_CLIENTS.items()} == {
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
    assert DEFAULT_LLM_PROVIDER == {
        "responses": "openai",
        "chat/completions": "openai",
        "messages": "anthropic",
    }


@pytest.mark.parametrize(
    ("provider", "base_url"),
    [
        ("anthropic", VLLM_ORIGIN),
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
        client: MessagesClient,
        request: NormalizedRequest,
    ) -> AsyncIterator[ModelResponseStreamEvent]:
        captured["capabilities"] = client._capabilities
        captured["base_url"] = client.base_url

        async def empty_stream() -> AsyncIterator[ModelResponseStreamEvent]:
            if False:
                yield

        return empty_stream()

    monkeypatch.setattr(MessagesClient, "events", stub_events)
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


def test_registered_clients_declare_their_credential() -> None:
    """Ensures each hosted client names its own key and only self-hosted vLLM names none.

    A client without a key name receives the non-secret placeholder.
    A self-hosted client that inherited a hosted parent's name would instead
    send that provider's real key to the caller's server.
    """
    assert {pair: client.REQUIRED_API_KEY for pair, client in LLM_CLIENTS.items()} == {
        ("openai", "responses"): "OPENAI_API_KEY",
        ("openai", "chat/completions"): "OPENAI_API_KEY",
        ("anthropic", "messages"): "ANTHROPIC_API_KEY",
        ("vllm", "responses"): None,
        ("vllm", "chat/completions"): None,
        ("vllm", "messages"): None,
        ("bedrock", "responses"): "AWS_BEARER_TOKEN_BEDROCK",
        ("bedrock", "chat/completions"): "AWS_BEARER_TOKEN_BEDROCK",
        ("bedrock", "messages"): "AWS_BEARER_TOKEN_BEDROCK",
        ("fireworks", "responses"): "FIREWORKS_API_KEY",
        ("fireworks", "chat/completions"): "FIREWORKS_API_KEY",
        ("openrouter", "responses"): "OPENROUTER_API_KEY",
        ("togetherai", "responses"): "TOGETHER_AI_API_KEY",
        ("togetherai", "chat/completions"): "TOGETHER_AI_API_KEY",
        ("gemini", "chat/completions"): "GEMINI_API_KEY",
    }


@pytest.mark.parametrize(
    "client_type",
    sorted(
        {client for client in LLM_CLIENTS.values() if client.REQUIRED_API_KEY},
        key=lambda client: client.__name__,
    ),
)
def test_required_api_key_names_a_secret_setting(client_type) -> None:
    """Ensures each declared key name maps to a secret setting that Molto can read.

    A name without a matching `EnvConfig` field would raise `AttributeError`
    on every request that omits `api_key`, instead of failing at test time.
    """
    field = EnvConfig.model_fields.get(client_type.REQUIRED_API_KEY.lower())
    assert field is not None
    assert field.annotation is SecretStr


@pytest.mark.parametrize(
    ("coordinator", "endpoint"),
    [
        ("responses", "responses"),
        ("chat_completions", "chat/completions"),
        ("messages", "messages"),
    ],
)
async def test_vllm_sends_placeholder_instead_of_configured_keys(
    monkeypatch: pytest.MonkeyPatch, coordinator: str, endpoint: str
) -> None:
    """Ensures every vLLM protocol uses the explicit URL and only the placeholder credential."""
    monkeypatch.setattr(ENV_CONFIG, "openai_api_key", SecretStr("configured-openai-key"))
    monkeypatch.setattr(ENV_CONFIG, "anthropic_api_key", SecretStr("configured-anthropic-key"))
    for sdk in ("OPENAI", "ANTHROPIC"):
        monkeypatch.setenv(f"{sdk}_API_KEY", "configured-sdk-key")
        monkeypatch.setenv(f"{sdk}_BASE_URL", "https://environment.invalid/v1")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "configured-token")
    monkeypatch.setenv("OPENAI_ORG_ID", "configured-organization")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "configured-project")
    requests: list[httpx.Request] = []

    def reject(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(401, json={"error": {"message": "unauthorized"}})

    async with Molto(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(reject))
    ) as molto:
        with pytest.raises((OpenAIAuthenticationError, AnthropicAuthenticationError)):
            await getattr(molto, coordinator)(
                body=_STREAMING_BODIES[coordinator],
                endpoint=endpoint,
                provider="vllm",
                base_url=base_url_for("vllm", endpoint),
            )

    assert len(requests) == 1
    assert str(requests[0].url) == f"{VLLM_ORIGIN}/v1/{endpoint}"
    headers = requests[0].headers
    assert headers.get_list("authorization") == [f"Bearer {DUMMY_KEY}"]
    assert headers.get_list("x-api-key") == ([DUMMY_KEY] if endpoint == "messages" else [])
    assert "openai-organization" not in headers
    assert "openai-project" not in headers
    assert not any("configured-" in value for value in headers.values())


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


@pytest.mark.parametrize(("provider", "api_key"), [("vllm", None), ("bedrock", "selected-key")])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("endpoint", ["responses", "chat/completions", "messages"])
@pytest.mark.parametrize("coordinator", ["responses", "chat_completions", "messages"])
async def test_provider_without_default_url_requires_base_url_on_every_route(
    coordinator: str, endpoint: str, stream: bool, provider: str, api_key: str | None
) -> None:
    """Ensures vLLM and Bedrock cannot send prompts or keys to a protocol's default server."""
    async with Molto(http_client=no_http()) as molto:
        with pytest.raises(ValueError, match="explicit base_url"):
            await getattr(molto, coordinator)(
                body={**_STREAMING_BODIES[coordinator], "stream": stream},
                endpoint=endpoint,
                provider=provider,
                api_key=api_key,
            )


@pytest.mark.parametrize("selector", ["organization", "project"])
@pytest.mark.parametrize(
    ("method", "endpoint", "provider"),
    [
        ("responses", "responses", "fireworks"),
        ("chat_completions", "chat/completions", "vllm"),
        ("messages", "messages", None),
        ("responses", "messages", "bedrock"),
        ("embeddings", "embeddings", "infinity"),
        ("embeddings", "cohere/embed", None),
    ],
)
async def test_account_selection_requires_openai(method, endpoint, provider, selector):
    """Ensure account selectors fail before HTTP on non-OpenAI routes, regardless of URL."""
    body = _STREAMING_BODIES.get(method, {"model": "m", "input": "Hi"})
    if endpoint == "cohere/embed":
        body = {**body, "input_type": "search_query"}
    async with Molto(http_client=no_http()) as client:
        with pytest.raises(ValueError, match="OpenAI"):
            await getattr(client, method)(
                body,
                endpoint=endpoint,
                provider=provider,
                api_key="test-key",
                base_url="https://api.openai.com/v1",
                **{selector: "account-id"},
            )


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
