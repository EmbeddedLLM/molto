"""Per-call `max_retries` on every public `Molto` method.

No cassette holds a status that the provider SDKs retry.
These tests therefore answer every request with a synthetic `500`,
and count the requests that reach the transport.
"""

from typing import Any

import httpx
import pytest
from anthropic import APIStatusError as AnthropicAPIStatusError
from anthropic import AsyncAnthropic
from openai import APIStatusError as OpenAIAPIStatusError
from openai import AsyncOpenAI

from molto import Molto

_RESPONSES = {"model": "m", "input": "Hi"}
_CHAT = {"model": "m", "messages": [{"role": "user", "content": "Hi"}]}
_MESSAGES = {**_CHAT, "max_tokens": 10}
# One call for each public method, one for the Bedrock Messages client,
# which builds its own SDK client, and one for a translated route.
_CALLS: dict[str, tuple[str, dict[str, Any]]] = {
    "responses": ("responses", {"body": _RESPONSES}),
    "chat_completions": ("chat_completions", {"body": _CHAT}),
    "messages": ("messages", {"body": _MESSAGES}),
    "bedrock_messages": (
        "messages",
        {
            "body": _MESSAGES,
            "provider": "bedrock",
            "base_url": "https://bedrock.example/anthropic",
        },
    ),
    "responses_through_messages": (
        "responses",
        {"body": {**_RESPONSES, "max_output_tokens": 10}, "endpoint": "messages"},
    ),
    "embeddings": ("embeddings", {"body": {"model": "m", "input": "Hi"}}),
    "rerank": ("rerank", {"body": {"model": "m", "query": "Hi", "documents": ["Hello"]}}),
}
_STATUS_ERRORS = (OpenAIAPIStatusError, AnthropicAPIStatusError)


def _unavailable(requests: list[httpx.Request]) -> httpx.AsyncClient:
    """Answer every request with a `500`, which both provider SDKs retry."""

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        # The SDK backoff starts at 0.5 seconds. This header shortens each wait to 1 ms.
        return httpx.Response(
            500, headers={"retry-after-ms": "1"}, json={"error": {"message": "unavailable"}}
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def _request_count(call: str, **options: Any) -> int:
    """Return how many upstream requests one failing Molto call sends."""
    method, arguments = _CALLS[call]
    requests: list[httpx.Request] = []
    async with Molto(http_client=_unavailable(requests)) as molto:
        with pytest.raises(_STATUS_ERRORS) as error:
            await getattr(molto, method)(**arguments, api_key="test-key", **options)
    assert error.value.status_code == 500
    return len(requests)


@pytest.mark.parametrize("max_retries", [0, 1])
@pytest.mark.parametrize("call", _CALLS)
async def test_max_retries_limits_upstream_requests(call: str, max_retries: int) -> None:
    """Ensures `max_retries` reaches the SDK client on every public method.

    A caller that retries a failed call itself passes `0`.
    Otherwise each of its attempts sends three upstream requests.
    """
    assert await _request_count(call, max_retries=max_retries) == max_retries + 1


@pytest.mark.parametrize("call", _CALLS)
async def test_omitted_max_retries_sends_three_requests(call: str) -> None:
    """Ensures a call without `max_retries` still retries twice, as it did before the argument."""
    assert await _request_count(call) == 3


@pytest.mark.parametrize("max_retries", [0, 1])
@pytest.mark.parametrize("protocol", ["responses", "messages"])
async def test_max_retries_matches_sdk_request_count(protocol: str, max_retries: int) -> None:
    """Ensures Molto sends as many requests as the provider SDK does with the same value."""
    sdk_requests: list[httpx.Request] = []
    async with _unavailable(sdk_requests) as http_client:
        if protocol == "messages":
            sdk = AsyncAnthropic(
                api_key="test-key", http_client=http_client, max_retries=max_retries
            )
            create, body = sdk.messages.create, _MESSAGES
        else:
            sdk = AsyncOpenAI(api_key="test-key", http_client=http_client, max_retries=max_retries)
            create, body = sdk.responses.create, _RESPONSES
        with pytest.raises(_STATUS_ERRORS):
            await create(**body)

    assert await _request_count(protocol, max_retries=max_retries) == len(sdk_requests)
