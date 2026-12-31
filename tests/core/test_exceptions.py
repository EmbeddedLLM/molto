from copy import deepcopy
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any, Literal

import pytest
from anthropic import AnthropicError, AsyncAnthropic
from anthropic import APIError as AnthropicAPIError
from anthropic import APIStatusError as AnthropicAPIStatusError
from anthropic import AuthenticationError as AnthropicAuthenticationError
from anthropic import BadRequestError as AnthropicBadRequestError
from anthropic import NotFoundError as AnthropicNotFoundError
from httpx import AsyncClient, MockTransport, Request, Response
from openai import APIError as OpenAIAPIError
from openai import APIStatusError as OpenAIAPIStatusError
from openai import AsyncOpenAI, OpenAIError
from openai import AuthenticationError as OpenAIAuthenticationError
from openai import BadRequestError as OpenAIBadRequestError
from openai import NotFoundError as OpenAINotFoundError
from openai import PermissionDeniedError as OpenAIPermissionDeniedError
from pydantic import SecretStr

from molto import Molto
from molto.configs import ENV_CONFIG
from molto.types.exceptions import (
    APIException,
    AuthenticationError,
    ContextLengthExceededError,
    ModelNotFoundError,
    ResourceNotFoundError,
)
from molto.utils.io import json_loads, read_yaml
from molto.utils.test import get_coordinator
from tests.cassette_discovery import (
    Mode,
    RouteCase,
    discover_conversations,
    route_cases,
)

CASSETTE_DIR = Path(__file__).parents[1] / "cassettes" / "conversational" / "errors"
Protocol = Literal["responses", "chat/completions", "messages"]
PROTOCOLS: tuple[Protocol, ...] = ("responses", "chat/completions", "messages")
ROUTES: tuple[tuple[Protocol, Protocol], ...] = tuple(product(PROTOCOLS, PROTOCOLS))
DOWNSTREAM_ERROR_TYPES: dict[Protocol, type[OpenAIAPIStatusError | AnthropicAPIStatusError]] = {
    "responses": OpenAIAPIStatusError,
    "chat/completions": OpenAIAPIStatusError,
    "messages": AnthropicAPIStatusError,
}
DOWNSTREAM_STATUS_ERROR_TYPES: dict[
    Protocol,
    dict[int, type[OpenAIAPIStatusError | AnthropicAPIStatusError]],
] = {
    "responses": {
        400: OpenAIBadRequestError,
        401: OpenAIAuthenticationError,
        404: OpenAINotFoundError,
    },
    "chat/completions": {
        400: OpenAIBadRequestError,
        401: OpenAIAuthenticationError,
        404: OpenAINotFoundError,
    },
    "messages": {
        401: AnthropicAuthenticationError,
        404: AnthropicNotFoundError,
    },
}


@dataclass(frozen=True)
class ErrorScenario:
    """A normalized error and its concrete SDK type in each protocol."""

    name: str
    normalized_error: type[APIException]
    error_types: dict[Protocol, type[OpenAIAPIError | AnthropicAPIError]]
    # True when the error was triggered by a deliberately wrong request URL.
    # Current SDKs normalize base_url joining, so Molto cannot reproduce the
    # recorded path; replay asserts the host and endpoint instead.
    noncanonical_request_url: bool = False


# New scenarios: record cassettes under tests/cassettes/conversational/errors/<name>/ and append here.
ERROR_SCENARIOS: tuple[ErrorScenario, ...] = (
    ErrorScenario(
        name="model_not_found",
        normalized_error=ModelNotFoundError,
        error_types={
            "responses": OpenAINotFoundError,
            "chat/completions": OpenAINotFoundError,
            "messages": AnthropicNotFoundError,
        },
    ),
    ErrorScenario(
        name="invalid_api_key",
        normalized_error=AuthenticationError,
        error_types={
            "responses": OpenAIAuthenticationError,
            "chat/completions": OpenAIAuthenticationError,
            "messages": AnthropicAuthenticationError,
        },
    ),
    ErrorScenario(
        name="not_found",
        normalized_error=ResourceNotFoundError,
        error_types={
            "responses": OpenAINotFoundError,
            "chat/completions": OpenAINotFoundError,
            "messages": AnthropicNotFoundError,
        },
        noncanonical_request_url=True,
    ),
    ErrorScenario(
        name="context_length_exceeded",
        normalized_error=ContextLengthExceededError,
        error_types={
            "responses": OpenAIAPIError,
            "chat/completions": OpenAIBadRequestError,
            "messages": AnthropicBadRequestError,
        },
    ),
)


ERROR_CONVERSATIONS = discover_conversations(
    CASSETTE_DIR, scenarios=(scenario.name for scenario in ERROR_SCENARIOS)
)


def _error_cases(mode: Mode) -> list[Any]:
    return [
        pytest.param(scenario, case, turn, id=f"{case.id}-{turn:02d}")
        for scenario in ERROR_SCENARIOS
        for case in route_cases(ERROR_CONVERSATIONS, scenario.name, mode, ROUTES)
        for turn in case.upstream.turns
    ]


def _response_body(cassette: dict[str, Any]) -> dict[str, Any]:
    body = cassette["response"]["body"]
    if isinstance(body, str):
        # Router 404s from a deliberately wrong URL legitimately carry no body.
        return json_loads(body) if body else {}
    return body


def _get_http_client(cassette: dict[str, Any]) -> tuple[AsyncClient, list[Request]]:
    # This is useful to assert retries
    requests: list[Request] = []

    def cassette_handler(request: Request) -> Response:
        requests.append(request)
        cassette_response = cassette["response"]
        headers = {
            name: value
            for name, value in cassette_response["headers"].items()
            if name.lower() not in {"connection", "content-length"}
        }
        if "sse" in cassette_response:
            return Response(
                cassette_response["status_code"],
                content="".join(cassette_response["sse"]).encode(),
                headers=headers,
            )
        body = cassette_response["body"]
        if isinstance(body, (dict, list)):
            return Response(
                cassette_response["status_code"],
                json=body,
                headers=headers,
            )
        return Response(
            cassette_response["status_code"],
            content=body,
            headers=headers,
        )

    return AsyncClient(transport=MockTransport(cassette_handler)), requests


@pytest.mark.parametrize("body", [{"error": "bad request"}, [], "", "bad request\n", b"\xff\x00"])
async def test_replay_preserves_response_body(body: dict | list | str | bytes) -> None:
    """Ensures error replay preserves parsed JSON, empty, text, and binary bodies."""
    cassette = {
        "response": {
            "status_code": 400,
            "headers": {"content-type": "application/json", "x-request-id": "request-1"},
            "body": body,
        },
    }
    client, _ = _get_http_client(cassette)
    async with client:
        response = await client.post("https://provider.test/v1/responses", json={"model": "m"})
    if isinstance(body, (dict, list)):
        assert response.json() == body
    else:
        assert response.content == (body.encode() if isinstance(body, str) else body)
    assert response.status_code == 400
    assert response.headers["x-request-id"] == "request-1"


async def _replay_sdk_error(
    cassette: dict[str, Any],
    protocol: Protocol,
    error_type: type[OpenAIAPIError | AnthropicAPIError],
) -> tuple[OpenAIAPIError | AnthropicAPIError, list[Any]]:
    http_client, requests = _get_http_client(cassette)
    events = []
    async with http_client:
        if protocol == "messages":
            sdk = AsyncAnthropic(http_client=http_client, api_key="test-api-key", max_retries=0)
            create = sdk.messages.create
        else:
            sdk = AsyncOpenAI(http_client=http_client, api_key="test-api-key", max_retries=0)
            create = (
                sdk.responses.create if protocol == "responses" else sdk.chat.completions.create
            )
        body = deepcopy(cassette["request"]["body"])
        with pytest.raises(error_type) as exc_info:
            result = await create(**body)
            if body["stream"]:
                async with result:
                    async for event in result:
                        events.append(event)
        response = result.response if "sse" in cassette["response"] else exc_info.value.response
        assert response.is_closed
    assert len(requests) == 1
    assert type(exc_info.value) is error_type
    return exc_info.value, events


@pytest.mark.parametrize(("scenario", "case", "turn"), _error_cases("stream"))
async def test_error_scenario(scenario: ErrorScenario, case: RouteCase, turn: int):
    """Ensures each discovered provider error preserves SDK parity and the full cause chain."""
    downstream, upstream = case.downstream.endpoint, case.upstream.endpoint
    downstream_cassette = read_yaml(case.downstream.paths[turn])
    upstream_cassette = read_yaml(case.upstream.paths[turn])
    expected_response = upstream_cassette["response"]
    stream_error = "sse" in expected_response
    sdk_error, sdk_events = await _replay_sdk_error(
        upstream_cassette, upstream, scenario.error_types[upstream]
    )
    # Native routes preserve the SDK subclass; translated routes preserve whether
    # the provider reported an HTTP failure or an error inside a successful stream.
    if downstream == upstream:
        expected_error_type = scenario.error_types[downstream]
    elif stream_error:
        expected_error_type = AnthropicAPIError if downstream == "messages" else OpenAIAPIError
    else:
        expected_error_type = DOWNSTREAM_STATUS_ERROR_TYPES[downstream].get(
            expected_response["status_code"], DOWNSTREAM_ERROR_TYPES[downstream]
        )

    body = deepcopy(downstream_cassette["request"]["body"])
    expected_request = upstream_cassette["request"]
    http_client, requests = _get_http_client(upstream_cassette)
    events = []
    async with http_client:
        client = Molto(http_client=http_client)
        coordinator = get_coordinator(client, downstream)
        with pytest.raises(expected_error_type) as exc_info:
            stream = await coordinator(
                body=body,
                endpoint=upstream,
                provider=case.upstream.provider,
                api_key="test-api-key",
            )
            async with stream:
                async for event in stream:
                    events.append(event)
        assert exc_info.value.__cause__.response.is_closed
        assert not http_client.is_closed

    assert len(requests) == 1
    request = requests[0]
    origin = "https://api.anthropic.com" if upstream == "messages" else "https://api.openai.com"
    assert request.method == expected_request["method"]
    if scenario.noncanonical_request_url:
        # The recorded path is the deliberate wrong-URL trigger for a router 404.
        # Molto always builds canonical provider URLs, so assert the request
        # targets the upstream host and endpoint instead of the recorded path.
        assert str(request.url).startswith(origin)
        assert request.url.path.endswith(f"/{upstream}")
    else:
        assert str(request.url) == f"{origin}{expected_request['path']}"
    assert json_loads(request.content) == expected_request["body"]

    error = exc_info.value
    assert type(error) is expected_error_type
    normalized_error = error.__cause__
    assert type(normalized_error) is scenario.normalized_error
    original_error = normalized_error.__cause__
    assert type(original_error) is type(sdk_error) is scenario.error_types[upstream]
    assert error.message == normalized_error.message == original_error.message == sdk_error.message
    assert error.body is normalized_error.body is original_error.body
    assert error.body == sdk_error.body
    assert normalized_error.response.status_code == expected_response["status_code"]
    assert normalized_error.request is normalized_error.response.request
    # Reconstructing the outward exception avoids a cycle in the cause chain.
    assert error is not original_error

    if stream_error:
        assert not hasattr(error, "status_code")
        assert not hasattr(error, "response")
        assert not hasattr(original_error, "status_code")
        assert error.request is normalized_error.response.request is original_error.request
        # The stream response still holds the sent request; the error must not expose its key.
        assert "authorization" not in error.request.headers
    else:
        assert error.status_code == sdk_error.status_code == expected_response["status_code"]
        assert error.response is normalized_error.response is original_error.response
        expected_body = _response_body(upstream_cassette)
        if expected_body:
            assert expected_body["error"]["message"] in error.message
            assert error.response.json() == sdk_error.response.json() == expected_body
        else:
            # Router 404s legitimately carry no body.
            assert error.response.content == sdk_error.response.content == b""

    if downstream == upstream:
        assert events == sdk_events
    elif sdk_events and upstream == "responses" and downstream == "messages":
        # Only the source-backed start is representable before this failure.
        assert [event.type for event in events] == ["message_start"]
        assert events[0].message.id == sdk_events[0].response.id
        assert events[0].message.model == sdk_events[0].response.model
        assert events[0].message.content == []
        assert events[0].message.stop_reason is None
    else:
        assert events == []


@pytest.mark.parametrize(("downstream", "upstream"), ROUTES)
@pytest.mark.parametrize("api_key", [None, ""])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("base_url", "expected_urls"),
    [
        (
            None,
            {
                "responses": "https://api.openai.com/v1/responses",
                "chat/completions": "https://api.openai.com/v1/chat/completions",
                "messages": "https://api.anthropic.com/v1/messages",
            },
        ),
        (
            "https://gateway.example/api",
            {
                "responses": "https://gateway.example/api/responses",
                "chat/completions": "https://gateway.example/api/chat/completions",
                "messages": "https://gateway.example/api/v1/messages",
            },
        ),
        (
            "https://gateway.example/api/",
            {
                "responses": "https://gateway.example/api/responses",
                "chat/completions": "https://gateway.example/api/chat/completions",
                "messages": "https://gateway.example/api/v1/messages",
            },
        ),
        (
            "https://gateway.example/api//",
            {
                "responses": "https://gateway.example/api//responses",
                "chat/completions": "https://gateway.example/api//chat/completions",
                "messages": "https://gateway.example/api//v1/messages",
            },
        ),
    ],
)
async def test_missing_credentials(
    downstream, upstream, api_key, stream, base_url, expected_urls, monkeypatch
):
    """Ensures missing keys fail locally with provider-specific guidance and the intended URL."""
    for name in (
        "OPENAI_API_KEY",
        "OPENAI_ADMIN_KEY",
        "OPENAI_CUSTOM_HEADERS",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_CUSTOM_HEADERS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ENV_CONFIG, "openai_api_key", SecretStr(""))
    monkeypatch.setattr(ENV_CONFIG, "anthropic_api_key", SecretStr(""))
    bodies = {
        "responses": {
            "model": "test-model",
            "input": "Hello",
            "max_output_tokens": 16,
            "stream": stream,
        },
        "chat/completions": {
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_completion_tokens": 16,
            "stream": stream,
        },
        "messages": {
            "model": "test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 16,
            "stream": stream,
        },
    }
    requests: list[Request] = []

    def fail_on_request(request: Request) -> Response:
        requests.append(request)
        raise AssertionError("Missing credentials must fail before HTTP transport")

    http_client = AsyncClient(transport=MockTransport(fail_on_request))
    # Molto rejects an empty key before the SDK can select another authentication method.
    sdk_error_type = TypeError if upstream == "messages" else OpenAIError
    cause_type, key_name = (
        (AnthropicError, "ANTHROPIC_API_KEY")
        if upstream == "messages"
        else (OpenAIError, "OPENAI_API_KEY")
    )
    expected_error_type = (
        AnthropicAuthenticationError if downstream == "messages" else OpenAIAuthenticationError
    )
    async with http_client:
        with pytest.raises(sdk_error_type):
            if upstream == "messages":
                sdk = AsyncAnthropic(
                    http_client=http_client, api_key="", max_retries=0, base_url=base_url
                )
                create = sdk.messages.create
            else:
                sdk = AsyncOpenAI(
                    http_client=http_client, api_key="", max_retries=0, base_url=base_url
                )
                create = (
                    sdk.responses.create
                    if upstream == "responses"
                    else sdk.chat.completions.create
                )
            await create(**bodies[upstream])
        assert requests == []

        client = Molto(http_client=http_client)
        coordinator = get_coordinator(client, downstream)
        with pytest.raises(expected_error_type) as exc_info:
            await coordinator(
                body=bodies[downstream],
                endpoint=upstream,
                api_key=api_key,
                base_url=base_url,
            )
        assert not http_client.is_closed

    error = exc_info.value
    assert type(error) is expected_error_type
    normalized_error = error.__cause__
    assert type(normalized_error) is AuthenticationError
    original_error = normalized_error.__cause__
    assert type(original_error) is cause_type
    assert error.message == normalized_error.message == str(original_error)
    assert error.message == f"Missing credentials. Set {key_name} or pass api_key."
    assert error.body is normalized_error.body is None
    assert normalized_error.response is None
    assert error.status_code == error.response.status_code == 401
    assert error.request is error.response.request is normalized_error.request
    assert error.request.method == "POST"
    assert str(error.request.url) == expected_urls[upstream]
    assert "authorization" not in error.request.headers
    assert "x-api-key" not in error.request.headers
    assert error.request_id is None
    assert original_error.__cause__ is None
    assert requests == []


@pytest.mark.parametrize("endpoint", PROTOCOLS)
@pytest.mark.parametrize("provider", [None, "vllm"])
async def test_sdk_environment_cannot_replace_missing_key(endpoint, provider, monkeypatch):
    """Ensures SDK admin credentials and custom authorization headers cannot enable HTTP."""
    monkeypatch.setenv("OPENAI_ADMIN_KEY", "unrelated-key")
    monkeypatch.setenv("ANTHROPIC_CUSTOM_HEADERS", "Authorization: Bearer unrelated-key")
    monkeypatch.setattr(ENV_CONFIG, "openai_api_key", SecretStr(""))
    monkeypatch.setattr(ENV_CONFIG, "anthropic_api_key", SecretStr(""))

    def unexpected(request):
        pytest.fail("Request without a resolved API key reached HTTP")

    # Omitting the vLLM key intentionally selects the self-hosted placeholder.
    async with Molto(http_client=AsyncClient(transport=MockTransport(unexpected))) as client:
        with pytest.raises(OpenAIAuthenticationError) as exc_info:
            await client.responses(
                {"model": "test", "input": "Hello", "max_output_tokens": 16},
                provider=provider,
                endpoint=endpoint,
                api_key="" if provider == "vllm" else None,
                base_url="https://gateway.example/v1",
            )
    assert exc_info.value.status_code == 401
    if provider == "vllm":
        assert exc_info.value.message == "Missing credentials. Pass api_key."


@pytest.mark.parametrize(("scenario", "case", "turn"), _error_cases("non_stream"))
async def test_non_streaming_error_scenario(scenario: ErrorScenario, case: RouteCase, turn: int):
    """Ensures discovered complete-response errors retain SDK behavior on every supported route."""
    downstream, upstream = case.downstream.endpoint, case.upstream.endpoint
    downstream_cassette = read_yaml(case.downstream.paths[turn])
    upstream_cassette = read_yaml(case.upstream.paths[turn])
    request_body = deepcopy(downstream_cassette["request"]["body"])
    assert request_body["stream"] is False
    expected_response = upstream_cassette["response"]
    upstream_error_type = DOWNSTREAM_STATUS_ERROR_TYPES[upstream].get(
        expected_response["status_code"], scenario.error_types[upstream]
    )
    translated = downstream != upstream
    expected_error_type = (
        DOWNSTREAM_STATUS_ERROR_TYPES[downstream].get(
            expected_response["status_code"], DOWNSTREAM_ERROR_TYPES[downstream]
        )
        if translated
        else upstream_error_type
    )
    # The caller and SDK reference use the recorded non-streaming request. These
    # cassettes contain HTTP errors, which are raised before an SSE stream opens;
    # their unchanged responses remain the reference for error parity below.
    # The outgoing-request assertion must also reflect Molto's execution mode:
    # native routes send stream=False, while translated routes force stream=True
    # upstream and collect the projected events into one downstream response.
    expected_request_body = deepcopy(upstream_cassette["request"]["body"])
    if translated:
        # Adjust only this expected wire request; keep the cassette and the
        # caller's non-streaming body unchanged, including their matched inputs.
        expected_request_body["stream"] = True
        if upstream == "chat/completions":
            # The Chat client requests a usage chunk so collection can include
            # token counts in the final response, even for a non-streaming caller.
            expected_request_body.setdefault("stream_options", {})["include_usage"] = True
        if downstream == "messages":
            # Messages has no obfuscation setting. Its adapter normalizes that
            # absence to False, which either OpenAI upstream protocol forwards.
            # This depends on the downstream protocol that produced the request.
            expected_request_body.setdefault("stream_options", {})["include_obfuscation"] = False
    http_client, requests = _get_http_client(upstream_cassette)
    sdk_error, _ = await _replay_sdk_error(upstream_cassette, upstream, upstream_error_type)

    async with http_client:
        client = Molto(http_client=http_client)
        coordinator = get_coordinator(client, downstream)
        with pytest.raises(expected_error_type) as exc_info:
            await coordinator(
                body=request_body,
                endpoint=upstream,
                provider=case.upstream.provider,
                api_key="test-api-key",
            )
        assert exc_info.value.__cause__.response.is_closed
        assert not http_client.is_closed

    assert len(requests) == 1
    assert json_loads(requests[0].content) == expected_request_body
    error = exc_info.value
    assert type(error) is expected_error_type
    normalized_error = error.__cause__
    assert type(normalized_error) is scenario.normalized_error
    original_error = normalized_error.__cause__
    assert type(original_error) is type(sdk_error) is upstream_error_type
    assert error.message == normalized_error.message == original_error.message == sdk_error.message
    assert error.body is normalized_error.body is original_error.body
    assert error.body == sdk_error.body
    assert normalized_error.response.status_code == expected_response["status_code"]
    assert normalized_error.request is normalized_error.response.request
    assert error is not original_error
    assert error.status_code == sdk_error.status_code == expected_response["status_code"]
    assert error.response is normalized_error.response is original_error.response
    assert error.response.content == sdk_error.response.content


@pytest.mark.parametrize(
    ("family", "body"),
    [
        ("responses", {"input": "Hello"}),
        ("chat_completions", {"messages": [{"role": "user", "content": "Hello"}]}),
        ("embeddings", {"input": "Hello"}),
        ("rerank", {"query": "Hello", "documents": ["Hello"]}),
    ],
)
async def test_native_routes_keep_the_sdk_error_class(family: str, body: dict[str, Any]) -> None:
    """Ensures a normalized failure keeps its SDK class for statuses other than 400, 401, and 404.

    No recorded error combines a recognized code with such a status, so this body is synthetic.
    """
    http_client = AsyncClient(
        transport=MockTransport(
            lambda _: Response(
                403, json={"error": {"message": "No access.", "code": "model_not_found"}}
            )
        )
    )
    async with Molto(http_client=http_client) as molto:
        with pytest.raises(OpenAIPermissionDeniedError) as raised:
            await getattr(molto, family)({"model": "example", **body}, api_key="test-api-key")
    assert isinstance(raised.value.__cause__, ModelNotFoundError)
    assert type(raised.value.__cause__.__cause__) is OpenAIPermissionDeniedError
    assert raised.value.status_code == 403


@pytest.mark.parametrize("stream", [False, True], ids=["non_stream", "stream"])
@pytest.mark.parametrize("sent_for", ["upstream", "downstream"])
@pytest.mark.parametrize(("downstream", "upstream"), ROUTES)
async def test_errors_keep_the_upstream_request_id(
    downstream: Protocol, upstream: Protocol, sent_for: str, stream: bool
) -> None:
    """Ensures the caller can quote the provider's request ID, whose header name differs per SDK.

    A gateway may send the header that only the caller's SDK knows, which must keep working.
    The responses are synthetic because no recorded conversational error has a request ID.
    """
    protocol = upstream if sent_for == "upstream" else downstream
    header = "request-id" if protocol == "messages" else "x-request-id"
    http_client = AsyncClient(
        transport=MockTransport(
            lambda _: Response(
                401, headers={header: "req_1"}, json={"error": {"message": "Invalid key."}}
            )
        )
    )
    messages = [{"role": "user", "content": "Hello"}]
    body = {
        "responses": {"input": "Hello", "max_output_tokens": 16},
        "chat/completions": {"messages": messages, "max_completion_tokens": 16},
        "messages": {"messages": messages, "max_tokens": 16},
    }[downstream]
    async with Molto(http_client=http_client) as molto:
        with pytest.raises((OpenAIAuthenticationError, AnthropicAuthenticationError)) as raised:
            await get_coordinator(molto, downstream)(
                {"model": "example", "stream": stream, **body},
                endpoint=upstream,
                api_key="test-api-key",
            )
    assert raised.value.request_id == "req_1"
