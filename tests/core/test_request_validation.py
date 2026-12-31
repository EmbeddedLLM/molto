"""Request-boundary validation and preservation of provider-owned input fields."""

from copy import deepcopy
from itertools import permutations, product
from typing import Any

import pytest
from anthropic import NOT_GIVEN as ANTHROPIC_NOT_GIVEN
from anthropic import AsyncAnthropic
from anthropic import BadRequestError as AnthropicBadRequestError
from anthropic import omit as anthropic_omit
from anthropic.types import TextBlock
from httpx import AsyncClient, MockTransport, Request, Response
from openai import NOT_GIVEN as OPENAI_NOT_GIVEN
from openai import BadRequestError as OpenAIBadRequestError
from openai import omit as openai_omit
from openai.types.shared import Reasoning
from pydantic import BaseModel, ValidationError, create_model

from molto import Molto
from molto.providers import LLMProvider
from molto.types.anthropic_messages import AnthropicMessagesCreateRequest
from molto.types.exceptions import UnsupportedInput
from molto.types.openai_chat_completions import OpenAIChatCompletionsCreateRequest
from molto.types.openai_responses import OpenAIResponsesCreateRequest
from molto.upstream.anthropic import AnthropicMessagesClient
from molto.upstream.openai import OpenAIChatCompletionsClient, OpenAIResponsesClient
from molto.utils.io import json_dumps, json_loads
from molto.utils.test import (
    assert_stream_lifecycle,
    collect_sdk_response,
    get_coordinator,
    sdk_result,
)
from tests.core.test_interface import (
    PROTOCOLS,
    ROUTES,
    Protocol,
    _assert_matched_response,
    _breakpoint_input,
    _get_http_client,
    _matched_cassette_path,
    _read_cassette,
)

_REQUEST_MODELS = {
    "responses": OpenAIResponsesCreateRequest,
    "chat/completions": OpenAIChatCompletionsCreateRequest,
    "messages": AnthropicMessagesCreateRequest,
}
_TRANSLATED_ROUTES = tuple(permutations(PROTOCOLS, 2))
_TIMESTAMP = "2026-12-21T00:00:00Z"


def _first_message(body: dict[str, Any], protocol: Protocol) -> dict[str, Any]:
    return body["input" if protocol == "responses" else "messages"][0]


async def _assert_text_response_parity(result, protocol: Protocol, mode: str) -> None:
    reference_path = _matched_cassette_path("simple_text", "responses", f"{mode}-00.yaml")
    reference_body = _read_cassette(reference_path)["request"]["body"]
    async with _get_http_client([reference_path]) as http_client:
        reference = await sdk_result(http_client, "responses", reference_body)
        if mode == "stream":
            reference = collect_sdk_response("responses", reference)
    _assert_matched_response(result, protocol, reference)


@pytest.mark.parametrize(
    ("protocol", "provider"),
    [
        ("responses", None),
        ("chat/completions", None),
        ("messages", None),
        ("chat/completions", "gemini"),
        ("chat/completions", "fireworks"),
    ],
)
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
async def test_native_requests_preserve_provider_fields_and_sdk_parity(
    protocol: Protocol, provider: LLMProvider | None, stream: bool
) -> None:
    """Ensures native extensions survive transport alongside provider-specific omissions."""
    mode = "stream" if stream else "non_stream"
    path = _matched_cassette_path("simple_text", protocol, f"{mode}-00.yaml")
    sdk_body = deepcopy(_read_cassette(path)["request"]["body"])
    sdk_body["stream"] = stream
    sdk_body["temperature"] = None
    sdk_body["service_tier"] = "provider-specific-tier"
    message = _first_message(sdk_body, protocol)
    message["provider_message"] = {"value": None}
    message["provider_message_null"] = None
    message["content"][0]["provider_part"] = True
    message["content"].append({"type": "provider-specific-part", "payload": {"value": None}})
    if protocol == "chat/completions":
        sdk_body["stream_options"] = {"include_usage": True, "include_obfuscation": False}
    extensions = {
        "provider_option": {"value": "body-value"},
        "provider_null": None,
        "extra_headers": {"x-body-only": "must-not-be-a-header"},
        "extra_query": {"body_only": "must-not-be-a-query"},
        "timeout": "body-only-timeout",
        "extra_body": {"body_only": "must-not-be-merged"},
    }
    body = deepcopy({**sdk_body, **extensions})
    overrides = {"provider_option": {"value": "override"}, "top_p": 0.75}
    original_body = deepcopy(body)
    original_overrides = deepcopy(overrides)
    if provider in ("gemini", "fireworks"):
        del sdk_body["messages"][0]["provider_message_null"]
        sdk_body["stream_options"] = {"include_usage": True}
    expected = {**sdk_body, **extensions, **overrides}
    requests: list[Request] = []

    # Synthetic requests replay OpenAI/Anthropic responses to test forwarding,
    # not live provider acceptance. Hosted Chat clients use the cassette URL.
    async with _get_http_client([path], protocol, expected_body=expected) as http_client:
        reference = await sdk_result(
            http_client, protocol, sdk_body, extra_body={**extensions, **overrides}
        )
    async with _get_http_client(
        [path], protocol, expected_body=expected, requests=requests
    ) as http_client:
        result = await get_coordinator(Molto(http_client=http_client), protocol)(
            body=body,
            endpoint=protocol,
            provider=provider,
            api_key="test-api-key",
            base_url="https://api.openai.com/v1" if provider is not None else None,
            extra_body=overrides,
        )
        if stream:
            result = [event async for event in result]
            assert [type(event) for event in result] == [type(event) for event in reference]
            assert [event.model_dump() for event in result] == [
                event.model_dump() for event in reference
            ]
        else:
            assert type(result) is type(reference)
            assert result.model_dump() == reference.model_dump()

    assert len(requests) == 1
    assert "x-body-only" not in requests[0].headers
    assert not requests[0].url.query
    assert body == original_body
    assert overrides == original_overrides


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("stream", [1, "false"], ids=["integer", "string"])
async def test_native_non_boolean_stream_preserves_provider_error(
    protocol: Protocol, stream: int | str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ensures truthy non-booleans take the stream path, as the SDKs do, with SDK error fidelity.

    The SDKs stream for any truthy `stream` (`stream=stream or False`); choosing the
    response path instead fails with a `TypeError` when a provider accepts the value
    and returns a stream.
    """
    path = _matched_cassette_path("error-invalid_request_error", protocol, "stream-00.yaml")
    body = {**deepcopy(_read_cassette(path)["request"]["body"]), "stream": stream}
    error_type = AnthropicBadRequestError if protocol == "messages" else OpenAIBadRequestError
    client_type = {
        "responses": OpenAIResponsesClient,
        "chat/completions": OpenAIChatCompletionsClient,
        "messages": AnthropicMessagesClient,
    }[protocol]

    async def unexpected_response(*args: Any) -> None:
        raise AssertionError("A truthy stream should select native_events, as the SDK streams")

    monkeypatch.setattr(client_type, "native_response", unexpected_response)
    # Replay an existing provider error to verify forwarding and error handling,
    # without claiming live acceptance of the modified stream value.
    async with _get_http_client([path], protocol, expected_body=body) as http_client:
        with pytest.raises(error_type) as reference:
            await sdk_result(http_client, protocol, body)
    requests: list[Request] = []
    async with _get_http_client(
        [path], protocol, expected_body=body, requests=requests
    ) as http_client:
        with pytest.raises(error_type) as actual:
            await get_coordinator(Molto(http_client=http_client), protocol)(
                body=body, api_key="test-api-key"
            )
    assert len(requests) == 1
    assert type(actual.value) is type(reference.value)
    assert actual.value.status_code == reference.value.status_code
    assert actual.value.body == reference.value.body


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
async def test_native_molto_models_omit_null_parameters(protocol: Protocol, stream: bool) -> None:
    """Ensures Molto model omission rules retain exact request and parsed SDK parity."""
    mode = "stream" if stream else "non_stream"
    path = _matched_cassette_path("simple_text", protocol, f"{mode}-00.yaml")
    expected = deepcopy(_read_cassette(path)["request"]["body"])
    request = _REQUEST_MODELS[protocol].model_validate({**expected, "temperature": None})
    original = request.model_copy(deep=True)
    async with _get_http_client([path], protocol, expected_body=expected) as http_client:
        reference = await sdk_result(http_client, protocol, expected)
    async with _get_http_client([path], protocol, expected_body=expected) as http_client:
        result = await get_coordinator(Molto(http_client=http_client), protocol)(
            body=request, endpoint=protocol, api_key="test-api-key"
        )
        if stream:
            async with result:
                events = [event async for event in result]
            assert_stream_lifecycle(protocol, events)
            assert [type(event) for event in events] == [type(event) for event in reference]
            assert [event.model_dump() for event in events] == [
                event.model_dump() for event in reference
            ]
        else:
            assert type(result) is type(reference)
            assert result.model_dump() == reference.model_dump()
    assert request == original


@pytest.mark.parametrize("protocol", ["responses", "messages"])
async def test_native_nested_sdk_models_preserve_sdk_serialization(protocol: Protocol) -> None:
    """Ensures SDK model defaults remain omitted when nested in a native request body."""
    path = _matched_cassette_path("simple_text", protocol, "stream-00.yaml")
    expected = deepcopy(_read_cassette(path)["request"]["body"])
    body = deepcopy(expected)
    if protocol == "responses":
        body["reasoning"] = Reasoning(effort="low")
        expected["reasoning"] = {"effort": "low"}
    else:
        message = _first_message(body, protocol)
        message["content"] = [TextBlock(**part) for part in message["content"]]
    original = deepcopy(body)
    async with _get_http_client([path], protocol, expected_body=expected) as http_client:
        reference = await sdk_result(http_client, protocol, body)
    async with _get_http_client([path], protocol, expected_body=expected) as http_client:
        result = await get_coordinator(Molto(http_client=http_client), protocol)(
            body=body, endpoint=protocol, api_key="test-api-key"
        )
        events = [event async for event in result]
    assert [type(event) for event in events] == [type(event) for event in reference]
    assert [event.model_dump() for event in events] == [event.model_dump() for event in reference]
    assert body == original


@pytest.mark.parametrize(("downstream", "upstream"), _TRANSLATED_ROUTES)
async def test_translated_requests_reject_unknown_top_level_fields(
    downstream: Protocol, upstream: Protocol
) -> None:
    """Ensures translation retains its existing top-level schema validation."""
    path = _matched_cassette_path("simple_text", downstream, "stream-00.yaml")
    body = deepcopy(_read_cassette(path)["request"]["body"])
    body["provider_unknown"] = True
    requests: list[Request] = []
    async with _get_http_client([], requests=requests) as http_client:
        with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
            await get_coordinator(Molto(http_client=http_client), downstream)(
                body=body, endpoint=upstream, api_key="test-api-key"
            )
    assert not requests


@pytest.mark.parametrize("upstream", ["chat/completions", "messages"])
@pytest.mark.parametrize(
    ("additions", "history", "match"),
    [
        ({"service_tier": "ultrafast"}, [], r"request fields.*\['service_tier'\]"),
        ({"reasoning": {"mode": "pro"}}, [], r"reasoning\.mode"),
        (
            {"reasoning": {"experimental": {"persistent": {"deadline": "24h"}}}},
            [],
            r"reasoning\.experimental",
        ),
        ({"tools": [{"type": "clock"}]}, [], "Unsupported Responses tool type: clock"),
        (
            {},
            [{"type": "clock_call", "id": "cc_1", "call_id": "call_1"}],
            "Unsupported Responses input type: clock_call",
        ),
        (
            {},
            [
                {
                    "type": "clock_call_output",
                    "id": "cco_1",
                    "call_id": "call_1",
                    "output": _TIMESTAMP,
                }
            ],
            "Unsupported Responses input type: clock_call_output",
        ),
        (
            {},
            [
                {
                    "type": "reasoning_deadline",
                    "id": "rd_1",
                    "deadline": _TIMESTAMP,
                    "reason": "activated",
                }
            ],
            "Unsupported Responses input type: reasoning_deadline",
        ),
        (
            {},
            [{"type": "current_time_reminder", "id": "ctr_1", "current_time": _TIMESTAMP}],
            "Unsupported Responses input type: current_time_reminder",
        ),
    ],
    ids=[
        "ultrafast",
        "pro_mode",
        "persistent_reasoning",
        "clock_tool",
        "clock_call",
        "clock_call_output",
        "reasoning_deadline",
        "current_time_reminder",
    ],
)
async def test_translated_responses_reject_native_only_features(
    upstream: Protocol, additions: dict[str, Any], history: list[dict[str, Any]], match: str
) -> None:
    """Ensures Ultrafast, Pro mode, and persistent reasoning inputs fail before transport.

    Covers `service_tier`, `reasoning.mode`, `reasoning.experimental`, the `clock` tool,
    and the `clock_call`, `clock_call_output`, `reasoning_deadline`, and `current_time_reminder` items.
    Neither Chat Completions nor Anthropic Messages has an equivalent field,
    so translating them would silently drop the caller's tier, reasoning mode,
    clock tool, or persistent reasoning state.
    """
    path = _matched_cassette_path("simple_text", "responses", "stream-00.yaml")
    body = deepcopy(_read_cassette(path)["request"]["body"]) | additions
    body["input"] = [*body["input"], *history]
    requests: list[Request] = []
    async with _get_http_client([], requests=requests) as http_client:
        with pytest.raises(UnsupportedInput, match=match):
            await Molto(http_client=http_client).responses(
                body=body, endpoint=upstream, api_key="test-api-key"
            )
    assert not requests


_FORMS = pytest.mark.parametrize("typed", [False, True], ids=["dict", "model"])


async def _translate(
    downstream: Protocol,
    upstream: Protocol,
    additions: dict[str, Any],
    *,
    typed: bool,
    stream: bool,
    requests: list[Request] | None = None,
) -> dict[str, Any]:
    """Translate the simple-text request with `additions` and return the upstream body.

    The recorded upstream reply only completes the call. It does not show that a provider
    accepts the added fields.
    """
    requests = [] if requests is None else requests
    path = _matched_cassette_path("simple_text", downstream, "stream-00.yaml")
    body = deepcopy(_read_cassette(path)["request"]["body"]) | additions | {"stream": stream}
    reply = "".join(
        _read_cassette(_matched_cassette_path("simple_text", upstream, "stream-00.yaml"))[
            "response"
        ]["sse"]
    )

    def respond(request: Request) -> Response:
        requests.append(request)
        return Response(200, headers={"content-type": "text/event-stream"}, content=reply.encode())

    async with AsyncClient(transport=MockTransport(respond)) as http_client:
        result = await get_coordinator(Molto(http_client=http_client), downstream)(
            body=_REQUEST_MODELS[downstream].model_validate(body) if typed else body,
            endpoint=upstream,
            api_key="test-api-key",
        )
        if stream:
            assert [event async for event in result]
    [request] = requests
    return json_loads(request.content)


async def _assert_rejected(
    downstream: Protocol, upstream: Protocol, additions: dict[str, Any], match: str
) -> None:
    """Assert that every request form and mode fails before any upstream request."""
    for typed, stream in product((False, True), repeat=2):
        requests: list[Request] = []
        with pytest.raises(UnsupportedInput, match=match):
            await _translate(
                downstream, upstream, additions, typed=typed, stream=stream, requests=requests
            )
        assert not requests


@_FORMS
@pytest.mark.parametrize("stream", [False, True], ids=["non-stream", "stream"])
@pytest.mark.parametrize("upstream", ["responses", "chat/completions"])
@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
async def test_messages_effort_applies_without_thinking(
    effort: str, upstream: Protocol, stream: bool, typed: bool
) -> None:
    """Ensures `output_config.effort` reaches OpenAI upstreams when `thinking` is omitted.

    Anthropic applies effort with or without thinking. The caller did not ask for summarized
    thinking, so the translated request must not ask for a reasoning summary.
    """
    sent = await _translate(
        "messages",
        upstream,
        {"output_config": {"effort": effort}},
        typed=typed,
        stream=stream,
    )
    if upstream == "responses":
        assert sent["reasoning"] == {"effort": effort}
    else:
        assert sent["reasoning_effort"] == effort


@pytest.mark.parametrize("upstream", ["responses", "chat/completions"])
@pytest.mark.parametrize(
    ("additions", "expected"),
    [
        ({"output_config": {"effort": None}}, None),
        ({"output_config": {"effort": "low"}, "thinking": {"type": "disabled"}}, "none"),
    ],
    ids=["null_effort", "thinking_disabled"],
)
async def test_messages_effort_without_reasoning(
    additions: dict[str, Any], expected: str | None, upstream: Protocol
) -> None:
    """Ensures a null effort requests nothing and disabled thinking keeps reasoning off."""
    sent = await _translate("messages", upstream, additions, typed=False, stream=False)
    if upstream == "responses":
        assert sent.get("reasoning") == (None if expected is None else {"effort": expected})
    else:
        assert sent.get("reasoning_effort") == expected


@pytest.mark.parametrize("upstream", ["responses", "messages"])
@pytest.mark.parametrize(
    ("role", "field", "value"),
    [
        *((role, "name", "Alice") for role in ("system", "developer", "user", "assistant")),
        ("assistant", "refusal", "I cannot help."),
        ("assistant", "audio", {"id": "audio_1"}),
        ("assistant", "function_call", {"name": "lookup", "arguments": "{}"}),
    ],
)
async def test_chat_message_fields_without_mapping_are_rejected(
    role: str, field: str, value: Any, upstream: Protocol
) -> None:
    """Ensures translated Chat history does not lose a participant name or an assistant answer."""
    message = {"role": role, "content": "Hello", field: value}
    await _assert_rejected(
        "chat/completions",
        upstream,
        {"messages": [message, {"role": "user", "content": "Continue"}]},
        rf"{role} message fields.*{field}",
    )


@pytest.mark.parametrize("upstream", ["responses", "messages"])
async def test_chat_null_message_fields_are_accepted(upstream: Protocol) -> None:
    """Ensures the null fields of a serialized SDK message do not prevent its replay."""
    turn = {"role": "assistant", "content": "Hi"}
    nulls = {"refusal": None, "audio": None, "function_call": None}
    user = {"role": "user", "content": "Continue"}
    plain, with_nulls = [
        await _translate(
            "chat/completions",
            upstream,
            {"messages": [message, user]},
            typed=False,
            stream=False,
        )
        for message in (turn, {**turn, **nulls})
    ]
    assert with_nulls == plain


@pytest.mark.parametrize("typed", [False, True], ids=["dict", "model"])
async def test_native_chat_forwards_message_names(typed: bool) -> None:
    """Ensures only translation rejects a participant name."""
    messages = [{"role": "user", "content": "Hello", "name": "Alice"}]
    sent = await _translate(
        "chat/completions",
        "chat/completions",
        {"messages": messages},
        typed=typed,
        stream=True,
    )
    assert sent["messages"] == messages


_RESPONSES_TOOL = {"type": "function", "name": "lookup", "parameters": {"type": "object"}}
_RESPONSES_CALL = {
    "type": "function_call",
    "call_id": "call_1",
    "name": "lookup",
    "arguments": "{}",
}
_RESPONSES_CALL_OUTPUT = {"type": "function_call_output", "call_id": "call_1", "output": "ok"}


@pytest.mark.parametrize("upstream", ["chat/completions", "messages"])
@pytest.mark.parametrize(
    ("additions", "match"),
    [
        ({"prompt_cache_options": {"prewarm": True}}, "prewarm"),
        (
            {"prompt_cache_options": {"comparison_response_id": "resp_1"}},
            "comparison_response_id",
        ),
        ({"tools": [{**_RESPONSES_TOOL, "async": True}]}, "Asynchronous"),
        ({"input": [{**_RESPONSES_CALL, "async": True}, _RESPONSES_CALL_OUTPUT]}, "Asynchronous"),
    ],
    ids=["prewarm", "comparison_response_id", "async_tool", "async_call"],
)
async def test_responses_nested_members_without_mapping_are_rejected(
    additions: dict[str, Any], match: str, upstream: Protocol
) -> None:
    """Ensures nested settings that change a Responses request are not silently dropped.

    Without `prewarm`, for example, a cache preparation becomes a normal billed generation.
    """
    await _assert_rejected("responses", upstream, additions, match)


@pytest.mark.parametrize("upstream", ["chat/completions", "messages"])
async def test_responses_nested_default_values_are_accepted(upstream: Protocol) -> None:
    """Ensures an explicit default of an untranslated nested member translates as its omission."""
    plain, with_defaults = [
        await _translate("responses", upstream, additions, typed=False, stream=False)
        for additions in (
            {
                "tools": [_RESPONSES_TOOL],
                "input": [_RESPONSES_CALL, _RESPONSES_CALL_OUTPUT],
                "prompt_cache_options": {"mode": "implicit"},
            },
            {
                "tools": [{**_RESPONSES_TOOL, "async": False}],
                "input": [{**_RESPONSES_CALL, "async": False}, _RESPONSES_CALL_OUTPUT],
                "prompt_cache_options": {
                    "mode": "implicit",
                    "prewarm": False,
                    "comparison_response_id": None,
                },
            },
        )
    ]
    assert with_defaults == plain


@pytest.mark.parametrize(
    ("position", "downstream", "upstream"),
    [
        (position, downstream, upstream)
        for position in ("user", "image", "system", "assistant", "tool")
        for downstream, upstream in _TRANSLATED_ROUTES
        if downstream != "messages"
    ],
)
async def test_cache_breakpoint_lifetimes_are_translated_or_rejected(
    position: str, downstream: Protocol, upstream: Protocol
) -> None:
    """Ensures a marker keeps its `30m` lifetime and rejects the unsupported `12h`."""
    marker = {"mode": "explicit", "ttl": "30m"}
    sent = await _translate(
        downstream,
        upstream,
        _breakpoint_input(downstream, position, marker),
        typed=False,
        stream=False,
    )
    if upstream == "messages":
        assert '"cache_control":{"type":"ephemeral","ttl":"1h"}' in json_dumps(sent)
    else:
        assert sent["prompt_cache_options"]["ttl"] == "30m"
    await _assert_rejected(
        downstream,
        upstream,
        _breakpoint_input(downstream, position, {**marker, "ttl": "12h"}),
        "12h",
    )


_MESSAGES_TEXT = {"type": "text", "text": "Hello"}
_MESSAGES_TOOL_USE = {"type": "tool_use", "id": "call_1", "name": "lookup", "input": {}}
_MESSAGES_SEARCH = {
    "type": "server_tool_use",
    "id": "srvtoolu_1",
    "name": "web_search",
    "input": {"query": "Molto"},
}
_MESSAGES_SEARCH_RESULT = {
    "type": "web_search_tool_result",
    "tool_use_id": "srvtoolu_1",
    "content": [],
}
_MESSAGES_CITATION = {
    "type": "web_search_result_location",
    "url": "https://example.com/",
    "title": "Example",
    "cited_text": "Hello",
    "encrypted_index": "opaque",
}


@pytest.mark.parametrize("upstream", ["responses", "chat/completions"])
@pytest.mark.parametrize(
    ("role", "blocks"),
    [
        ("user", [{**_MESSAGES_TEXT, "bogus": 1}]),
        ("system", [{**_MESSAGES_TEXT, "bogus": 1}]),
        ("assistant", [{**_MESSAGES_TEXT, "bogus": 1}]),
        ("assistant", [{**_MESSAGES_TOOL_USE, "bogus": 1}]),
        ("assistant", [{"type": "thinking", "thinking": "Hm", "signature": "", "bogus": 1}]),
        ("assistant", [{**_MESSAGES_SEARCH, "bogus": 1}, _MESSAGES_SEARCH_RESULT]),
        ("assistant", [_MESSAGES_SEARCH, {**_MESSAGES_SEARCH_RESULT, "bogus": 1}]),
        ("assistant", [{**_MESSAGES_TEXT, "citations": [{**_MESSAGES_CITATION, "bogus": 1}]}]),
        ("assistant", [{**_MESSAGES_TOOL_USE, "caller": {"type": "direct", "bogus": 1}}]),
        (
            "assistant",
            [
                _MESSAGES_SEARCH,
                {
                    **_MESSAGES_SEARCH_RESULT,
                    "content": {
                        "type": "web_search_tool_result_error",
                        "error_code": "unavailable",
                        "bogus": 1,
                    },
                },
            ],
        ),
        ("user", [{**_MESSAGES_TEXT, "cache_control": {"type": "ephemeral", "bogus": 1}}]),
        ("user", [{**_MESSAGES_TEXT, "cache_control": {"type": "bogus"}}]),
    ],
    ids=[
        "user_text",
        "system_text",
        "assistant_text",
        "tool_use",
        "thinking",
        "search",
        "search_result",
        "citation",
        "tool_caller",
        "search_error",
        "cache_control",
        "cache_control_type",
    ],
)
async def test_messages_unknown_block_members_are_rejected(
    role: str, blocks: list[dict[str, Any]], upstream: Protocol
) -> None:
    """Ensures the SDK response models in the content union do not hide unknown members."""
    messages = [{"role": role, "content": blocks}, {"role": "user", "content": "Continue"}]
    await _assert_rejected("messages", upstream, {"messages": messages}, "bogus")


async def test_messages_sdk_only_block_members_are_omitted() -> None:
    """Ensures null members and the `parsed_output` that the SDK derives do not prevent replay."""
    text = {**_MESSAGES_TEXT, "cache_control": {"type": "ephemeral"}}
    parsed = {
        **_MESSAGES_TEXT,
        "cache_control": {"type": "ephemeral", "scope": None},
        "citations": None,
        "parsed_output": {"greeting": "Hello"},
    }
    plain, with_members = [
        await _translate(
            "messages",
            "responses",
            {
                "messages": [
                    {"role": "assistant", "content": [block]},
                    {"role": "user", "content": "Continue"},
                ]
            },
            typed=False,
            stream=False,
        )
        for block in (text, parsed)
    ]
    assert with_members == plain


@pytest.mark.parametrize("stream_helper", [False, True], ids=["create", "stream_helper"])
@pytest.mark.parametrize("scenario", ["tool_call", "web_search"])
async def test_messages_sdk_output_replays_unmodified(scenario: str, stream_helper: bool) -> None:
    """Ensures dumped SDK messages stay valid history although they contain null output fields.

    The Anthropic SDK stream helper also adds a null `parsed_output` to each text block.
    """
    path = _matched_cassette_path(scenario, "messages", "stream-00.yaml")
    recorded = _read_cassette(path)["request"]["body"]
    async with _get_http_client([path], "messages") as http_client:
        if stream_helper:
            sdk = AsyncAnthropic(api_key="test-api-key", http_client=http_client)
            request = {key: value for key, value in recorded.items() if key != "stream"}
            async with sdk.messages.stream(**request) as stream:
                message = await stream.get_final_message()
        else:
            events = await sdk_result(http_client, "messages", recorded)
            message = collect_sdk_response("messages", events)
    history = [
        *recorded["messages"],
        {"role": "assistant", "content": message.model_dump()["content"]},
    ]
    if scenario == "tool_call":
        history.append(
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": block.id, "content": "ok"}
                    for block in message.content
                    if block.type == "tool_use"
                ],
            }
        )
    additions = {"messages": history, "tools": recorded["tools"]}
    sent = await _translate("messages", "responses", additions, typed=False, stream=False)
    assert len(sent["input"]) > len(recorded["messages"])


_SEARCH_CALL = {
    "type": "web_search_call",
    "id": "ws_1",
    "status": "completed",
    "action": {"type": "search", "query": "Molto"},
}
_IMAGE_WITH_FILE = {
    "type": "input_image",
    "image_url": "https://example.com/image.png",
    "file_id": "file_1",
}


@pytest.mark.parametrize("upstream", ["chat/completions", "messages"])
@pytest.mark.parametrize(
    ("items", "match"),
    [
        ([{"role": "user", "content": [_IMAGE_WITH_FILE]}], "file_id"),
        ([_RESPONSES_CALL, {**_RESPONSES_CALL_OUTPUT, "output": [_IMAGE_WITH_FILE]}], "file_id"),
        ([_RESPONSES_CALL, {"type": "function_call_output", "output": "ok"}], "tool_call_id"),
    ],
    ids=["user_image", "output_image", "missing_call_id"],
)
async def test_responses_unrepresentable_history_is_rejected(
    items: list[dict[str, Any]], match: str, upstream: Protocol
) -> None:
    """Ensures a second image reference is not dropped and a missing call ID is not a `KeyError`."""
    await _assert_rejected("responses", upstream, {"input": items}, match)


@pytest.mark.parametrize(
    ("additions", "action", "match"),
    [
        ({"results": [{"type": "text_result", "url": "https://example.com/"}]}, {}, "results"),
        (
            {"status": "searching"},
            {"sources": [{"type": "url", "url": "https://example.com/"}]},
            "unfinished",
        ),
        ({}, {"queries": ["other"]}, "query"),
    ],
    ids=["results", "unfinished_sources", "conflicting_query"],
)
async def test_responses_unrepresentable_searches_are_rejected(
    additions: dict[str, Any], action: dict[str, Any], match: str
) -> None:
    """Ensures search history that a Messages call and result cannot carry is not dropped."""
    search = {**_SEARCH_CALL, "action": {**_SEARCH_CALL["action"], **action}, **additions}
    await _assert_rejected(
        "responses",
        "messages",
        {"input": [search, {"role": "user", "content": "Hello"}]},
        match,
    )


@_FORMS
@pytest.mark.parametrize(
    ("downstream", "upstream", "plain", "with_empty"),
    [
        (
            "responses",
            "messages",
            {"input": [_SEARCH_CALL, {"role": "user", "content": "Hello"}]},
            {"input": [{**_SEARCH_CALL, "results": []}, {"role": "user", "content": "Hello"}]},
        ),
        (
            "messages",
            "responses",
            {"system": [_MESSAGES_TEXT], "messages": [{"role": "user", "content": "Hello"}]},
            {
                "system": [{**_MESSAGES_TEXT, "citations": []}],
                "messages": [{"role": "user", "content": [{**_MESSAGES_TEXT, "citations": []}]}],
            },
        ),
    ],
    ids=["search_results", "input_citations"],
)
async def test_empty_untranslated_lists_are_accepted(
    downstream: Protocol,
    upstream: Protocol,
    plain: dict[str, Any],
    with_empty: dict[str, Any],
    typed: bool,
) -> None:
    """Ensures an empty list is not mistaken for data, which a lazily validated list would be."""
    sent = [
        await _translate(downstream, upstream, additions, typed=typed, stream=False)
        for additions in (plain, with_empty)
    ]
    assert sent[0] == sent[1]


_DOCUMENT_CITED_TEXT = {
    **_MESSAGES_TEXT,
    "citations": [
        {
            "type": "char_location",
            "cited_text": "Hello",
            "document_index": 0,
            "document_title": None,
            "start_char_index": 0,
            "end_char_index": 5,
        }
    ],
}


@pytest.mark.parametrize("upstream", ["responses", "chat/completions"])
@pytest.mark.parametrize(
    "additions",
    [
        {"messages": [{"role": "user", "content": [_DOCUMENT_CITED_TEXT]}]},
        {"system": [_DOCUMENT_CITED_TEXT]},
        {
            "messages": [
                {"role": "assistant", "content": [_MESSAGES_TOOL_USE]},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "call_1",
                            "content": [_DOCUMENT_CITED_TEXT],
                        }
                    ],
                },
            ]
        },
    ],
    ids=["user", "system", "tool_result"],
)
async def test_messages_input_citations_are_rejected(
    additions: dict[str, Any], upstream: Protocol
) -> None:
    """Ensures citations on input text are rejected like those on assistant text."""
    await _assert_rejected("messages", upstream, additions, "citations")


async def test_messages_indirect_search_results_are_rejected() -> None:
    """Ensures a search result keeps its caller check when the call itself has no caller."""
    result = {
        **_MESSAGES_SEARCH_RESULT,
        "caller": {"type": "code_execution_20250825", "tool_id": "srvtoolu_2"},
    }
    await _assert_rejected(
        "messages",
        "responses",
        {
            "messages": [
                {"role": "assistant", "content": [_MESSAGES_SEARCH, result]},
                {"role": "user", "content": "Continue"},
            ]
        },
        "directly invoked",
    )


@pytest.mark.parametrize("upstream", ["responses", "chat/completions"])
async def test_messages_empty_user_message_is_preserved(upstream: Protocol) -> None:
    """Ensures an empty user message does not vanish and join its neighbors, as on other routes."""
    question = {"role": "user", "content": "Hello"}
    sent = await _translate(
        "messages",
        upstream,
        {"messages": [question, {"role": "user", "content": []}, question]},
        typed=False,
        stream=False,
    )
    items = sent["input" if upstream == "responses" else "messages"]
    assert [bool(item["content"]) for item in items] == [True, False, True]


@_FORMS
@pytest.mark.parametrize(
    ("plain", "with_default"),
    [
        (
            {"thinking": {"type": "adaptive"}},
            {"thinking": {"type": "adaptive", "display": None}},
        ),
        (
            {"tools": [{"name": "lookup", "input_schema": {"type": "object"}}]},
            {
                "tools": [
                    {
                        "name": "lookup",
                        "input_schema": {"type": "object"},
                        "allowed_callers": ["direct"],
                        "input_examples": [],
                    }
                ]
            },
        ),
        (
            {"tools": [{"type": "web_search_20250305", "name": "web_search"}]},
            {
                "tools": [
                    {
                        "type": "web_search_20250305",
                        "name": "web_search",
                        "cache_control": None,
                        "defer_loading": False,
                        "strict": False,
                    }
                ]
            },
        ),
    ],
    ids=["thinking", "function_tool", "search_tool"],
)
async def test_messages_default_values_are_accepted(
    plain: dict[str, Any], with_default: dict[str, Any], typed: bool
) -> None:
    """Ensures an explicit provider default translates in the same way as its omission."""
    sent = [
        await _translate("messages", "responses", additions, typed=typed, stream=False)
        for additions in (plain, with_default)
    ]
    assert sent[0] == sent[1]


@pytest.mark.parametrize(("downstream", "upstream"), ROUTES)
async def test_coordinators_reject_caller_defined_models(
    downstream: Protocol, upstream: Protocol
) -> None:
    """Ensures unsupported caller models fail before transport on every route."""
    path = _matched_cassette_path("simple_text", downstream, "stream-00.yaml")
    body = _read_cassette(path)["request"]["body"]
    request = create_model("CallerRequest", **{key: (Any, value) for key, value in body.items()})()
    requests: list[Request] = []
    async with _get_http_client([], requests=requests) as http_client:
        with pytest.raises(TypeError, match=_REQUEST_MODELS[downstream].__name__):
            await get_coordinator(Molto(http_client=http_client), downstream)(
                body=request, endpoint=upstream, api_key="test-api-key"
            )
    assert not requests


@pytest.mark.parametrize(("downstream", "upstream"), _TRANSLATED_ROUTES)
async def test_translated_molto_model_inputs_retain_sdk_parity(
    downstream: Protocol, upstream: Protocol
) -> None:
    """Ensures supported Molto model bodies retain translated request and response parity."""
    path = _matched_cassette_path("simple_text", downstream, "stream-00.yaml")
    upstream_path = _matched_cassette_path("simple_text", upstream, "stream-00.yaml")
    body = deepcopy(_read_cassette(path)["request"]["body"])
    request = _REQUEST_MODELS[downstream].model_validate({**body, "stream": False})
    async with _get_http_client([upstream_path], upstream, translated=True) as http_client:
        result = await get_coordinator(Molto(http_client=http_client), downstream)(
            body=request, endpoint=upstream, api_key="test-api-key"
        )
    await _assert_text_response_parity(result, downstream, "stream")


@pytest.mark.parametrize("max_tokens", ["missing", None])
async def test_native_messages_preserve_local_sdk_argument_errors(max_tokens):
    """Ensures SDK-local argument failures remain identical and make no HTTP request."""
    body = {"model": "test", "messages": [{"role": "user", "content": "hello"}]}
    if max_tokens != "missing":
        body["max_tokens"] = max_tokens
    requests: list[Request] = []
    async with _get_http_client([], requests=requests) as http_client:
        with pytest.raises(TypeError) as reference:
            await sdk_result(http_client, "messages", body)
        with pytest.raises(TypeError) as actual:
            await Molto(http_client=http_client).messages(body=body, api_key="test-api-key")
    assert str(actual.value) == str(reference.value)
    assert not requests


@pytest.mark.parametrize("protocol", PROTOCOLS)
@pytest.mark.parametrize("marker", ["omit", "not-given"])
async def test_native_requests_preserve_sdk_omission_markers(protocol: Protocol, marker: str):
    """Ensures SDK omission markers reach the SDK without premature JSON serialization."""
    path = _matched_cassette_path("simple_text", protocol, "stream-00.yaml")
    expected = deepcopy(_read_cassette(path)["request"]["body"])
    markers = (
        {"omit": anthropic_omit, "not-given": ANTHROPIC_NOT_GIVEN}
        if protocol == "messages"
        else {"omit": openai_omit, "not-given": OPENAI_NOT_GIVEN}
    )
    body = {**expected, "temperature": markers[marker]}
    async with _get_http_client([path], protocol, expected_body=expected) as http_client:
        reference = await sdk_result(http_client, protocol, body)
    async with _get_http_client([path], protocol, expected_body=expected) as http_client:
        stream = await get_coordinator(Molto(http_client=http_client), protocol)(
            body=body, api_key="test-api-key"
        )
        async with stream:
            events = [event async for event in stream]
    assert [type(event) for event in events] == [type(event) for event in reference]
    assert [event.model_dump() for event in events] == [event.model_dump() for event in reference]
    assert body["temperature"] is markers[marker]


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_native_requests_preserve_iterable_history(protocol: Protocol):
    """Ensures inspecting native history does not consume SDK-supported input iterables."""
    path = _matched_cassette_path("simple_text", protocol, "stream-00.yaml")
    expected = deepcopy(_read_cassette(path)["request"]["body"])
    body = deepcopy(expected)
    history_key = "input" if protocol == "responses" else "messages"
    for item in body[history_key]:
        item["content"] = iter(item["content"])
    body[history_key] = iter(body[history_key])
    async with _get_http_client([path], protocol, expected_body=expected) as http_client:
        reference = await sdk_result(http_client, protocol, expected)
    async with _get_http_client([path], protocol, expected_body=expected) as http_client:
        stream = await get_coordinator(Molto(http_client=http_client), protocol)(
            body=body, api_key="test-api-key"
        )
        async with stream:
            events = [event async for event in stream]
    assert [type(event) for event in events] == [type(event) for event in reference]
    assert [event.model_dump() for event in events] == [event.model_dump() for event in reference]


@pytest.mark.parametrize("protocol", PROTOCOLS)
async def test_native_requests_reject_nested_caller_models(protocol: Protocol) -> None:
    """Ensures unsupported nested models cannot become iterable field/value pairs."""

    class CallerMetadata(BaseModel):
        label: str = "example"

    path = _matched_cassette_path("simple_text", protocol, "stream-00.yaml")
    body = deepcopy(_read_cassette(path)["request"]["body"])
    body["metadata"] = CallerMetadata()
    requests: list[Request] = []
    async with _get_http_client([], requests=requests) as http_client:
        with pytest.raises(TypeError, match="Serialize caller-defined Pydantic models"):
            await get_coordinator(Molto(http_client=http_client), protocol)(
                body=body, api_key="test-api-key"
            )
    assert not requests
