"""Independent Anthropic recordings for redacted thinking and its translated continuation."""

from pathlib import Path

import pytest
from anthropic import BadRequestError as AnthropicBadRequestError
from httpx import AsyncClient, MockTransport, Request, Response
from openai import BadRequestError as OpenAIBadRequestError
from openai.types.responses import Response as OpenAIResponse

from molto import Molto
from molto.types.exceptions import UnsupportedInput
from molto.utils.io import json_loads
from molto.utils.test import assert_stream_lifecycle, collect_sdk_response
from tests.core.test_anthropic_web_search import _sdk_events
from tests.core.test_interface import _get_http_client, _read_cassette

REDACTED = (
    Path(__file__).parents[1]
    / "cassettes"
    / "anthropic"
    / "redacted_thinking"
    / "anthropic-messages-stream-00.yaml"
)
CONTINUATION = REDACTED.parent / "anthropic-messages-stream-01.yaml"
EXTRA_CONTENT = {"anthropic": {"type": "redacted_thinking"}}


def _responses_body(stream: bool):
    native = _read_cassette(REDACTED)["request"]["body"]
    return {
        "model": native["model"],
        "input": [
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": native["messages"][0]["content"][0]["text"]}
                ],
            }
        ],
        "max_output_tokens": native["max_tokens"],
        "reasoning": {"effort": native["output_config"]["effort"]},
        "stream": stream,
    }


async def _redacted_data() -> list[str]:
    """Return the recorded opaque payloads; their number differs between recordings."""
    reference = collect_sdk_response("messages", await _sdk_events(REDACTED))
    data = [block.data for block in reference.content if block.type == "redacted_thinking"]
    assert len(data) > 1
    return data


def _fail_on_http(request: Request) -> Response:
    raise AssertionError("The request must fail before HTTP")


async def test_recorded_redacted_thinking_preserves_native_sdk_events():
    """Ensures native Messages passthrough returns recorded `redacted_thinking` blocks unchanged."""
    expected = await _sdk_events(REDACTED)
    async with _get_http_client([REDACTED], "messages") as http_client:
        stream = await Molto(http_client=http_client).messages(
            body=_read_cassette(REDACTED)["request"]["body"],
            endpoint="messages",
            api_key="test-api-key",
        )
        actual = [event async for event in stream]
    assert_stream_lifecycle("messages", actual)
    assert [event.model_dump(exclude_unset=True) for event in actual] == [
        event.model_dump(exclude_unset=True) for event in expected
    ]
    assert [
        event.content_block.data
        for event in actual
        if event.type == "content_block_start" and event.content_block.type == "redacted_thinking"
    ] == await _redacted_data()


@pytest.mark.parametrize("stream", [True, False])
async def test_recorded_redacted_thinking_translates_to_encrypted_reasoning(stream: bool):
    """Ensures each `redacted_thinking` block becomes one ordered, marked encrypted reasoning item."""
    reference = collect_sdk_response("messages", await _sdk_events(REDACTED))
    data = await _redacted_data()
    async with _get_http_client([REDACTED], "messages") as http_client:
        result = await Molto(http_client=http_client).responses(
            body=_responses_body(stream), endpoint="messages", api_key="test-api-key"
        )
        if stream:
            events = [event async for event in result]
            assert_stream_lifecycle("responses", events)
            # The opaque state arrives complete, so the first snapshot already carries it.
            assert [
                (event.item.encrypted_content, event.item.model_dump()["extra_content"])
                for event in events
                if event.type == "response.output_item.added" and event.item.type == "reasoning"
            ] == [(payload, EXTRA_CONTENT) for payload in data]
            result = collect_sdk_response("responses", events)

    assert [item.type for item in result.output] == [*["reasoning"] * len(data), "message"]
    assert [
        item.model_dump(exclude={"id"}, exclude_none=True) for item in result.output[: len(data)]
    ] == [
        {
            "type": "reasoning",
            "status": "completed",
            "summary": [],
            "content": [],
            "encrypted_content": payload,
            "extra_content": EXTRA_CONTENT,
        }
        for payload in data
    ]
    assert result.id == reference.id
    assert result.model == reference.model
    assert result.status == "completed" and reference.stop_reason == "end_turn"
    assert result.output_text == reference.content[-1].text
    assert result.usage.output_tokens == reference.usage.output_tokens


@pytest.mark.parametrize("stream", [True, False])
async def test_recorded_redacted_history_restores_native_blocks(stream: bool):
    """Ensures replayed Responses history sends the original `redacted_thinking` blocks to Anthropic."""
    native_reference = collect_sdk_response("messages", await _sdk_events(REDACTED))
    followup_reference = collect_sdk_response("messages", await _sdk_events(CONTINUATION))
    native_followup = _read_cassette(CONTINUATION)["request"]["body"]
    requests = []
    body = _responses_body(stream)
    async with _get_http_client(
        [REDACTED, CONTINUATION], "messages", requests=requests
    ) as http_client:
        molto = Molto(http_client=http_client)
        result = await molto.responses(body=body, endpoint="messages", api_key="test-api-key")
        if stream:
            result = collect_sdk_response("responses", [event async for event in result])
        # A caller can persist the SDK response as JSON and append its output
        # later; both SDK loading and Molto request validation must retain state.
        restored = OpenAIResponse.model_validate_json(result.model_dump_json(exclude_none=True))
        history = [item.model_dump(exclude_none=True) for item in restored.output]
        body["input"] = [
            *body["input"],
            *history,
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": native_followup["messages"][-1]["content"][0]["text"],
                    }
                ],
            },
        ]
        result = await molto.responses(body=body, endpoint="messages", api_key="test-api-key")
        if stream:
            events = [event async for event in result]
            assert_stream_lifecycle("responses", events)
            result = collect_sdk_response("responses", events)

    assert len(requests) == 2
    sent = json_loads(requests[1].content)
    assert sent == native_followup
    assert sent["messages"][1]["content"] == [
        block.model_dump(exclude_none=True) for block in native_reference.content
    ]
    assert result.output_text == followup_reference.content[-1].text


@pytest.mark.parametrize(
    ("endpoint", "provider"), [("responses", None), ("responses", "vllm"), ("messages", "vllm")]
)
async def test_redacted_reasoning_metadata_reaches_other_upstream_routes(
    endpoint: str, provider: str | None
):
    """Ensures marked redacted reasoning reaches other routes for the provider to accept or reject.

    Native Responses forwards the marked items unchanged. Translated Messages restores the
    `redacted_thinking` blocks, as it does on the Anthropic route.
    """
    native_reference = collect_sdk_response("messages", await _sdk_events(REDACTED))
    body = _responses_body(False)
    async with _get_http_client([REDACTED], "messages") as http_client:
        result = await Molto(http_client=http_client).responses(
            body=body, endpoint="messages", api_key="test-api-key"
        )
    body["input"].extend(item.model_dump(exclude_none=True) for item in result.output)
    requests: list[Request] = []

    def reject(request: Request) -> Response:
        requests.append(request)
        error = {"type": "invalid_request_error", "message": "rejected"}
        return Response(400, json={"type": "error", "error": error})

    async with AsyncClient(transport=MockTransport(reject)) as http_client:
        with pytest.raises((OpenAIBadRequestError, AnthropicBadRequestError), match="rejected"):
            await Molto(http_client=http_client).responses(
                body=body, endpoint=endpoint, provider=provider, api_key="test-api-key"
            )
    assert len(requests) == 1
    sent = json_loads(requests[0].content)
    if endpoint == "responses":
        assert sent["input"] == body["input"]
    else:
        assert sent["messages"][1]["content"] == [
            block.model_dump(exclude_none=True) for block in native_reference.content
        ]


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("namespace", [None, "anthropic"])
async def test_recorded_redacted_thinking_is_rejected_by_chat_completions(
    namespace: str | None, stream: bool
):
    """Ensures Chat Completions output rejects redacted thinking with or without a namespace.

    A namespace gives Chat one message-level signature. Without the rejection,
    the recorded blocks lose their type and all payloads except the last.
    """
    native = _read_cassette(REDACTED)["request"]["body"]
    body = {
        "model": native["model"],
        "messages": [{"role": "user", "content": native["messages"][0]["content"][0]["text"]}],
        "max_completion_tokens": native["max_tokens"],
        "reasoning_effort": native["output_config"]["effort"],
        "stream": stream,
    }
    async with _get_http_client([REDACTED], "messages") as http_client:
        with pytest.raises(ValueError, match="cannot preserve redacted thinking"):
            result = await Molto(http_client=http_client).chat_completions(
                body=body,
                endpoint="messages",
                api_key="test-api-key",
                extra_content_namespace=namespace,
            )
            if stream:
                _ = [chunk async for chunk in result]


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    ("provider", "namespace"), [(None, None), (None, "anthropic"), ("gemini", None)]
)
async def test_redacted_reasoning_history_is_rejected_for_chat_upstreams(
    provider: str | None, namespace: str | None, stream: bool
):
    """Ensures marked redacted history fails before transport to a Chat Completions upstream.

    A namespace would send each recorded payload as a signature of that namespace,
    for example `extra_content.google.thought_signature` for Gemini.
    """
    body = _responses_body(False)
    async with _get_http_client([REDACTED], "messages") as http_client:
        result = await Molto(http_client=http_client).responses(
            body=body, endpoint="messages", api_key="test-api-key"
        )
    body["stream"] = stream
    body["input"].extend(item.model_dump(exclude_none=True) for item in result.output)
    requests = []

    def handle(request: Request) -> Response:
        requests.append(request)
        return _fail_on_http(request)

    async with AsyncClient(transport=MockTransport(handle)) as http_client:
        with pytest.raises(UnsupportedInput, match="cannot represent redacted thinking"):
            await Molto(http_client=http_client).responses(
                body=body,
                endpoint="chat/completions",
                provider=provider,
                api_key="test-api-key",
                extra_content_namespace=namespace,
            )
    assert requests == []


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("endpoint", ["responses", "chat/completions"])
async def test_messages_redacted_history_is_rejected_for_openai_upstreams(
    endpoint: str, stream: bool
):
    """Ensures Anthropic-only redacted history fails before transport to an OpenAI protocol."""
    body = {**_read_cassette(CONTINUATION)["request"]["body"], "stream": stream}
    requests = []

    def handle(request: Request) -> Response:
        requests.append(request)
        return _fail_on_http(request)

    async with AsyncClient(transport=MockTransport(handle)) as http_client:
        with pytest.raises(UnsupportedInput, match="redacted_thinking"):
            await Molto(http_client=http_client).messages(
                body=body, endpoint=endpoint, api_key="test-api-key"
            )
    assert requests == []
