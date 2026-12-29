"""Independent Anthropic recordings for redacted thinking and its translated continuation."""

from pathlib import Path

import pytest
from anthropic import BadRequestError as AnthropicBadRequestError
from httpx import AsyncClient, MockTransport, Request, Response
from openai import BadRequestError as OpenAIBadRequestError
from openai.types.chat import ChatCompletion
from openai.types.responses import Response as OpenAIResponse

from molto import Molto
from molto.types.exceptions import UnsupportedInput
from molto.utils.io import json_loads
from molto.utils.test import assert_stream_lifecycle, collect_sdk_response
from tests.core.test_anthropic_web_search import _sdk_events
from tests.core.test_interface import _get_http_client, _read_cassette
from tests.destinations import base_url_for

REDACTED = (
    Path(__file__).parents[1]
    / "cassettes"
    / "conversational"
    / "native"
    / "redacted_thinking"
    / "anthropic-messages-stream-00.yaml"
)
CONTINUATION = REDACTED.parent / "anthropic-messages-stream-01.yaml"
# Recorded through the Chat Completions route, with hosted search.
SEARCH_REDACTED = REDACTED.parents[1] / "redacted_thinking_search" / REDACTED.name
SEARCH_CONTINUATION = SEARCH_REDACTED.parent / CONTINUATION.name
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


def _chat_body(stream: bool, recording: Path = REDACTED):
    native = _read_cassette(recording)["request"]["body"]
    return {
        "model": native["model"],
        "messages": [{"role": "user", "content": native["messages"][0]["content"][0]["text"]}],
        "max_completion_tokens": native["max_tokens"],
        "reasoning_effort": native["output_config"]["effort"],
        # The hosted-search recording declares the `web_search` tool.
        **({"web_search_options": {}} if "tools" in native else {}),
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
                body=body,
                endpoint=endpoint,
                provider=provider,
                api_key="test-api-key",
                base_url=base_url_for(provider, endpoint),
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
async def test_recorded_redacted_thinking_requires_a_chat_namespace(stream: bool):
    """Ensures Chat Completions output rejects redacted thinking without a namespace.

    Chat has no standard field for opaque reasoning state.
    The `extra_content_namespace` selects where it goes, as it does for signatures.
    """
    async with _get_http_client([REDACTED], "messages") as http_client:
        with pytest.raises(ValueError, match="redacted thinking without extra_content_namespace"):
            result = await Molto(http_client=http_client).chat_completions(
                body=_chat_body(stream), endpoint="messages", api_key="test-api-key"
            )
            if stream:
                _ = [chunk async for chunk in result]


@pytest.mark.parametrize("stream", [True, False])
async def test_recorded_redacted_thinking_translates_to_chat_extension(stream: bool):
    """Ensures every `redacted_thinking` block reaches the Chat message, in order.

    Guards against projecting the blocks as signatures.
    The signature field holds one string, so it kept only the last recorded payload.
    """
    reference = collect_sdk_response("messages", await _sdk_events(REDACTED))
    data = await _redacted_data()
    async with _get_http_client([REDACTED], "messages") as http_client:
        result = await Molto(http_client=http_client).chat_completions(
            body=_chat_body(stream),
            endpoint="messages",
            api_key="test-api-key",
            extra_content_namespace="anthropic",
        )
        if stream:
            chunks = [chunk async for chunk in result]
            assert_stream_lifecycle("chat/completions", chunks)
            # Each block arrives complete, so each chunk carries one whole payload.
            assert [
                chunk.choices[0].delta.model_dump(exclude_none=True)
                for chunk in chunks[: len(data)]
            ] == [
                {
                    **({} if index else {"role": "assistant"}),
                    "extra_content": {
                        "anthropic": {
                            "thought_parts": [
                                {"index": index, "type": "redacted_thinking", "data": payload}
                            ]
                        }
                    },
                }
                for index, payload in enumerate(data)
            ]
            result = collect_sdk_response("chat/completions", chunks)

    assert result.choices[0].message.model_dump(exclude_none=True) == {
        "role": "assistant",
        "content": reference.content[-1].text,
        "extra_content": {
            "anthropic": {
                "thought_parts": [
                    {"index": index, "type": "redacted_thinking", "data": payload}
                    for index, payload in enumerate(data)
                ]
            }
        },
    }
    assert result.id == reference.id
    assert result.model == reference.model
    assert result.choices[0].finish_reason == "stop" and reference.stop_reason == "end_turn"
    assert result.usage.completion_tokens == reference.usage.output_tokens


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    ("first", "continuation"),
    [(REDACTED, CONTINUATION), (SEARCH_REDACTED, SEARCH_CONTINUATION)],
    ids=["text", "hosted_search"],
)
async def test_recorded_chat_redacted_history_restores_native_blocks(
    first: Path, continuation: Path, stream: bool
):
    """Ensures replayed Chat history sends the original `redacted_thinking` blocks to Anthropic.

    In the hosted-search recording, the blocks follow the search result.
    Chat does not carry the search blocks, and Anthropic accepted the recorded continuation
    without them: the redacted blocks in their order, followed by the text.
    """
    reference = collect_sdk_response("messages", await _sdk_events(first))
    redacted = [
        block.model_dump(exclude_none=True)
        for block in reference.content
        if block.type == "redacted_thinking"
    ]
    followup_reference = collect_sdk_response("messages", await _sdk_events(continuation))
    native_followup = _read_cassette(continuation)["request"]["body"]
    requests = []
    body = _chat_body(stream, first)
    async with _get_http_client(
        [first, continuation], "messages", requests=requests
    ) as http_client:
        molto = Molto(http_client=http_client)

        async def complete() -> ChatCompletion:
            result = await molto.chat_completions(
                body=body,
                endpoint="messages",
                api_key="test-api-key",
                extra_content_namespace="anthropic",
            )
            if stream:
                result = collect_sdk_response(
                    "chat/completions", [chunk async for chunk in result]
                )
            return result

        # A caller can persist the SDK response as JSON and append its message
        # later; both SDK loading and Molto request validation must retain state.
        restored = ChatCompletion.model_validate_json(
            (await complete()).model_dump_json(exclude_none=True)
        )
        body["messages"] = [
            *body["messages"],
            restored.choices[0].message.model_dump(exclude_none=True),
            {"role": "user", "content": native_followup["messages"][-1]["content"][0]["text"]},
        ]
        result = await complete()

    assert len(requests) == 2
    sent = json_loads(requests[1].content)
    assert sent == native_followup
    # The reference comes from the recorded response, not from the recorded continuation.
    assert len(redacted) > 1
    assert sent["messages"][1]["content"][: len(redacted)] == redacted
    assert [block["type"] for block in sent["messages"][1]["content"][len(redacted) :]] == ["text"]
    assert result.choices[0].message.content == followup_reference.content[-1].text


@pytest.mark.parametrize("stream", [True, False])
async def test_chat_redacted_history_is_rejected_for_responses_upstream(stream: bool):
    """Ensures Chat history with redacted thinking fails before transport to a Responses upstream.

    Without the rejection, the Anthropic payload reaches that upstream
    as the `encrypted_content` of an ordinary reasoning item.
    """
    body = _chat_body(stream)
    body["messages"] = [
        *body["messages"],
        {
            "role": "assistant",
            "content": "Answer",
            "extra_content": {
                "anthropic": {
                    "thought_parts": [
                        {"type": "redacted_thinking", "data": payload}
                        for payload in await _redacted_data()
                    ]
                }
            },
        },
        {"role": "user", "content": "Continue"},
    ]
    requests = []

    def handle(request: Request) -> Response:
        requests.append(request)
        return _fail_on_http(request)

    async with AsyncClient(transport=MockTransport(handle)) as http_client:
        with pytest.raises(UnsupportedInput, match="Responses cannot represent redacted"):
            await Molto(http_client=http_client).chat_completions(
                body=body,
                endpoint="responses",
                api_key="test-api-key",
                extra_content_namespace="anthropic",
            )
    assert requests == []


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
