import inspect

import pytest
from anthropic.lib.streaming._messages import accumulate_event
from anthropic.resources.messages.messages import AsyncMessages
from anthropic.types import Message, RawMessageStreamEvent, WebSearchToolResultBlock
from pydantic import ValidationError

from molto.types.anthropic_messages import (
    AnthropicMessagesCreateRequest,
    AnthropicMessagesResponse,
    AnthropicMessagesStreamEvent,
    AnthropicMessagesStreamEventAdapter,
)


def test_request_fields_match_messages_create_body_parameters():
    signature = inspect.signature(AsyncMessages.create)
    transport_parameters = {"self", "extra_headers", "extra_query", "extra_body", "timeout"}
    sdk_parameters = {
        parameter.name
        for parameter in signature.parameters.values()
        if parameter.name not in transport_parameters
    }

    assert set(AnthropicMessagesCreateRequest.model_fields) == sdk_parameters


def test_request_dump_accepts_compatible_thinking_history_without_signature():
    body = {
        "max_tokens": 2048,
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "2+2=4"},
                    {"type": "text", "text": "4"},
                ],
            },
        ],
        "model": "reasoning-model",
        "stream": True,
        "thinking": {"type": "adaptive", "display": "summarized"},
    }

    assert AnthropicMessagesCreateRequest.model_validate(body).model_dump() == body


@pytest.mark.parametrize("location", ["message", "tool-result", "system"])
def test_request_citations_remain_repeatable(location):
    """Ensures repeated request serialization retains nested text and citation history."""
    text = {
        "type": "text",
        "text": "An answer",
        "citations": [
            {
                "type": "web_search_result_location",
                "cited_text": "An answer",
                "encrypted_index": "opaque-index",
                "title": "Example",
                "url": "https://example.com/",
            }
        ],
    }
    body = {"model": "model", "max_tokens": 100, "messages": []}
    if location == "system":
        body["system"] = [text]
    else:
        content = (
            {"type": "tool_result", "tool_use_id": "call_1", "content": [text]}
            if location == "tool-result"
            else text
        )
        body["messages"] = [{"role": "user", "content": [content]}]
    request = AnthropicMessagesCreateRequest.model_validate(body)
    assert request.model_dump() == body
    assert request.model_dump() == body


def test_request_tool_examples_remain_repeatable():
    """Ensures repeated serialization keeps custom tool input examples."""
    tool = {"name": "lookup", "input_schema": {"type": "object"}, "input_examples": [{"q": "x"}]}
    request = AnthropicMessagesCreateRequest(model="m", max_tokens=1, messages=[], tools=[tool])
    assert request.model_dump()["tools"] == [tool]
    assert request.model_dump()["tools"] == [tool]


@pytest.mark.parametrize("location", ["tool-result", "citations", "system-citations"])
def test_request_validates_nested_iterables_eagerly(location):
    """Ensures malformed nested content fails before adapters consume the request."""
    body = {"model": "model", "max_tokens": 100, "messages": []}
    if location == "tool-result":
        content = {
            "type": "tool_result",
            "tool_use_id": "call_1",
            "content": [{"type": "text", "text": 42}],
        }
    else:
        content = {"type": "text", "text": "An answer", "citations": [{"type": "invalid"}]}
    if location == "system-citations":
        body["system"] = [content]
    else:
        body["messages"] = [{"role": "user", "content": [content]}]
    with pytest.raises(ValidationError):
        AnthropicMessagesCreateRequest.model_validate(body)


@pytest.mark.parametrize("sdk_block", [False, True])
@pytest.mark.parametrize(
    "content",
    [
        [],
        [
            {
                "type": "web_search_result",
                "url": "https://example.com/",
                "title": "Example",
                "encrypted_content": "opaque-content",
                "page_age": "1 day",
            }
        ],
        {"type": "web_search_tool_result_error", "error_code": "unavailable"},
    ],
    ids=["empty", "sources", "error"],
)
def test_request_preserves_search_result_history(content, sdk_block):
    """Ensures source lists stay eager and empty results survive dict and SDK history input."""
    block = {"type": "web_search_tool_result", "tool_use_id": "search_1", "content": content}
    request = AnthropicMessagesCreateRequest(
        model="model",
        max_tokens=100,
        messages=[
            {
                "role": "assistant",
                "content": [WebSearchToolResultBlock(**block) if sdk_block else block],
            }
        ],
    )
    result = request.messages[0].content[0]
    result_content = result["content"] if isinstance(result, dict) else result.content
    if isinstance(content, list):
        assert isinstance(result_content, list)
    first_dump = request.model_dump()
    assert first_dump["messages"][0]["content"] == [block]
    assert request.model_dump() == first_dump


@pytest.mark.parametrize(
    "source",
    [
        {"type": "web_search_result"},
        {
            "type": "web_search_result",
            "url": 42,
            "title": "Example",
            "encrypted_content": "opaque-content",
        },
    ],
    ids=["missing-fields", "invalid-url"],
)
def test_request_validates_search_sources_eagerly(source):
    """Ensures malformed search sources fail at request construction before iteration or transport."""
    with pytest.raises(ValidationError):
        AnthropicMessagesCreateRequest(
            model="model",
            max_tokens=100,
            messages=[
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "web_search_tool_result",
                            "tool_use_id": "search_1",
                            "content": [source],
                        }
                    ],
                }
            ],
        )


def test_result_types_use_sdk_models():
    assert AnthropicMessagesResponse is Message
    assert AnthropicMessagesStreamEvent is RawMessageStreamEvent


def test_sdk_signature_delta_replaces_initial_thinking_signature():
    # Exercise the pinned SDK accumulator directly so Molto's own state handling
    # cannot mask a change in this compatibility behavior.
    message_start = AnthropicMessagesStreamEventAdapter.validate_python(
        {
            "type": "message_start",
            "message": {
                "id": "msg_123",
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": "model",
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 0},
            },
        }
    )
    content_block_start = AnthropicMessagesStreamEventAdapter.validate_python(
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "thinking",
                "thinking": "",
                "signature": "initial-state",
            },
        }
    )
    signature_delta = AnthropicMessagesStreamEventAdapter.validate_python(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "signature_delta",
                "signature": "replacement-state",
            },
        }
    )

    snapshot = accumulate_event(event=message_start, current_snapshot=None)
    snapshot = accumulate_event(event=content_block_start, current_snapshot=snapshot)
    thinking = snapshot.content[0]
    assert thinking.type == "thinking"
    assert thinking.signature == "initial-state"

    snapshot = accumulate_event(event=signature_delta, current_snapshot=snapshot)
    thinking = snapshot.content[0]
    assert thinking.type == "thinking"
    assert thinking.signature == "replacement-state"


def test_stream_adapter_uses_official_response_service_tiers():
    event = {
        "type": "message_start",
        "message": {
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": "model",
            "stop_reason": None,
            "stop_sequence": None,
            "usage": {
                "input_tokens": 1,
                "output_tokens": 0,
                "service_tier": "standard",
            },
        },
    }

    parsed = AnthropicMessagesStreamEventAdapter.validate_python(event)
    assert parsed.message.usage.service_tier == "standard"

    event["message"]["usage"]["service_tier"] = "auto"
    with pytest.raises(ValidationError):
        AnthropicMessagesStreamEventAdapter.validate_python(event)
