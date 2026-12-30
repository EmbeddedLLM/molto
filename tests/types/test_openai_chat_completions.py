import inspect

import pytest
from openai.resources.chat.completions.completions import AsyncCompletions
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from pydantic import ValidationError

from molto.types.openai_chat_completions import (
    OpenAIChatCompletionsCreateRequest,
    OpenAIChatCompletionsResponse,
    OpenAIChatCompletionsStreamChunk,
)


def test_request_fields_match_chat_completions_create_parameters():
    signature = inspect.signature(AsyncCompletions.create)
    transport_parameters = {"self", "extra_headers", "extra_query", "extra_body", "timeout"}
    sdk_parameters = {
        parameter.name
        for parameter in signature.parameters.values()
        if parameter.name not in transport_parameters
    }

    assert set(OpenAIChatCompletionsCreateRequest.model_fields) == sdk_parameters


def test_request_dump_is_ready_for_chat_completions_create():
    body = OpenAIChatCompletionsCreateRequest(
        messages=[{"role": "user", "content": "Hello"}],
        model="gpt-4o-mini",
        temperature=0.2,
    )

    assert body.model_dump() == {
        "messages": [{"role": "user", "content": "Hello"}],
        "model": "gpt-4o-mini",
        "temperature": 0.2,
    }


@pytest.mark.parametrize("role", ["system", "developer", "user", "assistant"])
def test_request_dump_preserves_content_part_lists(role):
    """Ensures validation and repeated serialization preserve message and part boundaries."""
    body = OpenAIChatCompletionsCreateRequest(
        messages=[
            {
                "role": role,
                "content": [
                    {"type": "text", "text": "Part one"},
                    {"type": "text", "text": "Part two"},
                ],
            },
            {
                "role": role,
                "content": [{"type": "text", "text": "Follow-up"}],
            },
        ],
        model="gpt-4o-mini",
    )

    expected = {
        "messages": [
            {
                "role": role,
                "content": [
                    {"type": "text", "text": "Part one"},
                    {"type": "text", "text": "Part two"},
                ],
            },
            {
                "role": role,
                "content": [{"type": "text", "text": "Follow-up"}],
            },
        ],
        "model": "gpt-4o-mini",
    }
    assert body.model_dump() == expected
    assert body.model_dump() == expected


@pytest.mark.parametrize("role", ["system", "developer", "assistant"])
def test_request_rejects_malformed_instruction_content_parts(role):
    """Asserts that local schema extensions reject instruction and assistant parts lacking text."""
    with pytest.raises(ValidationError):
        OpenAIChatCompletionsCreateRequest(
            messages=[{"role": role, "content": [{"type": "text"}]}],
            model="gpt-4o-mini",
        )


def test_request_dump_preserves_tool_content_part_lists():
    body = OpenAIChatCompletionsCreateRequest(
        messages=[
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [
                    {"type": "text", "text": "Part one"},
                    {"type": "text", "text": "Part two"},
                ],
            }
        ],
        model="gpt-4o-mini",
    )

    expected = {
        "messages": [
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": [
                    {"type": "text", "text": "Part one"},
                    {"type": "text", "text": "Part two"},
                ],
            }
        ],
        "model": "gpt-4o-mini",
    }
    assert body.model_dump() == expected
    assert body.model_dump() == expected


def test_request_tool_calls_remain_repeatable():
    """Ensures repeated request serialization retains assistant tool-call history."""
    body = {
        "model": "model",
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            }
        ],
    }
    request = OpenAIChatCompletionsCreateRequest.model_validate(body)
    assert request.model_dump() == body
    assert request.model_dump() == body


@pytest.mark.parametrize(
    "additions",
    [
        {
            "tool_choice": {
                "type": "allowed_tools",
                "allowed_tools": {
                    "mode": "auto",
                    "tools": [{"type": "function", "function": {"name": "lookup"}}],
                },
            }
        },
        {"prediction": {"type": "content", "content": [{"type": "text", "text": "Draft"}]}},
    ],
    ids=["allowed_tools", "prediction"],
)
def test_request_settings_remain_repeatable(additions):
    """Ensures repeated serialization keeps the lists inside native-only Chat settings."""
    body = {"model": "model", "messages": [], **additions}
    request = OpenAIChatCompletionsCreateRequest.model_validate(body)
    assert request.model_dump() == body
    assert request.model_dump() == body


def test_request_validates_tool_calls_eagerly():
    """Ensures malformed tool calls fail before adapters consume the request."""
    with pytest.raises(ValidationError):
        OpenAIChatCompletionsCreateRequest(
            model="model",
            messages=[
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "call_1", "type": "function", "function": {"name": "lookup"}}
                    ],
                }
            ],
        )


@pytest.mark.parametrize(
    "content",
    [
        [{"type": "image_url", "image_url": {}}],
        [
            {
                "type": "image_url",
                "image_url": {"url": "https://example.test/image.png", "detail": "ultra"},
            }
        ],
    ],
    ids=["malformed-image", "unsupported-image-detail"],
)
def test_request_rejects_unsupported_user_content(content):
    with pytest.raises(ValidationError):
        OpenAIChatCompletionsCreateRequest(
            messages=[{"role": "user", "content": content}],
            model="gpt-4o-mini",
        )


def test_request_rejects_ultrafast_service_tier():
    """Asserts that Chat Completions rejects `ultrafast`, which only the Responses SDK accepts."""
    with pytest.raises(ValidationError, match="service_tier"):
        OpenAIChatCompletionsCreateRequest(
            messages=[{"role": "user", "content": "Hello"}],
            model="gpt-6-astra",
            service_tier="ultrafast",
        )


def test_non_streaming_chat_completion_uses_sdk_model():
    assert OpenAIChatCompletionsResponse is ChatCompletion
    assert set(OpenAIChatCompletionsResponse.model_fields) == {
        "id",
        "choices",
        "created",
        "metadata",
        "model",
        "object",
        "moderation",
        "service_tier",
        "system_fingerprint",
        "usage",
    }

    response = OpenAIChatCompletionsResponse.model_validate(
        {
            "id": "chatcmpl_123",
            "choices": [],
            "created": 1,
            "model": "gpt-4o-mini",
            "object": "chat.completion",
        }
    )

    assert response.id == "chatcmpl_123"


def test_streaming_chat_completion_chunk_uses_sdk_model():
    assert OpenAIChatCompletionsStreamChunk is ChatCompletionChunk
    assert set(OpenAIChatCompletionsStreamChunk.model_fields) == {
        "id",
        "choices",
        "created",
        "model",
        "object",
        "obfuscation",
        "moderation",
        "service_tier",
        "system_fingerprint",
        "usage",
    }

    chunk = OpenAIChatCompletionsStreamChunk.model_validate(
        {
            "id": "chatcmpl_123",
            "choices": [],
            "created": 1,
            "model": "gpt-4o-mini",
            "object": "chat.completion.chunk",
        }
    )

    assert chunk.object == "chat.completion.chunk"
