from collections.abc import AsyncIterator

import httpx
import pytest
from openai import NotFoundError

from molto.adapters.openai import OpenAIChatCompletionsAdapter, OpenAIResponsesAdapter
from molto.providers import ClientCapabilities
from molto.types.exceptions import ModelNotFoundError, UnsupportedInput
from molto.types.normalized import (
    AssistantInput,
    CacheBreakpoint,
    ModelResponseStreamEvent,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    PromptCache,
    Reasoning,
    ResponseEndEvent,
    ResponseStartEvent,
    SystemPrompt,
    TextDelta,
    TextInput,
    TextOutput,
    Thinking,
    ThinkingDelta,
    ToolCall,
    ToolCallDelta,
    Usage,
    UserInput,
)
from molto.types.openai_chat_completions import (
    OpenAIChatCompletionsCreateRequest,
    OpenAIChatCompletionsResponse,
)
from molto.types.openai_responses import (
    OpenAIResponsesCreateRequest,
    OpenAIResponsesResponse,
)
from molto.upstream.openai import OpenAIChatCompletionsClient, OpenAIResponsesClient
from molto.upstream.registry import LLM_CLIENTS
from molto.upstream.vllm import VLLMResponsesClient

_CAPABILITIES = OpenAIResponsesClient._build_capabilities()


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"query": {"type": "string"}}},
        {"type": "object", "properties": {}, "additionalProperties": False},
    ],
)
def test_responses_default_strictness_preserves_schema(schema):
    """Ensures the strict default neither repairs schemas nor mutates the caller's tool."""
    request = OpenAIResponsesCreateRequest(
        model="m",
        input="Hello",
        tools=[{"type": "function", "name": "lookup", "parameters": schema}],
    )
    original = request.model_dump()
    normalized = OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(request)
    assert normalized.tools[0].strict is True
    assert normalized.tools[0].parameters == schema
    assert request.model_dump() == original


@pytest.mark.parametrize(
    "content",
    [
        "a",
        [{"role": "user", "content": "a"}],
        [{"role": "user", "content": [{"type": "input_text", "text": "a"}]}],
    ],
    ids=["string", "easy-message", "typed-message"],
)
def test_responses_text_input(content):
    request = OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(
        OpenAIResponsesCreateRequest(input=content, model="m")
    )
    assert request.input == [UserInput(content=[TextInput(content="a")])]


@pytest.mark.parametrize(
    "content",
    [
        [{"role": "developer", "content": "a"}],
        [{"role": "system", "content": [{"type": "input_text", "text": "a"}]}],
    ],
    ids=["easy-message", "typed-message"],
)
def test_responses_developer_role_normalization(content):
    request = OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(
        OpenAIResponsesCreateRequest(input=content, model="m")
    )
    assert request.input == [SystemPrompt(content="a")]


def test_responses_normalizes_assistant_messages_without_flattening_parts():
    """Ensures Responses preserves message boundaries, IDs, markers, and standalone items."""
    request = OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(
        OpenAIResponsesCreateRequest(
            model="m",
            input=[
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "content": [{"type": "reasoning_text", "text": "Plan"}],
                    "summary": [],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "id": "msg_1",
                    "status": "completed",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "First",
                            "annotations": [],
                            "prompt_cache_breakpoint": {"mode": "explicit"},
                        },
                        {"type": "output_text", "text": "Second", "annotations": []},
                    ],
                },
                {"role": "assistant", "content": "Follow-up"},
                {"role": "assistant", "content": []},
                {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_1",
                    "name": "weather",
                    "arguments": "{}",
                },
            ],
        )
    )

    assert request.input == [
        Thinking(content="Plan", summary="", id="rs_1"),
        AssistantInput(
            id="msg_1",
            content=[
                TextOutput(content="First", cache_breakpoint=CacheBreakpoint()),
                TextOutput(content="Second"),
            ],
        ),
        AssistantInput(content=[TextOutput(content="Follow-up")]),
        AssistantInput(content=[]),
        ToolCall(tool_name="weather", args="{}", tool_call_id="call_1", id="fc_1"),
    ]


def test_chat_normalizes_complete_assistant_messages_without_flattening_parts():
    """Ensures Chat retains multipart, reasoning-only, empty, and adjacent assistant messages."""
    request = OpenAIChatCompletionsAdapter(
        VLLMResponsesClient._build_capabilities()
    ).normalize_request(
        OpenAIChatCompletionsCreateRequest(
            model="m",
            messages=[
                {
                    "role": "assistant",
                    "reasoning_content": "Plan",
                    "content": [
                        {"type": "text", "text": "First"},
                        {"type": "text", "text": "Second"},
                    ],
                    "tool_calls": [
                        {
                            "type": "function",
                            "id": "call_1",
                            "function": {"name": "weather", "arguments": "{}"},
                        }
                    ],
                },
                {"role": "assistant", "content": "Follow-up"},
                {"role": "assistant", "reasoning_content": "Another thought"},
                {"role": "assistant", "content": None},
            ],
        )
    )

    assert request.input == [
        AssistantInput(
            content=[
                Thinking(content="Plan", summary=""),
                TextOutput(content="First"),
                TextOutput(content="Second"),
                ToolCall(tool_name="weather", args="{}", tool_call_id="call_1"),
            ]
        ),
        AssistantInput(content=[TextOutput(content="Follow-up")]),
        AssistantInput(content=[Thinking(content="Another thought", summary="")]),
        AssistantInput(content=[]),
    ]


@pytest.mark.parametrize("arguments", ['{"city":"Paris"}', "{bad json", '["not","an","object"]'])
@pytest.mark.parametrize("protocol", ["responses", "chat/completions"])
def test_tool_history_preserves_raw_arguments(protocol, arguments):
    """Ensures valid, malformed, and non-object JSON arguments survive OpenAI history projection."""
    if protocol == "responses":
        request = OpenAIResponsesCreateRequest(
            model="m",
            input=[
                {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "lookup",
                    "arguments": arguments,
                }
            ],
        )
        normalized = OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(request)
        [tool_call] = normalized.input
    else:
        request = OpenAIChatCompletionsCreateRequest(
            model="m",
            messages=[
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "type": "function",
                            "id": "call_1",
                            "function": {"name": "lookup", "arguments": arguments},
                        }
                    ],
                }
            ],
        )
        normalized = OpenAIChatCompletionsAdapter(_CAPABILITIES).normalize_request(request)
        [assistant] = normalized.input
        [tool_call] = assistant.content

    assert tool_call.args == arguments
    responses = OpenAIResponsesClient._native_request(normalized).model_dump()
    chat = OpenAIChatCompletionsClient._native_request(normalized).model_dump()
    assert responses["input"][0]["arguments"] == arguments
    assert chat["messages"][0]["tool_calls"][0]["function"]["arguments"] == arguments


def test_adapters_preserve_multimodal_input_boundaries_and_order():
    responses = OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(
        OpenAIResponsesCreateRequest(
            input=[
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "before"},
                        {"type": "input_image", "image_url": "data:image/png;base64,AA=="},
                        {"type": "input_text", "text": "after"},
                    ],
                }
            ],
            model="m",
        )
    )
    chat = OpenAIChatCompletionsAdapter(_CAPABILITIES).normalize_request(
        OpenAIChatCompletionsCreateRequest(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "before"},
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/png;base64,AA=="},
                        },
                        {"type": "text", "text": "after"},
                    ],
                }
            ],
            model="m",
        )
    )

    assert responses.input == chat.input
    assert OpenAIResponsesClient._process_input(chat) == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "before"},
                {"type": "input_image", "image_url": "data:image/png;base64,AA=="},
                {"type": "input_text", "text": "after"},
            ],
        }
    ]
    assert OpenAIChatCompletionsClient._messages(responses) == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "before"},
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,AA=="},
                },
                {"type": "text", "text": "after"},
            ],
        }
    ]


def test_responses_adapter_rejects_image_file_id():
    with pytest.raises(UnsupportedInput, match="requires image_url"):
        OpenAIResponsesAdapter(_CAPABILITIES)._normalize_message(
            {
                "role": "user",
                "content": [{"type": "input_image", "file_id": "file_123"}],
            }
        )


@pytest.mark.parametrize(
    ("message", "field", "match"),
    [
        ({"role": "user"}, "content", r"^Unsupported Responses user content type: input_file$"),
        (
            {"type": "function_call_output", "call_id": "call_1"},
            "output",
            r"^Unsupported Responses function output content: input_file\.$",
        ),
    ],
)
def test_responses_adapter_rejects_input_file(message, field, match):
    """Ensures unsupported files identify the user message or function output that contained them."""
    with pytest.raises(UnsupportedInput, match=match):
        OpenAIResponsesAdapter(_CAPABILITIES)._normalize_message(
            {**message, field: [{"type": "input_file", "file_id": "file_123"}]}
        )


def test_responses_adapter_rejects_untranslated_request_fields():
    request = OpenAIResponsesCreateRequest(input="Hello", model="m", metadata={"key": "value"})

    with pytest.raises(UnsupportedInput, match=r"Responses request fields.*metadata"):
        OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(request)


def test_responses_adapter_ignores_encrypted_reasoning_include():
    request_without_include = OpenAIResponsesCreateRequest(input="Hello", model="m")
    request_with_include = OpenAIResponsesCreateRequest(
        input="Hello", model="m", include=["reasoning.encrypted_content"]
    )

    normalized_without_include = OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(
        request_without_include
    )
    normalized_with_include = OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(
        request_with_include
    )

    assert normalized_with_include == normalized_without_include


def test_responses_adapter_ignores_disabled_store():
    request_without_store = OpenAIResponsesCreateRequest(input="Hello", model="m")
    request_with_store_disabled = OpenAIResponsesCreateRequest(
        input="Hello", model="m", store=False
    )

    normalized_without_store = OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(
        request_without_store
    )
    normalized_with_store_disabled = OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(
        request_with_store_disabled
    )

    assert normalized_with_store_disabled == normalized_without_store


def test_responses_adapter_rejects_enabled_store():
    request = OpenAIResponsesCreateRequest(input="Hello", model="m", store=True)

    with pytest.raises(UnsupportedInput, match=r"store=true"):
        OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(request)


def test_responses_adapter_rejects_untranslated_include_values():
    request = OpenAIResponsesCreateRequest(
        input="Hello",
        model="m",
        include=["message.output_text.logprobs"],
    )

    with pytest.raises(UnsupportedInput, match=r"include values.*message.output_text.logprobs"):
        OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(request)


@pytest.mark.parametrize(
    ("member", "value"),
    [
        ("mode", "pro"),
        ("context", "all_turns"),
        ("generate_summary", "auto"),
        ("experimental", {"persistent": {"deadline": "24h"}}),
        ("unknown_member", True),
    ],
)
def test_responses_adapter_rejects_untranslated_reasoning_members(member, value):
    """Ensures populated reasoning members without a normalized equivalent are rejected.

    Guards against a Pro or persistent request silently running as ordinary reasoning.
    """
    request = OpenAIResponsesCreateRequest(
        input="Hello", model="m", reasoning={"effort": "high", member: value}
    )

    with pytest.raises(UnsupportedInput, match=member):
        OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(request)


def test_responses_adapter_translates_reasoning_effort_and_summary_ignoring_nulls():
    """Ensures effort and summary are translated while null untranslated members are omitted."""
    request = OpenAIResponsesCreateRequest(
        input="Hello",
        model="m",
        reasoning={
            "effort": "high",
            "summary": "auto",
            "mode": None,
            "context": None,
            "generate_summary": None,
            "experimental": None,
        },
    )

    normalized = OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(request)

    assert normalized.reasoning == Reasoning(effort="high", summary="auto")


@pytest.mark.parametrize(
    "part",
    [
        {"type": "input_text", "text": "hello", "prompt_cache_breakpoint": {"mode": "explicit"}},
        {
            "type": "input_image",
            "image_url": "https://example.com/a.png",
            "prompt_cache_breakpoint": {"mode": "explicit"},
        },
    ],
    ids=["text", "image"],
)
def test_responses_adapter_normalizes_prompt_cache_breakpoint(part):
    """Ensures text and image markers retain the OpenAI defaults needed for translation."""
    request = OpenAIResponsesCreateRequest(model="m", input=[{"role": "user", "content": [part]}])
    normalized = OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(request)
    assert list(normalized.iter_cache_breakpoints()) == [CacheBreakpoint()]
    assert normalized.prompt_cache == PromptCache(mode="implicit", ttl="30m")


@pytest.mark.parametrize(
    "message",
    [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hello", "prompt_cache_breakpoint": {"mode": "explicit"}}
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_123",
            "content": [
                {"type": "text", "text": "result", "prompt_cache_breakpoint": {"mode": "explicit"}}
            ],
        },
    ],
    ids=["user", "tool"],
)
def test_chat_adapter_normalizes_prompt_cache_breakpoint(message):
    """Ensures normalization preserves user and tool-result cache boundaries."""
    normalized = OpenAIChatCompletionsAdapter(_CAPABILITIES).normalize_request(
        OpenAIChatCompletionsCreateRequest(model="m", messages=[message], stream=True)
    )
    assert list(normalized.iter_cache_breakpoints()) == [CacheBreakpoint()]
    assert normalized.prompt_cache == PromptCache(mode="implicit", ttl="30m")


def test_openai_adapters_normalize_prompt_cache_fields():
    """Ensures both OpenAI protocols normalize cache intent without losing settings."""
    cache = {
        "prompt_cache_key": "turn-1",
        "prompt_cache_options": {"mode": "explicit", "ttl": "30m"},
        "prompt_cache_retention": "24h",
    }
    responses = OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(
        OpenAIResponsesCreateRequest(model="m", input="hi", stream=True, **cache)
    )
    chat = OpenAIChatCompletionsAdapter(_CAPABILITIES).normalize_request(
        OpenAIChatCompletionsCreateRequest(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            **cache,
        )
    )
    expected = PromptCache(key="turn-1", mode="explicit", ttl="30m", retention="24h")

    assert responses.prompt_cache == expected
    assert chat.prompt_cache == expected


def test_openai_adapters_omit_unconfigured_prompt_cache():
    """Ensures empty or omitted options do not introduce cache intent."""
    empty_options = OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(
        OpenAIResponsesCreateRequest(model="m", input="hi", prompt_cache_options={})
    )
    unset = OpenAIChatCompletionsAdapter(_CAPABILITIES).normalize_request(
        OpenAIChatCompletionsCreateRequest(model="m", messages=[{"role": "user", "content": "hi"}])
    )

    assert empty_options.prompt_cache is None
    assert unset.prompt_cache is None


@pytest.mark.parametrize(
    "content",
    [
        [{"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}}],
        [{"type": "file", "file": {"file_id": "file_123"}}],
    ],
    ids=["audio", "file"],
)
def test_chat_adapter_rejects_unsupported_user_content(content):
    adapter = OpenAIChatCompletionsAdapter(_CAPABILITIES)
    with pytest.raises(UnsupportedInput, match="Unsupported Chat user content type"):
        adapter._normalize_message({"role": "user", "content": content})


def test_chat_input_validation_rejects_image_tool_results():
    request = OpenAIChatCompletionsCreateRequest.model_construct(
        messages=[
            {
                "role": "tool",
                "tool_call_id": "call_123",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": "https://example.com/result.png"},
                    }
                ],
            }
        ],
        model="m",
    )

    with pytest.raises(UnsupportedInput, match="cannot represent image tool result"):
        OpenAIChatCompletionsAdapter(_CAPABILITIES).normalize_request(request)


def test_chat_adapter_rejects_untranslated_request_fields():
    request = OpenAIChatCompletionsCreateRequest(
        messages=[{"role": "user", "content": "Hello"}],
        model="m",
        stop=["END"],
    )

    with pytest.raises(UnsupportedInput, match=r"Chat Completions request fields.*stop"):
        OpenAIChatCompletionsAdapter(_CAPABILITIES).normalize_request(request)


def test_chat_adapter_normalizes_deprecated_max_tokens():
    request = OpenAIChatCompletionsCreateRequest(
        messages=[{"role": "user", "content": "Hello"}],
        model="m",
        max_tokens=10,
    )

    normalized = OpenAIChatCompletionsAdapter(_CAPABILITIES).normalize_request(request)

    assert normalized.max_output_tokens == 10


def test_chat_adapter_rejects_conflicting_max_token_fields():
    request = OpenAIChatCompletionsCreateRequest(
        messages=[{"role": "user", "content": "Hello"}],
        model="m",
        max_completion_tokens=10,
        max_tokens=20,
    )

    with pytest.raises(UnsupportedInput, match="cannot set both"):
        OpenAIChatCompletionsAdapter(_CAPABILITIES).normalize_request(request)


def test_chat_adapter_rejects_disabling_usage():
    request = OpenAIChatCompletionsCreateRequest(
        messages=[{"role": "user", "content": "Hello"}],
        model="m",
        stream=True,
        stream_options={"include_usage": False},
    )

    with pytest.raises(UnsupportedInput, match="always includes usage"):
        OpenAIChatCompletionsAdapter(_CAPABILITIES).normalize_request(request)


def test_chat_adapter_accepts_explicit_usage():
    normalized = OpenAIChatCompletionsAdapter(_CAPABILITIES).normalize_request(
        OpenAIChatCompletionsCreateRequest(
            messages=[{"role": "user", "content": "Hello"}],
            model="m",
            stream=True,
            stream_options={"include_usage": True},
        )
    )

    assert normalized.stream is True


@pytest.mark.parametrize(
    ("role", "part_type", "expected_type"),
    [
        ("developer", "input_text", "system-prompt"),
        ("assistant", "output_text", "assistant-input"),
    ],
)
def test_responses_adapter_validates_content_parts_by_message_role(role, part_type, expected_type):
    """Ensures supported text parts are normalized into the corresponding role container."""
    [item] = OpenAIResponsesAdapter(_CAPABILITIES)._normalize_message(
        {"type": "message", "role": role, "content": [{"type": part_type, "text": "x"}]}
    )

    assert item.content_type == expected_type


def test_responses_adapter_rejects_wrong_content_part_for_message_role():
    with pytest.raises(UnsupportedInput, match="assistant message content cannot be translated"):
        OpenAIResponsesAdapter(_CAPABILITIES)._normalize_message(
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}],
            }
        )


async def _stream(*events: ModelResponseStreamEvent) -> AsyncIterator[ModelResponseStreamEvent]:
    for event in events:
        yield event


def _responses_adapter(capabilities: ClientCapabilities):
    adapter = OpenAIResponsesAdapter(capabilities)
    request = adapter.normalize_request(
        OpenAIResponsesCreateRequest(input="Question", model="m", stream=True)
    )
    return adapter, request


def _chat_adapter(capabilities: ClientCapabilities):
    adapter = OpenAIChatCompletionsAdapter(capabilities)
    request = adapter.normalize_request(
        OpenAIChatCompletionsCreateRequest(
            messages=[{"role": "user", "content": "Hi"}], model="m", stream=True
        )
    )
    return adapter, request


_RESPONSE_START = ResponseStartEvent(id="resp_123", created_at=1, model="m")
_RESPONSE_END = ResponseEndEvent(id="resp_123", created_at=1, model="m", termination_reason="stop")
_CHAT_START = ResponseStartEvent(id="chatcmpl_123", created_at=1, model="m")


@pytest.mark.parametrize("arguments", ['{"city":"Paris"}', "{bad json", '["not","an","object"]'])
@pytest.mark.parametrize("protocol", ["responses", "chat/completions"])
async def test_response_projection_preserves_raw_tool_arguments(protocol, arguments):
    """Ensures collected OpenAI output retains raw tool JSON without parsing or repairing it."""
    factory = _responses_adapter if protocol == "responses" else _chat_adapter
    adapter, request = factory(_CAPABILITIES)
    part = ToolCall(tool_name="lookup", args=arguments, tool_call_id="call_1")
    response = await adapter.project_response(
        adapter.project_events(
            _stream(
                _RESPONSE_START,
                PartStartEvent(index=0, part=part),
                PartEndEvent(index=0, part=part),
                ResponseEndEvent(
                    id="resp_123", created_at=1, model="m", termination_reason="tool_call"
                ),
            ),
            request,
        ),
        request,
    )

    if protocol == "responses":
        [tool_call] = response.output
        assert tool_call.arguments == arguments
    else:
        [tool_call] = response.choices[0].message.tool_calls
        assert tool_call.function.arguments == arguments


async def test_responses_marks_redacted_reasoning():
    """Ensures redacted reasoning carries the marker that restores its block type on replay."""
    adapter = OpenAIResponsesAdapter(_CAPABILITIES)
    request = adapter.normalize_request(
        OpenAIResponsesCreateRequest(input="Question", model="m", stream=True)
    )
    part = Thinking(content="", summary="", signature="opaque-data", redacted=True)

    response = await adapter.project_response(
        adapter.project_events(
            _stream(
                _RESPONSE_START,
                PartStartEvent(index=0, part=part),
                PartEndEvent(index=0, part=part),
                _RESPONSE_END,
            ),
            request,
        ),
        request,
    )

    [item] = response.output
    assert item.encrypted_content == "opaque-data"
    assert item.model_dump()["extra_content"] == {"anthropic": {"type": "redacted_thinking"}}


def test_responses_normalizes_only_marked_reasoning_history_as_redacted():
    """Ensures the marker restores redacted reasoning without changing other encrypted reasoning."""
    adapter = OpenAIResponsesAdapter(_CAPABILITIES)

    request = adapter.normalize_request(
        OpenAIResponsesCreateRequest(
            input=[
                {
                    "type": "reasoning",
                    "summary": [],
                    "encrypted_content": "opaque-data",
                    "extra_content": {"anthropic": {"type": "redacted_thinking"}},
                },
                {"type": "reasoning", "summary": [], "encrypted_content": "state"},
            ],
            model="m",
        )
    )

    assert request.input == [
        Thinking(content="", summary="", signature="opaque-data", redacted=True),
        Thinking(content="", summary="", signature="state"),
    ]


@pytest.mark.parametrize(
    "fields",
    [
        {
            "summary": [{"type": "summary_text", "text": "Plan"}],
            "encrypted_content": "opaque-data",
        },
        {"summary": []},
    ],
)
def test_responses_rejects_marked_reasoning_history_with_text_or_without_state(fields: dict):
    """Ensures a redacted marker cannot discard reasoning text or replace missing opaque state."""
    adapter = OpenAIResponsesAdapter(_CAPABILITIES)

    with pytest.raises(UnsupportedInput, match="Redacted thinking"):
        adapter.normalize_request(
            OpenAIResponsesCreateRequest(
                input=[
                    {
                        "type": "reasoning",
                        "extra_content": {"anthropic": {"type": "redacted_thinking"}},
                        **fields,
                    }
                ],
                model="m",
            )
        )


async def test_responses_response_projection_returns_terminal_response() -> None:
    adapter, request = _responses_adapter(_CAPABILITIES)

    response = await adapter.project_response(
        adapter.project_events(
            _stream(
                _RESPONSE_START,
                PartStartEvent(index=0, part=TextOutput(content="")),
                PartDeltaEvent(index=0, delta=TextDelta(content_delta="Answer")),
                PartEndEvent(index=0, part=TextOutput(content="Answer")),
                ResponseEndEvent(
                    id="resp_123",
                    created_at=1,
                    model="m",
                    termination_reason="stop",
                    usage=Usage(
                        input_tokens=3,
                        input_tokens_details={"cached_tokens": 1},
                        output_tokens=2,
                        output_tokens_details={"reasoning_tokens": 0},
                        total_tokens=5,
                    ),
                ),
            ),
            request,
        ),
        request,
    )

    assert isinstance(response, OpenAIResponsesResponse)
    assert response.id == "resp_123"
    assert response.status == "completed"
    assert response.output[0].content[0].text == "Answer"
    assert response.usage is not None
    assert response.usage.input_tokens_details.cached_tokens == 1


async def test_responses_response_projection_drains_projected_stream() -> None:
    adapter, request = _responses_adapter(_CAPABILITIES)
    exhausted = False

    async def events() -> AsyncIterator[ModelResponseStreamEvent]:
        nonlocal exhausted
        yield _RESPONSE_START
        yield _RESPONSE_END
        exhausted = True

    await adapter.project_response(adapter.project_events(events(), request), request)

    assert exhausted


async def test_responses_response_projection_returns_incomplete_response() -> None:
    adapter, request = _responses_adapter(_CAPABILITIES)

    response = await adapter.project_response(
        adapter.project_events(
            _stream(
                _RESPONSE_START,
                ResponseEndEvent(
                    id="resp_123",
                    created_at=1,
                    model="m",
                    termination_reason="max_output_tokens",
                ),
            ),
            request,
        ),
        request,
    )

    assert response.status == "incomplete"
    assert response.incomplete_details is not None
    assert response.incomplete_details.reason == "max_output_tokens"


async def test_responses_response_projection_rejects_missing_terminal_event() -> None:
    adapter, request = _responses_adapter(_CAPABILITIES)

    with pytest.raises(ValueError, match="without a terminal response"):
        await adapter.project_response(
            adapter.project_events(_stream(_RESPONSE_START), request),
            request,
        )


async def test_chat_response_projection_accumulates_projected_chunks() -> None:
    adapter, request = _chat_adapter(VLLMResponsesClient._build_capabilities())

    response = await adapter.project_response(
        adapter.project_events(
            _stream(
                _CHAT_START,
                PartStartEvent(index=0, part=Thinking(content="", summary="")),
                PartDeltaEvent(index=0, delta=ThinkingDelta(content_delta="Think")),
                PartEndEvent(index=0, part=Thinking(content="Think", summary="")),
                PartStartEvent(index=1, part=TextOutput(content="")),
                PartDeltaEvent(index=1, delta=TextDelta(content_delta="Answer")),
                PartEndEvent(index=1, part=TextOutput(content="Answer")),
                PartStartEvent(
                    index=2,
                    part=ToolCall(
                        tool_name="weather",
                        args="",
                        tool_call_id="call_weather",
                    ),
                ),
                PartDeltaEvent(index=2, delta=ToolCallDelta(args_delta='{"city":')),
                PartDeltaEvent(index=2, delta=ToolCallDelta(args_delta='"Paris"}')),
                PartEndEvent(
                    index=2,
                    part=ToolCall(
                        tool_name="weather",
                        args='{"city":"Paris"}',
                        tool_call_id="call_weather",
                    ),
                ),
                ResponseEndEvent(
                    id="chatcmpl_123",
                    created_at=1,
                    model="m",
                    termination_reason="tool_call",
                    usage=Usage(
                        input_tokens=8,
                        input_tokens_details={
                            "cached_tokens": 3,
                            "cache_write_tokens": 2,
                        },
                        output_tokens=5,
                        output_tokens_details={"reasoning_tokens": 1},
                        total_tokens=13,
                    ),
                ),
            ),
            request,
        ),
        request,
    )

    assert type(response) is OpenAIChatCompletionsResponse
    assert response.id == "chatcmpl_123"
    assert response.object == "chat.completion"
    assert response.service_tier == "default"
    [choice] = response.choices
    assert choice.finish_reason == "tool_calls"
    assert choice.message.content == "Answer"
    assert choice.message.reasoning_content == "Think"
    assert choice.message.role == "assistant"
    assert choice.message.tool_calls is not None
    [tool_call] = choice.message.tool_calls
    assert tool_call.model_dump() == {
        "id": "call_weather",
        "function": {
            "arguments": '{"city":"Paris"}',
            "name": "weather",
            "parsed_arguments": None,
        },
        "type": "function",
        "index": 0,
    }
    assert response.usage is not None
    assert response.usage.prompt_tokens == 8
    assert response.usage.prompt_tokens_details is not None
    assert response.usage.prompt_tokens_details.cached_tokens == 3
    assert response.usage.prompt_tokens_details.cache_write_tokens == 2
    assert response.usage.completion_tokens_details is not None
    assert response.usage.completion_tokens_details.reasoning_tokens == 1


async def test_chat_response_projection_handles_completion_without_content() -> None:
    adapter, request = _chat_adapter(_CAPABILITIES)

    response = await adapter.project_response(
        adapter.project_events(
            _stream(
                _CHAT_START,
                ResponseEndEvent(
                    id="chatcmpl_123",
                    created_at=1,
                    model="m",
                    termination_reason="content_filter",
                ),
            ),
            request,
        ),
        request,
    )

    [choice] = response.choices
    assert choice.finish_reason == "content_filter"
    assert choice.message.role == "assistant"
    assert choice.message.content is None


@pytest.mark.parametrize("provider", ["openai", "vllm", "openrouter"])
@pytest.mark.parametrize(
    ("part", "deltas", "expected"),
    [
        (Thinking(content="", summary=""), [ThinkingDelta(content_delta="raw")], "raw"),
        (Thinking(content="", summary=""), [ThinkingDelta(summary_delta="summary")], "summary"),
        (Thinking(content="raw", summary=""), [], "raw"),
        (Thinking(content="", summary="summary"), [], "summary"),
    ],
    ids=["raw-delta", "summary-delta", "raw-start", "summary-start"],
)
async def test_chat_projection_carries_either_reasoning_representation(
    provider, part, deltas, expected
) -> None:
    """Ensures Chat reasoning carries raw text or a summary whatever the client classification."""
    adapter, request = _chat_adapter(LLM_CLIENTS[provider, "responses"]._build_capabilities())
    completed = Thinking(
        content=part.content + "".join(delta.content_delta or "" for delta in deltas),
        summary=part.summary + "".join(delta.summary_delta or "" for delta in deltas),
    )

    response = await adapter.project_response(
        adapter.project_events(
            _stream(
                _CHAT_START,
                PartStartEvent(index=0, part=part),
                *(PartDeltaEvent(index=0, delta=delta) for delta in deltas),
                PartEndEvent(index=0, part=completed),
                ResponseEndEvent(
                    id="chatcmpl_123", created_at=1, model="m", termination_reason="stop"
                ),
            ),
            request,
        ),
        request,
    )

    assert response.choices[0].message.reasoning_content == expected


async def test_chat_response_projection_rejects_missing_finish_reason() -> None:
    adapter, request = _chat_adapter(_CAPABILITIES)

    with pytest.raises(ValueError, match="without a finish reason"):
        await adapter.project_response(
            adapter.project_events(
                _stream(
                    _CHAT_START,
                    PartStartEvent(index=0, part=TextOutput(content="unfinished")),
                ),
                request,
            ),
            request,
        )


@pytest.mark.parametrize(
    ("capabilities", "part", "added_type", "done_types", "field"),
    [
        (
            VLLMResponsesClient._build_capabilities(),
            Thinking(content="Raw thought", summary=""),
            "response.content_part.added",
            ("response.reasoning_text.done", "response.content_part.done"),
            "content",
        ),
        (
            OpenAIResponsesClient._build_capabilities(),
            Thinking(content="", summary="Summary", signature="opaque-state"),
            "response.reasoning_summary_part.added",
            ("response.reasoning_summary_text.done", "response.reasoning_summary_part.done"),
            "summary",
        ),
    ],
    ids=["raw", "summary"],
)
async def test_responses_projection_completes_thinking_text_arriving_without_deltas(
    capabilities: ClientCapabilities,
    part: Thinking,
    added_type: str,
    done_types: tuple[str, str],
    field: str,
) -> None:
    adapter, request = _responses_adapter(capabilities)

    events = [
        event
        async for event in adapter.project_events(
            _stream(
                _RESPONSE_START,
                PartStartEvent(index=0, part=Thinking(content="", summary="")),
                PartEndEvent(index=0, part=part),
                _RESPONSE_END,
            ),
            request,
        )
    ]

    assert [event.type for event in events] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        added_type,
        *done_types,
        "response.output_item.done",
        "response.completed",
    ]
    done = next(event for event in events if event.type == "response.output_item.done")
    text = part.content or part.summary
    assert [part.text for part in getattr(done.item, field)] == [text]
    assert done.item.encrypted_content == part.signature


@pytest.mark.parametrize(
    (
        "capabilities",
        "start",
        "deltas",
        "completed",
        "part_added_type",
        "text_delta_type",
        "completed_field",
    ),
    [
        (
            OpenAIResponsesClient._build_capabilities(),
            Thinking(content="", summary="", signature=None),
            (
                ThinkingDelta(summary_delta="I am"),
                ThinkingDelta(summary_delta=" reasoning"),
            ),
            Thinking(
                content="",
                summary="I am reasoning",
                signature="opaque-signature",
            ),
            "response.reasoning_summary_part.added",
            "response.reasoning_summary_text.delta",
            "summary",
        ),
        (
            VLLMResponsesClient._build_capabilities(),
            Thinking(content="", summary="", signature=None),
            (
                ThinkingDelta(content_delta="I am"),
                ThinkingDelta(content_delta=" reasoning"),
            ),
            Thinking(content="I am reasoning", summary="", signature=None),
            "response.content_part.added",
            "response.reasoning_text.delta",
            "content",
        ),
        (
            VLLMResponsesClient._build_capabilities(),
            Thinking(content="I", summary="", signature=None),
            (
                ThinkingDelta(content_delta=" am"),
                ThinkingDelta(content_delta=" reasoning"),
            ),
            Thinking(content="I am reasoning", summary="", signature=None),
            "response.content_part.added",
            "response.reasoning_text.delta",
            "content",
        ),
    ],
    ids=["summary-empty-start", "raw-empty-start", "raw-non-empty-start"],
)
async def test_responses_projection_preserves_streamed_reasoning(
    capabilities: ClientCapabilities,
    start: Thinking,
    deltas: tuple[ThinkingDelta, ...],
    completed: Thinking,
    part_added_type: str,
    text_delta_type: str,
    completed_field: str,
) -> None:
    adapter, request = _responses_adapter(capabilities)

    events = [
        event
        async for event in adapter.project_events(
            _stream(
                _RESPONSE_START,
                PartStartEvent(index=0, part=start),
                *(PartDeltaEvent(index=0, delta=delta) for delta in deltas),
                PartEndEvent(index=0, part=completed),
                _RESPONSE_END,
            ),
            request,
        )
    ]

    part_added = next(event for event in events if event.type == part_added_type)
    text_deltas = [event.delta for event in events if event.type == text_delta_type]
    done = next(event for event in events if event.type == "response.output_item.done")

    assert part_added.part.text == (start.content or start.summary)
    assert text_deltas == [delta.content_delta or delta.summary_delta for delta in deltas]
    assert [part.text for part in getattr(done.item, completed_field)] == ["I am reasoning"]
    assert done.item.encrypted_content == completed.signature


async def test_responses_projection_preserves_signature_only_reasoning_snapshots() -> None:
    adapter, request = _responses_adapter(OpenAIResponsesClient._build_capabilities())

    events = [
        event
        async for event in adapter.project_events(
            _stream(
                _RESPONSE_START,
                PartStartEvent(
                    index=0,
                    part=Thinking(content="", summary="", signature="initial-signature"),
                ),
                PartEndEvent(
                    index=0,
                    part=Thinking(content="", summary="", signature="final-signature"),
                ),
                _RESPONSE_END,
            ),
            request,
        )
    ]

    assert [event.type for event in events] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.output_item.done",
        "response.completed",
    ]
    added = next(event for event in events if event.type == "response.output_item.added")
    done = next(event for event in events if event.type == "response.output_item.done")
    assert added.item.content == added.item.summary == []
    assert added.item.encrypted_content == "initial-signature"
    assert done.item.content == done.item.summary == []
    assert done.item.encrypted_content == "final-signature"


@pytest.mark.parametrize(
    "capabilities",
    [OpenAIResponsesClient._build_capabilities(), VLLMResponsesClient._build_capabilities()],
)
@pytest.mark.parametrize("populated_start", [True, False])
async def test_responses_projection_preserves_both_text_lifecycles(
    capabilities, populated_start
) -> None:
    """Ensures each explicit representation has a balanced lifecycle and shares the final signature."""
    adapter, request = _responses_adapter(capabilities)
    start = Thinking(
        content="R" if populated_start else "",
        summary="S" if populated_start else "",
        signature="initial",
    )
    delta = ThinkingDelta(content_delta="aw", summary_delta="ummary", signature_delta="final")
    completed = Thinking(content="Raw", summary="Summary", signature="final")
    events = [
        event
        async for event in adapter.project_events(
            _stream(
                _RESPONSE_START,
                PartStartEvent(index=0, part=start),
                *([PartDeltaEvent(index=0, delta=delta)] if populated_start else []),
                PartEndEvent(index=0, part=completed),
                _RESPONSE_END,
            ),
            request,
        )
    ]
    assert [
        (event.type, event.part.text) for event in events if event.type.endswith("part.added")
    ] == [
        ("response.content_part.added", start.content),
        ("response.reasoning_summary_part.added", start.summary),
    ]
    assert [(event.type, event.delta) for event in events if event.type.endswith(".delta")] == (
        [
            ("response.reasoning_text.delta", "aw"),
            ("response.reasoning_summary_text.delta", "ummary"),
        ]
        if populated_start
        else []
    )
    assert [
        (event.type, event.part.text) for event in events if event.type.endswith("part.done")
    ] == [
        ("response.content_part.done", "Raw"),
        ("response.reasoning_summary_part.done", "Summary"),
    ]
    item = events[-1].response.output[0]
    assert item.content[0].text == "Raw"
    assert item.summary[0].text == "Summary"
    assert item.encrypted_content == "final"


@pytest.mark.parametrize(
    "signature_fields", [{}, {"encrypted_content": ""}, {"encrypted_content": "state"}]
)
def test_responses_normalization_preserves_summary_history(
    signature_fields: dict[str, str],
) -> None:
    """Ensures Responses normalization leaves summary-signature requirements to the destination."""
    request = OpenAIResponsesCreateRequest(
        input=[
            {
                "type": "reasoning",
                "content": [],
                "summary": [{"type": "summary_text", "text": "Summary"}],
                **signature_fields,
            }
        ],
        model="m",
    )

    normalized = OpenAIResponsesAdapter(_CAPABILITIES).normalize_request(request)
    assert normalized.input == [
        Thinking(
            content="",
            summary="Summary",
            signature=signature_fields.get("encrypted_content") or None,
        )
    ]


@pytest.mark.parametrize("signature", [None, ""])
async def test_responses_projection_preserves_unsigned_summary_completion(
    signature: str | None,
) -> None:
    """Ensures Responses completes unsigned reasoning summaries without inventing opaque state."""
    adapter, request = _responses_adapter(_CAPABILITIES)

    events = [
        event
        async for event in adapter.project_events(
            _stream(
                _RESPONSE_START,
                PartStartEvent(
                    index=0, part=Thinking(content="", summary="", signature=signature)
                ),
                PartDeltaEvent(index=0, delta=ThinkingDelta(summary_delta="Summary")),
                PartEndEvent(
                    index=0, part=Thinking(content="", summary="Summary", signature=signature)
                ),
                _RESPONSE_END,
            ),
            request,
        )
    ]

    assert [
        event.delta for event in events if event.type == "response.reasoning_summary_text.delta"
    ] == ["Summary"]
    completed = next(event.item for event in events if event.type == "response.output_item.done")
    assert completed.summary[0].text == "Summary"
    assert completed.encrypted_content is None
    assert events[-1].type == "response.completed"
    assert events[-1].response.output[0] == completed


async def test_responses_projection_signature_only_delta_defers_to_completed_item() -> None:
    # Responses has no mid-stream signature event, so a signature-only delta emits
    # nothing and does not register a text representation; the completed item
    # carries the final snapshot.
    adapter, request = _responses_adapter(_CAPABILITIES)

    events = [
        event
        async for event in adapter.project_events(
            _stream(
                _RESPONSE_START,
                PartStartEvent(
                    index=0, part=Thinking(content="", summary="", signature="initial")
                ),
                PartDeltaEvent(index=0, delta=ThinkingDelta(signature_delta="final")),
                PartEndEvent(
                    index=0, part=Thinking(content="", summary="Summary", signature="final")
                ),
                _RESPONSE_END,
            ),
            request,
        )
    ]

    assert [event.type for event in events] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.reasoning_summary_part.added",
        "response.reasoning_summary_text.done",
        "response.reasoning_summary_part.done",
        "response.output_item.done",
        "response.completed",
    ]
    added = next(event for event in events if event.type == "response.output_item.added")
    done = next(event for event in events if event.type == "response.output_item.done")
    assert added.item.encrypted_content == "initial"
    assert [part.text for part in done.item.summary] == ["Summary"]
    assert done.item.encrypted_content == "final"


@pytest.mark.parametrize(
    ("delta", "message"),
    [
        (ToolCallDelta(tool_name_delta="Extra"), "cannot update a function name"),
        (ToolCallDelta(tool_call_id="call_new"), "cannot update a call ID"),
    ],
)
async def test_responses_projection_rejects_tool_identity_updates(
    delta: ToolCallDelta, message: str
) -> None:
    adapter, request = _responses_adapter(_CAPABILITIES)

    with pytest.raises(ValueError, match=message):
        [
            event
            async for event in adapter.project_events(
                _stream(
                    _RESPONSE_START,
                    PartStartEvent(
                        index=0,
                        part=ToolCall(tool_name="First", args="", tool_call_id="call_one"),
                    ),
                    PartDeltaEvent(index=0, delta=delta),
                ),
                request,
            )
        ]


async def test_responses_projection_rejects_delta_before_part_start() -> None:
    adapter, request = _responses_adapter(_CAPABILITIES)

    with pytest.raises(ValueError, match="delta before its output item started"):
        [
            event
            async for event in adapter.project_events(
                _stream(
                    _RESPONSE_START,
                    PartDeltaEvent(index=0, delta=TextDelta(content_delta="text")),
                ),
                request,
            )
        ]


@pytest.mark.parametrize(
    ("part", "expected_id"),
    [
        (Thinking(content="", summary="", id="rs_custom"), "rs_custom"),
        (TextOutput(content="", id="msg_custom"), "msg_custom"),
        (
            ToolCall(tool_name="First", args="", tool_call_id="call_one", id="fc_custom"),
            "fc_custom",
        ),
    ],
)
async def test_responses_projection_preserves_native_part_ids(
    part: Thinking | TextOutput | ToolCall, expected_id: str
) -> None:
    adapter, request = _responses_adapter(_CAPABILITIES)

    events = [
        event
        async for event in adapter.project_events(
            _stream(_RESPONSE_START, PartStartEvent(index=0, part=part)),
            request,
        )
    ]

    added = next(event for event in events if event.type == "response.output_item.added")
    assert added.item.id == expected_id


@pytest.mark.parametrize(
    ("part", "prefix"),
    [
        (Thinking(content="", summary=""), ""),
        (TextOutput(content=""), "msg_"),
        (ToolCall(tool_name="First", args="", tool_call_id="call_one"), "fc_"),
    ],
)
async def test_responses_projection_generates_prefixed_item_ids(
    part: Thinking | TextOutput | ToolCall, prefix: str
) -> None:
    adapter, request = _responses_adapter(_CAPABILITIES)

    events = [
        event
        async for event in adapter.project_events(
            _stream(_RESPONSE_START, PartStartEvent(index=0, part=part)),
            request,
        )
    ]

    added = next(event for event in events if event.type == "response.output_item.added")
    assert added.item.id is not None
    assert added.item.id.startswith(prefix)
    assert len(added.item.id) == len(prefix) + 32


@pytest.mark.parametrize(
    ("capabilities", "part", "expected_delta"),
    [
        (
            _CAPABILITIES,
            Thinking(content="", summary=""),
            {"role": "assistant", "content": None, "reasoning_content": ""},
        ),
        (
            VLLMResponsesClient._build_capabilities(),
            Thinking(content="Raw thought", summary=""),
            {"role": "assistant", "content": None, "reasoning_content": "Raw thought"},
        ),
        (
            _CAPABILITIES,
            Thinking(content="", summary="Summarized thought"),
            {"role": "assistant", "content": None, "reasoning_content": "Summarized thought"},
        ),
        (
            _CAPABILITIES,
            TextOutput(content=""),
            {"role": "assistant", "content": "", "refusal": None},
        ),
        (
            _CAPABILITIES,
            TextOutput(content="Ready answer"),
            {"role": "assistant", "content": "Ready answer", "refusal": None},
        ),
        (
            _CAPABILITIES,
            ToolCall(tool_name="First", args="{}", tool_call_id="call_one"),
            {"role": "assistant", "content": None, "refusal": None},
        ),
    ],
)
async def test_chat_projection_initial_chunk_matches_first_part(
    capabilities: ClientCapabilities,
    part: Thinking | TextOutput | ToolCall,
    expected_delta: dict,
) -> None:
    adapter, request = _chat_adapter(capabilities)

    events = [
        event
        async for event in adapter.project_events(
            _stream(_CHAT_START, PartStartEvent(index=0, part=part)),
            request,
        )
    ]

    assert events[0].choices[0].delta.model_dump(exclude_unset=True) == expected_delta


@pytest.mark.parametrize("search", [False, True])
@pytest.mark.parametrize("signature_event", ["start", "delta", "end"])
async def test_chat_projection_rejects_signatures_independently_of_search(
    search: bool, signature_event: str
) -> None:
    """Ensures signed snapshots and deltas fail regardless of search declarations."""
    adapter = OpenAIChatCompletionsAdapter(_CAPABILITIES)
    request = adapter.normalize_request(
        OpenAIChatCompletionsCreateRequest(
            messages=[{"role": "user", "content": "Hi"}],
            model="m",
            stream=True,
            web_search_options={} if search else None,
        )
    )
    signed = Thinking(content="", summary="", signature="opaque-state")
    events: list[ModelResponseStreamEvent] = [_CHAT_START]
    if signature_event == "start":
        events.append(PartStartEvent(index=0, part=signed))
    else:
        events.append(PartStartEvent(index=0, part=Thinking(content="", summary="")))
        events.append(
            PartDeltaEvent(index=0, delta=ThinkingDelta(signature_delta="opaque-state"))
            if signature_event == "delta"
            else PartEndEvent(index=0, part=signed)
        )
    with pytest.raises(ValueError, match="Chat Completions cannot preserve reasoning signatures"):
        async for _ in adapter.project_events(_stream(*events), request):
            pass


async def test_chat_projection_preserves_non_empty_later_part_starts() -> None:
    # A non-initial part start may already carry text; preserve it as its own
    # chunk instead of waiting for deltas that may not exist.
    adapter, request = _chat_adapter(_CAPABILITIES)

    events = [
        event
        async for event in adapter.project_events(
            _stream(
                _CHAT_START,
                PartStartEvent(index=0, part=TextOutput(content="First")),
                PartEndEvent(index=0, part=TextOutput(content="First")),
                PartStartEvent(index=1, part=Thinking(content="", summary="Second thought")),
                PartEndEvent(index=1, part=Thinking(content="", summary="Second thought")),
                PartStartEvent(index=2, part=TextOutput(content="Second")),
                PartEndEvent(index=2, part=TextOutput(content="Second")),
            ),
            request,
        )
    ]

    assert [event.choices[0].delta.model_dump(exclude_unset=True) for event in events] == [
        {"role": "assistant", "content": "First", "refusal": None},
        {"reasoning_content": "Second thought"},
        {"content": "Second"},
    ]


async def test_responses_projection_seeds_lifecycle_from_non_empty_part_starts() -> None:
    # A non-empty start snapshot opens the Responses text lifecycle with that
    # text, keeping the stream consistent with the completed item.
    adapter, request = _responses_adapter(VLLMResponsesClient._build_capabilities())

    events = [
        event
        async for event in adapter.project_events(
            _stream(
                _RESPONSE_START,
                PartStartEvent(index=0, part=Thinking(content="Initial", summary="", id="rs_1")),
                PartDeltaEvent(index=0, delta=ThinkingDelta(content_delta=" more")),
                PartEndEvent(
                    index=0, part=Thinking(content="Initial more", summary="", id="rs_1")
                ),
                PartStartEvent(index=1, part=TextOutput(content="Answer", id="msg_1")),
                PartEndEvent(index=1, part=TextOutput(content="Answer", id="msg_1")),
                _RESPONSE_END,
            ),
            request,
        )
    ]

    assert [event.type for event in events] == [
        "response.created",
        "response.in_progress",
        "response.output_item.added",
        "response.content_part.added",
        "response.reasoning_text.delta",
        "response.reasoning_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.output_item.added",
        "response.content_part.added",
        "response.output_text.done",
        "response.content_part.done",
        "response.output_item.done",
        "response.completed",
    ]
    part_adds = [event for event in events if event.type == "response.content_part.added"]
    assert [part_adds[0].part.text, part_adds[1].part.text] == ["Initial", "Answer"]
    reasoning_delta = next(
        event for event in events if event.type == "response.reasoning_text.delta"
    )
    assert reasoning_delta.delta == " more"
    done_items = [event for event in events if event.type == "response.output_item.done"]
    assert [part.text for part in done_items[0].item.content] == ["Initial more"]
    assert [part.text for part in done_items[1].item.content] == ["Answer"]


async def test_chat_projection_skips_empty_thinking_delta() -> None:
    adapter, request = _chat_adapter(_CAPABILITIES)

    events = [
        event
        async for event in adapter.project_events(
            _stream(
                _CHAT_START,
                PartStartEvent(index=0, part=Thinking(content="", summary="")),
                PartDeltaEvent(index=0, delta=ThinkingDelta()),
            ),
            request,
        )
    ]

    assert [event.choices[0].delta.model_dump(exclude_unset=True) for event in events] == [
        {"role": "assistant", "content": None, "reasoning_content": ""}
    ]


async def test_chat_projection_applies_tool_identity_deltas() -> None:
    adapter, request = _chat_adapter(_CAPABILITIES)

    events = [
        event
        async for event in adapter.project_events(
            _stream(
                _CHAT_START,
                PartStartEvent(
                    index=0,
                    part=ToolCall(tool_name="First", args="", tool_call_id="call_one"),
                ),
                PartDeltaEvent(
                    index=0,
                    delta=ToolCallDelta(
                        tool_name_delta="Extra", tool_call_id="call_two", args_delta="{}"
                    ),
                ),
            ),
            request,
        )
    ]

    tool_call = events[-1].choices[0].delta.tool_calls[0]
    assert tool_call.model_dump(exclude_unset=True) == {
        "index": 0,
        "id": "call_two",
        "function": {"name": "Extra", "arguments": "{}"},
    }


async def test_chat_projection_rejects_tool_delta_before_call_start() -> None:
    adapter, request = _chat_adapter(_CAPABILITIES)

    with pytest.raises(ValueError, match="tool delta before its call started"):
        [
            event
            async for event in adapter.project_events(
                _stream(
                    _CHAT_START,
                    PartDeltaEvent(index=0, delta=ToolCallDelta(args_delta="{}")),
                ),
                request,
            )
        ]


def _model_not_found_error() -> ModelNotFoundError:
    body = {
        "error": {
            "code": "model_not_found",
            "message": "Unknown model",
            "param": "model",
            "type": "invalid_request_error",
        }
    }
    response = httpx.Response(
        404,
        json=body,
        request=httpx.Request("POST", "https://api.openai.com/v1/responses"),
    )
    try:
        raise NotFoundError("Unknown model", response=response, body=body)
    except NotFoundError as error:
        try:
            raise ModelNotFoundError(
                error.message, response=error.response, body=error.body
            ) from error
        except ModelNotFoundError as normalized_error:
            return normalized_error


async def _failing_events() -> AsyncIterator[ModelResponseStreamEvent]:
    raise _model_not_found_error()
    yield


@pytest.mark.parametrize("native", [True, False], ids=["native", "translated"])
async def test_error_projection_selects_subclass_from_status(native: bool) -> None:
    if native:
        # Native passthrough never normalizes a request.
        adapter = OpenAIResponsesAdapter(_CAPABILITIES)
        stream = adapter.project_native_events(_failing_events())
    else:
        adapter, request = _responses_adapter(_CAPABILITIES)
        stream = adapter.project_events(_failing_events(), request)

    with pytest.raises(NotFoundError) as exc_info:
        [event async for event in stream]

    error = exc_info.value
    assert type(error) is NotFoundError
    assert isinstance(error.__cause__, ModelNotFoundError)
    assert type(error.__cause__.__cause__) is NotFoundError
    assert error is not error.__cause__.__cause__


@pytest.mark.parametrize("role", ["system", "developer", "assistant"])
def test_chat_normalizes_marked_text_arrays_without_merging_parts(role):
    """Ensures text parts stay separate so instruction and assistant cache prefixes survive."""
    request = OpenAIChatCompletionsCreateRequest(
        model="m",
        messages=[
            {
                "role": role,
                "content": [
                    {
                        "type": "text",
                        "text": "Cached",
                        "prompt_cache_breakpoint": {"mode": "explicit"},
                    },
                    {"type": "text", "text": "Uncached"},
                ],
            }
        ],
    )
    normalized = OpenAIChatCompletionsAdapter(_CAPABILITIES).normalize_request(request)
    item_type = TextOutput if role == "assistant" else SystemPrompt
    parts = [
        item_type(content="Cached", cache_breakpoint=CacheBreakpoint()),
        item_type(content="Uncached"),
    ]
    assert normalized.input == ([AssistantInput(content=parts)] if role == "assistant" else parts)
    assert normalized.prompt_cache == PromptCache(mode="implicit", ttl="30m")


@pytest.mark.parametrize("raw_first", [True, False], ids=["raw-first", "summary-first"])
async def test_chat_reasoning_run_signatures_and_collection(raw_first):
    """Ensures reasoning streams immediately and signatures flush at their attachment boundaries."""
    adapter, request = _chat_adapter(
        ClientCapabilities(
            thinking="raw", chat_reasoning_field="reasoning", extra_content_namespace="issuer"
        )
    )
    empty = Thinking(content="", summary="")
    call = ToolCall(tool_call_id="call1", tool_name="lookup", args="{}")

    def reasoning_delta(text, raw):
        return ThinkingDelta(content_delta=text) if raw else ThinkingDelta(summary_delta=text)

    events = [
        _CHAT_START,
        PartStartEvent(index=0, part=empty),
        PartDeltaEvent(index=0, delta=ThinkingDelta(signature_delta="A")),
        PartDeltaEvent(index=0, delta=reasoning_delta("1", raw_first)),
        PartDeltaEvent(index=0, delta=reasoning_delta("other", not raw_first)),
        PartDeltaEvent(index=0, delta=ThinkingDelta(signature_delta="B")),
        PartDeltaEvent(index=0, delta=reasoning_delta("2", raw_first)),
        PartEndEvent(
            index=0,
            part=Thinking(
                content="12" if raw_first else "other",
                summary="other" if raw_first else "12",
                signature="B",
            ),
        ),
        PartStartEvent(index=1, part=TextOutput(content="answer")),
        PartEndEvent(index=1, part=TextOutput(content="answer")),
        PartStartEvent(index=2, part=Thinking(content="raw", summary="summary", signature="C")),
        PartEndEvent(index=2, part=Thinking(content="raw!", summary="summary", signature="D")),
        PartStartEvent(index=3, part=Thinking(content="", summary="", signature="tool-old")),
        PartDeltaEvent(index=3, delta=ThinkingDelta(signature_delta="tool-final")),
        PartEndEvent(index=3, part=Thinking(content="", summary="", signature="tool-final")),
        PartStartEvent(index=4, part=call),
        PartEndEvent(index=4, part=call),
        PartStartEvent(index=5, part=Thinking(content="", summary="", signature="E")),
        PartDeltaEvent(index=5, delta=ThinkingDelta(signature_delta="F")),
        PartEndEvent(index=5, part=Thinking(content="", summary="", signature="F")),
        _RESPONSE_END,
    ]
    chunks = [chunk async for chunk in adapter.project_events(_stream(*events), request)]
    deltas = [chunk.choices[0].delta.model_dump(exclude_none=True) for chunk in chunks]

    def extra(token):
        return {"issuer": {"thought_signature": token}}

    assert deltas == [
        {"role": "assistant", "reasoning": ""},
        {"reasoning": "1"},
        {"reasoning": "2"},
        {"extra_content": extra("B")},
        {"content": "answer"},
        {"reasoning": "raw"},
        {"reasoning": "!"},
        {"extra_content": extra("D")},
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                    "extra_content": extra("tool-final"),
                }
            ]
        },
        {"extra_content": extra("F")},
        {},
    ]
    # The stock SDK concatenates values from distinct runs at the same field path.
    result = await adapter.project_response(_stream(*chunks), request)
    message = result.choices[0].message
    assert message.reasoning == "12raw!"
    assert message.extra_content["issuer"]["thought_signature"] == "BDF"
    assert message.tool_calls[0].extra_content == extra("tool-final")


async def test_chat_carries_redacted_thinking_beside_signed_reasoning():
    """Ensures redacted blocks keep every payload and stay out of the signature state.

    Guards against a payload becoming the `thought_signature` of the next tool call.
    The `thinking` entry records that the reasoning text came before both redacted blocks.
    Synthetic: no recording has adjacent `thinking` and `redacted_thinking` blocks.
    """
    capabilities = ClientCapabilities(
        thinking="summary",
        chat_reasoning_field="reasoning_content",
        extra_content_namespace="issuer",
    )
    adapter, request = _chat_adapter(capabilities)
    parts = [
        Thinking(content="", summary="thought", signature="sig"),
        Thinking(content="", summary="", signature="first", redacted=True),
        Thinking(content="", summary="", signature="second", redacted=True),
        ToolCall(tool_call_id="call1", tool_name="lookup", args="{}"),
    ]
    events = [_CHAT_START]
    for index, part in enumerate(parts):
        events += [PartStartEvent(index=index, part=part), PartEndEvent(index=index, part=part)]
    chunks = [
        chunk async for chunk in adapter.project_events(_stream(*events, _RESPONSE_END), request)
    ]
    assert [chunk.choices[0].delta.model_dump(exclude_none=True) for chunk in chunks] == [
        {"role": "assistant", "reasoning_content": "thought"},
        {
            "extra_content": {
                "issuer": {
                    "thought_parts": [
                        {"index": 0, "type": "thinking"},
                        {"index": 1, "type": "redacted_thinking", "data": "first"},
                    ]
                }
            }
        },
        {
            "extra_content": {
                "issuer": {
                    "thought_parts": [{"index": 2, "type": "redacted_thinking", "data": "second"}]
                }
            }
        },
        {"extra_content": {"issuer": {"thought_signature": "sig"}}},
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{}"},
                }
            ]
        },
        {},
    ]
    result = await adapter.project_response(_stream(*chunks), request)
    message = result.choices[0].message.model_dump(exclude_none=True)
    assert message["extra_content"] == {
        "issuer": {
            "thought_parts": [
                {"index": 0, "type": "thinking"},
                {"index": 1, "type": "redacted_thinking", "data": "first"},
                {"index": 2, "type": "redacted_thinking", "data": "second"},
            ],
            "thought_signature": "sig",
        }
    }
    # The collected call keeps the stream-only `index`, which the request schema rejects.
    del message["tool_calls"][0]["index"]
    history = OpenAIChatCompletionsAdapter(capabilities).normalize_request(
        OpenAIChatCompletionsCreateRequest(model="m", messages=[message])
    )
    assert history.input == [AssistantInput(content=parts)]


_SIGNED = Thinking(content="", summary="thought", signature="sig")
_SIGNATURE_ONLY = Thinking(content="", summary="", signature="sig")
_REDACTED_A = Thinking(content="", summary="", signature="a", redacted=True)
_REDACTED_B = Thinking(content="", summary="", signature="b", redacted=True)
_ANSWER = TextOutput(content="answer")
_LOOKUP = ToolCall(tool_call_id="call1", tool_name="lookup", args="{}")


async def _chat_history_round_trip(parts):
    """Project parts to a collected Chat message, then normalize it as request history."""
    capabilities = ClientCapabilities(
        thinking="summary",
        chat_reasoning_field="reasoning_content",
        extra_content_namespace="issuer",
    )
    adapter, request = _chat_adapter(capabilities)
    events = [_CHAT_START]
    for index, part in enumerate(parts):
        events += [PartStartEvent(index=index, part=part), PartEndEvent(index=index, part=part)]
    chunks = [
        chunk async for chunk in adapter.project_events(_stream(*events, _RESPONSE_END), request)
    ]
    result = await adapter.project_response(_stream(*chunks), request)
    message = result.choices[0].message.model_dump(exclude_none=True)
    for tool_call in message.get("tool_calls", []):
        del tool_call["index"]
    history = OpenAIChatCompletionsAdapter(capabilities).normalize_request(
        OpenAIChatCompletionsCreateRequest(model="m", messages=[message])
    )
    return history.input


@pytest.mark.parametrize(
    "parts",
    [
        [_REDACTED_A, _SIGNED, _LOOKUP],
        [_REDACTED_A, _SIGNED, _REDACTED_B, _LOOKUP],
        [_REDACTED_A, _SIGNED, _ANSWER],
        [_REDACTED_A, _SIGNATURE_ONLY, _LOOKUP],
        [_SIGNATURE_ONLY, _REDACTED_A, _LOOKUP],
        [_SIGNATURE_ONLY, _REDACTED_A, _ANSWER],
        [_REDACTED_A, _SIGNATURE_ONLY, _REDACTED_B, _LOOKUP],
        [_SIGNED, _REDACTED_A, _REDACTED_B, _ANSWER],
        [_REDACTED_A, _REDACTED_B, _ANSWER, _LOOKUP],
    ],
)
async def test_chat_history_restores_the_order_of_redacted_and_signed_reasoning(parts):
    """Ensures a collected Chat message returns its leading thinking blocks in their order.

    Guards against a `redacted_thinking` block moving behind a `thinking` block that followed it.
    Also guards against a signature-only part before a redacted block moving to a later tool call.
    Anthropic requires the blocks of the latest assistant message to return in their order.
    Synthetic: no recording has adjacent `thinking` and `redacted_thinking` blocks.
    """
    assert await _chat_history_round_trip(parts) == [AssistantInput(content=parts)]


@pytest.mark.parametrize(
    "parts",
    [
        [_ANSWER, _REDACTED_A],
        [_LOOKUP, _REDACTED_A],
        [_SIGNED, _ANSWER, _REDACTED_A, _ANSWER],
        [_SIGNED, _REDACTED_A, _SIGNED, _LOOKUP],
    ],
)
async def test_chat_rejects_redacted_thinking_orders_it_cannot_restore(parts):
    """Ensures an order that a Chat message cannot hold fails instead of being rearranged.

    Anthropic returned a 400 for a `redacted_thinking` block that followed text
    and came back next to an earlier thinking block. Chat has no position after text
    or a tool call, and one reasoning text field for the reasoning on both sides
    of a redacted block.
    """
    with pytest.raises(ValueError, match="cannot preserve this redacted thinking order"):
        await _chat_history_round_trip(parts)


@pytest.mark.parametrize(
    ("parts", "restored"),
    [
        # Without a `thinking` entry, the reasoning returns before the redacted block.
        ([_REDACTED_A, _ANSWER, _SIGNED], [_SIGNED, _REDACTED_A, _ANSWER]),
        # The later reasoning joins the reasoning text at the `thinking` entry.
        (
            [_SIGNED, _REDACTED_A, _ANSWER, Thinking(content="", summary=" more")],
            [Thinking(content="", summary="thought more", signature="sig"), _REDACTED_A, _ANSWER],
        ),
    ],
)
async def test_chat_keeps_reasoning_after_the_answer_in_the_reasoning_field(parts, restored):
    """Ensures reasoning after text stays in the one reasoning text field beside redacted blocks.

    Chat output without redacted blocks already returns such reasoning before the text.
    A redacted block in the message must not turn that reasoning into an error
    or give it a `thinking` entry, because no recording or live response has this order.
    """
    assert await _chat_history_round_trip(parts) == [AssistantInput(content=restored)]


def test_chat_rejects_redacted_thinking_on_a_tool_call():
    """Ensures only the assistant message carries redacted payloads.

    A tool call has no position for a block, so its payload would be dropped.
    """
    capabilities = ClientCapabilities(
        thinking="summary",
        chat_reasoning_field="reasoning_content",
        extra_content_namespace="issuer",
    )
    request = OpenAIChatCompletionsCreateRequest(
        model="m",
        messages=[
            {
                "role": "assistant",
                "tool_calls": [
                    {
                        "id": "call1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                        "extra_content": {
                            "issuer": {
                                "thought_parts": [{"type": "redacted_thinking", "data": "data"}]
                            }
                        },
                    }
                ],
            }
        ],
    )
    with pytest.raises(UnsupportedInput, match="extra_content cannot be translated"):
        OpenAIChatCompletionsAdapter(capabilities).normalize_request(request)


@pytest.mark.parametrize(
    "part_fields",
    [
        {"extra_content": {"google": {"unrecognized": "state"}}},
        {"prompt_cache_breakpoint": {"mode": "explicit"}},
    ],
)
@pytest.mark.parametrize("parent_marked", [False, True])
def test_marked_chat_reasoning_validates_nested_state(part_fields, parent_marked):
    """Ensures a message or part thought marker never hides unsupported per-part state."""
    part = {"type": "text", "text": "thought", **part_fields}
    if not parent_marked:
        google = part.get("extra_content", {}).get("google", {})
        part["extra_content"] = {"google": {**google, "thought": True}}
    request = OpenAIChatCompletionsCreateRequest(
        model="m",
        messages=[
            {
                "role": "assistant",
                "content": [part],
                "extra_content": {"google": {"thought": parent_marked}},
            }
        ],
    )
    with pytest.raises(UnsupportedInput, match="extra_content|cache breakpoint"):
        OpenAIChatCompletionsAdapter(_CAPABILITIES).normalize_request(request)
