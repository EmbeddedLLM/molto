import inspect
from copy import deepcopy
from pathlib import Path
from typing import get_args

import pytest
from openai.resources.responses.responses import AsyncResponses
from openai.types.responses.easy_input_message_param import EasyInputMessageParam
from openai.types.responses.response import Response
from openai.types.responses.response_function_web_search_param import (
    ResponseFunctionWebSearchParam,
)
from openai.types.responses.response_input_param import Message as SDKResponseInputMessageParam
from openai.types.responses.response_input_param import ResponseInputItemParam
from openai.types.responses.response_media_user_message_param import (
    ResponseMediaUserMessageParam as SDKResponseMediaUserMessageParam,
)
from openai.types.responses.response_output_message_param import ResponseOutputMessageParam
from openai.types.responses.response_reasoning_item_param import ResponseReasoningItemParam
from openai.types.responses.response_stream_event import ResponseStreamEvent
from pydantic import TypeAdapter, ValidationError, create_model

from molto.types.openai_responses import (
    OpenAICompatibleResponsesResponse,
    OpenAIResponsesCreateRequest,
    OpenAIResponsesInputItemParam,
    OpenAIResponsesResponse,
    OpenAIResponsesStreamEvent,
    OpenAIResponsesStreamEventAdapter,
    ResponseEasyInputMessageParam,
    ResponseFunctionWebSearchHistoryParam,
    ResponseInputMessageParam,
    ResponseMediaUserMessageParam,
    ResponseOutputMessageOptionalIDParam,
    ResponseReasoningItemOptionalIDParam,
)
from molto.utils.io import read_yaml


@pytest.mark.parametrize("strictness", [{}, {"strict": False}, {"strict": True}, {"strict": None}])
def test_function_tool_preserves_optional_strictness(strictness):
    """Ensures omitted strictness stays omitted and explicit values retain existing serialization."""
    tool = {"type": "function", "name": "add", "parameters": {}, **strictness}
    request = OpenAIResponsesCreateRequest(model="m", tools=[tool])
    expected = {key: value for key, value in tool.items() if value is not None}
    assert request.model_dump()["tools"] == [expected]
    assert request.model_dump()["tools"] == [expected]


def test_allowed_tools_remain_repeatable():
    """Ensures reading or sending a request does not consume its allowed tool list."""
    choice = {"type": "allowed_tools", "mode": "required", "tools": [{"type": "web_search"}]}
    request = OpenAIResponsesCreateRequest(model="m", tool_choice=choice)
    assert request.tool_choice == choice
    assert request.model_dump()["tool_choice"] == choice
    assert request.model_dump()["tool_choice"] == choice


@pytest.mark.parametrize("field", ["type", "name", "parameters"])
def test_function_tool_still_requires_sdk_identity_and_schema(field):
    """Ensures optional strictness does not loosen other required function definition fields."""
    tool = {"type": "function", "name": "add", "parameters": {}}
    del tool[field]
    with pytest.raises(ValidationError):
        OpenAIResponsesCreateRequest(model="m", tools=[tool])


def test_request_fields_match_responses_create_body_parameters():
    signature = inspect.signature(AsyncResponses.create)
    transport_parameters = {"self", "extra_headers", "extra_query", "extra_body", "timeout"}
    sdk_parameters = {
        parameter.name
        for parameter in signature.parameters.values()
        if parameter.name not in transport_parameters
    }

    assert set(OpenAIResponsesCreateRequest.model_fields) == sdk_parameters


def test_request_input_replaces_only_sdk_history_types():
    """Ensures local history extensions retain every other native SDK input variant."""
    sdk_items = set(get_args(ResponseInputItemParam))
    molto_items = set(get_args(OpenAIResponsesInputItemParam))

    assert molto_items == sdk_items - {
        EasyInputMessageParam,
        SDKResponseInputMessageParam,
        SDKResponseMediaUserMessageParam,
        ResponseReasoningItemParam,
        ResponseOutputMessageParam,
        ResponseFunctionWebSearchParam,
    } | {
        ResponseEasyInputMessageParam,
        ResponseInputMessageParam,
        ResponseMediaUserMessageParam,
        ResponseReasoningItemOptionalIDParam,
        ResponseOutputMessageOptionalIDParam,
        ResponseFunctionWebSearchHistoryParam,
    }


@pytest.mark.parametrize("model_body", [False, True])
def test_request_materializes_iterable_history_before_union_validation(model_body):
    """Ensures trying message variants cannot consume iterator content from the accepted item."""
    message = {"role": "user", "content": [{"type": "input_text", "text": "hello"}]}
    body = {"model": "test", "input": iter([{**message, "content": iter(message["content"])}])}
    request = (
        create_model("CallerRequest", model=(str, "test"), input=(object, body["input"]))()
        if model_body
        else body
    )
    validated = OpenAIResponsesCreateRequest.model_validate(request)
    expected = {"model": "test", "input": [message]}
    assert validated.model_dump() == expected
    assert validated.model_dump() == expected


def _search_history():
    return [
        {
            "type": "web_search_call",
            "id": "srvtoolu_search",
            "status": "completed",
            "action": {
                "type": "search",
                "query": "example",
                "sources": [{"type": "url", "url": "https://example.com"}],
            },
        },
        {
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [
                {
                    "type": "output_text",
                    "text": "An example.",
                    "annotations": [
                        {
                            "type": "url_citation",
                            "url": "https://example.com",
                            "title": "Example",
                            "start_index": 0,
                            "end_index": 11,
                        }
                    ],
                }
            ],
        },
    ]


@pytest.mark.parametrize("metadata_location", ["none", "source", "citation", "both"])
def test_search_history_metadata_survives_repeated_serialization(metadata_location):
    """Ensures source and citation state survives JSON history replay without consumed iterators."""
    history = _search_history()
    if metadata_location in {"source", "both"}:
        history[0]["action"]["sources"][0]["extra_content"] = {
            "anthropic": {
                "encrypted_content": "opaque-source",
                "title": "Original source title",
                "page_age": "2026-10-01",
            }
        }
    if metadata_location in {"citation", "both"}:
        history[1]["content"][0]["annotations"][0]["extra_content"] = {
            "anthropic": {"encrypted_index": "opaque-index", "cited_text": "Original excerpt"}
        }

    request = OpenAIResponsesCreateRequest(input=history, model="claude-sonnet-4-6")

    assert request.model_dump()["input"] == history
    assert request.model_dump()["input"] == history
    restored = OpenAIResponsesCreateRequest.model_validate_json(request.model_dump_json())
    assert restored.model_dump()["input"] == history


@pytest.mark.parametrize(
    ("location", "metadata"),
    [
        ("source", {}),
        ("source", {"anthropic": {}}),
        ("source", {"anthropic": {"encrypted_content": 1}}),
        ("source", {"anthropic": {"encrypted_content": "opaque", "unknown": True}}),
        ("source", {"openai": {"encrypted_content": "opaque"}}),
        ("source", {"anthropic": {"encrypted_content": "opaque"}, "unknown": {}}),
        ("citation", {}),
        ("citation", {"anthropic": {"encrypted_index": "opaque"}}),
        ("citation", {"anthropic": {"cited_text": "Excerpt"}}),
        ("citation", {"anthropic": {"encrypted_index": [], "cited_text": "Excerpt"}}),
        (
            "citation",
            {"anthropic": {"encrypted_index": "opaque", "cited_text": "Excerpt", "extra": 1}},
        ),
    ],
)
def test_search_history_rejects_invalid_extra_content(location, metadata):
    """Ensures malformed or unknown search-state fields fail during request validation."""
    history = _search_history()
    target = (
        history[0]["action"]["sources"][0]
        if location == "source"
        else history[1]["content"][0]["annotations"][0]
    )
    target["extra_content"] = metadata

    with pytest.raises(ValidationError):
        OpenAIResponsesCreateRequest(input=history, model="claude-sonnet-4-6")


def test_search_history_accepts_api_sources():
    """Ensures request models accept and serialize OpenAI's `api` source unchanged.

    The pinned SDK declares only URL sources, but OpenAI returns `{"type": "api", ...}`
    sources such as `oai-weather` and accepts them back as history.
    """
    history = _search_history()
    history[0]["action"]["sources"].append({"type": "api", "name": "oai-weather"})

    request = OpenAIResponsesCreateRequest(input=history, model="gpt-5.1")

    assert request.model_dump()["input"] == history
    restored = OpenAIResponsesCreateRequest.model_validate_json(request.model_dump_json())
    assert restored.model_dump()["input"] == history


@pytest.mark.parametrize(
    "source",
    [
        {"type": "api"},
        {"type": "unknown", "name": "x"},
        {"type": "url", "url": "https://example.com", "provider_field": True},
        {"url": "https://example.com"},
    ],
)
def test_search_history_rejects_undeclared_sources(source):
    """Asserts that request models stay strict for sources beyond URL and `api`."""
    history = _search_history()
    history[0]["action"]["sources"].append(source)

    with pytest.raises(ValidationError):
        OpenAIResponsesCreateRequest(input=history, model="gpt-5.1")


def test_search_extension_preserves_other_sdk_actions_and_annotations():
    """Ensures search metadata support preserves native browsing and non-URL annotations."""
    history = _search_history()
    for action in (
        {"type": "open_page", "url": "https://example.com"},
        {"type": "find_in_page", "url": "https://example.com", "pattern": "example"},
    ):
        call = deepcopy(history[0])
        call["action"] = action
        history.insert(0, call)
    history[-1]["content"][0]["annotations"].extend(
        [
            {"type": "file_citation", "file_id": "file_1", "filename": "a.txt", "index": 0},
            {"type": "file_path", "file_id": "file_1", "index": 0},
            {
                "type": "container_file_citation",
                "container_id": "container_1",
                "file_id": "file_1",
                "filename": "a.txt",
                "start_index": 0,
                "end_index": 11,
            },
        ]
    )
    history[-1]["content"].append({"type": "refusal", "refusal": "Unable to answer."})

    request = OpenAIResponsesCreateRequest(input=history, model="gpt-4o-mini")

    assert request.model_dump()["input"] == history
    assert request.model_dump()["input"] == history


@pytest.mark.parametrize(
    "content",
    [
        [{"type": "input_file", "file_id": "file_123"}],
        [{"type": "input_image", "file_id": "file_123"}],
        [
            {
                "type": "input_image",
                "image_url": "https://example.com/image.png",
                "file_id": "file_123",
            }
        ],
        [
            {
                "type": "input_image",
                "image_url": "https://example.com/image.png",
                "prompt_cache_breakpoint": {"mode": "explicit"},
            }
        ],
        [
            {
                "type": "input_text",
                "text": "hello",
                "prompt_cache_breakpoint": {"mode": "explicit"},
            }
        ],
    ],
)
@pytest.mark.parametrize("message_fields", [{}, {"type": "message", "status": "completed"}])
def test_request_accepts_sdk_input_variants_for_native_passthrough(content, message_fields):
    request = OpenAIResponsesCreateRequest(
        input=[
            {
                "role": "user",
                "content": content,
                **message_fields,
            }
        ],
        model="m",
        stream=True,
    )

    assert request.model_dump()["input"] == [
        {"role": "user", "content": content, **message_fields}
    ]


def test_request_accepts_image_without_detail():
    # The SDK marks input_image `detail` as required, but the API defaults it to
    # "auto"; native passthrough must preserve the omission rather than invent it.
    request = OpenAIResponsesCreateRequest(
        input=[
            {
                "role": "user",
                "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}],
            }
        ],
        model="m",
        stream=True,
    )

    assert request.model_dump()["input"] == [
        {
            "role": "user",
            "content": [{"type": "input_image", "image_url": "https://example.com/a.png"}],
        }
    ]


@pytest.mark.parametrize(
    "content",
    [
        [{"type": "input_image", "image_url": "https://example.com/a.png", "detail": "ultra"}],
        [{"type": "input_unknown"}],
    ],
)
def test_request_rejects_invalid_message_content(content):
    with pytest.raises(ValidationError):
        OpenAIResponsesCreateRequest(
            input=[{"role": "user", "content": content}],
            model="m",
            stream=True,
        )


def test_request_dump_is_ready_for_responses_create():
    body = OpenAIResponsesCreateRequest(
        input=[{"role": "user", "content": "Hello"}],
        model="gpt-4o-mini",
        stream=True,
        tools=[
            {
                "type": "function",
                "name": "lookup",
                "description": "Look something up.",
                "parameters": {"type": "object", "properties": {}},
                "strict": False,
            }
        ],
    )

    assert body.model_dump() == {
        "input": [{"role": "user", "content": "Hello"}],
        "model": "gpt-4o-mini",
        "stream": True,
        "tools": [
            {
                "type": "function",
                "name": "lookup",
                "description": "Look something up.",
                "parameters": {"type": "object", "properties": {}},
                "strict": False,
            }
        ],
    }


def test_request_accepts_ultrafast_service_tier():
    """Ensures `service_tier="ultrafast"` validates and serializes unchanged for Responses."""
    body = OpenAIResponsesCreateRequest(
        input="Hello",
        model="gpt-6-astra",
        service_tier="ultrafast",
    )

    assert body.model_dump() == {
        "input": "Hello",
        "model": "gpt-6-astra",
        "service_tier": "ultrafast",
    }


def test_request_validates_idless_provider_response_history():
    history = [
        {
            "type": "reasoning",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": "2+2=4"}],
            "status": "completed",
        },
        {
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "phase": "final_answer",
            "content": [
                {
                    "type": "output_text",
                    "text": "4",
                    "annotations": [],
                    "logprobs": [],
                }
            ],
        },
    ]

    request = OpenAIResponsesCreateRequest(input=history, model="reasoning-model", stream=True)

    assert isinstance(request.input[0], ResponseReasoningItemOptionalIDParam)
    assert isinstance(request.input[1], ResponseOutputMessageOptionalIDParam)
    assert request.model_dump()["input"] == history


@pytest.mark.parametrize(
    "item",
    [
        {
            "type": "reasoning",
            "content": [{"type": "reasoning_text", "text": "2+2=4"}],
        },
        {
            "type": "reasoning",
            "summary": "not-a-list",
        },
        {
            "id": "reasoning_123",
            "type": "reasoning",
            "summary": "not-a-list",
        },
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "4", "annotations": []}],
        },
        {"type": "unsupported"},
    ],
)
def test_request_rejects_invalid_response_history(item):
    with pytest.raises(ValidationError):
        OpenAIResponsesCreateRequest(input=[item], model="reasoning-model", stream=True)


def test_non_streaming_response_uses_sdk_model():
    assert OpenAIResponsesResponse is Response
    assert set(OpenAIResponsesResponse.model_fields) == {
        "id",
        "created_at",
        "error",
        "incomplete_details",
        "instructions",
        "metadata",
        "model",
        "object",
        "output",
        "parallel_tool_calls",
        "temperature",
        "tool_choice",
        "tools",
        "top_p",
        "access_programs",
        "background",
        "completed_at",
        "conversation",
        "image",
        "input_transformations",
        "max_output_tokens",
        "max_tool_calls",
        "moderation",
        "previous_response_id",
        "prompt",
        "prompt_cache_diagnostics",
        "prompt_cache_key",
        "prompt_cache_options",
        "prompt_cache_retention",
        "reasoning",
        "safety_identifier",
        "service_tier",
        "status",
        "text",
        "tool_usage",
        "top_logprobs",
        "truncation",
        "usage",
        "user",
    }

    response = OpenAIResponsesResponse.model_validate(
        {
            "id": "resp_123",
            "created_at": 1.0,
            "model": "gpt-4o-mini",
            "object": "response",
            "output": [],
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
        }
    )

    assert response.id == "resp_123"
    assert response.model_dump()["object"] == "response"


@pytest.mark.parametrize("writes", [{}, {"cache_write_tokens": None}, {"cache_write_tokens": 0}])
def test_compatible_response_preserves_reported_cache_writes(writes):
    """Ensures only the optional cache-write count differs from the pinned SDK schema."""
    path = (
        Path(__file__).parents[1]
        / "cassettes/conversational/upstream_ir/tool_use_reasoning_low/fireworks-responses-non_stream-00.yaml"
    )
    body = read_yaml(path)["response"]["body"]
    details = body["usage"]["input_tokens_details"]
    assert "cache_write_tokens" not in details
    details.update(writes)
    response = OpenAICompatibleResponsesResponse.model_validate(body)
    assert response.usage.input_tokens_details.cache_write_tokens == writes.get(
        "cache_write_tokens"
    )
    for kind in ("completed", "created", "failed", "in_progress", "incomplete", "queued"):
        event = OpenAIResponsesStreamEventAdapter.validate_python(
            {"type": f"response.{kind}", "sequence_number": 0, "response": body}
        )
        assert event.response.usage.input_tokens_details == response.usage.input_tokens_details
    del details["cached_tokens"]
    with pytest.raises(ValidationError, match="cached_tokens"):
        OpenAICompatibleResponsesResponse.model_validate(body)


def test_stream_event_union_wraps_every_sdk_event_and_field():
    molto_events = get_args(get_args(OpenAIResponsesStreamEvent)[0])
    sdk_events = get_args(get_args(ResponseStreamEvent)[0])

    assert len(molto_events) == len(sdk_events)
    assert all(
        any(issubclass(molto_event, sdk_event) for molto_event in molto_events)
        for sdk_event in sdk_events
    )
    assert all("sequence_number" in event.model_fields for event in molto_events)


def test_streaming_event_union_validates_by_type():
    event = TypeAdapter(OpenAIResponsesStreamEvent).validate_python(
        {
            "type": "response.output_text.delta",
            "content_index": 0,
            "delta": "Hello",
            "item_id": "msg_123",
            "logprobs": [],
            "output_index": 0,
            "sequence_number": 1,
        }
    )

    assert event.type == "response.output_text.delta"
    assert event.delta == "Hello"


def test_function_arguments_done_accepts_omitted_redundant_name():
    event = OpenAIResponsesStreamEventAdapter.validate_python(
        {
            "type": "response.function_call_arguments.done",
            "arguments": '{"city":"Paris"}',
            "item_id": "fc_123",
            "output_index": 0,
            "sequence_number": 1,
        }
    )

    assert event.name is None


def _redacted_reasoning_history():
    return [
        {
            "type": "reasoning",
            "summary": [],
            "encrypted_content": "opaque-reasoning",
            "extra_content": {"anthropic": {"type": "redacted_thinking"}},
        }
    ]


def test_reasoning_history_metadata_survives_repeated_serialization():
    """Ensures the redacted-reasoning marker survives JSON history replay."""
    history = _redacted_reasoning_history()

    request = OpenAIResponsesCreateRequest(input=history, model="claude-sonnet-4-6")

    assert request.model_dump()["input"] == history
    restored = OpenAIResponsesCreateRequest.model_validate_json(request.model_dump_json())
    assert restored.model_dump()["input"] == history


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"anthropic": {}},
        {"anthropic": {"type": "thinking"}},
        {"anthropic": {"type": "redacted_thinking", "data": "opaque"}},
        {"openai": {"type": "redacted_thinking"}},
        {"anthropic": {"type": "redacted_thinking"}, "unknown": {}},
    ],
)
def test_reasoning_history_rejects_invalid_extra_content(metadata):
    """Ensures malformed or unknown reasoning-state fields fail during request validation."""
    history = _redacted_reasoning_history()
    history[0]["extra_content"] = metadata

    with pytest.raises(ValidationError):
        OpenAIResponsesCreateRequest(input=history, model="claude-sonnet-4-6")
