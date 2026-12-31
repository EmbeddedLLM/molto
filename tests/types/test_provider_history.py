"""Synthetic provider history boundaries; these cases do not certify live models."""

from copy import deepcopy

import pytest
from openai.types.chat import ChatCompletionMessage
from openai.types.responses import ResponseReasoningItem
from pydantic import ValidationError

from molto.types.exceptions import UnsupportedInput
from molto.types.openai_chat_completions import (
    OpenAIChatCompletionsCreateRequest,
    chat_thought_parts,
    chat_thought_state,
)
from molto.types.openai_responses import OpenAIResponsesCreateRequest


@pytest.mark.parametrize(
    "call",
    [
        {"id": "call_1", "type": "function", "function": {"name": "add", "arguments": '{"a":2}'}},
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "add", "arguments": '{"a":2}'},
            "index": 0,
        },
        {"id": "call_2", "type": "custom", "custom": {"name": "code", "input": " x\n"}},
    ],
    ids=["function", "collected_function", "custom"],
)
def test_tool_history_is_eager_and_repeatable(call):
    """Ensures function and custom calls survive repeated serialization without lazy iterators."""
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    request = OpenAIChatCompletionsCreateRequest(model="model", messages=[message])
    expected = {"model": "model", "messages": [message]}
    assert request.model_dump(warnings="error") == expected
    assert request.model_dump(warnings="error") == expected


@pytest.mark.parametrize("kind", ["function", "custom"])
@pytest.mark.parametrize(
    "corruption",
    ["missing_id", "missing_name", "missing_payload", "extra", "nested_extra"],
)
def test_tool_history_rejects_corruption_at_construction(kind, corruption):
    """Ensures malformed call history fails before transport instead of disappearing on dump."""
    payload = "arguments" if kind == "function" else "input"
    call = {"id": "call_1", "type": kind, kind: {"name": "tool", payload: "{}"}}
    if corruption == "missing_id":
        del call["id"]
    elif corruption == "missing_name":
        del call[kind]["name"]
    elif corruption == "missing_payload":
        del call[kind][payload]
    elif corruption == "extra":
        call["unexpected"] = True
    else:
        call[kind]["unexpected"] = True
    with pytest.raises(ValidationError):
        OpenAIChatCompletionsCreateRequest(
            model="model", messages=[{"role": "assistant", "tool_calls": [call]}]
        )


def google_state(value):
    return {"google": {"thought_signature": value}}


@pytest.mark.parametrize("role", ["user", "system", "developer", "assistant", "tool"])
@pytest.mark.parametrize("parts", [False, True])
def test_google_message_and_part_attachments_remain_independent(role, parts):
    """Ensures opaque message and individual part values remain at their original attachments."""
    message = {"role": role, "content": "Text", "extra_content": google_state(" message\n")}
    if parts:
        message["content"] = [
            {"type": "text", "text": "First", "extra_content": google_state("part-1")},
            {"type": "text", "text": "Second", "extra_content": google_state("part-2")},
        ]
    if role == "tool":
        message["tool_call_id"] = "call_1"
        message["extra_content"]["google"]["parts"] = [
            {
                "file_data": {
                    "mime_type": "application/pdf",
                    "display_name": "report",
                    "file_uri": "gs://example/report.pdf",
                }
            }
        ]
    original = deepcopy(message)
    request = OpenAIChatCompletionsCreateRequest(model="model", messages=[message])
    assert request.model_dump()["messages"] == [original]
    assert request.model_dump()["messages"] == [original]
    assert message == original


def test_google_parallel_calls_preserve_distinct_opaque_state():
    """Ensures each parallel call retains its own signature, identity and argument bytes."""
    message = ChatCompletionMessage.model_validate(
        {
            "role": "assistant",
            "content": None,
            "extra_content": google_state("message"),
            "tool_calls": [
                {
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {"name": "add", "arguments": f'{{"a":{i}}}'},
                    "extra_content": google_state(f"call-{i}"),
                }
                for i in range(2)
            ],
        }
    ).model_dump(exclude_unset=True)
    request = OpenAIChatCompletionsCreateRequest(model="model", messages=[message])
    assert request.model_dump(warnings="error")["messages"] == [message]
    assert request.model_dump(warnings="error")["messages"] == [message]


@pytest.mark.parametrize("extension", [{"google": "bad"}, {"acme": 1}, None])
def test_extra_content_requires_namespaced_objects(extension):
    """Ensures `extra_content` maps each provider namespace to an object, not arbitrary values."""
    with pytest.raises(ValidationError):
        OpenAIChatCompletionsCreateRequest(
            model="model",
            messages=[{"role": "user", "content": "Text", "extra_content": extension}],
        )


def test_extra_content_accepts_any_provider_namespace():
    """Ensures the schema does not fix the namespace; translation selects it per call."""
    message = {"role": "user", "content": "Text", "extra_content": {"acme": {"thought": True}}}
    request = OpenAIChatCompletionsCreateRequest(model="model", messages=[message])
    assert request.model_dump()["messages"] == [message]


@pytest.mark.parametrize(
    ("extra", "namespace", "expected"),
    [
        ({"google": {"thought": True, "thought_signature": "sig"}}, "google", (True, "sig")),
        ({"acme": {"thought": True, "thought_signature": "sig"}}, "acme", (True, "sig")),
        ({"acme": {"thought": False}}, "acme", (False, None)),
        # Output from another namespace stays visible text and keeps no signature.
        ({"google": {"thought": True, "thought_signature": "sig"}}, "acme", (False, None)),
        ({"google": {"thought": True}}, None, (False, None)),
    ],
)
def test_thought_marker_and_signature_follow_the_configured_namespace(extra, namespace, expected):
    """Ensures the thought marker and signature are read only under the configured namespace."""
    assert chat_thought_state(extra, namespace) == expected


@pytest.mark.parametrize(
    ("extra", "namespace"),
    [
        ({"google": {"thought": True}}, None),
        ({"google": {"thought": True}}, "acme"),
        ({"acme": {"thought": True}, "other": {}}, "acme"),
        ({"acme": {"thought": True, "unknown": 1}}, "acme"),
    ],
)
def test_history_rejects_extra_content_outside_the_configured_namespace(extra, namespace):
    """Ensures translated history rejects extensions that the target request cannot carry.

    History from one provider's namespace is not reinterpreted under another, so
    Gemini-marked history sent to a client without the `google` namespace fails.
    """
    with pytest.raises(UnsupportedInput, match="extra_content cannot be translated"):
        chat_thought_state(extra, namespace, history=True)


def test_thought_parts_follow_the_configured_namespace():
    """Ensures the ordered block list is split only from the configured namespace.

    The `index` that SDK collection leaves on each entry is accepted and ignored.
    Under any other namespace the key stays in place, so history validation rejects it.
    """
    entries = [
        {"index": 0, "type": "redacted_thinking", "data": "first"},
        {"index": 1, "type": "thinking"},
        {"type": "redacted_thinking", "data": "second"},
    ]
    extra = {"acme": {"thought_signature": "sig", "thought_parts": entries}}
    assert chat_thought_parts(extra, "acme") == (
        ["first", None, "second"],
        {"acme": {"thought_signature": "sig"}},
    )
    for namespace in ("other", None):
        assert chat_thought_parts(extra, namespace) == ([], extra)
        with pytest.raises(UnsupportedInput, match="extra_content cannot be translated"):
            chat_thought_state(extra, namespace, history=True)


@pytest.mark.parametrize(
    "entries",
    [
        "data",
        None,
        ["data"],
        [{"type": "redacted_thinking", "data": ""}],
        [{"type": "redacted_thinking", "data": 1}],
        [{"type": "redacted_thinking"}],
        [{"type": "thinking", "data": "text"}],
        [{"type": "thinking"}, {"type": "thinking"}],
        [{"type": "text", "data": "data"}],
    ],
)
def test_thought_parts_must_be_well_formed(entries):
    """Ensures a malformed block list fails instead of reaching Anthropic as blocks."""
    with pytest.raises(UnsupportedInput, match="thought_parts must be a list"):
        chat_thought_parts({"acme": {"thought_parts": entries}}, "acme")


def test_openrouter_reasoning_format_round_trips_sdk_history():
    """Ensures SDK-retained reasoning format survives repeated native history serialization."""
    item = ResponseReasoningItem.model_validate(
        {
            "id": "rs_1",
            "type": "reasoning",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": " Think\n"}],
            "status": "completed",
            "format": "unknown",
        }
    ).model_dump(exclude_unset=True)
    request = OpenAIResponsesCreateRequest(model="model", input=[item])
    assert request.model_dump()["input"] == [item]
    assert request.model_dump()["input"] == [item]
