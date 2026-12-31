from __future__ import annotations

from collections.abc import AsyncIterator, Iterable
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from anthropic import AsyncAnthropic
from anthropic import AsyncStream as AnthropicAsyncStream
from anthropic.lib.streaming._messages import accumulate_event
from httpx import AsyncClient, MockTransport, Request, Response
from openai import AsyncOpenAI
from openai import AsyncStream as OpenAIAsyncStream
from openai.lib.streaming.chat import ChatCompletionStreamState
from pydantic import BaseModel

from molto.core import Molto, MoltoStream
from molto.providers import LLMEndpoint
from molto.types.anthropic_messages import AnthropicMessagesStreamEventAdapter
from molto.types.openai_chat_completions import (
    OpenAIChatCompletionsCreateRequest,
    OpenAIChatCompletionsStreamChunk,
)
from molto.types.openai_responses import (
    OpenAIResponsesCreateRequest,
    OpenAIResponsesStreamEventAdapter,
)
from molto.upstream.base import BaseLLMClient
from molto.utils.io import dumps_sse, load_sse, read_yaml

if TYPE_CHECKING:
    from pytest import MonkeyPatch

_RECONSTRUCTIBLE_RESPONSE_FIELDS = {
    "id",
    "incomplete_details",
    "model",
    "object",
    "output",
    "service_tier",
    "status",
    "usage",
}

_RECONSTRUCTIBLE_CHAT_COMPLETIONS_FIELDS = {
    "choices",
    "created",
    "id",
    "model",
    "object",
    "service_tier",
    "usage",
}

_ANTHROPIC_EVENT_ADAPTER = AnthropicMessagesStreamEventAdapter


def get_coordinator(client: Molto, protocol: LLMEndpoint):
    """Select the public Molto method for the downstream protocol under test."""
    return {
        "responses": client.responses,
        "chat/completions": client.chat_completions,
        "messages": client.messages,
    }[protocol]


async def sdk_result(
    http_client: AsyncClient,
    protocol: LLMEndpoint,
    body: dict[str, Any],
    *,
    extra_body: dict[str, Any] | None = None,
) -> BaseModel | list[BaseModel]:
    """Return the SDK's native response or parsed stream events independently of Molto."""
    if protocol == "messages":
        sdk = AsyncAnthropic(
            api_key="test-api-key",
            base_url="https://api.anthropic.com",
            http_client=http_client,
        )
        create = sdk.messages.create
        stream_type = AnthropicAsyncStream
    else:
        sdk = AsyncOpenAI(
            api_key="test-api-key", base_url="https://api.openai.com/v1", http_client=http_client
        )
        create = sdk.responses.create if protocol == "responses" else sdk.chat.completions.create
        stream_type = OpenAIAsyncStream
    result = await create(**body, extra_body=extra_body)
    if body.get("stream"):
        assert isinstance(result, stream_type)
        async with result:
            return [event async for event in result]
    assert not isinstance(result, stream_type)
    return result


def collect_sdk_response(protocol: LLMEndpoint, events: list[BaseModel]) -> BaseModel:
    """Collect parsed SDK events without invoking Molto's adapters or collectors."""
    if protocol == "responses":
        assert events[-1].type in {"response.completed", "response.incomplete"}
        return events[-1].response
    if protocol == "chat/completions":
        state = ChatCompletionStreamState()
        for event in events:
            state.handle_chunk(event.model_copy(deep=True))
        return state.current_completion_snapshot
    snapshot = None
    for event in events:
        snapshot = accumulate_event(event=event.model_copy(deep=True), current_snapshot=snapshot)
        # The SDK accumulator does not copy this compatible-provider extension,
        # although its parsed message_delta preserves the observed value.
        if (
            event.type == "message_delta"
            and getattr(event.usage, "output_tokens_details", None) is not None
        ):
            snapshot.usage = snapshot.usage.model_copy(
                update={"output_tokens_details": event.usage.output_tokens_details}
            )
    assert snapshot is not None
    return snapshot


def assert_stream_lifecycle(
    protocol: LLMEndpoint, events: list[BaseModel], *, native: bool = False
) -> None:
    """Assert balanced protocol lifecycles, retaining native Responses snapshot differences."""
    if protocol == "responses":
        assert_responses_stream_invariants([dumps_sse(event) for event in events], native=native)
        assert events[0].type == "response.created"
        assert events[-1].type in {"response.completed", "response.incomplete"}
        added = [
            event.output_index for event in events if event.type == "response.output_item.added"
        ]
        done = [
            event.output_index for event in events if event.type == "response.output_item.done"
        ]
        assert added == done == list(range(len(added)))
    elif protocol == "messages":
        assert events[0].type == "message_start"
        assert events[-1].type == "message_stop"
        opened = set()
        starts = []
        for event in events:
            if event.type == "content_block_start":
                assert event.index == len(starts)
                starts.append(event.index)
                opened.add(event.index)
            elif event.type == "content_block_delta":
                assert event.index in opened
            elif event.type == "content_block_stop":
                assert event.index in opened
                opened.remove(event.index)
        assert not opened
        assert sum(event.type == "message_delta" for event in events) == 1
    else:
        assert (
            sum(choice.finish_reason is not None for event in events for choice in event.choices)
            == 1
        )


def assert_responses_stream_invariants(sse_events: list[str], *, native: bool = False) -> None:
    """Assert Responses sequence numbers, item identities, and completed output snapshots."""
    events = [load_sse(sse) for sse in sse_events]
    sequence_numbers = [event["sequence_number"] for event in events]
    assert all(current == previous + 1 for previous, current in pairwise(sequence_numbers)), (
        f"Non-contiguous sequence numbers: {sequence_numbers}"
    )

    started: dict[int, dict[str, Any]] = {}
    completed: dict[int, dict[str, Any]] = {}
    item_ids: set[str] = set()
    for event in events:
        event_type = event["type"]
        if "output_index" in event or "item_id" in event:
            index = event["output_index"]
            if event_type == "response.output_item.added":
                assert index not in started, f"Output item {index} started twice"
                item = event["item"]
                assert item["id"] and item["id"] not in item_ids, "Duplicate or empty item ID"
                item_ids.add(item["id"])
                started[index] = item
            else:
                assert index in started, f"Update before output item {index} started"
                assert index not in completed, f"Update after output item {index} completed"
                if event_type == "response.output_item.done":
                    item = event["item"]
                    assert item["id"] == started[index]["id"], "Completed item ID changed"
                    assert item["type"] == started[index]["type"], "Completed item type changed"
                    if item["type"] == "function_call":
                        assert item["call_id"] == started[index]["call_id"]
                    completed[index] = item
                else:
                    assert event["item_id"] == started[index]["id"], "Update targets another item"
        elif event_type in {"response.completed", "response.incomplete"}:
            assert event is events[-1], "Events after terminal response"
            output = event["response"]["output"]
            assert started.keys() == completed.keys() == set(range(len(output))), (
                "Unbalanced output item starts, completions, or terminal output"
            )
            for index, item in enumerate(output):
                done = completed[index]
                if (
                    native
                    and item["type"] == "reasoning"
                    and done.get("encrypted_content")
                    and item.get("encrypted_content")
                ):
                    # Native Responses may expose a third opaque snapshot. A
                    # translated terminal item must reuse its done snapshot.
                    done = {**done, "encrypted_content": item["encrypted_content"]}
                if (
                    native
                    and item["type"] == "web_search_call"
                    and item["action"]["type"] == "search"
                    and "sources" in item["action"]
                ):
                    # Native search may report more sources in its terminal
                    # snapshot. Translated output retains the done snapshot.
                    done = {
                        **done,
                        "action": {**done["action"], "sources": item["action"]["sources"]},
                    }
                assert item == done, f"Terminal output differs from completed item {index}"
    assert events[-1]["type"] in {"response.completed", "response.incomplete"}, (
        "Missing terminal response"
    )


def assert_contains_expected(actual: Any, expected: Any, path: str = "$") -> None:
    """Assert that actual recursively contains the expected value."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict), f"Expected an object at {path}, got {type(actual)}"
        missing_keys = expected.keys() - actual.keys()
        assert not missing_keys, f"Missing keys at {path}: {sorted(missing_keys)}"
        for key, expected_value in expected.items():
            assert_contains_expected(actual[key], expected_value, f"{path}.{key}")
    elif isinstance(expected, list):
        assert isinstance(actual, list), f"Expected a list at {path}, got {type(actual)}"
        assert len(actual) == len(expected), (
            f"Expected {len(expected)} items at {path}, got {len(actual)}"
        )
        for index, (actual_item, expected_item) in enumerate(zip(actual, expected, strict=True)):
            assert_contains_expected(actual_item, expected_item, f"{path}[{index}]")
    else:
        assert actual == expected, f"Value mismatch at {path}: {actual!r} != {expected!r}"


def reconstructable_chat_completions_chunks(
    sse: str,
    body: dict[str, Any],
) -> list[dict[str, Any]]:
    """Validate and normalize one Chat Completions SSE chunk for comparison."""
    OpenAIChatCompletionsCreateRequest.model_validate(body)
    chunk = OpenAIChatCompletionsStreamChunk.model_validate(load_sse(sse)).model_dump(
        mode="json",
        exclude_unset=True,
    )
    chunk = {
        key: value
        for key, value in chunk.items()
        if key in _RECONSTRUCTIBLE_CHAT_COMPLETIONS_FIELDS
    }

    choices = chunk["choices"]
    for choice in choices:
        # TODO: Remove this as soon as we support logprobs
        if choice.get("logprobs") in (None, ""):
            choice.pop("logprobs", None)
        if choice["finish_reason"] is not None:
            delta = choice["delta"]
            for field_name in ("content", "reasoning_content"):
                if delta.get(field_name) in (None, ""):
                    delta.pop(field_name, None)

    usage = chunk.get("usage")
    if not isinstance(usage, dict):
        return [chunk]

    prompt_details = usage.get("prompt_tokens_details") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    chunk["usage"] = {
        "prompt_tokens": usage["prompt_tokens"],
        "completion_tokens": usage["completion_tokens"],
        "total_tokens": usage["total_tokens"],
        "prompt_tokens_details": {
            "cached_tokens": prompt_details.get("cached_tokens") or 0,
            "cache_write_tokens": prompt_details.get("cache_write_tokens"),
        },
        "completion_tokens_details": {
            "reasoning_tokens": completion_details.get("reasoning_tokens") or 0,
        },
    }
    if not choices:
        return [chunk]

    # Providers may combine terminal usage with the finish chunk or send it next.
    usage_chunk = {**chunk, "choices": []}
    chunk["usage"] = None
    return [chunk, usage_chunk]


def reconstructable_responses_event(
    sse: str,
    body: dict[str, Any],
) -> dict[str, Any]:
    """Validate a Responses SSE event and retain fields reconstructible from Chat."""
    request = OpenAIResponsesCreateRequest.model_validate(body)
    event = OpenAIResponsesStreamEventAdapter.validate_python(load_sse(sse)).model_dump(
        mode="json",
        exclude_unset=True,
    )
    event.pop("item_id", None)

    item = event.get("item")
    if isinstance(item, dict):
        # Chat results expose neither Responses item IDs nor assistant phases.
        item.pop("id", None)
        item.pop("phase", None)

    response = event.get("response")
    if isinstance(response, dict):
        response = {
            key: value
            for key, value in response.items()
            if key in request.model_fields_set or key in _RECONSTRUCTIBLE_RESPONSE_FIELDS
        }
        # SDK responses may omit this optional field when there is no incomplete reason.
        response.setdefault("incomplete_details", None)
        # Chat and Messages preserve the total cache writes but do not report
        # the Responses TTLs. With zero writes these two counts are redundant.
        details = (response.get("usage") or {}).get("input_tokens_details") or {}
        if details.get("cache_write_tokens") == 0 and details.get(
            "cache_write_tokens_details"
        ) == {
            "ttl_30m_tokens": 0,
            "ttl_12h_tokens": 0,
        }:
            del details["cache_write_tokens_details"]
        reasoning = response.get("reasoning")
        if isinstance(reasoning, dict):
            # Chat exposes reasoning effort, but not Responses context, mode, or summary.
            response["reasoning"] = {
                key: value for key, value in reasoning.items() if key == "effort"
            }
        if (
            event["type"] in {"response.created", "response.in_progress"}
            and response.get("service_tier") == "auto"
        ):
            # Native Responses may report an unresolved tier before completion;
            # translated responses use the documented target default throughout.
            response["service_tier"] = "default"
        for output_item in response.get("output") or []:
            output_item.pop("id", None)
            output_item.pop("phase", None)
        event["response"] = response

    return event


def reconstructable_anthropic_event(sse: str) -> dict[str, Any]:
    """Validate an Anthropic SSE event and retain fields available across protocols."""
    event = _ANTHROPIC_EVENT_ADAPTER.validate_python(load_sse(sse)).model_dump(
        mode="json",
        exclude_unset=True,
    )
    if event["type"] == "message_start":
        message = event["message"]
        message.pop("stop_details", None)
        # An explicit null and an omitted field both report no diagnostics.
        message.setdefault("diagnostics", None)
        # Other protocols report usage only when the stream ends. Matching the
        # Messages start counts would require buffering its otherwise-live stream.
        usage = message.pop("usage", None)
        if isinstance(usage, dict) and "service_tier" in usage:
            message["usage"] = {"service_tier": usage["service_tier"]}
    elif event["type"] == "message_delta":
        event["delta"].pop("stop_details", None)
    return event


def replay_transport(cassette: dict[str, Any]) -> MockTransport:
    """Serve a cassette's recorded response for every request, without checking the request."""
    recorded = cassette["response"]

    def handler(request: Request) -> Response:
        if "sse" in recorded:
            return Response(
                recorded["status_code"],
                content="".join(recorded["sse"]).encode(),
                headers={"content-type": "text/event-stream"},
            )
        return Response(recorded["status_code"], json=recorded["body"])

    return MockTransport(handler)


async def coordinator_outcome(
    method: str,
    body: dict[str, Any],
    http_client: AsyncClient,
    **arguments: Any,
) -> dict[str, Any]:
    """Call one `Molto` coordinator and return what the caller observes, as JSON values.

    A stream is consumed in full. A failure is reported by exception class and
    message, so outcomes compare equal only when the caller saw the same thing.
    """
    async with Molto(http_client=http_client) as molto:
        try:
            result = await getattr(molto, method)(body=body, **arguments)
            if isinstance(result, MoltoStream):
                async with result:
                    return {"events": [event.model_dump(mode="json") async for event in result]}
            return {"response": result.model_dump(mode="json")}
        except Exception as error:
            return {"error": type(error).__name__, "message": str(error)}


async def replayed_outcomes(cases: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return each case's coordinator outcome, replaying its recorded upstream response.

    Each case names a `method`, an `endpoint`, the `request` cassette whose body is
    sent, and an optional `response` cassette (the request cassette otherwise). Paths
    are cassette files; no request reaches the network.
    """
    outcomes = []
    for case in cases:
        request = read_yaml(case["request"])
        response = read_yaml(case.get("response") or case["request"])
        outcomes.append(
            await coordinator_outcome(
                case["method"],
                request["request"]["body"],
                AsyncClient(transport=replay_transport(response)),
                endpoint=case["endpoint"],
                api_key="test-key",
            )
        )
    return outcomes


def stub_native_events[RequestT: BaseModel, EventT](
    monkeypatch: MonkeyPatch,
    client: BaseLLMClient[RequestT, EventT, Any],
    events: Iterable[EventT],
) -> list[RequestT]:
    """Yield native events for `client.events()` and capture its translated request models."""
    requests: list[RequestT] = []

    async def native_events(request: RequestT) -> AsyncIterator[EventT]:
        requests.append(request)
        for event in events:
            yield event

    monkeypatch.setattr(client, "native_events", native_events)
    return requests
