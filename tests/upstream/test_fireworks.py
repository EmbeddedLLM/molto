"""Fireworks reasoning semantics retain native wire labels for continuation."""

from itertools import chain

import httpx

from molto.types.normalized import (
    NormalizedRequest,
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    Thinking,
    ThinkingDelta,
)
from molto.types.openai_responses import OpenAIResponsesStreamEventAdapter
from molto.upstream.fireworks import FireworksResponsesClient
from molto.utils.test import stub_native_events
from tests.upstream.test_openai import _response_completed


async def test_summary_labeled_lifecycle_retains_wire_labels(monkeypatch):
    """Ensures Fireworks summary labels survive every part of the Responses lifecycle."""
    items = [
        {
            "type": "response.output_item.added",
            "item": {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "A"}],
            },
        },
        {
            "type": "response.reasoning_summary_part.added",
            "item_id": "rs_1",
            "summary_index": 0,
            "part": {"type": "summary_text", "text": "B"},
        },
        {
            "type": "response.reasoning_summary_text.delta",
            "item_id": "rs_1",
            "summary_index": 0,
            "delta": "C",
        },
        {
            "type": "response.output_item.done",
            "item": {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{"type": "summary_text", "text": "ABC"}],
            },
        },
    ]

    native_events = (
        OpenAIResponsesStreamEventAdapter.validate_python(
            {"output_index": 0, "sequence_number": index, **item}
        )
        for index, item in enumerate(items)
    )

    async with httpx.AsyncClient() as transport:
        client = FireworksResponsesClient(transport)
        stub_native_events(monkeypatch, client, chain(native_events, [_response_completed()]))
        events = [event async for event in client.events(NormalizedRequest(model="m"))]
    assert events[:-1] == [
        PartStartEvent(index=0, part=Thinking(id="rs_1", content="", summary="A")),
        PartDeltaEvent(index=0, delta=ThinkingDelta(summary_delta="B")),
        PartDeltaEvent(index=0, delta=ThinkingDelta(summary_delta="C")),
        PartEndEvent(index=0, part=Thinking(id="rs_1", content="", summary="ABC")),
    ]
