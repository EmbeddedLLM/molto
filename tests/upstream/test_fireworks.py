"""Fireworks reasoning semantics retain native wire labels for continuation."""

from itertools import chain

from molto.types.normalized import (
    PartDeltaEvent,
    PartEndEvent,
    PartStartEvent,
    Thinking,
    ThinkingDelta,
)
from molto.types.openai_responses import OpenAIResponsesStreamEventAdapter
from molto.upstream.fireworks import FireworksResponsesClient
from tests.upstream.events import collect_events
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

    events = await collect_events(
        monkeypatch, FireworksResponsesClient, chain(native_events, [_response_completed()])
    )
    assert events[:-1] == [
        PartStartEvent(index=0, part=Thinking(id="rs_1", content="", summary="A")),
        PartDeltaEvent(index=0, delta=ThinkingDelta(summary_delta="B")),
        PartDeltaEvent(index=0, delta=ThinkingDelta(summary_delta="C")),
        PartEndEvent(index=0, part=Thinking(id="rs_1", content="", summary="ABC")),
    ]
