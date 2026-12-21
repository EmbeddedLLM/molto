"""Checks of the native Responses recording driver that run without a proxy or provider."""

from pathlib import Path

import pytest
from openai.types.responses import (
    Response,
    ResponseClockCall,
    ResponseClockCallOutput,
    ResponseReasoningDeadline,
)
from openai.types.responses.response_create_params import ResponseCreateParamsNonStreaming
from pydantic import TypeAdapter

from molto.types.openai_responses import OpenAIResponsesCreateRequest
from scripts import record_openai_responses_native_cassettes as driver

PERSISTENT_OUTPUT = [
    ResponseReasoningDeadline(
        id="rd_1", deadline="2026-12-22T00:00:00Z", reason="activated", type="reasoning_deadline"
    ),
    ResponseClockCall(id="cc_1", call_id="call_1", type="clock_call"),
    ResponseClockCallOutput(
        id="cco_1", call_id="call_1", output="2026-12-21T00:00:00Z", type="clock_call_output"
    ),
]


def _record(monkeypatch, first_response: Response) -> list[dict]:
    """Run every planned call against a fake `send` and return the bodies it received."""
    sent = []

    def fake_send(key, base, body, mode):
        sent.append(body)
        return first_response

    monkeypatch.setattr(driver, "send", fake_send)
    for call in driver.calls("key", driver.SCENARIOS).values():
        call("http://proxy.invalid")
    return sent


def test_every_request_is_a_valid_responses_body(monkeypatch):
    """Ensures each body, including the persistent history turn, validates as a Responses request."""
    response = Response.model_construct(status="completed", output=PERSISTENT_OUTPUT)
    sent = _record(monkeypatch, response)
    assert len(sent) == 8
    sdk_params = TypeAdapter(ResponseCreateParamsNonStreaming)
    for body in sent:
        OpenAIResponsesCreateRequest.model_validate(body)
        sdk_params.validate_python(body)
    history_types = [item.get("type") for item in sent[-1]["input"]]
    assert history_types == [None, "reasoning_deadline", "clock_call", "clock_call_output", None]


def test_second_persistent_turn_needs_the_new_items(monkeypatch):
    """Ensures no second turn is sent when the first turn lacks the history under test."""
    response = Response.model_construct(status="completed", output=PERSISTENT_OUTPUT[:1])
    planned = driver.calls("key", ["persistent_reasoning"])
    first, second = list(planned.values())[:2]
    sent = []
    monkeypatch.setattr(
        driver, "send", lambda key, base, body, mode: sent.append(body) or response
    )
    first("http://proxy.invalid")
    with pytest.raises(SystemExit, match="second turn was not sent"):
        second("http://proxy.invalid")
    assert len(sent) == 1
    assert list(planned)[:2] == [
        Path("persistent_reasoning", "openai-responses-non_stream-00.yaml"),
        Path("persistent_reasoning", "openai-responses-non_stream-01.yaml"),
    ]
