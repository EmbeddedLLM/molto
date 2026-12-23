"""Checks of the native Responses recording driver that run without a provider."""

import json
import socket
import threading
import time
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
import yaml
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
from scripts.record_embedding_cassettes import record_provider

PERSISTENT_OUTPUT = [
    ResponseReasoningDeadline(
        id="rd_1", deadline="2026-12-22T00:00:00Z", reason="activated", type="reasoning_deadline"
    ),
    ResponseClockCall(id="cc_1", call_id="call_1", type="clock_call"),
    ResponseClockCallOutput(
        id="cco_1", call_id="call_1", output="2026-12-21T00:00:00Z", type="clock_call_output"
    ),
]


def _fake_send(monkeypatch, response: Response) -> list[dict]:
    """Replace `send` with a fake that returns `response`, and return the bodies it receives."""
    sent = []

    def fake_send(key, base, body, mode):
        sent.append(body)
        return response

    monkeypatch.setattr(driver, "send", fake_send)
    return sent


def test_every_request_is_a_valid_responses_body(monkeypatch):
    """Ensures each body, including the persistent history turn, validates as a Responses request."""
    response = Response.model_construct(status="completed", output=PERSISTENT_OUTPUT)
    sent = _fake_send(monkeypatch, response)
    planned = driver.calls("key", driver.SCENARIOS)
    for call in planned.values():
        call("http://proxy.invalid")
    # One request per planned cassette, including both persistent turns in each mode.
    assert len(sent) == len(planned)
    sdk_params = TypeAdapter(ResponseCreateParamsNonStreaming)
    for body in sent:
        OpenAIResponsesCreateRequest.model_validate(body)
        sdk_params.validate_python(body)
    # User messages carry no `type`, so the first prompt and the follow-up are `None`.
    history_types = [item.get("type") for item in sent[-1]["input"]]
    assert history_types == [None, "reasoning_deadline", "clock_call", "clock_call_output", None]


def test_persistent_turns_are_planned_in_sending_order():
    """Ensures each mode's first persistent turn is sent before the second turn that needs it."""
    assert list(driver.calls("key", ["persistent_reasoning"])) == [
        Path("persistent_reasoning", f"openai-responses-{mode}-{turn:02}.yaml")
        for mode in driver.MODES
        for turn in (0, 1)
    ]


@pytest.mark.parametrize("first_turn_returns", [True, False])
def test_second_persistent_turn_needs_the_new_items(monkeypatch, first_turn_returns):
    """Ensures no second turn is sent when the first turn lacks the history under test.

    The first turn may return without the items, or raise, which `record_provider`
    reports before it still calls the second turn.
    """
    response = Response.model_construct(status="completed", output=PERSISTENT_OUTPUT[:1])
    sent = _fake_send(monkeypatch, response)
    first, second = list(driver.calls("key", ["persistent_reasoning"]).values())[:2]
    if first_turn_returns:
        first("http://proxy.invalid")
    with pytest.raises(SystemExit, match="second turn was not sent"):
        second("http://proxy.invalid")
    assert len(sent) == int(first_turn_returns)


def test_streamed_recordings_are_saved_through_the_proxy(tmp_path):
    """Ensures the driver waits for each streamed recording, which the proxy saves after the stream.

    The SDK disconnects at an `error` event, and that partial recording must be saved too.
    """
    events = {
        "response.completed": {"type": "response.completed", "response": {}},
        # The SDK stops reading only when the event data has an `error` member.
        "error": {"type": "error", "error": {"message": "failed"}},
    }

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            # Each request's input names the event to send.
            name = json.loads(self.rfile.read(int(self.headers["content-length"])))["input"]
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            self.wfile.write(f"event: {name}\ndata: {json.dumps(events[name])}\n\n".encode())
            if name == "error":
                # The proxy notices that the SDK has disconnected only when it forwards more data,
                # so keep sending until the proxy closes this connection.
                with suppress(OSError):
                    for _ in range(200):
                        self.wfile.write(b": keep-alive\n\n")
                        time.sleep(0.05)

        def log_message(self, *args):
            pass

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    with HTTPServer(("127.0.0.1", 0), Provider) as provider:
        threading.Thread(target=provider.serve_forever, daemon=True).start()
        try:
            record_provider(
                target=f"http://127.0.0.1:{provider.server_port}",
                port=port,
                output_dir=tmp_path,
                calls={
                    Path(f"{name}.yaml"): lambda base, name=name: driver.send(
                        "key-1", base, {"model": "m", "input": name}, "stream"
                    )
                    for name in events
                },
                secret="key-1",
            )
        finally:
            provider.shutdown()
    for name, status in {"response.completed": "complete", "error": "disconnected"}.items():
        recording = yaml.safe_load((tmp_path / f"{name}.yaml").read_text(encoding="utf-8"))
        assert recording["response"]["sse"][0] == f"event: {name}\n"
        assert recording["response"]["stream_status"] == status
