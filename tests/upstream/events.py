"""Helpers for testing upstream event normalization."""

from collections.abc import Iterable
from typing import Any

import pytest

from molto.types.normalized import ModelResponseStreamEvent, NormalizedRequest
from molto.upstream.base import BaseLLMClient
from molto.utils.test import stub_native_events
from tests.http_client import no_http


async def collect_events[EventT](
    monkeypatch: pytest.MonkeyPatch,
    client_type: type[BaseLLMClient[Any, EventT, Any]],
    native_events: Iterable[EventT],
) -> list[ModelResponseStreamEvent]:
    """Collect normalized events from a client's stubbed native stream without HTTP."""
    async with no_http() as http_client:
        client = client_type(http_client)
        stub_native_events(monkeypatch, client, native_events)
        return [event async for event in client.events(NormalizedRequest(model="m"))]
