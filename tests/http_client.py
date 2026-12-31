"""HTTP clients for tests that expect local validation to stop a request."""

import pytest
from httpx import AsyncClient, MockTransport


def no_http() -> AsyncClient:
    """Fail the test immediately if the client attempts any HTTP request."""
    return AsyncClient(transport=MockTransport(lambda _: pytest.fail("Unexpected HTTP request")))
