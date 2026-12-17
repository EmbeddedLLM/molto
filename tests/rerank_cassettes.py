"""Rerank cassette loading and replay shared by the recorded rerank tests."""

import json
from pathlib import Path

import httpx
import yaml

CASSETTES = Path(__file__).parent / "cassettes" / "rerank"


def load_recording(provider, scenario):
    """Load a scenario's faithful recording from `recorded/` or `errors/`, whichever holds it.

    `matched/` holds edited copies of some of these recordings, so it is never searched.
    """
    (path,) = [
        path
        for kind in ("recorded", "errors")
        for path in CASSETTES.glob(f"{kind}/{scenario}/{provider}-*.yaml")
    ]
    return yaml.safe_load(path.read_text())


def replay_recording(recording, seen):
    """A transport that asserts the exact recorded request and answers with its response."""

    def respond(request):
        seen.append(request)
        assert str(request.url) == recording["upstream_url"]
        assert json.loads(request.content) == recording["request"]["body"]
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(
            recording["response"]["status_code"],
            # Infinity's 401 has an empty body and no content type.
            headers={
                key: value
                for key, value in recording["response"]["headers"].items()
                if key == "content-type"
            },
            json=recording["response"]["body"],
        )

    return httpx.MockTransport(respond)
