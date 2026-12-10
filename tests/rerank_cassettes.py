"""Rerank cassette loading and replay shared by the recorded rerank tests."""

import json
from pathlib import Path

import httpx
import yaml

RECORDED = Path(__file__).parent / "cassettes" / "rerank" / "recorded"


def load_recording(provider, scenario):
    return yaml.safe_load((RECORDED / provider / f"{scenario}.yaml").read_text())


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
