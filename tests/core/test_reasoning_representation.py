"""Raw reasoning profile checks; synthetic history does not establish provider support."""

from copy import deepcopy
from pathlib import Path

import httpx
import pytest

from molto import Molto
from molto.utils.io import json_loads, read_yaml
from molto.utils.test import collect_sdk_response


@pytest.mark.parametrize(
    ("provider", "endpoint"),
    [
        ("openrouter", "responses"),
        ("fireworks", "responses"),
        ("fireworks", "chat/completions"),
        ("togetherai", "responses"),
        ("togetherai", "chat/completions"),
        ("vllm", "responses"),
        ("vllm", "chat/completions"),
        ("bedrock", "chat/completions"),
    ],
)
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("thinking", ["", "Prior thought"])
async def test_raw_history_preserves_signatures_on_the_wire(provider, endpoint, stream, thinking):
    """Ensures signed raw history survives every fixed raw profile on both wires."""
    body = {
        "model": "synthetic",
        "max_tokens": 32,
        "stream": stream,
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": thinking, "signature": "synthetic-state"}
                ],
            }
        ],
    }
    before = deepcopy(body)
    cassette_protocol = endpoint.replace("/", "_")
    recording = read_yaml(
        Path(__file__).parents[1]
        / f"cassettes/conversational/matched/simple_text/openai-{cassette_protocol}-stream-00.yaml"
    )
    requests = []

    def handle(request):
        requests.append(json_loads(request.content))
        return httpx.Response(
            200,
            content="".join(recording["response"]["sse"]),
            headers={"content-type": "text/event-stream"},
        )

    async with Molto(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
    ) as client:
        result = await client.messages(
            body,
            provider=provider,
            endpoint=endpoint,
            extra_content_namespace="issuer",
            api_key="test-key",
            base_url="https://example.test",
        )
        if stream:
            events = [event async for event in result]
            result = collect_sdk_response("messages", events)
    assert result.content
    if endpoint == "responses":
        (item,) = requests[0]["input"]
        assert item["encrypted_content"] == "synthetic-state"
        assert [part["text"] for part in item.get("content", [])] == (
            [thinking] if thinking else []
        )
        assert item["summary"] == []
    else:
        (item,) = requests[0]["messages"]
        assert item["extra_content"] == {"issuer": {"thought_signature": "synthetic-state"}}
        assert (item.get("reasoning_content") or item.get("reasoning") or "") == thinking
    assert body == before


@pytest.mark.parametrize(
    ("model", "summary"),
    [
        ("openai/o3", True),
        ("openai/o3:nitro", True),
        ("openai/o3:floor", True),
        ("openai/gpt-oss-120b:nitro", False),
    ],
)
async def test_openrouter_variants_keep_the_model_reasoning_label(model, summary):
    """Ensures an OpenRouter `:nitro` or `:floor` variant sends history like its base model.

    The variants select providers for the same model. Guards against `openai/o3:nitro`
    sending `reasoning_text` where `openai/o3` sends `summary_text`.
    """
    recording = read_yaml(
        Path(__file__).parents[1]
        / "cassettes/conversational/matched/simple_text/openai-responses-stream-00.yaml"
    )
    requests = []

    def handle(request):
        requests.append(json_loads(request.content))
        return httpx.Response(
            200,
            content="".join(recording["response"]["sse"]),
            headers={"content-type": "text/event-stream"},
        )

    async with Molto(
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handle))
    ) as client:
        await client.chat_completions(
            {
                "model": model,
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hello", "reasoning_content": "Thought"},
                ],
            },
            provider="openrouter",
            endpoint="responses",
            api_key="test-key",
            base_url="https://example.test",
        )
    reasoning = next(item for item in requests[0]["input"] if item.get("type") == "reasoning")
    text = [{"type": "summary_text" if summary else "reasoning_text", "text": "Thought"}]
    assert reasoning.get("summary") == (text if summary else [])
    assert reasoning.get("content", []) == ([] if summary else text)
