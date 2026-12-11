"""Public embedding routes against matched cassettes, with OpenAI Embeddings as the reference.

Each scenario holds an OpenAI cassette and aligned Cohere and VoyageAI cassettes.
The OpenAI request drives every route. The expected upstream request and the expected
result both come from the cassettes, independent of Molto's translation code.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from httpx import AsyncClient, MockTransport, Request, Response
from openai import AsyncOpenAI

from molto import Molto
from molto.utils.io import read_yaml

MATCHED = Path(__file__).parent / "cassettes" / "embeddings" / "matched"
SCENARIOS = ["documents-base64", "documents-float", "query-base64", "query-float"]
ROUTES = {
    "cohere-cohere_embed.yaml": "cohere/embed",
    "voyageai-voyage_embeddings.yaml": "voyage/embeddings",
}


def _client(cassette: dict[str, Any], seen: list[Request]) -> AsyncClient:
    def replay(request: Request) -> Response:
        seen.append(request)
        assert request.url.path == cassette["request"]["path"]
        assert json.loads(request.content) == cassette["request"]["body"]
        return Response(
            cassette["response"]["status_code"],
            headers={"content-type": cassette["response"]["headers"]["content-type"]},
            json=cassette["response"]["body"],
        )

    return AsyncClient(transport=MockTransport(replay))


async def _reference(openai: dict[str, Any]) -> dict[str, Any]:
    async with _client(openai, []) as http_client:
        parsed = await AsyncOpenAI(
            api_key="key", http_client=http_client, max_retries=0
        ).embeddings.create(**openai["request"]["body"])
    return parsed.model_dump()


# The provider task fields that each translated request adds to the OpenAI request.
TASK_FIELDS = {
    "cohere/embed": ("input_type", "truncate"),
    "voyage/embeddings": ("input_type", "truncation"),
}


@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_matched_openai_embeddings_native_parity(scenario):
    """Ensures the native OpenAI route sends the recorded request and returns the SDK result."""
    openai = read_yaml(str(MATCHED / scenario / "openai-embeddings.yaml"))
    seen = []
    async with Molto(http_client=_client(openai, seen)) as molto:
        actual = await molto.embeddings(openai["request"]["body"], api_key="key")
    assert actual.model_dump() == await _reference(openai)
    assert len(seen) == 1


# The Voyage SDK always requests base64 on the wire, so Voyage has no float scenarios.
# Every other pair must exist, so that a deleted cassette fails instead of skipping a case.
@pytest.mark.parametrize(
    "scenario,filename",
    [
        (scenario, filename)
        for scenario in SCENARIOS
        for filename in ROUTES
        if not (filename.startswith("voyageai") and scenario.endswith("-float"))
    ],
)
async def test_matched_embeddings_translation(scenario, filename):
    """Ensures an OpenAI request reaches Cohere or Voyage exactly and returns the OpenAI result.

    The aligned provider cassette fixes the expected upstream request and response values.
    Token usage maps the provider's input token count to both prompt and total tokens.
    """
    openai = read_yaml(str(MATCHED / scenario / "openai-embeddings.yaml"))
    cassette = read_yaml(str(MATCHED / scenario / filename))
    endpoint = ROUTES[filename]
    seen = []
    async with Molto(http_client=_client(cassette, seen)) as molto:
        wire = cassette["request"]["body"]
        actual = await molto.embeddings(
            {
                **openai["request"]["body"],
                **{field: wire[field] for field in TASK_FIELDS[endpoint]},
            },
            endpoint=endpoint,
            api_key="key",
        )
    assert actual.model_dump() == await _reference(openai)
    assert len(seen) == 1


ENGINES = {"infinity-embeddings.yaml": "infinity", "vllm-embeddings.yaml": "vllm"}


@pytest.mark.parametrize("filename", ENGINES)
@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_matched_engine_embeddings(scenario, filename):
    """Ensures an OpenAI request reaches Infinity or vLLM unchanged and returns the SDK result.

    The engine result is compared with the SDK's parse of the engine cassette,
    because vLLM adds its own `id`, `created`, and `completion_tokens` fields.
    Its vectors and model must still equal the OpenAI reference.
    """
    openai = read_yaml(str(MATCHED / scenario / "openai-embeddings.yaml"))
    cassette = read_yaml(str(MATCHED / scenario / filename))
    seen = []
    async with Molto(http_client=_client(cassette, seen)) as molto:
        actual = await molto.embeddings(
            openai["request"]["body"],
            provider=ENGINES[filename],
            base_url="http://engine.example/v1",
            api_key="key",
        )
    result = actual.model_dump()
    assert result == await _reference(cassette)
    reference = await _reference(openai)
    assert (result["data"], result["model"]) == (reference["data"], reference["model"])
    assert len(seen) == 1
