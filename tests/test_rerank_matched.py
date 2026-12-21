"""Public rerank routes against matched cassettes, with Cohere v2 Rerank as the reference.

Each scenario holds a Cohere cassette and vLLM, VoyageAI, Jina AI, and Infinity cassettes
whose ranking is aligned with it. The Cohere query, documents, and top-N limit drive
every route, each with its provider's own model. The expected upstream request and the
expected ranking both come from the cassettes, independent of Molto's translation code,
and the pinned Cohere SDK parses the reference.
"""

from pathlib import Path

import httpx
import pytest
from cohere import AsyncClientV2
from cohere.v2.types import V2RerankResponse

from molto import Molto
from molto.utils.io import read_yaml
from tests.rerank_cassettes import replay_recording

MATCHED = Path(__file__).parent / "cassettes" / "rerank" / "matched"
SCENARIOS = ["default", "duplicates", "top_n"]
COHERE = "cohere-rerank.yaml"
# The public routing arguments that select each provider's route.
ROUTES = {
    COHERE: {"provider": "cohere"},
    # The local vLLM 0.33.0 container that the vLLM recordings were made against.
    "vllm-rerank.yaml": {"provider": "vllm", "base_url": "http://127.0.0.1:8000/v2"},
    "voyageai-voyage_rerank.yaml": {"endpoint": "voyage/rerank"},
    "jina-jina_rerank.yaml": {"endpoint": "jina/rerank"},
    # The local Infinity 3.0.0 container that the Infinity recordings were made against.
    "infinity-infinity_rerank.yaml": {
        "endpoint": "infinity/rerank",
        "base_url": "http://127.0.0.1:7997",
    },
}


async def _reference(scenario: str) -> V2RerankResponse:
    cohere = read_yaml(str(MATCHED / scenario / COHERE))
    transport = replay_recording(cohere, [])
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = AsyncClientV2(api_key="test-key", httpx_client=http_client)
        return await client.rerank(**cohere["request"]["body"])


@pytest.mark.parametrize("scenario", SCENARIOS)
async def test_matched_cohere_native_sdk_parity(scenario):
    """Ensures the native Cohere route sends the recorded request and returns the SDK result."""
    cohere = read_yaml(str(MATCHED / scenario / COHERE))
    seen = []
    async with Molto(httpx.AsyncClient(transport=replay_recording(cohere, seen))) as molto:
        result = await molto.rerank(
            cohere["request"]["body"], provider="cohere", api_key="test-key"
        )
    reference = await _reference(scenario)
    assert result.model_dump(exclude_unset=True) == reference.model_dump(exclude_unset=True)
    assert len(seen) == 1


# Infinity has no top-N field, so it has no top_n recording to align.
# Every other pair must exist, so that a deleted cassette fails instead of skipping a case.
@pytest.mark.parametrize(
    "scenario,filename",
    [
        (scenario, filename)
        for scenario in SCENARIOS
        for filename in ROUTES
        if not (filename.startswith("infinity") and scenario == "top_n")
    ],
)
async def test_matched_rerank_routes_return_the_cohere_ranking(scenario, filename):
    """Ensures a Cohere request reaches each provider exactly and returns Cohere's ranking.

    The aligned provider cassette fixes the expected upstream request and the ranking.
    Only the ranking is compared: the order, each document index, and each score.
    Cohere bills search units and returns an id, which translated routes cannot produce,
    and vLLM's native route keeps its echoed documents.
    """
    cohere = read_yaml(str(MATCHED / scenario / COHERE))
    cassette = read_yaml(str(MATCHED / scenario / filename))
    body = {**cohere["request"]["body"], "model": cassette["request"]["body"]["model"]}
    seen = []
    async with Molto(httpx.AsyncClient(transport=replay_recording(cassette, seen))) as molto:
        result = await molto.rerank(body, api_key="test-key", **ROUTES[filename])
    reference = await _reference(scenario)
    assert [(item.index, item.relevance_score) for item in result.results] == [
        (item.index, item.relevance_score) for item in reference.results
    ]
    assert len(seen) == 1
