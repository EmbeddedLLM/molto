"""The native Cohere v2 Rerank route against faithful Cohere recordings."""

import httpx
import pytest
from openai import AuthenticationError, BadRequestError, NotFoundError

from molto import Molto
from molto.types.exceptions import APIException, ResourceNotFoundError
from molto.types.exceptions import AuthenticationError as NormalizedAuthenticationError
from molto.types.rerank import CohereRerankRequest
from tests.test_rerank_translation import _recording, _replay


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize(
    "scenario", ["default", "top-n", "duplicates", "max-tokens-per-doc", "over-limit"]
)
async def test_cohere_recorded_parity(scenario, typed):
    """Ensures Molto returns exactly the Cohere v2 Rerank result that Cohere sent.

    The recorded wire body is the public request, as a dictionary or a typed
    `CohereRerankRequest`, and reaches Cohere unchanged. The result keeps the id,
    order, raw scores, ties, and `meta`, including the unmodeled `api_version`.
    Cohere truncates an over-limit document instead of rejecting it.
    """
    cassette = _recording("cohere", scenario)
    wire = cassette["request"]["body"]
    body = CohereRerankRequest(**wire) if typed else wire
    seen = []
    async with Molto(httpx.AsyncClient(transport=_replay(cassette, seen))) as molto:
        result = await molto.rerank(body, api_key="test-key")
    assert result.model_dump(exclude_unset=True) == cassette["response"]["body"]
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("scenario", "error_type", "cause_type"),
    [
        ("invalid-model", NotFoundError, ResourceNotFoundError),
        ("invalid-key", AuthenticationError, NormalizedAuthenticationError),
        ("top-n-zero", BadRequestError, None),
    ],
)
async def test_cohere_recorded_errors(scenario, error_type, cause_type):
    """Ensures actual Cohere error bodies reach the caller intact.

    A 401 or 404 gains a normalized cause. Cohere rejects `top_n: 0` with a 400,
    which passes through without a guessed classification.
    Molto does not reject it itself, because the vLLM 0.33.0 source treats 0 as every document.
    """
    cassette = _recording("cohere", scenario)
    seen = []
    async with Molto(httpx.AsyncClient(transport=_replay(cassette, seen))) as molto:
        with pytest.raises(error_type) as caught:
            await molto.rerank(cassette["request"]["body"], api_key="test-key")
    assert caught.value.response.json() == cassette["response"]["body"]
    cause = caught.value.__cause__
    assert (type(cause) is cause_type) if cause_type else not isinstance(cause, APIException)
    assert len(seen) == 1
