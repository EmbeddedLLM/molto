"""The native Cohere v2 Rerank route against faithful Cohere and vLLM recordings."""

import httpx
import pytest
from openai import AuthenticationError, BadRequestError, NotFoundError

from molto import Molto
from molto.types.exceptions import (
    APIException,
    ContextLengthExceededError,
    ResourceNotFoundError,
)
from molto.types.exceptions import AuthenticationError as NormalizedAuthenticationError
from molto.types.rerank import CohereRerankRequest
from tests.rerank_cassettes import load_recording, replay_recording

# vLLM requires an explicit destination: the local vLLM 0.33.0 container that was recorded.
BASE_URLS = {"cohere": None, "vllm": "http://127.0.0.1:8000/v2"}


async def _rerank(provider, body, cassette, seen):
    async with Molto(httpx.AsyncClient(transport=replay_recording(cassette, seen))) as molto:
        return await molto.rerank(
            body, provider=provider, base_url=BASE_URLS[provider], api_key="test-key"
        )


@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize(
    ("provider", "scenario"),
    [
        (provider, scenario)
        for provider in BASE_URLS
        for scenario in ["default", "top_n", "duplicates", "max_tokens_per_doc"]
    ]
    + [("cohere", "context_length_exceeded"), ("vllm", "top_n_zero")],
)
async def test_recorded_native_parity(provider, scenario, typed):
    """Ensures Molto returns exactly the Cohere v2 Rerank result that the provider sent.

    The recorded wire body is the public request, as a dictionary or a typed
    `CohereRerankRequest`, and reaches the provider unchanged. The result keeps the id,
    order, raw scores, ties, `meta`, and native extensions such as vLLM's echoed
    `document`, `model`, and `usage`. Cohere truncates an over-limit document
    instead of rejecting it. vLLM returns every document for `top_n: 0`.
    """
    cassette = load_recording(provider, scenario)
    wire = cassette["request"]["body"]
    seen = []
    result = await _rerank(
        provider, CohereRerankRequest(**wire) if typed else wire, cassette, seen
    )
    assert result.model_dump(exclude_unset=True) == cassette["response"]["body"]
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("provider", "scenario", "error_type", "cause_type"),
    [
        ("cohere", "model_not_found", NotFoundError, ResourceNotFoundError),
        ("cohere", "invalid_api_key", AuthenticationError, NormalizedAuthenticationError),
        ("cohere", "top_n_zero", BadRequestError, None),
        ("vllm", "model_not_found", NotFoundError, ResourceNotFoundError),
        ("vllm", "invalid_api_key", AuthenticationError, NormalizedAuthenticationError),
        ("vllm", "context_length_exceeded", BadRequestError, ContextLengthExceededError),
    ],
)
async def test_recorded_native_errors(provider, scenario, error_type, cause_type):
    """Ensures actual Cohere and vLLM error bodies reach the caller intact.

    A 401 or 404 gains a normalized cause. vLLM sends no context-length error code,
    so its over-limit 400 is recognized by a phrase from the recorded message.
    Cohere rejects `top_n: 0` with a 400, which passes through without a guessed
    classification. Molto does not reject it itself, because vLLM accepts it.
    """
    cassette = load_recording(provider, scenario)
    seen = []
    with pytest.raises(error_type) as caught:
        await _rerank(provider, cassette["request"]["body"], cassette, seen)
    assert caught.value.response.json() == cassette["response"]["body"]
    cause = caught.value.__cause__
    assert (type(cause) is cause_type) if cause_type else not isinstance(cause, APIException)
    assert len(seen) == 1
