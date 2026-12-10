"""Public rerank translation against faithful provider recordings."""

import json
from pathlib import Path

import httpx
import pytest
import yaml
from openai import AuthenticationError, BadRequestError
from pydantic import SecretStr, ValidationError

from molto import Molto
from molto.configs import ENV_CONFIG
from molto.types.exceptions import (
    APIException,
    ContextLengthExceededError,
    UnsupportedInput,
)
from molto.types.exceptions import AuthenticationError as NormalizedAuthenticationError
from molto.types.rerank import CohereRerankRequest, VoyageRerankRequest

RECORDED = Path(__file__).parent / "cassettes" / "rerank" / "recorded"
VOYAGE = "voyage/rerank"
BODY = {"model": "model", "query": "query", "documents": ["a", "b"]}


def _recording(provider, scenario):
    return yaml.safe_load((RECORDED / provider / f"{scenario}.yaml").read_text())


def _replay(recording, seen):
    def respond(request):
        seen.append(request)
        assert str(request.url) == recording["upstream_url"]
        assert json.loads(request.content) == recording["request"]["body"]
        assert request.headers["authorization"] == "Bearer test-key"
        return httpx.Response(
            recording["response"]["status_code"],
            headers={"content-type": recording["response"]["headers"]["content-type"]},
            json=recording["response"]["body"],
        )

    return httpx.MockTransport(respond)


def _respond_with(body):
    return httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    )


def _no_http():
    return httpx.AsyncClient(transport=httpx.MockTransport(lambda _: pytest.fail("HTTP")))


def _voyage_body(wire):
    """The public request that Molto translates into the recorded Voyage wire body."""
    body = {key: wire[key] for key in ("model", "query", "documents", "truncation") if key in wire}
    if "top_k" in wire:
        body["top_n"] = wire["top_k"]
    return body


@pytest.mark.parametrize("scenario", ["default", "top-n", "duplicates"])
async def test_voyage_recorded_public_translation(scenario):
    """Ensures Voyage results keep their order, indices, raw scores, ties, and usage.

    `top_n` becomes Voyage's `top_k`. Voyage reports only `total_tokens`,
    which is billed input, so it becomes `meta.billed_units.input_tokens`.
    Voyage sends no response id.
    """
    cassette = _recording("voyageai", scenario)
    seen = []
    async with Molto(httpx.AsyncClient(transport=_replay(cassette, seen))) as molto:
        result = await molto.rerank(
            _voyage_body(cassette["request"]["body"]), endpoint=VOYAGE, api_key="test-key"
        )
    native = cassette["response"]["body"]
    assert result.model_dump(exclude_unset=True) == {
        "results": native["data"],
        "meta": {"billed_units": {"input_tokens": native["usage"]["total_tokens"]}},
        "model": native["model"],
    }
    assert result.id is None
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("scenario", "error_type", "cause_type"),
    [
        ("invalid-model", BadRequestError, None),
        ("invalid-key", AuthenticationError, NormalizedAuthenticationError),
        ("over-limit", BadRequestError, ContextLengthExceededError),
    ],
)
async def test_voyage_recorded_errors(scenario, error_type, cause_type):
    """Ensures actual Voyage error bodies reach the caller intact.

    A 401 gains a normalized cause. Voyage sends no error code,
    so a context-length 400 is recognized by a phrase from its recorded message.
    Other 400s pass through without a guessed classification.
    """
    cassette = _recording("voyageai", scenario)
    seen = []
    async with Molto(httpx.AsyncClient(transport=_replay(cassette, seen))) as molto:
        with pytest.raises(error_type) as caught:
            await molto.rerank(
                _voyage_body(cassette["request"]["body"]), endpoint=VOYAGE, api_key="test-key"
            )
    assert caught.value.response.json() == cassette["response"]["body"]
    cause = caught.value.__cause__
    assert (type(cause) is cause_type) if cause_type else not isinstance(cause, APIException)
    assert len(seen) == 1


@pytest.mark.parametrize(
    "change",
    [{"max_tokens_per_doc": 4}, {"relevant_spans": {"mode": "enabled"}}, {"priority": 1}],
)
async def test_cohere_only_controls_are_rejected_before_http(change):
    """Ensures a Cohere-only control is never dropped silently on a translated route."""
    async with Molto(_no_http()) as molto:
        with pytest.raises(UnsupportedInput):
            await molto.rerank({**BODY, **change}, endpoint=VOYAGE, api_key="test-key")


@pytest.mark.parametrize(
    "change",
    [
        {"top_k": 1},
        {"return_documents": True},
        {"documents": [{"text": "a"}]},
        {"truncation": "END"},
    ],
)
async def test_foreign_and_structured_fields_fail_validation(change):
    """Ensures native fields, structured documents, and wrong truncation values are not reused.

    A translated request accepts only the Cohere v2 fields and its provider's own controls.
    """
    async with Molto(_no_http()) as molto:
        with pytest.raises(ValidationError):
            await molto.rerank({**BODY, **change}, endpoint=VOYAGE, api_key="test-key")


@pytest.mark.parametrize(
    ("endpoint", "body"),
    [(VOYAGE, CohereRerankRequest(**BODY)), ("rerank", VoyageRerankRequest(**BODY))],
)
async def test_typed_request_must_match_its_route(endpoint, body):
    """Ensures a typed request for one rerank protocol is never sent through another."""
    async with Molto(_no_http()) as molto:
        with pytest.raises(TypeError, match="body must be"):
            await molto.rerank(body, endpoint=endpoint, api_key="test-key")


async def test_typed_voyage_request_reaches_the_provider():
    """Ensures a typed request serializes only its set fields, with `top_n` sent as `top_k`."""
    seen = []

    def respond(request):
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"data": [{"index": 1, "relevance_score": 0.5}], "usage": {"total_tokens": 3}},
        )

    async with Molto(httpx.AsyncClient(transport=httpx.MockTransport(respond))) as molto:
        result = await molto.rerank(
            VoyageRerankRequest(**BODY, top_n=1, truncation=False),
            endpoint=VOYAGE,
            api_key="test-key",
        )
    assert seen == [{**BODY, "top_k": 1, "truncation": False}]
    assert result.model == "model"


async def test_voyage_missing_credential_does_not_use_openai(monkeypatch):
    """Ensures an absent Voyage key never leaks an ambient OpenAI key to another service."""
    monkeypatch.setattr(ENV_CONFIG, "voyage_api_key", SecretStr(""))
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    async with Molto(_no_http()) as molto:
        with pytest.raises(AuthenticationError):
            await molto.rerank(BODY, endpoint=VOYAGE)


async def test_extra_body_documents_bound_the_index_check():
    """Ensures `extra_body` documents replace the body's before indices are checked.

    The provider ranks the documents it receives, so an index beyond the body's documents
    is valid when the effective documents include it.
    """
    seen = []

    def respond(request):
        seen.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"data": [{"index": 2, "relevance_score": 0.5}], "usage": {"total_tokens": 3}},
        )

    async with Molto(httpx.AsyncClient(transport=httpx.MockTransport(respond))) as molto:
        result = await molto.rerank(
            BODY, endpoint=VOYAGE, api_key="test-key", extra_body={"documents": ["a", "b", "c"]}
        )
    assert seen[0]["documents"] == ["a", "b", "c"]
    assert [item.index for item in result.results] == [2]


@pytest.mark.parametrize(
    ("data", "error"),
    [
        ([{"index": 0, "relevance_score": 0.5}, {"index": 0, "relevance_score": 0.4}], ValueError),
        ([{"index": 2, "relevance_score": 0.5}], ValueError),
        ([{"index": -1, "relevance_score": 0.5}], ValueError),
        ([{"index": "0", "relevance_score": 0.5}], ValidationError),
    ],
)
async def test_voyage_malformed_output_is_rejected(data, error):
    """Ensures a duplicate, out-of-range, or coerced index can never score the wrong document."""
    async with Molto(_respond_with({"data": data, "usage": {"total_tokens": 3}})) as molto:
        with pytest.raises(error):
            await molto.rerank(BODY, endpoint=VOYAGE, api_key="test-key")
