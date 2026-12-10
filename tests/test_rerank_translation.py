"""Public rerank translation against faithful provider recordings."""

import json
from pathlib import Path

import httpx
import pytest
import yaml
from openai import AuthenticationError, BadRequestError, UnprocessableEntityError
from pydantic import SecretStr, ValidationError

from molto import Molto
from molto.configs import ENV_CONFIG
from molto.types.exceptions import (
    APIException,
    ContextLengthExceededError,
    UnsupportedInput,
)
from molto.types.exceptions import AuthenticationError as NormalizedAuthenticationError
from molto.types.rerank import CohereRerankRequest, JinaRerankRequest, VoyageRerankRequest

RECORDED = Path(__file__).parent / "cassettes" / "rerank" / "recorded"
VOYAGE = "voyage/rerank"
JINA = "jina/rerank"
# Each translated provider's endpoint and the response field that holds its ranked results.
ROUTES = {"voyageai": (VOYAGE, "data"), "jina": (JINA, "results")}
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


def _ranked(provider, results, seen=None):
    """A client that answers with `results` in the provider's response shape."""
    body = {ROUTES[provider][1]: results, "usage": {"total_tokens": 3}}

    def respond(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(200, json=body)

    return httpx.AsyncClient(transport=httpx.MockTransport(respond))


def _no_http():
    return httpx.AsyncClient(transport=httpx.MockTransport(lambda _: pytest.fail("HTTP")))


def _public_body(wire):
    """The public request that Molto translates into a recorded Voyage or Jina wire body.

    Voyage's `top_k` is the public `top_n`. Jina's `return_documents` is always added by Molto.
    """
    fields = ("model", "query", "documents", "top_n", "truncation")
    body = {key: wire[key] for key in fields if key in wire}
    if "top_k" in wire:
        body["top_n"] = wire["top_k"]
    return body


@pytest.mark.parametrize(
    ("provider", "scenario"),
    [
        (provider, scenario)
        for provider in ROUTES
        for scenario in ["default", "top-n", "duplicates"]
    ]
    + [("jina", "over-limit")],
)
async def test_recorded_public_translation(provider, scenario):
    """Ensures translated results keep their order, indices, raw scores, ties, and usage.

    Each provider reports only `total_tokens`, which is billed input,
    so it becomes `meta.billed_units.input_tokens`. Neither provider sends a response id.
    Jina truncates an over-limit document instead of rejecting it, and Molto returns that result.
    """
    endpoint, results = ROUTES[provider]
    cassette = _recording(provider, scenario)
    seen = []
    async with Molto(httpx.AsyncClient(transport=_replay(cassette, seen))) as molto:
        result = await molto.rerank(
            _public_body(cassette["request"]["body"]), endpoint=endpoint, api_key="test-key"
        )
    native = cassette["response"]["body"]
    assert result.model_dump(exclude_unset=True) == {
        "results": native[results],
        "meta": {"billed_units": {"input_tokens": native["usage"]["total_tokens"]}},
        "model": native["model"],
    }
    assert result.id is None
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("provider", "scenario", "error_type", "cause_type"),
    [
        ("voyageai", "invalid-model", BadRequestError, None),
        ("voyageai", "invalid-key", AuthenticationError, NormalizedAuthenticationError),
        ("voyageai", "over-limit", BadRequestError, ContextLengthExceededError),
        ("jina", "invalid-model", UnprocessableEntityError, None),
        ("jina", "invalid-key", AuthenticationError, NormalizedAuthenticationError),
    ],
)
async def test_recorded_errors(provider, scenario, error_type, cause_type):
    """Ensures actual Voyage and Jina error bodies reach the caller intact.

    A 401 gains a normalized cause. Voyage sends no error code,
    so a context-length 400 is recognized by a phrase from its recorded message.
    Other errors, such as an unknown model, pass through without a guessed classification.
    """
    endpoint = ROUTES[provider][0]
    cassette = _recording(provider, scenario)
    seen = []
    async with Molto(httpx.AsyncClient(transport=_replay(cassette, seen))) as molto:
        with pytest.raises(error_type) as caught:
            await molto.rerank(
                _public_body(cassette["request"]["body"]), endpoint=endpoint, api_key="test-key"
            )
    assert caught.value.response.json() == cassette["response"]["body"]
    cause = caught.value.__cause__
    assert (type(cause) is cause_type) if cause_type else not isinstance(cause, APIException)
    assert len(seen) == 1


@pytest.mark.parametrize("endpoint", [VOYAGE, JINA])
@pytest.mark.parametrize(
    "change",
    [{"max_tokens_per_doc": 4}, {"relevant_spans": {"mode": "enabled"}}, {"priority": 1}],
)
async def test_cohere_only_controls_are_rejected_before_http(endpoint, change):
    """Ensures a Cohere-only control is never dropped silently on a translated route."""
    async with Molto(_no_http()) as molto:
        with pytest.raises(UnsupportedInput):
            await molto.rerank({**BODY, **change}, endpoint=endpoint, api_key="test-key")


@pytest.mark.parametrize(
    ("endpoint", "change"),
    [
        (VOYAGE, {"top_k": 1}),
        (VOYAGE, {"return_documents": True}),
        (VOYAGE, {"documents": [{"text": "a"}]}),
        (VOYAGE, {"truncation": "END"}),
        (JINA, {"return_documents": True}),
        (JINA, {"truncation": False}),
        (JINA, {"documents": [{"text": "a"}]}),
    ],
)
async def test_foreign_and_structured_fields_fail_validation(endpoint, change):
    """Ensures native fields, structured documents, and wrong truncation values are not reused.

    A translated request accepts only the Cohere v2 fields and its provider's own controls.
    """
    async with Molto(_no_http()) as molto:
        with pytest.raises(ValidationError):
            await molto.rerank({**BODY, **change}, endpoint=endpoint, api_key="test-key")


@pytest.mark.parametrize(
    ("endpoint", "body"),
    [
        (VOYAGE, CohereRerankRequest(**BODY)),
        (VOYAGE, JinaRerankRequest(**BODY)),
        (JINA, VoyageRerankRequest(**BODY)),
        ("rerank", JinaRerankRequest(**BODY)),
    ],
)
async def test_typed_request_must_match_its_route(endpoint, body):
    """Ensures a typed request for one rerank protocol is never sent through another."""
    async with Molto(_no_http()) as molto:
        with pytest.raises(TypeError, match="body must be"):
            await molto.rerank(body, endpoint=endpoint, api_key="test-key")


@pytest.mark.parametrize(
    ("provider", "request_body", "wire"),
    [
        (
            "voyageai",
            VoyageRerankRequest(**BODY, top_n=1, truncation=False),
            {**BODY, "top_k": 1, "truncation": False},
        ),
        (
            "jina",
            JinaRerankRequest(**BODY, top_n=1),
            {**BODY, "top_n": 1, "return_documents": False},
        ),
    ],
)
async def test_typed_request_reaches_the_provider(provider, request_body, wire):
    """Ensures a typed request sends only its set fields in the provider's own names.

    Jina returns every document's text unless asked not to, so Molto always disables it.
    """
    seen = []
    async with Molto(_ranked(provider, [{"index": 1, "relevance_score": 0.5}], seen)) as molto:
        result = await molto.rerank(request_body, endpoint=ROUTES[provider][0], api_key="test-key")
    assert seen == [wire]
    assert result.model == "model"


@pytest.mark.parametrize(
    ("endpoint", "field"), [(VOYAGE, "voyage_api_key"), (JINA, "jina_api_key")]
)
async def test_missing_credential_does_not_use_openai(endpoint, field, monkeypatch):
    """Ensures an absent provider key never leaks an ambient OpenAI key to another service."""
    monkeypatch.setattr(ENV_CONFIG, field, SecretStr(""))
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")
    async with Molto(_no_http()) as molto:
        with pytest.raises(AuthenticationError):
            await molto.rerank(BODY, endpoint=endpoint)


@pytest.mark.parametrize("provider", list(ROUTES))
async def test_extra_body_is_applied_before_the_index_check(provider):
    """Ensures `extra_body` replaces body fields before indices are checked.

    The provider ranks the documents it receives, so an index beyond the body's documents
    is valid when the effective documents include it. An `extra_body` override of
    Jina's `return_documents` also takes precedence over Molto's default.
    """
    seen = []
    extra_body = {"documents": ["a", "b", "c"], "return_documents": True}
    results = [{"index": 2, "relevance_score": 0.5, "document": {"text": "c"}}]
    async with Molto(_ranked(provider, results, seen)) as molto:
        result = await molto.rerank(
            BODY, endpoint=ROUTES[provider][0], api_key="test-key", extra_body=extra_body
        )
    assert seen[0]["documents"] == ["a", "b", "c"]
    assert seen[0]["return_documents"] is True
    assert result.model_dump(exclude_unset=True)["results"] == results


@pytest.mark.parametrize("provider", list(ROUTES))
@pytest.mark.parametrize(
    ("results", "error"),
    [
        ([{"index": 0, "relevance_score": 0.5}, {"index": 0, "relevance_score": 0.4}], ValueError),
        ([{"index": 2, "relevance_score": 0.5}], ValueError),
        ([{"index": -1, "relevance_score": 0.5}], ValueError),
        ([{"index": "0", "relevance_score": 0.5}], ValidationError),
    ],
)
async def test_malformed_output_is_rejected(provider, results, error):
    """Ensures a duplicate, out-of-range, or coerced index can never score the wrong document."""
    async with Molto(_ranked(provider, results)) as molto:
        with pytest.raises(error):
            await molto.rerank(BODY, endpoint=ROUTES[provider][0], api_key="test-key")
