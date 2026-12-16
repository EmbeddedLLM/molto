"""Public rerank translation against faithful provider recordings."""

import json

import httpx
import pytest
from openai import APIStatusError, AuthenticationError, BadRequestError, UnprocessableEntityError
from pydantic import SecretStr, ValidationError

from molto import Molto
from molto.configs import ENV_CONFIG
from molto.types.exceptions import (
    APIException,
    ContextLengthExceededError,
    UnsupportedInput,
)
from molto.types.exceptions import AuthenticationError as NormalizedAuthenticationError
from molto.types.rerank import (
    CohereRerankRequest,
    InfinityRerankRequest,
    JinaRerankRequest,
    VoyageRerankRequest,
)
from tests.rerank_cassettes import load_recording, replay_recording

VOYAGE = "voyage/rerank"
JINA = "jina/rerank"
INFINITY = "infinity/rerank"
# The local Infinity 3.0.0 container that the Infinity recordings were made against.
INFINITY_URL = "http://127.0.0.1:7997"
ENDPOINTS = {"voyageai": VOYAGE, "jina": JINA}
# The response field that holds each provider's ranked results.
RESULTS_FIELD = {"voyageai": "data", "jina": "results"}
BODY = {"model": "model", "query": "query", "documents": ["a", "b"]}


def _ranked(provider, results, seen=None):
    """A client that answers with `results` in the provider's response shape."""
    body = {RESULTS_FIELD[provider]: results, "usage": {"total_tokens": 3}}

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
        for provider in ENDPOINTS
        for scenario in ["default", "top_n", "duplicates"]
    ]
    + [("jina", "context_length_exceeded")],
)
async def test_recorded_public_translation(provider, scenario):
    """Ensures translated results keep their order, indices, raw scores, ties, and usage.

    Each provider reports only `total_tokens`, which is billed input,
    so it becomes `meta.billed_units.input_tokens`. Neither provider sends a response id.
    Jina truncates an over-limit document instead of rejecting it, and Molto returns that result.
    """
    endpoint, results = ENDPOINTS[provider], RESULTS_FIELD[provider]
    cassette = load_recording(provider, scenario)
    seen = []
    async with Molto(httpx.AsyncClient(transport=replay_recording(cassette, seen))) as molto:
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
        ("voyageai", "model_not_found", BadRequestError, None),
        ("voyageai", "invalid_api_key", AuthenticationError, NormalizedAuthenticationError),
        ("voyageai", "context_length_exceeded", BadRequestError, ContextLengthExceededError),
        ("jina", "model_not_found", UnprocessableEntityError, None),
        ("jina", "invalid_api_key", AuthenticationError, NormalizedAuthenticationError),
    ],
)
async def test_recorded_errors(provider, scenario, error_type, cause_type):
    """Ensures actual Voyage and Jina error bodies reach the caller intact.

    A 401 gains a normalized cause. Voyage sends no error code,
    so a context-length 400 is recognized by a phrase from its recorded message.
    Other errors, such as an unknown model, pass through without a guessed classification.
    """
    endpoint = ENDPOINTS[provider]
    cassette = load_recording(provider, scenario)
    seen = []
    async with Molto(httpx.AsyncClient(transport=replay_recording(cassette, seen))) as molto:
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
    The response names no model, so the result names none either:
    Molto never reports the requested name as the provider's model.
    """
    seen = []
    async with Molto(_ranked(provider, [{"index": 1, "relevance_score": 0.5}], seen)) as molto:
        result = await molto.rerank(request_body, endpoint=ENDPOINTS[provider], api_key="test-key")
    assert seen == [wire]
    assert "model" not in result.model_dump(exclude_unset=True)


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


@pytest.mark.parametrize("provider", list(ENDPOINTS))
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
            BODY, endpoint=ENDPOINTS[provider], api_key="test-key", extra_body=extra_body
        )
    assert seen[0]["documents"] == ["a", "b", "c"]
    assert seen[0]["return_documents"] is True
    assert result.model_dump(exclude_unset=True)["results"] == results


@pytest.mark.parametrize("provider", list(ENDPOINTS))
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
            await molto.rerank(BODY, endpoint=ENDPOINTS[provider], api_key="test-key")


async def _infinity_rerank(body, transport, base_url=INFINITY_URL, **kwargs):
    async with Molto(httpx.AsyncClient(transport=transport)) as molto:
        return await molto.rerank(
            body, endpoint=INFINITY, base_url=base_url, api_key="test-key", **kwargs
        )


def _infinity_ranked(results):
    return httpx.MockTransport(lambda _: httpx.Response(200, json=results))


def _infinity_body(wire):
    """The public request that Molto translates into a recorded Infinity wire body."""
    return {"model": wire["model"], "query": wire["query"], "documents": wire["texts"]}


def _infinity_base_url(cassette):
    """Each Infinity server setup was recorded on its own local port."""
    return cassette["upstream_url"].removesuffix("/rerank")


def _infinity_extra_body(wire):
    """Infinity's `truncate` is not a Cohere v2 field, so a caller sends it through `extra_body`."""
    return {"truncate": wire["truncate"]} if "truncate" in wire else None


@pytest.mark.parametrize(
    "scenario",
    [
        "default",
        "duplicates",
        "model_not_found",
        "truncate_omitted",
        "truncate_override",
        "multi_model_first",
        "multi_model_second",
    ],
)
async def test_infinity_recorded_public_translation(scenario):
    """Ensures Infinity's bare result array keeps its order, indices, raw scores, and ties.

    Each `score` becomes `relevance_score`. Infinity reports no usage, id, or model,
    so the result has none. The recorded single-model server ignored the requested name,
    so an unknown model still succeeds there.
    An over-limit document succeeds when the request omits `truncate` on a server
    with Infinity's default `--auto-truncate=true`, and when `truncate: true` overrides
    a server started with `--auto-truncate=false`.
    """
    cassette = load_recording("infinity", scenario)
    wire = cassette["request"]["body"]
    seen = []
    result = await _infinity_rerank(
        _infinity_body(wire),
        replay_recording(cassette, seen),
        base_url=_infinity_base_url(cassette),
        extra_body=_infinity_extra_body(wire),
    )
    assert result.model_dump(exclude_unset=True) == {
        "results": [
            {"index": item["index"], "relevance_score": item["score"]}
            for item in cassette["response"]["body"]
        ],
    }
    assert len(seen) == 1


async def test_infinity_multi_model_server_selects_by_model():
    """Ensures a multi-model Infinity server ranks with the model the request names.

    The two recordings differ only in `model`, so their different scores show that
    Infinity selected the model rather than ignoring the name, as a single-model server does.
    """
    first = load_recording("infinity", "multi_model_first")
    second = load_recording("infinity", "multi_model_second")
    first_wire, second_wire = first["request"]["body"], second["request"]["body"]
    assert first_wire["model"] != second_wire["model"]
    assert {**first_wire, "model": second_wire["model"]} == second_wire
    assert first["response"]["body"] != second["response"]["body"]


@pytest.mark.parametrize("top_n", [1, 2, 4, 10])
async def test_infinity_top_n_keeps_the_best_results(top_n):
    """Ensures Molto applies `top_n` itself, because Infinity has no top-N field.

    Infinity's results are sorted by score, so the first `top_n` are the best ones.
    A `top_n` above the document count returns every result.
    """
    cassette = load_recording("infinity", "default")
    body = {**_infinity_body(cassette["request"]["body"]), "top_n": top_n}
    result = await _infinity_rerank(body, replay_recording(cassette, []))
    native = cassette["response"]["body"]
    assert [(item.index, item.relevance_score) for item in result.results] == [
        (item["index"], item["score"]) for item in native[:top_n]
    ]


@pytest.mark.parametrize(
    ("scenario", "error_type", "cause_type"),
    [
        ("invalid_api_key", AuthenticationError, NormalizedAuthenticationError),
        ("context_length_exceeded", APIStatusError, ContextLengthExceededError),
        ("auto_truncate_disabled", APIStatusError, ContextLengthExceededError),
        ("multi_model_not_found", BadRequestError, None),
    ],
)
async def test_infinity_recorded_errors(scenario, error_type, cause_type):
    """Ensures actual Infinity error bodies reach the caller intact.

    A 401 gains a normalized cause. Infinity rejects an input over the model's token limit
    with a 413, which the OpenAI SDK has no class for, so it stays a plain `APIStatusError`.
    Infinity sends no error code, so a phrase from the recorded message identifies the
    context-length cause. The default server truncates, so one over-limit request sets
    `truncate: false` through `extra_body`, while the other omits `truncate` on a server
    started with `--auto-truncate=false`. A multi-model server rejects an unknown model
    with a 400 that has no error code, so it keeps no normalized cause.
    """
    cassette = load_recording("infinity", scenario)
    wire = cassette["request"]["body"]
    seen = []
    with pytest.raises(error_type) as caught:
        await _infinity_rerank(
            _infinity_body(wire),
            replay_recording(cassette, seen),
            base_url=_infinity_base_url(cassette),
            extra_body=_infinity_extra_body(wire),
        )
    assert type(caught.value) is error_type
    assert caught.value.response.json() == cassette["response"]["body"]
    cause = caught.value.__cause__
    assert (type(cause) is cause_type) if cause_type else not isinstance(cause, APIException)
    assert len(seen) == 1


async def test_infinity_typed_request_reaches_the_provider():
    """Ensures a typed request sends documents as Infinity's `texts` and never sends `top_n`."""
    seen = []

    def respond(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json=[{"index": 1, "score": 0.5}])

    result = await _infinity_rerank(
        InfinityRerankRequest(**BODY, top_n=1), httpx.MockTransport(respond)
    )
    assert seen == [{"model": "model", "query": "query", "texts": ["a", "b"]}]
    assert [item.index for item in result.results] == [1]


async def test_infinity_requires_a_base_url():
    """Ensures the self-hosted Infinity route is never sent to an implicit destination."""
    async with Molto(_no_http()) as molto:
        with pytest.raises(ValueError, match="base_url"):
            await molto.rerank(BODY, endpoint=INFINITY)


@pytest.mark.parametrize(
    "change",
    [
        {"max_tokens_per_doc": 4},
        {"relevant_spans": {"mode": "enabled"}},
        {"priority": 1},
        {"top_n": 0},
        {"top_n": -1},
    ],
)
async def test_infinity_unsupported_input_is_rejected_before_http(change):
    """Ensures Cohere-only controls and a non-positive `top_n` are rejected, not misapplied.

    Molto applies `top_n` by slicing, and a slice of zero or a negative length
    would return a wrong subset instead of Cohere's error.
    """
    with pytest.raises(UnsupportedInput):
        await _infinity_rerank(
            {**BODY, **change}, httpx.MockTransport(lambda _: pytest.fail("HTTP"))
        )


@pytest.mark.parametrize(
    ("results", "error"),
    [
        ([{"index": 0, "score": 0.4}, {"index": 1, "score": 0.5}], ValueError),
        ([{"index": 0, "score": 0.5}, {"index": 0, "score": 0.4}], ValueError),
        ([{"index": 2, "score": 0.5}], ValueError),
        ([{"index": "0", "score": 0.5}], ValidationError),
        ({"results": []}, ValidationError),
    ],
)
async def test_infinity_malformed_output_is_rejected(results, error):
    """Ensures unsorted scores or a bad index can never return the wrong documents.

    Molto slices Infinity's results by position, so they must be sorted by score.
    """
    with pytest.raises(error):
        await _infinity_rerank({**BODY, "top_n": 1}, _infinity_ranked(results))
