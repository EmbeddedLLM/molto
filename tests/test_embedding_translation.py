"""Public embedding translation against faithful recordings."""

import json
from pathlib import Path

import httpx
import pytest
import yaml
from openai import AuthenticationError, BadRequestError, NotFoundError
from pydantic import SecretStr, ValidationError

from molto import Molto
from molto.configs import ENV_CONFIG
from molto.types.embeddings import CohereEmbeddingsCreateRequest, VoyageEmbeddingsCreateRequest
from molto.types.exceptions import (
    APIException,
    ContextLengthExceededError,
    ResourceNotFoundError,
    UnsupportedInput,
)
from molto.types.exceptions import AuthenticationError as NormalizedAuthenticationError

CASSETTES = Path(__file__).parent / "cassettes" / "embeddings"


def _recording(provider, scenario):
    """Load a faithful capture from `recorded/` or `errors/`, whichever holds it."""
    (path,) = [
        path
        for kind in ("recorded", "errors")
        for path in CASSETTES.glob(f"{kind}/{scenario}/{provider}-*.yaml")
    ]
    return yaml.safe_load(path.read_text())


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


@pytest.mark.parametrize(
    ("scenario", "encoding"),
    [
        (scenario, encoding)
        for scenario in ["single_query", "batch_document", "classification", "clustering"]
        for encoding in [None, "float"]
    ]
    + [("batch_base64", "base64")],
)
async def test_cohere_recorded_public_translation(scenario, encoding):
    """Ensures Cohere's native v2 schema preserves task, vectors, order, dimensions, and usage."""
    cassette = _recording("cohere", scenario)
    wire = cassette["request"]["body"]
    actual_encoding = wire["embedding_types"][0]
    body = {
        "model": wire["model"],
        "input": wire["texts"][0] if scenario == "single_query" else wire["texts"],
        "dimensions": wire["output_dimension"],
        "input_type": wire["input_type"],
        "truncate": wire["truncate"],
    }
    if encoding is not None:
        body["encoding_format"] = encoding
    seen = []
    client = httpx.AsyncClient(transport=_replay(cassette, seen))
    async with Molto(client) as molto:
        result = await molto.embeddings(body, endpoint="cohere/embed", api_key="test-key")
        assert not client.is_closed
    assert client.is_closed
    native = cassette["response"]["body"]
    assert result.object == "list"
    assert result.model == wire["model"]
    assert [item.index for item in result.data] == list(range(len(wire["texts"])))
    assert [item.embedding for item in result.data] == native["embeddings"][actual_encoding]
    tokens = native["meta"]["billed_units"]["input_tokens"]
    assert result.usage.model_dump() == {"prompt_tokens": tokens, "total_tokens": tokens}
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("scenario", "encoding"),
    [
        (scenario, encoding)
        for scenario in ["single_default", "single_query", "batch_document"]
        for encoding in [None, "float"]
    ]
    + [("batch_base64", "base64")],
)
async def test_voyage_recorded_public_translation(scenario, encoding):
    """Ensures Voyage's live native schema preserves task, vectors, order, dimensions, and usage.

    Voyage reports only `total_tokens`; an embedding has no output tokens, so it is also the
    prompt token count.
    """
    cassette = _recording("voyageai", scenario)
    wire = cassette["request"]["body"]
    body = {
        "model": wire["model"],
        "input": wire["input"],
        "dimensions": wire["output_dimension"],
        "truncation": wire["truncation"],
    }
    if "input_type" in wire:
        body["input_type"] = wire["input_type"]
    if encoding is not None:
        body["encoding_format"] = encoding
    seen = []
    async with Molto(httpx.AsyncClient(transport=_replay(cassette, seen))) as molto:
        result = await molto.embeddings(body, endpoint="voyage/embeddings", api_key="test-key")
    native = cassette["response"]["body"]
    assert result.object == "list"
    assert result.model == native["model"]
    assert [item.index for item in result.data] == [item["index"] for item in native["data"]]
    assert [item.embedding for item in result.data] == [
        item["embedding"] for item in native["data"]
    ]
    tokens = native["usage"]["total_tokens"]
    assert result.usage.model_dump() == {"prompt_tokens": tokens, "total_tokens": tokens}
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("provider", "scenario", "error_type", "cause_type"),
    [
        ("cohere", "model_not_found", NotFoundError, ResourceNotFoundError),
        ("cohere", "invalid_api_key", AuthenticationError, NormalizedAuthenticationError),
        ("cohere", "context_length_exceeded", BadRequestError, ContextLengthExceededError),
        ("voyageai", "model_not_found", BadRequestError, None),
        ("voyageai", "invalid_api_key", AuthenticationError, NormalizedAuthenticationError),
        ("voyageai", "context_length_exceeded", BadRequestError, ContextLengthExceededError),
    ],
)
async def test_recorded_native_errors(provider, scenario, error_type, cause_type):
    """Ensures actual Cohere and Voyage error bodies reach the caller intact.

    A 401 or 404 is a recognized SDK error class and gains a normalized cause.
    Neither provider sends an error code, so a context-length 400 is recognized by
    a phrase from its recorded message. Other 400s pass through without a guessed
    classification.
    """
    cassette = _recording(provider, scenario)
    wire = cassette["request"]["body"]
    cohere = provider == "cohere"
    body = {"model": wire["model"], "input": wire["texts"] if cohere else wire["input"]}
    if "output_dimension" in wire:
        body["dimensions"] = wire["output_dimension"]
    if "encoding_format" in wire:
        body["encoding_format"] = wire["encoding_format"]
    body.update(
        {key: wire[key] for key in ("input_type", "truncate", "truncation") if key in wire}
    )
    seen = []
    async with Molto(httpx.AsyncClient(transport=_replay(cassette, seen))) as molto:
        with pytest.raises(error_type) as caught:
            await molto.embeddings(
                body,
                endpoint="cohere/embed" if cohere else "voyage/embeddings",
                api_key="test-key",
            )
    assert caught.value.response.json() == cassette["response"]["body"]
    cause = caught.value.__cause__
    assert (type(cause) is cause_type) if cause_type else not isinstance(cause, APIException)
    assert len(seen) == 1


@pytest.mark.parametrize(
    ("scenario", "encoding"),
    [("batch_document", None), ("batch_document", "float"), ("batch_base64", "base64")],
)
async def test_voyage_translation_keeps_reordered_vectors(scenario, encoding):
    """Ensures each Voyage vector keeps its own index when the response is out of order.

    The live recordings always return indices in order, so this test reverses the
    recorded data. Molto must keep each index and not renumber the vectors by position,
    which would associate them with the wrong inputs.
    """
    fixture = _recording("voyageai", scenario)
    native = fixture["response"]["body"]
    native["data"].reverse()
    expected = fixture["request"]["body"]
    seen = []

    def respond(request):
        seen.append(request)
        assert request.url == "https://example.test/prefix/embeddings"
        assert json.loads(request.content) == expected
        assert request.headers["authorization"] == "Bearer test-key"
        assert request.headers["x-request-note"] == "trace"
        assert "openai-organization" not in request.headers
        return httpx.Response(200, json=native)

    body = {
        "model": expected["model"],
        "input": expected["input"],
        "dimensions": expected["output_dimension"],
        "input_type": expected["input_type"],
        "truncation": expected["truncation"],
    }
    if encoding is not None:
        body["encoding_format"] = encoding
    async with Molto(httpx.AsyncClient(transport=httpx.MockTransport(respond))) as molto:
        result = await molto.embeddings(
            body,
            endpoint="voyage/embeddings",
            api_key="test-key",
            base_url="https://example.test/prefix",
            extra_headers={
                "Authorization": "unsafe",
                "OpenAI-Organization": "unsafe",
                "x-request-note": "trace",
            },
        )
    assert [item.index for item in result.data] == [1, 0]
    assert [item.embedding for item in result.data] == [
        item["embedding"] for item in native["data"]
    ]
    tokens = native["usage"]["total_tokens"]
    assert result.usage.model_dump() == {"prompt_tokens": tokens, "total_tokens": tokens}
    assert len(seen) == 1


# Cohere requires an input type, so every Cohere request in these tests carries one.
TASK_FIELDS = {"cohere/embed": {"input_type": "search_query"}, "voyage/embeddings": {}}


@pytest.mark.parametrize(
    "endpoint,field", [("cohere/embed", "cohere_api_key"), ("voyage/embeddings", "voyage_api_key")]
)
async def test_hosted_missing_credentials_do_not_use_openai(endpoint, field, monkeypatch):
    """Ensures an absent native key never leaks an ambient OpenAI key to another service."""
    monkeypatch.setattr(ENV_CONFIG, field, SecretStr(""))
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-leak")

    def respond(request):
        pytest.fail("No request may be made without the selected provider credential.")

    async with Molto(httpx.AsyncClient(transport=httpx.MockTransport(respond))) as molto:
        with pytest.raises(AuthenticationError):
            await molto.embeddings(
                {"model": "model", "input": "hello", **TASK_FIELDS[endpoint]}, endpoint=endpoint
            )


@pytest.mark.parametrize("endpoint", ["cohere/embed", "voyage/embeddings"])
@pytest.mark.parametrize("change", [{"input": [1, 2]}, {"input": [[1], [2]]}, {"user": "user"}])
async def test_unsupported_translation_is_local(endpoint, change):
    """Ensures token IDs and OpenAI user metadata cannot silently disappear in native translation."""

    def respond(request):
        pytest.fail("Unsupported translation must be rejected before HTTP.")

    async with Molto(httpx.AsyncClient(transport=httpx.MockTransport(respond))) as molto:
        with pytest.raises(UnsupportedInput):
            await molto.embeddings(
                {"model": "model", "input": "hello", **TASK_FIELDS[endpoint], **change},
                endpoint=endpoint,
                api_key="test-key",
            )


@pytest.mark.parametrize(
    "endpoint,fields",
    [
        ("cohere/embed", {}),
        ("cohere/embed", {"input_type": "query"}),
        ("cohere/embed", {"input_type": "search_query", "truncation": False}),
        ("voyage/embeddings", {"input_type": "search_query"}),
        ("voyage/embeddings", {"truncate": "NONE"}),
        ("voyage/embeddings", {"stream": True}),
    ],
)
async def test_native_task_fields_are_not_interchangeable(endpoint, fields):
    """Ensures Cohere requires intent and task fields from another protocol are never reused.

    Each translated request model holds only its own provider's fields and values,
    so a missing or foreign field fails validation before HTTP.
    """
    async with Molto(
        httpx.AsyncClient(transport=httpx.MockTransport(lambda _: pytest.fail("HTTP")))
    ) as molto:
        with pytest.raises(ValidationError):
            await molto.embeddings(
                {"model": "model", "input": "hello", **fields},
                endpoint=endpoint,
                api_key="test-key",
            )


@pytest.mark.parametrize(
    "endpoint,body",
    [
        ("cohere/embed", VoyageEmbeddingsCreateRequest(model="model", input="hello")),
        (
            "voyage/embeddings",
            CohereEmbeddingsCreateRequest(model="model", input="hello", input_type="search_query"),
        ),
        (
            "embeddings",
            CohereEmbeddingsCreateRequest(model="model", input="hello", input_type="search_query"),
        ),
    ],
)
async def test_typed_request_must_match_its_route(endpoint, body):
    """Ensures a typed request for one protocol is never sent through another.

    The route models are siblings, so a request for another route would otherwise
    send or drop the other provider's fields.
    """
    async with Molto(
        httpx.AsyncClient(transport=httpx.MockTransport(lambda _: pytest.fail("HTTP")))
    ) as molto:
        with pytest.raises(TypeError, match="body must be"):
            await molto.embeddings(body, endpoint=endpoint, api_key="test-key")


@pytest.mark.parametrize("provider", ["cohere", "voyageai"])
async def test_typed_translated_request_reaches_the_provider(provider):
    """Ensures a typed translated request sends its task fields exactly as a dictionary does."""
    cohere = provider == "cohere"
    cassette = _recording(provider, "single_query")
    wire = cassette["request"]["body"]
    if cohere:
        body = CohereEmbeddingsCreateRequest(
            model=wire["model"],
            input=wire["texts"][0],
            dimensions=wire["output_dimension"],
            input_type=wire["input_type"],
            truncate=wire["truncate"],
        )
    else:
        body = VoyageEmbeddingsCreateRequest(
            model=wire["model"],
            input=wire["input"],
            dimensions=wire["output_dimension"],
            input_type=wire["input_type"],
            truncation=wire["truncation"],
        )
    seen = []
    async with Molto(httpx.AsyncClient(transport=_replay(cassette, seen))) as molto:
        await molto.embeddings(
            body, endpoint="cohere/embed" if cohere else "voyage/embeddings", api_key="test-key"
        )
    assert len(seen) == 1


@pytest.mark.parametrize("provider", ["cohere", "voyageai"])
async def test_native_extra_body_overrides_are_applied_before_output_projection(provider):
    """Ensures upstream overrides control model, inputs, dimensions, encoding, and task together."""
    cohere = provider == "cohere"
    fixture = _recording(provider, "batch_base64")
    wire = fixture["request"]["body"]

    def respond(request):
        assert json.loads(request.content) == wire
        return httpx.Response(200, json=fixture["response"]["body"])

    async with Molto(httpx.AsyncClient(transport=httpx.MockTransport(respond))) as molto:
        result = await molto.embeddings(
            {
                "model": "overridden",
                "input": "overridden",
                "dimensions": 1,
                "encoding_format": "float",
                "input_type": "search_query" if cohere else "query",
            },
            endpoint="cohere/embed" if cohere else "voyage/embeddings",
            api_key="test-key",
            extra_body=wire,
        )
    assert result.model == wire["model"]
    assert len(result.data) == 2
    assert all(isinstance(item.embedding, str) for item in result.data)


@pytest.mark.parametrize(
    "corruption",
    ["missing", "nested", "dimensions", "multiple", "usage", "no_meta", "no_vectors"],
)
async def test_cohere_malformed_output_rejects_without_coercion(corruption):
    """Ensures incomplete, multi-vector, wrong-sized, quantized, or usage-less responses fail.

    A missing billed input token count must not become `None` or zero usage.
    Every case raises a `ValueError`, such as a Pydantic `ValidationError`,
    and never a `KeyError`, `TypeError`, or `AttributeError` from parsing.
    """
    fixture = _recording("cohere", "batch_document")
    native = fixture["response"]["body"]
    if corruption == "missing":
        native["embeddings"]["float"].pop()
    elif corruption == "nested":
        native["embeddings"]["float"][0] = [[0.5], [0.25]]
    elif corruption == "dimensions":
        native["embeddings"]["float"][0].pop()
    elif corruption == "usage":
        del native["meta"]["billed_units"]["input_tokens"]
    elif corruption == "no_meta":
        native["meta"] = None
    elif corruption == "no_vectors":
        native["embeddings"] = {}
    else:
        native["embeddings"]["int8"] = [[1, 2], [3, 4]]
    wire = fixture["request"]["body"]
    async with Molto(
        httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=native))
        )
    ) as molto:
        with pytest.raises(ValueError):
            await molto.embeddings(
                {
                    "model": wire["model"],
                    "input": wire["texts"],
                    "dimensions": wire["output_dimension"],
                    "input_type": wire["input_type"],
                },
                endpoint="cohere/embed",
                api_key="test-key",
            )


@pytest.mark.parametrize("corruption", ["no_index", "no_usage", "null_usage", "strings"])
async def test_voyage_malformed_output_rejects_without_coercion(corruption):
    """Ensures a Voyage response without indices or token usage, or with string values, fails.

    Every case raises a `ValueError`, such as a Pydantic `ValidationError`,
    and never a `KeyError`, `TypeError`, or `AttributeError` from parsing.
    """
    fixture = _recording("voyageai", "batch_document")
    native = fixture["response"]["body"]
    if corruption == "no_index":
        del native["data"][0]["index"]
    elif corruption == "no_usage":
        del native["usage"]
    elif corruption == "null_usage":
        native["usage"] = None
    else:
        native["data"][0]["embedding"] = ["0.5"] * len(native["data"][0]["embedding"])
    wire = fixture["request"]["body"]
    async with Molto(
        httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=native))
        )
    ) as molto:
        with pytest.raises(ValueError):
            await molto.embeddings(
                {"model": wire["model"], "input": wire["input"]},
                endpoint="voyage/embeddings",
                api_key="test-key",
            )


async def test_cohere_ignores_unmodeled_embedding_fields():
    """Ensures unfamiliar fields and null representations do not count as another vector type."""
    fixture = _recording("cohere", "single_query")
    native = fixture["response"]["body"]
    native["embeddings"]["provider_revision"] = "synthetic-extension"
    native["embeddings"]["int8"] = None
    wire = fixture["request"]["body"]
    async with Molto(
        httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=native))
        )
    ) as molto:
        result = await molto.embeddings(
            {"model": wire["model"], "input": wire["texts"], "input_type": wire["input_type"]},
            endpoint="cohere/embed",
            api_key="test-key",
        )
    assert [item.embedding for item in result.data] == native["embeddings"]["float"]


@pytest.mark.parametrize(
    ("indices", "error"),
    [
        ([0, 0], "indices do not match"),
        ([1, 2], "indices do not match"),
        ([False, 1], r"data\.0\.index"),
        (["0", 1], r"data\.0\.index"),
    ],
)
async def test_voyage_invalid_indices_cannot_misassociate_inputs(indices, error):
    """Ensures duplicate, missing, or non-integer native indices never associate vectors incorrectly.

    The response is otherwise valid, so each case fails on its indices and not on another field.
    """
    native = {
        "data": [{"index": index, "embedding": [0.5]} for index in indices],
        "usage": {"total_tokens": 2},
    }
    async with Molto(
        httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _: httpx.Response(200, json=native))
        )
    ) as molto:
        with pytest.raises(ValueError, match=error):
            await molto.embeddings(
                {"model": "voyage-3.5-lite", "input": ["first", "second"]},
                endpoint="voyage/embeddings",
                api_key="test-key",
            )
