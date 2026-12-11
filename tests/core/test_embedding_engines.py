"""Infinity and vLLM SDK parity for forms that the matched engine recordings do not cover."""

import base64
import json
import struct

import pytest
from httpx import AsyncClient, MockTransport, Request, Response
from openai import AsyncOpenAI, AuthenticationError, BadRequestError
from pydantic import SecretStr

from molto import Molto
from molto.configs import ENV_CONFIG, EnvConfig
from molto.core import DUMMY_KEY
from molto.upstream.infinity import InfinityEmbeddingsClient
from molto.upstream.registry import EMBEDDING_CLIENTS
from molto.upstream.vllm import VLLMEmbeddingsClient

ENGINES = ("infinity", "vllm")
BASE_URL = "https://engine.example/v1"
MODEL = "schema-test-model"
VECTOR = [0.125, 0.25, 0.375]

# Response and error shapes from each engine's source at a pinned version, not from a running server:
# Infinity 3.0.0 (09acbe5) libs/infinity-v3/docs/openapi.json and
# vLLM 0.33.0 (4ba787e) vllm/entrypoints/pooling/embed/protocol.py.
# Only vLLM adds top-level and usage fields to the OpenAI response.
RESPONSE_EXTRAS = {"infinity": {}, "vllm": {"id": "embd-schema-test", "created": 1793664000}}
USAGE_EXTRAS = {"infinity": {}, "vllm": {"completion_tokens": 0}}
# Infinity returns its error fields at the top level; vLLM wraps them in `error`.
EMPTY_INPUT_ERRORS = {
    "infinity": {"message": "Batch is empty", "code": 400, "error_type": "Empty"},
    "vllm": {
        "error": {
            "message": "Input cannot be empty",
            "type": "BadRequestError",
            "param": None,
            "code": 400,
        }
    },
}

# Each case is `(body, extra_body)`. The empty input makes the engine reject the request.
COMMON_CASES = {
    "single-default": ({"model": MODEL, "input": "one"}, None),
    "batch-float": ({"model": MODEL, "input": ["one", "two"], "encoding_format": "float"}, None),
    "tokens-base64": ({"model": MODEL, "input": [11, 12], "encoding_format": "base64"}, None),
    "token-batch-float": (
        {"model": MODEL, "input": [[11, 12], [21]], "encoding_format": "float"},
        None,
    ),
    "dimensions": (
        {"model": MODEL, "input": ["one", "two"], "encoding_format": "float", "dimensions": 2},
        None,
    ),
    "user": (
        {"model": MODEL, "input": "one", "encoding_format": "float", "user": "embedding-test"},
        None,
    ),
    "empty-input": ({"model": MODEL, "input": [], "encoding_format": "float"}, None),
}
VLLM_CASES = {
    "token-options": (
        {"model": MODEL, "input": [11, 12], "encoding_format": "float"},
        {"add_special_tokens": False, "truncate_prompt_tokens": 2, "truncation_side": "left"},
    ),
}
CASES = [(engine, name, *case) for engine in ENGINES for name, case in COMMON_CASES.items()] + [
    ("vllm", name, *case) for name, case in VLLM_CASES.items()
]


def _engine_response(engine: str, body: dict) -> Response:
    """Answer an embedding request in the engine's response or error shape."""
    inputs = body["input"]
    if not inputs:
        return Response(400, json=EMPTY_INPUT_ERRORS[engine])
    # A string or one token list is one input; any other list is a batch.
    count = 1 if isinstance(inputs, str) or isinstance(inputs[0], int) else len(inputs)
    embedding = (
        base64.b64encode(struct.pack(f"<{len(VECTOR)}f", *VECTOR)).decode()
        if body.get("encoding_format") == "base64"
        else VECTOR
    )
    return Response(
        200,
        json={
            "object": "list",
            "data": [
                {"object": "embedding", "index": index, "embedding": embedding}
                for index in range(count)
            ],
            "model": body["model"],
            "usage": {
                "prompt_tokens": 2 * count,
                "total_tokens": 2 * count,
                **USAGE_EXTRAS[engine],
            },
            **RESPONSE_EXTRAS[engine],
        },
    )


@pytest.mark.parametrize(
    ("engine", "name", "body", "extra_body"), CASES, ids=[f"{c[0]}-{c[1]}" for c in CASES]
)
@pytest.mark.parametrize("api_key", [None, "engine-test-key"])
async def test_engine_sdk_parity(engine, name, body, extra_body, api_key):
    """Ensures Molto sends each engine request and parses its result exactly as the SDK does."""
    requests = []
    resolved_key = api_key or DUMMY_KEY

    def handle(request: Request) -> Response:
        requests.append(request)
        assert str(request.url) == f"{BASE_URL}/embeddings"
        assert request.headers["authorization"] == f"Bearer {resolved_key}"
        return _engine_response(engine, json.loads(request.content))

    failing = not body["input"]
    async with AsyncClient(transport=MockTransport(handle)) as reference_http:
        sdk = AsyncOpenAI(
            api_key=resolved_key, base_url=BASE_URL, http_client=reference_http, max_retries=0
        )
        if failing:
            with pytest.raises(BadRequestError) as reference_error:
                await sdk.embeddings.create(**body, extra_body=extra_body)
        else:
            expected = await sdk.embeddings.create(**body, extra_body=extra_body)

    original_body = json.loads(json.dumps(body))
    async with Molto(http_client=AsyncClient(transport=MockTransport(handle))) as molto:
        kwargs = dict(provider=engine, api_key=api_key, base_url=BASE_URL, extra_body=extra_body)
        if failing:
            with pytest.raises(BadRequestError) as actual_error:
                await molto.embeddings(body, **kwargs)
            assert actual_error.value.status_code == reference_error.value.status_code
            assert actual_error.value.body == reference_error.value.body
            assert actual_error.value.response.content == reference_error.value.response.content
        else:
            actual = await molto.embeddings(body, **kwargs)
            assert type(actual) is type(expected)
            assert actual.model_dump() == expected.model_dump()
    assert body == original_body
    sdk_request, molto_request = requests
    assert json.loads(molto_request.content) == json.loads(sdk_request.content)


@pytest.mark.parametrize("engine", ENGINES)
async def test_engine_requires_explicit_destination(engine):
    """Ensures an engine credential cannot be sent to a hosted default destination."""

    def unexpected_request(request: Request) -> Response:
        pytest.fail("Missing engine URL must fail before HTTP")

    async with Molto(
        http_client=AsyncClient(transport=MockTransport(unexpected_request))
    ) as molto:
        with pytest.raises(ValueError, match="base_url"):
            await molto.embeddings({"model": "test", "input": "text"}, provider=engine)


@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize(
    "embedding",
    [
        [[0.25, 0.5], [0.75, 1.0]],
        {"shape": [2], "dtype": "float32", "data_encoding": "base64", "data": "AACAPwAAAEA="},
        {"indices": [1, 3], "values": [0.25, 0.75]},
    ],
)
async def test_engine_rejects_non_dense_vectors(engine, embedding):
    """Ensures server token matrices, tensors and sparse data are never flattened to dense vectors."""

    def handle(request: Request) -> Response:
        return Response(
            200,
            json={
                "object": "list",
                "model": "test",
                "data": [{"index": 0, "object": "embedding", "embedding": embedding}],
                "usage": {"prompt_tokens": 1, "total_tokens": 1},
            },
        )

    async with Molto(http_client=AsyncClient(transport=MockTransport(handle))) as molto:
        with pytest.raises(ValueError):
            await molto.embeddings(
                {"model": "test", "input": "text", "encoding_format": "float"},
                provider=engine,
                base_url=BASE_URL,
            )


@pytest.mark.parametrize("engine", ENGINES)
async def test_engine_preserves_response_order_and_indices(engine):
    """Ensures reordered native results retain their indices and extensions without reassociation."""
    body = COMMON_CASES["batch-float"][0]
    response_body = _engine_response(engine, body).json()
    response_body["data"].reverse()
    response_body["server_extension"] = {"revision": "test"}
    response_body["data"][0]["item_extension"] = "retained"

    def handle(request: Request) -> Response:
        assert json.loads(request.content) == body
        return Response(200, json=response_body)

    async with Molto(http_client=AsyncClient(transport=MockTransport(handle))) as molto:
        result = await molto.embeddings(body, provider=engine, base_url=BASE_URL)
    assert [item.index for item in result.data] == [1, 0]
    assert result.model_dump() == response_body


@pytest.mark.parametrize("client_type", [InfinityEmbeddingsClient, VLLMEmbeddingsClient])
async def test_engine_client_requires_explicit_destination(client_type):
    """Ensures self-hosted destination policy belongs to each client, even outside Molto."""
    async with AsyncClient() as http_client:
        with pytest.raises(ValueError, match="explicit base_url"):
            client_type(http_client, api_key="engine-test-key")


def test_embedding_clients_declare_their_credential():
    """Ensures each hosted embedding client names its own secret setting and engines name none.

    An engine that inherited OpenAI's key name would send the configured OpenAI key
    to the caller's server instead of the non-secret placeholder.
    A name without a `SecretStr` setting would raise `AttributeError` on each request.
    """
    assert {pair: client.REQUIRED_API_KEY for pair, client in EMBEDDING_CLIENTS.items()} == {
        ("openai", "embeddings"): "OPENAI_API_KEY",
        ("infinity", "embeddings"): None,
        ("vllm", "embeddings"): None,
        ("cohere", "cohere/embed"): "COHERE_API_KEY",
        ("voyageai", "voyage/embeddings"): "VOYAGE_API_KEY",
    }
    for client in EMBEDDING_CLIENTS.values():
        if client.REQUIRED_API_KEY:
            assert EnvConfig.model_fields[client.REQUIRED_API_KEY.lower()].annotation is SecretStr


@pytest.mark.parametrize("engine", ENGINES)
async def test_engine_sends_placeholder_instead_of_configured_openai_key(engine, monkeypatch):
    """Ensures a self-hosted engine never receives the configured OpenAI key."""
    monkeypatch.setattr(ENV_CONFIG, "openai_api_key", SecretStr("configured-openai-key"))
    requests = []

    def reject(request: Request) -> Response:
        requests.append(request)
        return Response(401, json={"error": {"message": "unauthorized"}})

    async with Molto(http_client=AsyncClient(transport=MockTransport(reject))) as molto:
        with pytest.raises(AuthenticationError):
            await molto.embeddings(
                {"model": "model", "input": "text"},
                provider=engine,
                base_url=BASE_URL,
            )
    assert [request.headers["authorization"] for request in requests] == [f"Bearer {DUMMY_KEY}"]
