"""Public embeddings parity against independently recorded native SDK requests."""

import asyncio
import inspect
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
from httpx import AsyncClient, MockTransport, Request, Response
from openai import APIStatusError, AsyncOpenAI, AuthenticationError, OpenAIError
from openai.resources.embeddings import AsyncEmbeddings
from openai.types import CreateEmbeddingResponse
from pydantic import SecretStr, ValidationError

from molto import Molto
from molto.configs import ENV_CONFIG
from molto.types.embeddings import CohereEmbeddingsCreateRequest
from molto.types.exceptions import AuthenticationError as NormalizedAuthenticationError
from molto.types.exceptions import UnsupportedInput
from molto.types.openai_embeddings import (
    OpenAIEmbeddingsCreateRequest,
    OpenAIEmbeddingsResponse,
)
from molto.upstream.cohere import CohereEmbeddingsClient
from molto.upstream.infinity import InfinityEmbeddingsClient
from molto.upstream.openai import OpenAIEmbeddingsClient
from molto.upstream.vllm import VLLMEmbeddingsClient
from molto.upstream.voyageai import VoyageAIEmbeddingsClient
from molto.utils.io import read_yaml

CASSETTE_DIR = Path(__file__).parents[1] / "cassettes/embeddings"
# The faithful OpenAI captures, keyed by scenario, from both `recorded/` and `errors/`.
CASSETTE_PATHS = {
    path.parent.name: path
    for kind in ("recorded", "errors")
    for path in sorted(CASSETTE_DIR.glob(f"{kind}/*/openai-embeddings.yaml"))
}
RECORDINGS = {name: read_yaml(path) for name, path in CASSETTE_PATHS.items()}
SUCCESS_CASES = [
    name for name, cassette in RECORDINGS.items() if cassette["response"]["status_code"] < 400
]
ERROR_CASES = [name for name in RECORDINGS if name not in SUCCESS_CASES]


def _recording(name: str) -> dict[str, Any]:
    return read_yaml(CASSETTE_PATHS[name])


def _sdk_arguments(name: str) -> dict[str, Any]:
    """Return the arguments of the SDK call that made the recording."""
    body = deepcopy(RECORDINGS[name]["request"]["body"])
    # The SDK sends `encoding_format: base64` when the caller omits it,
    # so the wire body does not show that this recording was made without it.
    if name == "default_dimensions":
        del body["encoding_format"]
    return body


def _client(cassette: dict[str, Any]) -> tuple[AsyncClient, list[Request]]:
    requests = []

    def replay(request: Request) -> Response:
        requests.append(request)
        assert request.method == cassette["request"]["method"]
        assert request.url.path == cassette["request"]["path"]
        assert json.loads(request.content) == cassette["request"]["body"]
        recorded = cassette["response"]
        return Response(
            recorded["status_code"],
            headers={"content-type": recorded["headers"]["content-type"]},
            json=recorded["body"],
            request=request,
        )

    return AsyncClient(transport=MockTransport(replay)), requests


@pytest.mark.parametrize("name", SUCCESS_CASES)
async def test_embeddings_native_recorded_sdk_parity(name: str) -> None:
    """Ensures exact requests and parsed SDK vectors, indices, models, and usage survive."""
    cassette = RECORDINGS[name]
    body = _sdk_arguments(name)
    reference_client, reference_requests = _client(cassette)
    async with reference_client:
        reference = await AsyncOpenAI(
            api_key="reference-key", http_client=reference_client, max_retries=0
        ).embeddings.create(**body)

    http_client, requests = _client(cassette)
    async with Molto(http_client=http_client) as molto:
        actual = await molto.embeddings(body, api_key="molto-key")
        assert not http_client.is_closed
    assert http_client.is_closed
    assert isinstance(actual, CreateEmbeddingResponse)
    assert actual.model_dump(mode="python", warnings=False) == reference.model_dump(
        mode="python", warnings=False
    )
    assert body == _sdk_arguments(name)
    assert len(requests) == len(reference_requests) == 1
    assert requests[0].url == reference_requests[0].url
    recorded = cassette["response"]["body"]
    assert actual.model == recorded["model"]
    assert [row.index for row in actual.data] == [row["index"] for row in recorded["data"]]
    expected_type = str if body.get("encoding_format") == "base64" else list
    assert all(isinstance(row.embedding, expected_type) for row in actual.data)
    if expected_type is list:
        assert all(len(row.embedding) == body.get("dimensions", 1536) for row in actual.data)


@pytest.mark.parametrize("name", ERROR_CASES)
async def test_embeddings_recorded_error_sdk_parity(name: str) -> None:
    """Ensures native provider failures keep the SDK exception and original response."""
    cassette = RECORDINGS[name]
    reference_client, _ = _client(cassette)
    async with reference_client:
        with pytest.raises(APIStatusError) as reference:
            await AsyncOpenAI(
                api_key="reference-key", http_client=reference_client, max_retries=0
            ).embeddings.create(**_sdk_arguments(name))

    http_client, requests = _client(cassette)
    async with Molto(http_client=http_client) as molto:
        with pytest.raises(APIStatusError) as actual:
            await molto.embeddings(_sdk_arguments(name), api_key="molto-key")
    assert len(requests) == 1
    assert type(actual.value) is type(reference.value)
    assert actual.value.status_code == reference.value.status_code
    assert actual.value.body == reference.value.body
    assert actual.value.message == reference.value.message
    assert actual.value.response.content == reference.value.response.content


def test_embeddings_public_schema_tracks_sdk() -> None:
    """Ensures the public request fields and native response alias match the SDK contract."""
    parameters = set(inspect.signature(AsyncEmbeddings.create).parameters)
    transport = {"self", "extra_headers", "extra_query", "extra_body", "timeout"}
    assert set(OpenAIEmbeddingsCreateRequest.model_fields) == parameters - transport
    assert OpenAIEmbeddingsResponse is CreateEmbeddingResponse
    request = OpenAIEmbeddingsCreateRequest(model="example", input="text")
    assert request.model_dump() == {"model": "example", "input": "text"}


# Cohere requires an input type, so every Cohere request in these tests carries one.
TASK_FIELDS = {"cohere/embed": {"input_type": "search_query"}, "voyage/embeddings": {}}


@pytest.mark.parametrize("endpoint", TASK_FIELDS)
@pytest.mark.parametrize(
    "input_value",
    [True, 1, 1.5, [True], [1.5], [[False]], [[1.5]], [1, "text"], {"text": "value"}],
)
async def test_translated_embeddings_reject_coerced_inputs_before_http(
    endpoint: str, input_value: object
) -> None:
    """Ensures translated routes never coerce invalid token and text forms into different inputs."""
    calls = []

    def unexpected(request: Request) -> Response:
        calls.append(request)
        raise AssertionError("Invalid input reached HTTP")

    async with Molto(http_client=AsyncClient(transport=MockTransport(unexpected))) as molto:
        with pytest.raises(ValidationError):
            await molto.embeddings(
                {"model": "example", "input": input_value, **TASK_FIELDS[endpoint]},
                endpoint=endpoint,
                api_key="key",
            )
    assert calls == []


@pytest.mark.parametrize("endpoint", TASK_FIELDS)
@pytest.mark.parametrize("field", ["stream", "title", "unknown"])
async def test_translated_embeddings_reject_unmodeled_body_fields(
    endpoint: str, field: str
) -> None:
    """Ensures a translated route never silently drops a body field it cannot send."""
    async with Molto(
        http_client=AsyncClient(transport=MockTransport(lambda _: pytest.fail()))
    ) as molto:
        with pytest.raises(ValidationError):
            await molto.embeddings(
                {"model": "example", "input": "text", **TASK_FIELDS[endpoint], field: True},
                endpoint=endpoint,
                api_key="key",
            )


async def test_native_embeddings_forward_unknown_fields_and_nulls() -> None:
    """Ensures the native route sends a dictionary body as the SDK would, like the chat routes.

    Unknown top-level fields travel through the SDK's `extra_body`, explicit nulls stay,
    and invalid values reach the provider, which owns their validation.
    """
    cassette = _recording("batch_float")
    body = {
        "model": "example",
        "input": [True, "text"],
        "user": None,
        "input_type": "query",
        "truncate_prompt_tokens": 8,
    }
    sent = []

    def respond(request: Request) -> Response:
        sent.append(json.loads(request.content))
        return Response(200, json=cassette["response"]["body"], request=request)

    async with AsyncClient(transport=MockTransport(respond)) as reference_client:
        reference = await AsyncOpenAI(
            api_key="key", http_client=reference_client, max_retries=0
        ).embeddings.create(
            model="example",
            input=[True, "text"],
            user=None,
            extra_body={"input_type": "query", "truncate_prompt_tokens": 8},
        )
    async with Molto(http_client=AsyncClient(transport=MockTransport(respond))) as molto:
        actual = await molto.embeddings(body, api_key="key")
    assert sent[1] == sent[0]
    assert {"user": None, "input_type": "query", "truncate_prompt_tokens": 8}.items() <= sent[
        1
    ].items()
    assert actual.model_dump() == reference.model_dump()


@pytest.mark.parametrize(
    "body",
    [
        CohereEmbeddingsCreateRequest(model="example", input="text", input_type="search_query"),
        CreateEmbeddingResponse(
            data=[], model="example", object="list", usage={"prompt_tokens": 0, "total_tokens": 0}
        ),
    ],
)
async def test_native_embeddings_reject_other_models(body: Any) -> None:
    """Ensures the native route accepts only a dictionary or `OpenAIEmbeddingsCreateRequest`.

    Validating another Pydantic model through attributes would silently drop its other fields.
    """
    async with Molto(
        http_client=AsyncClient(transport=MockTransport(lambda _: pytest.fail()))
    ) as molto:
        with pytest.raises(TypeError, match="body must be"):
            await molto.embeddings(body, api_key="key")


@pytest.mark.parametrize(
    ("endpoint", "provider"),
    [
        ("chat/completions", "openai"),
        ("embeddings", "cohere"),
        ("embeddings", "voyageai"),
        ("cohere/embed", "openai"),
        ("voyage/embeddings", "openai"),
        ("embeddings", "unknown"),
        ("embeddings", ""),
        ("unknown", "openai"),
    ],
)
async def test_embeddings_rejects_incompatible_routes_before_http(
    endpoint: str, provider: str
) -> None:
    """Ensures provider selection never silently switches the declared wire protocol.

    An unsupported route is a caller error, as on the conversational routes,
    so it raises a plain `ValueError` rather than `UnsupportedInput`.
    An empty provider never selects the default one. The route is checked
    before the body, so an invalid body cannot hide the route error.
    """
    async with Molto(
        http_client=AsyncClient(transport=MockTransport(lambda _: pytest.fail()))
    ) as molto:
        with pytest.raises(ValueError, match="embedding endpoint") as error:
            await molto.embeddings(
                {"model": "example", "input": "text", "unknown": True},
                endpoint=endpoint,
                provider=provider,
                api_key="key",
            )
    assert not isinstance(error.value, (UnsupportedInput, ValidationError))


@pytest.mark.parametrize(
    ("name", "encoding", "override"),
    [
        ("batch_float", "base64", "float"),
        ("batch_base64", "float", "base64"),
        ("batch_base64", None, "base64"),
    ],
)
async def test_embeddings_extra_body_retains_sdk_encoding_precedence(
    name: str, encoding: str | None, override: str
) -> None:
    """Ensures wire overrides and the SDK's explicit-versus-omitted decoding remain identical."""
    cassette = _recording(name)
    arguments = deepcopy(cassette["request"]["body"])
    arguments.pop("encoding_format")
    arguments["input"] = "This input is deliberately overridden."
    arguments["model"] = "deliberately-overridden-model"
    arguments["dimensions"] = 64
    if encoding is not None:
        arguments["encoding_format"] = encoding
    extra_body = {
        field: cassette["request"]["body"][field] for field in ("input", "model", "dimensions")
    }
    extra_body["encoding_format"] = override
    reference_client, _ = _client(cassette)
    async with reference_client:
        reference = await AsyncOpenAI(
            api_key="key", http_client=reference_client, max_retries=0
        ).embeddings.create(**arguments, extra_body=extra_body)
    http_client, _ = _client(cassette)
    async with Molto(http_client=http_client) as molto:
        actual = await molto.embeddings(arguments, api_key="key", extra_body=extra_body)
    assert actual.model_dump(mode="python", warnings=False) == reference.model_dump(
        mode="python", warnings=False
    )


async def test_embeddings_extra_body_token_tuple_is_one_input() -> None:
    """Ensures accepted token sequences remain one input when serialized by the SDK."""
    cassette = _recording("token_array_float")
    body = {**cassette["request"]["body"], "input": "overridden text"}
    extra_body = {"input": tuple(cassette["request"]["body"]["input"])}
    reference_client, _ = _client(cassette)
    async with reference_client:
        reference = await AsyncOpenAI(
            api_key="key", http_client=reference_client, max_retries=0
        ).embeddings.create(**body, extra_body=extra_body)
    http_client, _ = _client(cassette)
    async with Molto(http_client=http_client) as molto:
        actual = await molto.embeddings(body, api_key="key", extra_body=extra_body)
    assert actual.model_dump() == reference.model_dump()
    assert len(actual.data) == 1


async def test_embeddings_native_preserves_reordered_results_and_extensions() -> None:
    """Ensures a synthetic reordered native response retains input indices and opaque metadata."""
    cassette = _recording("batch_float")
    payload = deepcopy(cassette["response"]["body"])
    payload["data"].reverse()
    payload["data"][0]["provider_metadata"] = {"source": "second input"}
    payload["usage"]["billable_units"] = 7
    payload["provider_request_id"] = "synthetic-request"
    cassette["response"]["body"] = payload
    reference_client, _ = _client(cassette)
    async with reference_client:
        reference = await AsyncOpenAI(
            api_key="key", http_client=reference_client, max_retries=0
        ).embeddings.create(**cassette["request"]["body"])
    http_client, _ = _client(cassette)
    async with Molto(http_client=http_client) as molto:
        actual = await molto.embeddings(cassette["request"]["body"], api_key="key")
    assert actual.model_dump() == reference.model_dump()
    assert [item.index for item in actual.data] == [1, 0]
    assert actual.data[0].model_extra == {"provider_metadata": {"source": "second input"}}
    assert actual.usage.model_extra == {"billable_units": 7}


async def test_embeddings_credentials_headers_base_url_and_shared_lifecycle(monkeypatch) -> None:
    """Ensures the shared client keeps credentials, account IDs, and headers request-scoped."""
    monkeypatch.setattr(ENV_CONFIG, "openai_api_key", SecretStr("configured-key"))
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-environment-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://wrong.invalid/")
    monkeypatch.setenv("OPENAI_ORG_ID", "unrelated-organization")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "unrelated-project")
    monkeypatch.delenv("OPENAI_CUSTOM_HEADERS", raising=False)
    cassette = _recording("batch_float")
    requests = []
    reference_client, reference_requests = _client(cassette)
    async with reference_client:
        expected = await AsyncOpenAI(
            api_key="reference-key",
            base_url="https://api.openai.com/v1",
            organization="org-selected",
            project="proj-selected",
            http_client=reference_client,
        ).embeddings.create(**cassette["request"]["body"])
    monkeypatch.setenv(
        "OPENAI_CUSTOM_HEADERS",
        "OpenAI-Organization: ambient-org\nOpenAI-Project: ambient-project",
    )

    def replay(request: Request) -> Response:
        requests.append(request)
        assert json.loads(request.content) == cassette["request"]["body"]
        assert request.extensions["timeout"] == {
            name: 7.5 for name in ("connect", "read", "write", "pool")
        }
        assert request.url == "https://example.test/custom/v1/embeddings"
        for excluded in ("x-api-key", "cookie", "x-connection-token", "x-forwarded-for"):
            assert excluded not in request.headers
        return Response(200, json=cassette["response"]["body"], request=request)

    http_client = AsyncClient(transport=MockTransport(replay), timeout=7.5)
    async with Molto(http_client=http_client) as molto:
        actual = await molto.embeddings(
            cassette["request"]["body"],
            base_url="https://example.test/custom/v1",
            organization="org-selected",
            project="proj-selected",
            extra_headers={
                "Authorization": "Bearer client-secret",
                "X-Api-Key": "client-secret",
                "Cookie": "session=client-secret",
                "Connection": "X-Connection-Token",
                "X-Connection-Token": "client-secret",
                "OpenAI-Organization": "client-organization",
                "OpenAI-Project": "client-project",
                "X-Forwarded-For": "192.0.2.1",
                "X-Application": "first-call",
            },
        )
        assert actual == expected
        assert not http_client.is_closed
        await molto.embeddings(
            cassette["request"]["body"],
            api_key="explicit-key",
            base_url="https://example.test/custom/v1/",
        )
        assert not http_client.is_closed
    assert http_client.is_closed
    assert len(requests) == 2
    assert requests[0].headers["authorization"] == "Bearer configured-key"
    for header in ("openai-organization", "openai-project"):
        assert requests[0].headers[header] == reference_requests[0].headers[header]
        assert header not in requests[1].headers
    assert requests[0].headers["x-application"] == "first-call"
    assert requests[1].headers["authorization"] == "Bearer explicit-key"
    assert "x-application" not in requests[1].headers


async def test_embeddings_missing_credentials_do_not_fall_back_to_sdk_environment(
    monkeypatch,
) -> None:
    """Ensures a missing resolved key fails locally even when the SDK environment contains a key."""
    monkeypatch.setattr(ENV_CONFIG, "openai_api_key", SecretStr(""))
    monkeypatch.setenv("OPENAI_API_KEY", "unrelated-environment-key")
    async with Molto(
        http_client=AsyncClient(transport=MockTransport(lambda _: pytest.fail()))
    ) as molto:
        with pytest.raises(AuthenticationError) as error:
            await molto.embeddings(
                {"model": "example", "input": "text"}, base_url="https://gateway.test/v1/"
            )
    assert error.value.status_code == 401
    assert str(error.value.request.url) == "https://gateway.test/v1/embeddings"
    cause = error.value.__cause__
    assert isinstance(cause, NormalizedAuthenticationError)
    assert cause.response is None
    assert cause.request is error.value.request
    assert type(cause.__cause__) is OpenAIError
    assert error.value.message == cause.message == str(cause.__cause__)
    assert error.value.message == "Missing credentials. Set OPENAI_API_KEY or pass api_key."


async def test_embeddings_cancellation_does_not_close_shared_client() -> None:
    """Ensures cancelling one in-flight embedding request releases execution but preserves the client."""
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def wait_for_cancellation(request: Request) -> Response:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()
        raise AssertionError("Unreachable")

    http_client = AsyncClient(transport=MockTransport(wait_for_cancellation))
    async with Molto(http_client=http_client) as molto:
        task = asyncio.create_task(
            molto.embeddings({"model": "example", "input": "text"}, api_key="key")
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cancelled.is_set()
        assert not http_client.is_closed
    assert http_client.is_closed


@pytest.mark.parametrize(
    ("provider", "endpoint", "client_type"),
    [
        ("openai", "embeddings", OpenAIEmbeddingsClient),
        ("infinity", "embeddings", InfinityEmbeddingsClient),
        ("vllm", "embeddings", VLLMEmbeddingsClient),
        ("cohere", "cohere/embed", CohereEmbeddingsClient),
        ("voyageai", "voyage/embeddings", VoyageAIEmbeddingsClient),
    ],
)
async def test_embedding_routes_select_provider_protocol_client(
    provider, endpoint, client_type, monkeypatch
):
    """Ensures each public provider/protocol route invokes its dedicated client."""

    class SelectedClient(Exception):
        pass

    def check_client(self):
        assert type(self) is client_type
        raise SelectedClient

    monkeypatch.setattr(client_type, "_make_sdk_client", check_client)
    async with Molto(
        http_client=AsyncClient(transport=MockTransport(lambda _: pytest.fail()))
    ) as molto:
        with pytest.raises(SelectedClient):
            await molto.embeddings(
                {"model": "example", "input": "text", **TASK_FIELDS.get(endpoint, {})},
                endpoint=endpoint,
                provider=provider,
                api_key="test-key",
                base_url="https://provider.example/v1",
            )
