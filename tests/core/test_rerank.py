"""Public rerank coordinator behavior on the native Cohere v2 Rerank route.

Response bodies here are deliberate synthetic cases in the Cohere v2 and vLLM 0.33.0 shapes.
They test routing, credentials, and output checks.
"""

import asyncio
import json
from typing import Any

import pytest
from httpx import AsyncClient, MockTransport, Request, Response
from openai import AuthenticationError as OpenAIAuthenticationError
from pydantic import BaseModel, SecretStr, ValidationError

from molto import Molto
from molto.configs import ENV_CONFIG, EnvConfig
from molto.core import DUMMY_KEY
from molto.types.exceptions import AuthenticationError, UnsupportedInput
from molto.types.openai_embeddings import OpenAIEmbeddingsCreateRequest
from molto.types.rerank import CohereRerankRequest, RerankResponse
from molto.upstream.cohere import CohereRerankClient
from molto.upstream.infinity import InfinityRerankClient
from molto.upstream.jina import JinaRerankClient
from molto.upstream.registry import RERANK_CLIENTS
from molto.upstream.vllm import VLLMRerankClient
from molto.upstream.voyageai import VoyageAIRerankClient
from tests.destinations import VLLM_ORIGIN

BODY = {"model": "rerank-v3.5", "query": "capital", "documents": ["a", "b", "a"], "top_n": 2}
# Synthetic vLLM 0.33.0 shape: the document and usage are vLLM extensions.
VLLM_RESPONSE = {
    "id": "rerank-1",
    "model": "rerank-v3.5",
    "usage": {"prompt_tokens": 9, "total_tokens": 9},
    "results": [
        {"index": 2, "document": {"text": "a", "multi_modal": None}, "relevance_score": 0.5},
        {"index": 0, "document": {"text": "a", "multi_modal": None}, "relevance_score": 0.5},
    ],
}


def _replay(seen: list[Request], body: Any = VLLM_RESPONSE, status: int = 200) -> AsyncClient:
    def handler(request: Request) -> Response:
        seen.append(request)
        return Response(status, json=body, request=request)

    return AsyncClient(transport=MockTransport(handler))


def _no_http() -> AsyncClient:
    return AsyncClient(transport=MockTransport(lambda _: pytest.fail("Unexpected HTTP request")))


async def test_native_rerank_forwards_body_and_keeps_upstream_results() -> None:
    """Ensures the native route sends the body unchanged and keeps order, ties, and extensions.

    Tied scores keep the upstream order, and duplicate document texts keep their own indices.
    """
    seen: list[Request] = []
    body = {**BODY, "unknown": True, "priority": None}
    async with Molto(http_client=_replay(seen)) as molto:
        result = await molto.rerank(body, provider="vllm", base_url=f"{VLLM_ORIGIN}/v2")
    assert str(seen[0].url) == f"{VLLM_ORIGIN}/v2/rerank"
    assert json.loads(seen[0].content) == body
    assert seen[0].headers["authorization"] == f"Bearer {DUMMY_KEY}"
    assert isinstance(result, RerankResponse)
    assert result.model_dump(exclude_unset=True) == VLLM_RESPONSE


@pytest.mark.parametrize("documents", [["a", "b", "c"], ("a", "b", "c")])
async def test_native_rerank_extra_body_overrides_the_body(documents: Any) -> None:
    """Asserts that `extra_body` replaces body fields, and indices are checked against its documents.

    A tuple is sent as a JSON array, so it counts as three documents, not one.
    """
    seen: list[Request] = []
    async with Molto(http_client=_replay(seen)) as molto:
        await molto.rerank(
            {**BODY, "documents": ["a"]},
            api_key="key",
            extra_body={"documents": documents, "top_n": 0},
        )
    assert json.loads(seen[0].content) == {**BODY, "documents": ["a", "b", "c"], "top_n": 0}


async def test_typed_rerank_request_is_serialized_without_unset_fields() -> None:
    """Ensures a typed request reaches Cohere with only the fields the caller set."""
    seen: list[Request] = []
    async with Molto(http_client=_replay(seen)) as molto:
        await molto.rerank(CohereRerankRequest.model_validate(BODY), api_key="key")
    assert str(seen[0].url) == "https://api.cohere.com/v2/rerank"
    assert json.loads(seen[0].content) == BODY


@pytest.mark.parametrize("documents", [[{"text": "a"}], ["a", 1], "a"])
def test_typed_rerank_request_rejects_non_string_documents(documents: Any) -> None:
    """Ensures structured documents fail validation instead of being stringified or dropped."""
    with pytest.raises(ValidationError):
        CohereRerankRequest.model_validate({**BODY, "documents": documents})


class _CallerModel(BaseModel):
    model: str = "rerank-v3.5"


@pytest.mark.parametrize(
    "body",
    [_CallerModel(), OpenAIEmbeddingsCreateRequest(model="example", input="text")],
)
async def test_rerank_rejects_other_models(body: BaseModel) -> None:
    """Asserts that only a dictionary or the route's request model is accepted."""
    async with Molto(http_client=_no_http()) as molto:
        with pytest.raises(TypeError, match="body must be"):
            await molto.rerank(body, api_key="key")


@pytest.mark.parametrize(
    ("endpoint", "provider"),
    [("embeddings", None), ("rerank", "voyageai"), ("rerank", ""), ("rerank", "openai")],
)
async def test_rerank_rejects_unregistered_routes_before_http(
    endpoint: str, provider: str | None
) -> None:
    """Ensures an unregistered route raises `ValueError` and never selects another protocol.

    An empty provider never selects the default one.
    """
    async with Molto(http_client=_no_http()) as molto:
        with pytest.raises(ValueError, match="rerank endpoint") as error:
            await molto.rerank(
                {**BODY, "unknown": True}, endpoint=endpoint, provider=provider, api_key="key"
            )
    assert not isinstance(error.value, UnsupportedInput | ValidationError)


@pytest.mark.parametrize(
    "results",
    [
        [{"index": 0, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.1}],
        [{"index": 3, "relevance_score": 0.9}],
        [{"index": -1, "relevance_score": 0.9}],
    ],
)
async def test_native_rerank_rejects_indices_that_misassociate_documents(
    results: list[dict[str, Any]],
) -> None:
    """Ensures duplicate or out-of-range indices fail instead of scoring the wrong document."""
    async with Molto(http_client=_replay([], {"results": results})) as molto:
        with pytest.raises(ValueError, match="indices"):
            await molto.rerank(BODY, api_key="key")


async def test_native_rerank_does_not_count_uncounted_document_forms() -> None:
    """Ensures a native document form that Molto cannot count is left to the provider.

    vLLM 0.33.0 accepts `{"content": [...]}`, which holds several documents.
    Duplicate and negative indices are still rejected.
    """
    documents = {"content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}
    response = {"results": [{"index": 1, "relevance_score": 0.9}]}
    async with Molto(http_client=_replay([], response)) as molto:
        result = await molto.rerank(
            {**BODY, "documents": documents}, provider="vllm", base_url=VLLM_ORIGIN
        )
    assert [item.index for item in result.results] == [1]
    response = {"results": [{"index": 1, "relevance_score": 0.9}] * 2}
    async with Molto(http_client=_replay([], response)) as molto:
        with pytest.raises(ValueError, match="indices"):
            await molto.rerank(
                {**BODY, "documents": documents}, provider="vllm", base_url=VLLM_ORIGIN
            )


async def test_rerank_credentials_headers_and_shared_lifecycle(monkeypatch) -> None:
    """Ensures the Cohere key is resolved per call and client credential headers never leak."""
    monkeypatch.setattr(ENV_CONFIG, "cohere_api_key", SecretStr("configured-key"))
    seen: list[Request] = []
    http_client = _replay(seen)
    async with Molto(http_client=http_client) as molto:
        await molto.rerank(
            BODY,
            extra_headers={
                "Authorization": "Bearer client-secret",
                "X-Api-Key": "client-secret",
                "Cookie": "session=client-secret",
                "X-Application": "first-call",
            },
        )
        await molto.rerank(BODY, api_key="explicit-key")
        assert not http_client.is_closed
    assert http_client.is_closed
    assert seen[0].headers["authorization"] == "Bearer configured-key"
    assert seen[0].headers["x-application"] == "first-call"
    assert "x-api-key" not in seen[0].headers
    assert "cookie" not in seen[0].headers
    assert seen[1].headers["authorization"] == "Bearer explicit-key"


async def test_rerank_missing_cohere_key_fails_before_http(monkeypatch) -> None:
    """Ensures a missing Cohere key fails locally and never falls back to another key."""
    monkeypatch.setattr(ENV_CONFIG, "cohere_api_key", SecretStr(""))
    monkeypatch.setattr(ENV_CONFIG, "openai_api_key", SecretStr("openai-key"))
    async with Molto(http_client=_no_http()) as molto:
        with pytest.raises(OpenAIAuthenticationError) as error:
            await molto.rerank(BODY)
    assert error.value.status_code == 401
    assert str(error.value.request.url) == "https://api.cohere.com/v2/rerank"
    assert error.value.message == "Missing credentials. Set COHERE_API_KEY or pass api_key."
    assert isinstance(error.value.__cause__, AuthenticationError)


async def test_vllm_rerank_requires_base_url_and_never_sends_the_cohere_key(monkeypatch) -> None:
    """Ensures vLLM needs an explicit destination and receives the placeholder key."""
    monkeypatch.setattr(ENV_CONFIG, "cohere_api_key", SecretStr("cohere-key"))
    async with Molto(http_client=_no_http()) as molto:
        with pytest.raises(ValueError, match="base_url"):
            await molto.rerank(BODY, provider="vllm")
    seen: list[Request] = []
    async with Molto(http_client=_replay(seen)) as molto:
        await molto.rerank(BODY, provider="vllm", base_url=f"{VLLM_ORIGIN}/v1/")
    assert str(seen[0].url) == f"{VLLM_ORIGIN}/v1/rerank"
    assert seen[0].headers["authorization"] == f"Bearer {DUMMY_KEY}"


async def test_rerank_upstream_authentication_error_keeps_sdk_error_type() -> None:
    """Ensures an upstream 401 surfaces as the OpenAI SDK error with Molto's normalized cause."""
    body = {"id": "error-1", "message": "invalid api token"}
    async with Molto(http_client=_replay([], body, status=401)) as molto:
        with pytest.raises(OpenAIAuthenticationError) as error:
            await molto.rerank(BODY, api_key="bad-key")
    assert error.value.status_code == 401
    assert isinstance(error.value.__cause__, AuthenticationError)


async def test_rerank_cancellation_does_not_close_shared_client() -> None:
    """Ensures cancelling an in-flight rerank request preserves the shared client."""
    started = asyncio.Event()

    async def wait_forever(request: Request) -> Response:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("Unreachable")

    http_client = AsyncClient(transport=MockTransport(wait_forever))
    async with Molto(http_client=http_client) as molto:
        task = asyncio.create_task(molto.rerank(BODY, api_key="key"))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not http_client.is_closed
    assert http_client.is_closed


def test_rerank_clients_declare_their_credential() -> None:
    """Ensures hosted clients name their own key and self-hosted clients name none.

    A self-hosted client that inherited the Cohere key would send it to another server.
    """
    expected = {
        CohereRerankClient: "COHERE_API_KEY",
        VLLMRerankClient: None,
        VoyageAIRerankClient: "VOYAGE_API_KEY",
        JinaRerankClient: "JINA_API_KEY",
        InfinityRerankClient: None,
    }
    assert {client: client.REQUIRED_API_KEY for client in RERANK_CLIENTS.values()} == expected
    for key in filter(None, expected.values()):
        assert EnvConfig.model_fields[key.lower()].annotation is SecretStr
