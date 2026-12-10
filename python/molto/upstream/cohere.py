"""Cohere v2 Embed and Rerank upstream transports."""

from typing import Any

from molto.types.embeddings import (
    CohereEmbeddingsCreateRequest,
    CohereEmbedResponse,
    EmbeddingVector,
)
from molto.types.openai_embeddings import OpenAIEmbeddingsResponse
from molto.types.rerank import CohereRerankRequest, RerankResponse
from molto.upstream.base import BaseEmbeddingsClient, BaseRerankClient


class CohereEmbeddingsClient(BaseEmbeddingsClient):
    DEFAULT_BASE_URL = "https://api.cohere.com/v2"
    REQUEST_MODEL = CohereEmbeddingsCreateRequest
    REQUIRED_API_KEY = "COHERE_API_KEY"
    PATH = "/embed"
    CONTEXT_LENGTH_PHRASE = "too long"

    async def response(self, request: CohereEmbeddingsCreateRequest) -> OpenAIEmbeddingsResponse:
        value = self._text_input(request)
        body: dict[str, Any] = {
            "model": request.model,
            "texts": [value] if isinstance(value, str) else value,
            "embedding_types": [request.encoding_format or "float"],
            **request.model_dump(include={"input_type", "truncate"}),
        }
        if request.dimensions is not None:
            body["output_dimension"] = request.dimensions
        body.update(self._extra_body or {})
        encoding = body["embedding_types"][0]
        result = CohereEmbedResponse.model_validate(await self._post(body))
        representations = {"float", "base64", "int8", "uint8", "binary", "ubinary"}
        if any(
            key in representations and key != encoding and value is not None
            for key, value in result.embeddings.items()
        ):
            raise ValueError("Cohere returned multiple embedding representations.")
        rows = result.embeddings.get(encoding)
        if not isinstance(rows, list):
            raise ValueError(f"Cohere returned no {encoding} embeddings.")
        vectors = [
            EmbeddingVector(index=index, embedding=vector) for index, vector in enumerate(rows)
        ]
        self._check_translated_vectors(
            vectors,
            count=len(body["texts"]),
            dimensions=body.get("output_dimension"),
            encoding=encoding,
        )
        # Cohere returns no model identity, so the effective requested model is reported.
        return self._openai_response(
            model=body["model"],
            vectors=vectors,
            input_tokens=result.meta.billed_units.input_tokens,
        )


class RerankClient(BaseRerankClient):
    """The Cohere v2 Rerank wire implementation, shared by Cohere and vLLM."""

    DEFAULT_BASE_URL = "https://api.cohere.com/v2"
    REQUEST_MODEL = CohereRerankRequest
    PATH = "/rerank"

    async def native_response(self, body: dict[str, Any]) -> RerankResponse:
        # Molto merges `extra_body` itself, so the effective documents are known here.
        # `extra_body` is sent unchanged, as on the other native routes.
        body = {**body, **(self._extra_body or {})}
        result = RerankResponse.model_validate(await self._post(body))
        documents = body.get("documents")
        # A native body is validated upstream, as on the native embedding route.
        # Molto counts only an array of documents; JSON encodes a list or tuple as one.
        # Other native forms, such as vLLM multimodal content, are not counted.
        count = len(documents) if isinstance(documents, list | tuple) else None
        self._check_indices(result.results, count)
        return result


class CohereRerankClient(RerankClient):
    """Cohere's hosted v2 Rerank API."""

    REQUIRED_API_KEY = "COHERE_API_KEY"
