"""VoyageAI upstream transports.

Embeddings translate an OpenAI embeddings request, and rerank translates a Cohere v2 Rerank request.
"""

from typing import Any

from molto.types.embeddings import VoyageEmbeddingsCreateRequest, VoyageEmbeddingsResponse
from molto.types.openai_embeddings import OpenAIEmbeddingsResponse
from molto.types.rerank import RerankResponse, VoyageRerankRequest, VoyageRerankResponse
from molto.upstream.base import BaseEmbeddingsClient, BaseRerankClient


class VoyageAIEmbeddingsClient(BaseEmbeddingsClient):
    DEFAULT_BASE_URL = "https://api.voyageai.com/v1"
    REQUEST_MODEL = VoyageEmbeddingsCreateRequest
    REQUIRED_API_KEY = "VOYAGE_API_KEY"
    PATH = "/embeddings"
    CONTEXT_LENGTH_PHRASE = "does not fit"

    async def response(self, request: VoyageEmbeddingsCreateRequest) -> OpenAIEmbeddingsResponse:
        body: dict[str, Any] = {
            "model": request.model,
            "input": self._text_input(request),
            "output_dtype": "float",
            **request.model_dump(include={"input_type", "truncation"}),
        }
        if request.dimensions is not None:
            body["output_dimension"] = request.dimensions
        # Voyage uses an omitted/null encoding for JSON floats, not "float".
        if request.encoding_format == "base64":
            body["encoding_format"] = "base64"
        body.update(self._extra_body or {})
        result = VoyageEmbeddingsResponse.model_validate(await self._post(body))
        self._check_translated_vectors(
            result.data,
            count=1 if isinstance(body["input"], str) else len(body["input"]),
            dimensions=body.get("output_dimension"),
            encoding=body.get("encoding_format"),
        )
        return self._openai_response(
            model=result.model or body["model"],
            vectors=result.data,
            input_tokens=result.usage.total_tokens,
        )


class VoyageAIRerankClient(BaseRerankClient):
    """VoyageAI Rerank, translated from a Cohere v2 Rerank request."""

    DEFAULT_BASE_URL = "https://api.voyageai.com/v1"
    REQUEST_MODEL = VoyageRerankRequest
    REQUIRED_API_KEY = "VOYAGE_API_KEY"
    PATH = "/rerank"
    CONTEXT_LENGTH_PHRASE = "does not fit"

    async def response(self, request: VoyageRerankRequest) -> RerankResponse:
        self._check_translatable(request)
        body: dict[str, Any] = request.model_dump(
            include={"model", "query", "documents", "truncation"}
        )
        if request.top_n is not None:
            body["top_k"] = request.top_n
        body.update(self._extra_body or {})
        result = VoyageRerankResponse.model_validate(await self._post(body))
        return self._translated_response(
            result.data,
            count=len(body["documents"]),
            model=result.model,
            tokens=result.usage.total_tokens,
        )
