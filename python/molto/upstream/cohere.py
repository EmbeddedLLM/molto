"""Cohere v2 Embed upstream transport, translated from an OpenAI embeddings request."""

from typing import Any

from molto.types.embeddings import (
    CohereEmbeddingsCreateRequest,
    CohereEmbedResponse,
    EmbeddingVector,
)
from molto.types.openai_embeddings import OpenAIEmbeddingsResponse
from molto.upstream.base import BaseEmbeddingsClient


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
