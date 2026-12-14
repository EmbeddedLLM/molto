"""VoyageAI embeddings upstream transport, translated from an OpenAI embeddings request."""

from typing import Any

from molto.types.embeddings import VoyageEmbeddingsCreateRequest, VoyageEmbeddingsResponse
from molto.types.openai_embeddings import OpenAIEmbeddingsResponse
from molto.upstream.base import BaseEmbeddingsClient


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
