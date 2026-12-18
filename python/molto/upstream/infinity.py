"""Infinity upstream transports.

Embeddings reuse the shared OpenAI implementation, and rerank translates a Cohere v2 Rerank request.
"""

from typing import Any

from pydantic import TypeAdapter

from molto.types.exceptions import UnsupportedInput
from molto.types.rerank import (
    InfinityRerankRequest,
    InfinityRerankResult,
    RerankResponse,
    RerankResult,
)
from molto.upstream.base import BaseRerankClient
from molto.upstream.openai import EmbeddingsClient

_INFINITY_RESULTS = TypeAdapter(list[InfinityRerankResult])


class InfinityEmbeddingsClient(EmbeddingsClient):
    """Infinity embeddings using the shared Embeddings implementation."""

    REQUIRES_BASE_URL = True


class InfinityRerankClient(BaseRerankClient):
    """Infinity rerank, translated from a Cohere v2 Rerank request."""

    REQUEST_MODEL = InfinityRerankRequest
    REQUIRES_BASE_URL = True
    PATH = "/rerank"
    # Infinity also uses 413 for batch-size validation errors,
    # so only the recorded over-limit message identifies a context-length error.
    CONTEXT_LENGTH_PHRASE = "must have less than"

    async def response(self, request: InfinityRerankRequest) -> RerankResponse:
        self._check_translatable(request)
        # Infinity has no top-N field, so Molto keeps the first `top_n` of its sorted results.
        if request.top_n is not None and request.top_n < 1:
            raise UnsupportedInput("Infinity rerank requires a positive top_n.")
        body: dict[str, Any] = {
            "model": request.model,
            "query": request.query,
            "texts": request.documents,
        }
        body.update(self._extra_body or {})
        ranked = _INFINITY_RESULTS.validate_python(await self._post(body))
        scores = [item.score for item in ranked]
        # Slicing an unsorted list would keep documents that are not the best `top_n`.
        if scores != sorted(scores, reverse=True):
            raise ValueError("Infinity rerank results are not sorted by score.")
        results = [RerankResult(index=item.index, relevance_score=item.score) for item in ranked]
        # The whole list is checked before the slice, so a malformed tail is not hidden.
        self._check_indices(results, len(body["texts"]))
        # Infinity's response names no model, even on a multi-model deployment
        # where `model` selects the served model. Infinity also reports no usage.
        return self._translated_response(results[: request.top_n], count=len(body["texts"]))
