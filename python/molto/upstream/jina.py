"""Jina AI rerank upstream transport, translated from a Cohere v2 Rerank request."""

from typing import Any

from molto.types.rerank import JinaRerankRequest, JinaRerankResponse, RerankResponse
from molto.upstream.base import BaseRerankClient


class JinaRerankClient(BaseRerankClient):
    """The Jina AI Reranker API, translated from a Cohere v2 Rerank request."""

    DEFAULT_BASE_URL = "https://api.jina.ai/v1"
    REQUEST_MODEL = JinaRerankRequest
    REQUIRED_API_KEY = "JINA_API_KEY"
    PATH = "/rerank"
    # No CONTEXT_LENGTH_PHRASE: the recorded over-limit document was truncated, not rejected.

    async def response(self, request: JinaRerankRequest) -> RerankResponse:
        self._check_translatable(request)
        body: dict[str, Any] = {
            **request.model_dump(include={"model", "query", "documents", "top_n"}),
            # Jina returns every document's text by default, which Cohere v2 never does.
            "return_documents": False,
        }
        body.update(self._extra_body or {})
        result = JinaRerankResponse.model_validate(await self._post(body))
        return self._translated_response(
            result.results,
            count=len(body["documents"]),
            model=result.model,
            tokens=result.usage.total_tokens,
        )
