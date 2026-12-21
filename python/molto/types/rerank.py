"""Rerank requests and responses in the Cohere v2 Rerank shape.

The public contract is Cohere v2 Rerank, because OpenAI has no rerank API.
Molto owns these models instead of aliasing the Cohere SDK, which is not a dependency.
They track the fields of `cohere==7.3.2` `AsyncClientV2.rerank` and `V2RerankResponse`.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictBool, StrictFloat, StrictInt, StrictStr

from molto.types.base import ExcludeNoneModel


class RerankRelevantSpans(ExcludeNoneModel):
    """Cohere's request for the document spans that contributed to each rank (Rerank v5+)."""

    mode: Literal["enabled", "disabled"]
    threshold: StrictFloat | None = None
    max_spans: StrictInt | None = None


class BaseRerankRequest(ExcludeNoneModel):
    """The Cohere v2 Rerank request fields.

    Documents are plain strings, as in Cohere v2.
    Structured and multimodal documents fail validation instead of being stringified.
    """

    model: StrictStr
    query: StrictStr
    documents: list[StrictStr]
    top_n: StrictInt | None = None
    max_tokens_per_doc: StrictInt | None = None
    relevant_spans: RerankRelevantSpans | None = None
    priority: StrictInt | None = None


class CohereRerankRequest(BaseRerankRequest):
    """A request for the native Cohere v2 Rerank protocol."""


class VoyageRerankRequest(BaseRerankRequest):
    """A Cohere v2 Rerank request with VoyageAI's truncation control."""

    truncation: StrictBool | None = None


class JinaRerankRequest(BaseRerankRequest):
    """A Cohere v2 Rerank request for the Jina AI Reranker API."""


class InfinityRerankRequest(BaseRerankRequest):
    """A Cohere v2 Rerank request for the Infinity rerank API."""


class _OpenModel(BaseModel):
    # Unmodeled fields are kept, as in the Cohere SDK models,
    # so that native provider extensions survive validation.
    model_config = ConfigDict(extra="allow")


class RerankBilledUnits(_OpenModel):
    search_units: float | None = None
    input_tokens: float | None = None


class RerankMeta(_OpenModel):
    billed_units: RerankBilledUnits | None = None


class RerankResult(_OpenModel):
    """One ranked document, identified by its index in the request's `documents`."""

    index: StrictInt
    relevance_score: StrictFloat


class RerankResponse(_OpenModel):
    """The Cohere v2 Rerank response. Results keep the upstream order."""

    id: StrictStr | None = None
    results: list[RerankResult]
    meta: RerankMeta | None = None


class _ProviderUsage(BaseModel):
    total_tokens: StrictInt


class VoyageRerankResponse(BaseModel):
    """The VoyageAI rerank fields that Molto maps; other fields are ignored."""

    data: list[RerankResult]
    model: StrictStr | None = None
    usage: _ProviderUsage


class JinaRerankResponse(BaseModel):
    """The Jina AI rerank fields that Molto maps; other fields are ignored."""

    results: list[RerankResult]
    model: StrictStr | None = None
    usage: _ProviderUsage


class InfinityRerankResult(BaseModel):
    """One Infinity rerank result; other fields are ignored."""

    index: StrictInt
    score: StrictFloat
