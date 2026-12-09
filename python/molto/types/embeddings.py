"""Translated embedding requests and validated upstream responses.

Task names and truncation controls remain protocol-specific because their
semantics are not interchangeable between providers.
"""

import base64
import binascii
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, StrictBool, StrictFloat, StrictInt, StrictStr

from molto.types.openai_embeddings import OpenAIEmbeddingsCreateRequest


class CohereEmbeddingsCreateRequest(OpenAIEmbeddingsCreateRequest):
    """An OpenAI embedding request with Cohere v2 Embed task controls."""

    input_type: Literal["search_query", "search_document", "classification", "clustering"]
    truncate: Literal["NONE", "START", "END"] | None = None


class VoyageEmbeddingsCreateRequest(OpenAIEmbeddingsCreateRequest):
    """An OpenAI embedding request with VoyageAI task controls."""

    input_type: Literal["query", "document"] | None = None
    truncation: StrictBool | None = None


def _float32_base64(value: str) -> str:
    try:
        raw = base64.b64decode(value, validate=True)
    except binascii.Error as error:
        raise ValueError("Invalid base64 embedding.") from error
    if len(raw) % 4:
        raise ValueError("Base64 embedding is not a float32 vector.")
    return value


class EmbeddingVector(BaseModel):
    """One dense vector: float values, or base64-encoded float32 values.

    Matrices, tensor objects, and sparse structures fail validation,
    so they are never flattened into one vector.
    """

    index: StrictInt
    embedding: list[StrictFloat] | Annotated[StrictStr, AfterValidator(_float32_base64)]


class _CohereBilledUnits(BaseModel):
    input_tokens: StrictInt


class _CohereMeta(BaseModel):
    billed_units: _CohereBilledUnits


class CohereEmbedResponse(BaseModel):
    """The Cohere v2 Embed fields that Molto maps; other fields are ignored."""

    embeddings: dict[str, Any]
    meta: _CohereMeta


class _VoyageUsage(BaseModel):
    total_tokens: StrictInt


class VoyageEmbeddingsResponse(BaseModel):
    """The VoyageAI embedding fields that Molto maps; other fields are ignored."""

    data: list[EmbeddingVector]
    model: StrictStr | None = None
    usage: _VoyageUsage
