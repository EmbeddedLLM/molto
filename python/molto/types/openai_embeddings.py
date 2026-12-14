"""Validated requests and SDK-native results for OpenAI embeddings."""

from typing import Literal

from openai.types import CreateEmbeddingResponse
from pydantic import StrictInt, StrictStr

from molto.types.base import ExcludeNoneModel


class BaseEmbeddingsCreateRequest(ExcludeNoneModel):
    """The body parameters accepted by `AsyncOpenAI.embeddings.create`.

    Every embedding route accepts these fields. The route models are siblings, so that
    `isinstance` accepts a typed request only on its own route.
    """

    input: StrictStr | list[StrictStr] | list[StrictInt] | list[list[StrictInt]]
    model: StrictStr
    dimensions: StrictInt | None = None
    encoding_format: Literal["float", "base64"] | None = None
    user: StrictStr | None = None


class OpenAIEmbeddingsCreateRequest(BaseEmbeddingsCreateRequest):
    """An OpenAI embedding request for the native `embeddings` route."""


OpenAIEmbeddingsResponse = CreateEmbeddingResponse
