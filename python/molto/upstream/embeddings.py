"""Native OpenAI transport and text-only Cohere/Voyage embedding protocols."""

import base64
from typing import Any, ClassVar, NoReturn

from openai import APIStatusError, AsyncOpenAI, OpenAIError
from openai import AuthenticationError as OpenAIAuthenticationError
from openai import BadRequestError as OpenAIBadRequestError
from openai import NotFoundError as OpenAINotFoundError
from openai.types import Embedding
from openai.types.create_embedding_response import Usage

from molto.types.embeddings import (
    CohereEmbeddingsCreateRequest,
    CohereEmbedResponse,
    EmbeddingVector,
    VoyageEmbeddingsCreateRequest,
    VoyageEmbeddingsResponse,
)
from molto.types.exceptions import (
    AuthenticationError,
    ContextLengthExceededError,
    ModelNotFoundError,
    ResourceNotFoundError,
    UnsupportedInput,
)
from molto.types.openai_embeddings import (
    OpenAIEmbeddingsCreateRequest,
    OpenAIEmbeddingsResponse,
)
from molto.upstream.base import BaseHTTPClient


def _check_indices(vectors: list[EmbeddingVector], count: int) -> None:
    """Reject duplicate or missing indices, which would associate vectors with the wrong input."""
    if sorted(item.index for item in vectors) != list(range(count)):
        raise ValueError("Embedding response indices do not match the requested inputs.")


def _check_translated_vectors(
    vectors: list[EmbeddingVector], *, count: int, dimensions: int | None, encoding: str | None
) -> None:
    """Check that a translated result answers the wire request that Molto sent."""
    _check_indices(vectors, count)
    for item in vectors:
        encoded = isinstance(item.embedding, str)
        if encoded != (encoding == "base64"):
            raise ValueError("Embedding output does not match the requested encoding.")
        size = len(base64.b64decode(item.embedding)) // 4 if encoded else len(item.embedding)
        if dimensions is not None and size != dimensions:
            raise ValueError("Embedding output dimensions do not match the request.")


def _openai_response(
    *, model: str, vectors: list[EmbeddingVector], input_tokens: int
) -> OpenAIEmbeddingsResponse:
    """Express a translated embedding result as the OpenAI SDK response.

    An embedding request has no output tokens, so the provider's input token count
    is both `prompt_tokens` and `total_tokens`.
    `model_construct` matches the SDK's own parsing, which keeps base64 strings
    that the `list[float]` annotation of `Embedding.embedding` does not describe.
    """
    return OpenAIEmbeddingsResponse.model_construct(
        object="list",
        model=model,
        data=[
            Embedding.model_construct(
                object="embedding", index=item.index, embedding=item.embedding
            )
            for item in vectors
        ],
        usage=Usage(prompt_tokens=input_tokens, total_tokens=input_tokens),
    )


class _EmbeddingsHTTPClient(BaseHTTPClient):
    PATH: str
    # Cohere and VoyageAI send no error code for an input over the context limit.
    # A phrase from a recorded 400 message identifies it, as on Anthropic Messages.
    # If the provider changes the wording, the error stays a plain `BadRequestError`.
    CONTEXT_LENGTH_PHRASE: ClassVar[str | None] = None

    def _sdk_client(self) -> AsyncOpenAI:
        if not self._api_key:
            error = OpenAIError("Missing credentials. Supply an embedding provider API key.")
            raise AuthenticationError(
                str(error),
                response=None,
                body=None,
                request=self._make_authentication_request(self.PATH.lstrip("/")),
            ) from error
        return self._make_sdk_client()

    def _handle_error(self, error: Exception) -> NoReturn:
        if isinstance(error, APIStatusError):
            error_type = None
            phrase = self.CONTEXT_LENGTH_PHRASE
            if error.code == "context_length_exceeded" or (
                phrase is not None
                and isinstance(error, OpenAIBadRequestError)
                and phrase in error.message
            ):
                error_type = ContextLengthExceededError
            elif error.code == "model_not_found":
                error_type = ModelNotFoundError
            elif isinstance(error, OpenAIAuthenticationError):
                error_type = AuthenticationError
            elif isinstance(error, OpenAINotFoundError):
                error_type = ResourceNotFoundError
            if error_type is not None:
                raise error_type(
                    error.message, response=error.response, body=error.body
                ) from error
        raise error

    async def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        try:
            return await self._sdk_client().post(
                self.PATH,
                body=body,
                cast_to=dict[str, Any],
                options={"headers": self._extra_headers or {}},
            )
        except Exception as error:
            self._handle_error(error)


class EmbeddingsClient(_EmbeddingsHTTPClient):
    """Shared OpenAI-compatible Embeddings transport.

    Every `embeddings` provider client inherits this implementation. It reuses
    the SDK's omitted-encoding decoder and native response models.
    """

    DEFAULT_BASE_URL = "https://api.openai.com/v1"
    REQUEST_MODEL = OpenAIEmbeddingsCreateRequest
    PATH = "/embeddings"

    async def native_response(self, body: dict[str, Any]) -> OpenAIEmbeddingsResponse:
        try:
            response = await self._sdk_client().embeddings.create(**self._request_kwargs(body))
        except Exception as error:
            self._handle_error(error)
        # Native passthrough does not validate the request, and `extra_body` may replace
        # its input or dimensions, so only the response itself is checked.
        # The SDK builds its models without validation. Each item must still be
        # one dense vector with a distinct index, so that no input is misassociated.
        vectors = [
            EmbeddingVector(index=item.index, embedding=item.embedding) for item in response.data
        ]
        _check_indices(vectors, len(vectors))
        return response


class OpenAIEmbeddingsClient(EmbeddingsClient):
    """OpenAI's own Embeddings API."""

    REQUIRED_API_KEY = "OPENAI_API_KEY"


class InfinityEmbeddingsClient(EmbeddingsClient):
    """Infinity embeddings using the shared Embeddings implementation."""

    REQUIRES_BASE_URL = True


class VLLMEmbeddingsClient(EmbeddingsClient):
    """vLLM embeddings using the shared Embeddings implementation."""

    REQUIRES_BASE_URL = True


def _text_input(request: OpenAIEmbeddingsCreateRequest) -> str | list[str]:
    value = request.input
    if not isinstance(value, str) and not (
        isinstance(value, list) and all(isinstance(item, str) for item in value)
    ):
        raise UnsupportedInput("This embedding protocol accepts text, not token IDs.")
    if request.user is not None:
        raise UnsupportedInput("This embedding protocol cannot preserve the OpenAI user field.")
    return value


class CohereEmbeddingsClient(_EmbeddingsHTTPClient):
    DEFAULT_BASE_URL = "https://api.cohere.com/v2"
    REQUEST_MODEL = CohereEmbeddingsCreateRequest
    REQUIRED_API_KEY = "COHERE_API_KEY"
    PATH = "/embed"
    CONTEXT_LENGTH_PHRASE = "is too long. Max tokens per text"

    async def response(self, request: CohereEmbeddingsCreateRequest) -> OpenAIEmbeddingsResponse:
        value = _text_input(request)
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
        _check_translated_vectors(
            vectors,
            count=len(body["texts"]),
            dimensions=body.get("output_dimension"),
            encoding=encoding,
        )
        # Cohere returns no model identity, so the effective requested model is reported.
        return _openai_response(
            model=body["model"],
            vectors=vectors,
            input_tokens=result.meta.billed_units.input_tokens,
        )


class VoyageAIEmbeddingsClient(_EmbeddingsHTTPClient):
    DEFAULT_BASE_URL = "https://api.voyageai.com/v1"
    REQUEST_MODEL = VoyageEmbeddingsCreateRequest
    REQUIRED_API_KEY = "VOYAGE_API_KEY"
    PATH = "/embeddings"
    CONTEXT_LENGTH_PHRASE = "does not fit into the model's context window"

    async def response(self, request: VoyageEmbeddingsCreateRequest) -> OpenAIEmbeddingsResponse:
        body: dict[str, Any] = {
            "model": request.model,
            "input": _text_input(request),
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
        _check_translated_vectors(
            result.data,
            count=1 if isinstance(body["input"], str) else len(body["input"]),
            dimensions=body.get("output_dimension"),
            encoding=body.get("encoding_format"),
        )
        return _openai_response(
            model=result.model or body["model"],
            vectors=result.data,
            input_tokens=result.usage.total_tokens,
        )
