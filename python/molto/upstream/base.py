import base64
import os
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from contextlib import aclosing
from typing import Any, ClassVar, NoReturn, cast

from anthropic import AsyncAnthropic
from anthropic import AsyncStream as AnthropicAsyncStream
from httpx import URL, AsyncClient, Headers, Request, Response
from openai import DEFAULT_MAX_RETRIES, APIStatusError, AsyncOpenAI, OpenAIError, omit
from openai import AsyncStream as OpenAIAsyncStream
from openai import AuthenticationError as OpenAIAuthenticationError
from openai import NotFoundError as OpenAINotFoundError
from openai.types import Embedding
from openai.types.create_embedding_response import Usage
from pydantic import BaseModel

from molto.providers import ChatReasoningField, ClientCapabilities, ReasoningRepresentation
from molto.types.embeddings import EmbeddingVector
from molto.types.exceptions import (
    AuthenticationError,
    ContextLengthExceededError,
    ModelNotFoundError,
    ResourceNotFoundError,
    UnsupportedInput,
)
from molto.types.normalized import (
    ModelResponseStreamEvent,
    NormalizedRequest,
    Thinking,
    ThinkingDelta,
)
from molto.types.openai_embeddings import (
    BaseEmbeddingsCreateRequest,
    OpenAIEmbeddingsResponse,
)
from molto.types.rerank import (
    BaseRerankRequest,
    RerankBilledUnits,
    RerankMeta,
    RerankResponse,
    RerankResult,
)


class BaseHTTPClient:
    """Request-scoped transport borrowing the facade's shared HTTP client."""

    # Only the client of a hosted provider sets a URL, never the protocol client it inherits from.
    # Another provider's client would otherwise inherit that URL,
    # and send its prompts and API key to the wrong company.
    DEFAULT_BASE_URL: str | None = None
    PATH: str
    REQUEST_MODEL: type[BaseModel]
    REQUIRED_API_KEY: str | None = None

    def __init__(
        self,
        http_client: AsyncClient,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> None:
        self._http_client = http_client
        self._api_key = api_key
        self.base_url = self.resolve_base_url(base_url)
        self._extra_body = extra_body
        self._extra_headers = extra_headers
        self._max_retries = max_retries
        self.response_headers = Headers()

    @classmethod
    def resolve_base_url(cls, base_url: str | None) -> str:
        """Return the HTTP destination for `base_url`, defaulting to the client's native URL."""
        destination = base_url or cls.DEFAULT_BASE_URL
        if not destination:
            raise ValueError(f"{cls.__name__} requires an explicit base_url.")
        return destination

    @staticmethod
    def _omit_custom_headers[T](variable: str, names: tuple[str, ...], omit: T) -> dict[str, T]:
        # Both SDKs first merge environment headers by exact spelling. A case
        # variant can survive a canonical override, so omit every matching name.
        headers = {}
        for line in os.getenv(variable, "").split("\n"):
            name = line.partition(":")[0].strip()
            if name.lower() in names:
                headers[name] = omit
        return headers

    def _request_kwargs(self, request: BaseModel | dict[str, Any]) -> dict[str, Any]:
        """Separate JSON body extensions from the SDK's named body arguments."""
        body = request.model_dump() if isinstance(request, BaseModel) else request
        # Request model fields track SDK body parameters, excluding transport
        # options. Body keys such as extra_headers must remain JSON properties.
        body_fields = self.REQUEST_MODEL.model_fields
        parameters = {key: value for key, value in body.items() if key in body_fields}
        extensions = {key: value for key, value in body.items() if key not in body_fields}
        return {
            **parameters,
            "extra_body": {**extensions, **(self._extra_body or {})} or None,
            "extra_headers": self._extra_headers,
        }

    def _require_api_key(self, sdk_error_type: type[Exception]) -> str:
        """Return the selected key or raise Molto's AuthenticationError with an SDK cause."""
        # Both SDKs can accept unrelated environment credentials even with an empty
        # key. Reject it before construction so the request cannot reach HTTP.
        if self._api_key:
            return self._api_key
        if self.REQUIRED_API_KEY:
            message = f"Missing credentials. Set {self.REQUIRED_API_KEY} or pass api_key."
        else:
            message = "Missing credentials. Pass api_key."

        # No request was sent. The adapter needs the intended URL for the synthetic
        # 401, including any path prefix and trailing slashes preserved by the SDK.
        base_url = URL(self.base_url)
        raw_path = base_url.raw_path
        if not raw_path.endswith(b"/"):
            raw_path += b"/"
        url = base_url.copy_with(raw_path=raw_path + self.PATH.lstrip("/").encode())
        raise AuthenticationError(
            message, response=None, body=None, request=Request("POST", url)
        ) from sdk_error_type(message)


class BaseOpenAISDKClient(BaseHTTPClient):
    """OpenAI SDK transport for Responses, Chat Completions, embeddings, and rerank."""

    # Some providers send no `context_length_exceeded` code for an input over the context limit.
    # A phrase from a recorded error message identifies it, as on Anthropic Messages.
    # The phrase is matched against the whole body because openai 3.x builds
    # `error.message` only from an `error.message` or `message` field,
    # which Voyage AI's `detail` and Infinity's string `error` are not.
    # If the provider changes the wording, the error keeps no normalized cause.
    CONTEXT_LENGTH_PHRASE: ClassVar[str | None] = None

    def _make_sdk_client(self) -> AsyncOpenAI:
        api_key = self._require_api_key(OpenAIError)
        omitted = self._omit_custom_headers(
            "OPENAI_CUSTOM_HEADERS", ("openai-organization", "openai-project"), omit
        )
        return AsyncOpenAI(
            api_key=api_key,
            base_url=self.base_url,
            default_headers={
                # Only the coordinator's request headers may select an OpenAI account.
                **omitted,
                "Authorization": f"Bearer {api_key}",
                "OpenAI-Organization": omit,
                "OpenAI-Project": omit,
            },
            http_client=self._http_client,
            max_retries=self._max_retries,
        )

    def _handle_error(self, error: Exception, *, response: Response | None = None) -> NoReturn:
        if isinstance(error, APIStatusError):
            error_type = None
            phrase = self.CONTEXT_LENGTH_PHRASE
            if error.code == "context_length_exceeded" or (
                phrase is not None and phrase in str(error.body)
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


class BaseLLMClient[
    NativeRequestT: BaseModel,
    NativeEventT,
    NativeResponseT: BaseModel,
](BaseHTTPClient, ABC):
    """Conversational transport and normalized event lifecycle."""

    REQUEST_MODEL: type[NativeRequestT]
    PROTOCOL_NAME: ClassVar[str]
    # How unlabeled Chat or Messages reasoning text from this client's models is
    # classified. `None` classifies by model name, for hosts with mixed model families.
    THINKING: ClassVar[ReasoningRepresentation | None]
    # Chat wire defaults. They apply to a Chat upstream request and also to
    # translated Chat output, whichever client serves the call.
    REASONING_FIELD: ClassVar[ChatReasoningField] = "reasoning_content"
    EXTRA_CONTENT_NAMESPACE: ClassVar[str | None] = None

    @classmethod
    def _build_capabilities(
        cls,
        *,
        chat_reasoning_field: ChatReasoningField | None = None,
        extra_content_namespace: str | None = None,
    ) -> ClientCapabilities:
        """Combine this client's declared defaults with the caller's overrides."""
        return ClientCapabilities(
            thinking=cls.THINKING,
            chat_reasoning_field=chat_reasoning_field or cls.REASONING_FIELD,
            extra_content_namespace=extra_content_namespace or cls.EXTRA_CONTENT_NAMESPACE,
        )

    def __init__(
        self,
        http_client: AsyncClient,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        max_retries: int = DEFAULT_MAX_RETRIES,
        chat_reasoning_field: ChatReasoningField | None = None,
        extra_content_namespace: str | None = None,
    ) -> None:
        super().__init__(
            http_client,
            api_key=api_key,
            base_url=base_url,
            extra_body=extra_body,
            extra_headers=extra_headers,
            max_retries=max_retries,
        )
        self._capabilities = self._build_capabilities(
            chat_reasoning_field=chat_reasoning_field,
            extra_content_namespace=extra_content_namespace,
        )

    @property
    def capabilities(self) -> ClientCapabilities:
        """The translation settings this client resolved for the call."""
        return self._capabilities

    def _classify_thinking(
        self, text: str, *, model: str | None, signature: str | None = None
    ) -> Thinking:
        """Place a protocol's ambiguous reasoning text in the model's representation.

        Chat Completions `reasoning_content` and Messages `thinking_delta` do not
        say whether their text is raw reasoning or a summary; the client's
        capabilities classify it. Responses labels its reasoning events
        explicitly and never uses this helper.
        """
        raw = self._capabilities.reasoning_representation(model) == "raw"
        return Thinking(
            content=text if raw else "",
            summary="" if raw else text,
            signature=signature or None,
        )

    def _classify_thinking_delta(self, text: str, *, model: str | None) -> ThinkingDelta:
        """Classify one ambiguous reasoning text chunk as a normalized delta."""
        raw = self._capabilities.reasoning_representation(model) == "raw"
        return ThinkingDelta(
            content_delta=text if raw else None,
            summary_delta=None if raw else text,
        )

    @abstractmethod
    def _make_sdk_client(self) -> AsyncOpenAI | AsyncAnthropic:
        """Build the protocol's SDK wrapper using the shared HTTP client."""
        raise NotImplementedError

    @abstractmethod
    async def _send_native_request(
        self, request: NativeRequestT | dict[str, Any]
    ) -> NativeResponseT | OpenAIAsyncStream[NativeEventT] | AnthropicAsyncStream[NativeEventT]:
        """Call the SDK resource, checking credentials before preparing request arguments."""
        raise NotImplementedError

    async def native_events(
        self, request: NativeRequestT | dict[str, Any]
    ) -> AsyncIterator[NativeEventT]:
        """Yield SDK events and close the stream when iteration ends."""
        response = None
        try:
            stream = await self._send_native_request(request)
            if not isinstance(stream, OpenAIAsyncStream | AnthropicAsyncStream):
                raise TypeError(f"{self.PROTOCOL_NAME} request did not return a stream.")
            # OpenAI annotates this as httpx2, but both SDKs use our injected httpx client.
            response = cast(Response, stream.response)
            # The coordinator already holds this Headers instance when it prefetches the stream.
            self.response_headers.clear()
            self.response_headers.update(response.headers)
            async with stream:
                async for event in stream:
                    yield event
        except Exception as error:
            self._handle_error(error, response=response)

    async def native_response(self, request: NativeRequestT | dict[str, Any]) -> NativeResponseT:
        """Return the SDK's non-streaming response."""
        try:
            response = await self._send_native_request(request)
            if isinstance(response, OpenAIAsyncStream | AnthropicAsyncStream):
                raise TypeError(
                    f"{self.PROTOCOL_NAME} request did not return a non-streaming response."
                )
            return response
        except Exception as error:
            self._handle_error(error)

    async def events(self, request: NormalizedRequest) -> AsyncIterator[ModelResponseStreamEvent]:
        """Stream provider events translated to normalized events with error handling."""
        try:
            async with aclosing(self._events(request)) as events:
                async for event in events:
                    yield event
        except Exception as error:
            self._handle_error(error)

    @abstractmethod
    def _events(self, request: NormalizedRequest) -> AsyncIterator[ModelResponseStreamEvent]:
        """Stream provider events translated to normalized events."""
        raise NotImplementedError

    @abstractmethod
    def _handle_error(self, error: Exception, *, response: Response | None = None) -> NoReturn:
        """Normalize known failures, retaining the HTTP response for in-stream errors."""
        raise NotImplementedError


class BasePostClient(BaseOpenAISDKClient):
    """Shared transport for embedding and rerank requests with a single JSON response."""

    async def _post(self, body: dict[str, Any]) -> Any:
        """Send one JSON request and return the parsed JSON body for the caller to validate.

        The body may be any JSON value, such as Infinity's bare rerank array.
        """
        try:
            return await self._make_sdk_client().post(
                self.PATH,
                body=body,
                cast_to=object,
                options={"headers": self._extra_headers or {}},
            )
        except Exception as error:
            self._handle_error(error)


class BaseRerankClient(BasePostClient):
    """Rerank output checks."""

    @staticmethod
    def _check_indices(results: list[RerankResult], document_count: int | None) -> None:
        """Reject duplicate or out-of-range indices, which would score the wrong document.

        `None` means Molto cannot count the documents, so only the upper bound is skipped.
        """
        indices = [item.index for item in results]
        limit = float("inf") if document_count is None else document_count
        if len(set(indices)) != len(indices) or not all(0 <= index < limit for index in indices):
            raise ValueError("Rerank response indices do not match the requested documents.")

    @staticmethod
    def _check_translatable(request: BaseRerankRequest) -> None:
        """Reject Cohere-only controls, which another provider would silently ignore."""
        for name in ("max_tokens_per_doc", "relevant_spans", "priority"):
            if getattr(request, name) is not None:
                raise UnsupportedInput(f"{name} has no equivalent on this rerank route.")

    def _translated_response(
        self,
        results: list[RerankResult],
        *,
        count: int,
        model: str | None = None,
        tokens: int | None = None,
    ) -> RerankResponse:
        """Build the Cohere v2 result from a translated provider's ranked results and usage.

        The provider's token count is billed input, so it becomes `billed_units.input_tokens`.
        A provider that reports no usage gets no `meta`.
        The `model` is returned as an extension, as on the native vLLM route,
        unless it is `None` because the provider does not identify its model.
        """
        self._check_indices(results, count)
        # Only the fields the provider reported are set, as when parsing a native response.
        fields: dict[str, Any] = {"results": results}
        if tokens is not None:
            fields["meta"] = RerankMeta(billed_units=RerankBilledUnits(input_tokens=tokens))
        if model is not None:
            fields["model"] = model
        return RerankResponse(**fields)


class BaseEmbeddingsClient(BasePostClient):
    """Embedding output checks and the translated OpenAI embedding response."""

    @staticmethod
    def _check_indices(vectors: list[EmbeddingVector], count: int) -> None:
        """Reject duplicate or missing indices, which would associate vectors with the wrong input."""
        if sorted(item.index for item in vectors) != list(range(count)):
            raise ValueError("Embedding response indices do not match the requested inputs.")

    @classmethod
    def _check_translated_vectors(
        cls,
        vectors: list[EmbeddingVector],
        *,
        count: int,
        dimensions: int | None,
        encoding: str | None,
    ) -> None:
        """Check that a translated result answers the wire request that Molto sent."""
        cls._check_indices(vectors, count)
        for item in vectors:
            encoded = isinstance(item.embedding, str)
            if encoded != (encoding == "base64"):
                raise ValueError("Embedding output does not match the requested encoding.")
            size = len(base64.b64decode(item.embedding)) // 4 if encoded else len(item.embedding)
            if dimensions is not None and size != dimensions:
                raise ValueError("Embedding output dimensions do not match the request.")

    @staticmethod
    def _text_input(request: BaseEmbeddingsCreateRequest) -> str | list[str]:
        value = request.input
        if not isinstance(value, str) and not (
            isinstance(value, list) and all(isinstance(item, str) for item in value)
        ):
            raise UnsupportedInput("This embedding protocol accepts text, not token IDs.")
        if request.user is not None:
            raise UnsupportedInput(
                "This embedding protocol cannot preserve the OpenAI user field."
            )
        return value

    @staticmethod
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
