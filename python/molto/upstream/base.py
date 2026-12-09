from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping
from contextlib import aclosing
from typing import Any, ClassVar, NoReturn

from httpx import URL, AsyncClient, Headers, Request
from openai import AsyncOpenAI, OpenAIError, omit
from pydantic import BaseModel

from molto.providers import ChatReasoningField, ClientCapabilities, ReasoningRepresentation
from molto.types.normalized import (
    ModelResponseStreamEvent,
    NormalizedRequest,
    Thinking,
    ThinkingDelta,
)


class BaseHTTPClient:
    """Request-scoped transport borrowing the facade's shared HTTP client."""

    DEFAULT_BASE_URL: str
    REQUEST_MODEL: type[BaseModel]
    REQUIRED_API_KEY: str | None = None
    REQUIRES_BASE_URL = False

    def __init__(
        self,
        http_client: AsyncClient,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
    ) -> None:
        if self.REQUIRES_BASE_URL and not base_url:
            raise ValueError(f"{type(self).__name__} requires an explicit base_url.")
        self._http_client = http_client
        self._api_key = api_key
        self._base_url = base_url
        self._extra_body = extra_body
        self._extra_headers = extra_headers
        self.response_headers = Headers()

    def _capture_response_headers(self, headers: Headers) -> None:
        self.response_headers.clear()
        self.response_headers.update(headers)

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

    def _make_sdk_client(self) -> AsyncOpenAI:
        # The OpenAI SDK reports a missing key itself, but always names OPENAI_API_KEY.
        # Molto keeps that message for OpenAI, matching the native SDK.
        # Other providers fail here first, so the message names their own variable.
        if self.REQUIRED_API_KEY not in (None, "OPENAI_API_KEY") and not self._api_key:
            raise OpenAIError(f"Missing credentials. Set {self.REQUIRED_API_KEY} or pass api_key.")
        return AsyncOpenAI(
            api_key=self._api_key,
            base_url=self._base_url or self.DEFAULT_BASE_URL,
            default_headers={
                # Preserve Molto's explicit credential boundary instead of merging
                # OpenAI account settings from the SDK's environment variables.
                "Authorization": f"Bearer {self._api_key}",
                "OpenAI-Organization": omit,
                "OpenAI-Project": omit,
            },
            http_client=self._http_client,
        )

    def _make_authentication_request(self, path: str) -> Request:
        # Only for missing SDK credentials, which fail before an HTTP request is sent.
        # The downstream SDK AuthenticationError requires a response with a request;
        # this unsent request supplies its intended URL for our synthetic 401 response.
        # HTTP and stream errors retain their real requests instead. Match SDK path
        # appending here, including custom base prefixes and trailing slashes.
        base_url = URL(self._base_url or self.DEFAULT_BASE_URL)
        raw_path = base_url.raw_path
        if not raw_path.endswith(b"/"):
            raw_path += b"/"
        return Request("POST", base_url.copy_with(raw_path=raw_path + path.encode()))


class BaseLLMClient[
    NativeRequestT: BaseModel,
    NativeEventT,
    NativeResponseT: BaseModel,
](BaseHTTPClient, ABC):
    """Conversational transport and normalized event lifecycle."""

    REQUEST_MODEL: type[NativeRequestT]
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
        chat_reasoning_field: ChatReasoningField | None = None,
        extra_content_namespace: str | None = None,
    ) -> None:
        super().__init__(
            http_client,
            api_key=api_key,
            base_url=base_url,
            extra_body=extra_body,
            extra_headers=extra_headers,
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
    def native_events(
        self, request: NativeRequestT | dict[str, Any]
    ) -> AsyncIterator[NativeEventT]:
        """Stream events using the provider's native protocol.

        Implementations must delegate failures to `_handle_error()` so the native
        path normalizes known errors to the same IR causes as `events()`.
        """
        raise NotImplementedError

    @abstractmethod
    async def native_response(self, request: NativeRequestT | dict[str, Any]) -> NativeResponseT:
        """Return a native response, delegating failures to `_handle_error()`."""
        raise NotImplementedError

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
    def _handle_error(self, error: Exception) -> NoReturn:
        """Translate or re-raise an error raised while streaming normalized events."""
        raise NotImplementedError
