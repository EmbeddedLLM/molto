from collections.abc import AsyncIterator, Mapping
from typing import Any, Self, get_args

from httpx import AsyncClient, Headers

from molto.adapters.anthropic import AnthropicMessagesAdapter, CitationPolicy
from molto.adapters.openai import (
    OpenAIChatCompletionsAdapter,
    OpenAIResponsesAdapter,
    _raise_openai_error,
)
from molto.configs import ENV_CONFIG
from molto.providers import (
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_PROVIDER_BY_ENDPOINT,
    ChatReasoningField,
    ClientCapabilities,
    EmbeddingEndpoint,
    EmbeddingProvider,
    Endpoint,
    Provider,
)
from molto.types.anthropic_messages import (
    AnthropicMessagesCreateRequest,
    AnthropicMessagesResponse,
    AnthropicMessagesStreamEvent,
)
from molto.types.embeddings import CohereEmbeddingOptions, VoyageEmbeddingOptions
from molto.types.exceptions import UnsupportedInput
from molto.types.openai_chat_completions import (
    OpenAIChatCompletionsCreateRequest,
    OpenAIChatCompletionsResponse,
    OpenAIChatCompletionsStreamChunk,
)
from molto.types.openai_embeddings import (
    OpenAIEmbeddingsCreateRequest,
    OpenAIEmbeddingsResponse,
)
from molto.types.openai_responses import (
    OpenAIResponsesCreateRequest,
    OpenAIResponsesResponse,
    OpenAIResponsesStreamEvent,
)
from molto.upstream.base import BaseClient, BaseHTTPClient
from molto.upstream.registry import CLIENTS, EMBEDDING_CLIENTS
from molto.utils.io import request_to_dict

VLLM_DUMMY_API_KEY = "EMPTY"

_CREDENTIAL_HEADERS = frozenset(
    {
        "anthropic-api-key",
        "api-key",
        "authorization",
        "cookie",
        "openai-organization",
        "openai-project",
        "proxy-authorization",
        "x-api-key",
        "x-oai-attestation",
        "x-openai-api-key",
    }
)
_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
_INGRESS_TRANSPORT_HEADERS = frozenset(
    {
        "accept",
        "accept-encoding",
        "content-encoding",
        "content-length",
        "content-type",
        "expect",
        "forwarded",
        "host",
        "proxy-connection",
        "via",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-port",
        "x-forwarded-proto",
        "x-real-ip",
    }
)


def _upstream_headers(extra_headers: Mapping[str, str] | None) -> dict[str, str] | None:
    """Remove client credentials and connection-specific headers before forwarding."""
    if extra_headers is None:
        return None
    headers = Headers(extra_headers)
    connection_headers = {
        name.strip().lower()
        for value in headers.get_list("connection")
        for name in value.split(",")
        if name.strip()
    }
    excluded = (
        _CREDENTIAL_HEADERS | _HOP_BY_HOP_HEADERS | _INGRESS_TRANSPORT_HEADERS | connection_headers
    )
    return {name: value for name, value in headers.items() if name.lower() not in excluded}


class MoltoStream[EventT](AsyncIterator[EventT]):
    """Replay prefetched events and manage the source stream lifecycle."""

    def __init__(
        self,
        events: list[EventT],
        stream: AsyncIterator[EventT],
        response_headers: Headers,
    ) -> None:
        self._events = events
        self._stream = stream
        self._closed = False
        self.response_headers = Headers(response_headers)

    def __aiter__(self) -> AsyncIterator[EventT]:
        return self

    async def __anext__(self) -> EventT:
        if self._closed:
            raise StopAsyncIteration
        if self._events:
            return self._events.pop()
        return await anext(self._stream)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._events.clear()
        close = getattr(self._stream, "aclose", None)
        if close is not None:
            await close()


async def _prefetch_stream[EventT](
    stream: AsyncIterator[EventT], response_headers: Headers
) -> MoltoStream[EventT]:
    """Start a stream now so setup failures are raised by the coordinator await."""
    try:
        first_event = await anext(stream)
    except StopAsyncIteration:
        return MoltoStream([], stream, response_headers)
    return MoltoStream([first_event], stream, response_headers)


class Molto:
    def __init__(
        self,
        http_client: AsyncClient | None = None,
    ) -> None:
        self._http_client = http_client or AsyncClient()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http_client.aclose()

    async def embeddings(
        self,
        body: OpenAIEmbeddingsCreateRequest | dict[str, Any],
        endpoint: EmbeddingEndpoint = "embeddings",
        provider: EmbeddingProvider | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        *,
        options: CohereEmbeddingOptions | VoyageEmbeddingOptions | None = None,
    ) -> OpenAIEmbeddingsResponse:
        """Create dense embeddings with an OpenAI-shaped request and result.

        `endpoint` selects the wire protocol independently of `provider` and
        `base_url`. Cohere and Voyage task/truncation controls use their typed
        `options`; native provider metadata is retained in `provider_metadata`.
        Unknown token usage is `None`, never an invented zero. See
        `docs/provider-embeddings.md` for supported forms and evidence limits.
        """
        request = OpenAIEmbeddingsCreateRequest.model_validate(body)
        if endpoint not in DEFAULT_EMBEDDING_PROVIDER:
            raise UnsupportedInput(f"Unsupported embedding endpoint: {endpoint!r}.")
        resolved_provider = provider or DEFAULT_EMBEDDING_PROVIDER[endpoint]
        if (resolved_provider, endpoint) not in EMBEDDING_CLIENTS:
            raise UnsupportedInput(
                f"Provider {resolved_provider!r} does not support embedding endpoint {endpoint!r}."
            )
        client_type = EMBEDDING_CLIENTS[resolved_provider, endpoint]
        upstream = client_type(
            self._http_client,
            api_key=self._resolve_api_key(client_type, resolved_provider, api_key),
            base_url=base_url,
            extra_body=extra_body,
            extra_headers=_upstream_headers(extra_headers),
        )
        try:
            if endpoint == "embeddings":
                if options is not None:
                    raise UnsupportedInput(
                        "Native embedding options require their matching endpoint."
                    )
                return await upstream.native_response(request)
            if endpoint == "cohere/embed":
                if options is not None and not isinstance(options, CohereEmbeddingOptions):
                    raise UnsupportedInput("Cohere embeddings require CohereEmbeddingOptions.")
            else:
                if options is not None and not isinstance(options, VoyageEmbeddingOptions):
                    raise UnsupportedInput("Voyage embeddings require VoyageEmbeddingOptions.")
            return await upstream.response(request, options)
        except Exception as error:
            _raise_openai_error(error)

    @staticmethod
    def _resolve_api_key(
        client_type: type[BaseHTTPClient],
        provider: Provider | EmbeddingProvider,
        api_key: str | None,
    ) -> str | None:
        if api_key is not None:
            return api_key
        if client_type.REQUIRED_API_KEY:
            return getattr(ENV_CONFIG, client_type.REQUIRED_API_KEY.lower()).get_secret_value()
        if provider == "openai":
            return ENV_CONFIG.openai_api_key_plain
        if provider == "anthropic":
            return ENV_CONFIG.anthropic_api_key_plain
        if provider == "cohere":
            return ENV_CONFIG.cohere_api_key_plain
        if provider == "voyageai":
            return ENV_CONFIG.voyage_api_key_plain
        if provider in {"vllm", "infinity"}:
            return VLLM_DUMMY_API_KEY
        return None

    @staticmethod
    def _resolve_provider(endpoint: Endpoint, provider: Provider | None) -> Provider:
        # Validate the endpoint before any adapter normalization so an unknown
        # endpoint cannot surface as an unrelated translation error.
        if endpoint not in DEFAULT_PROVIDER_BY_ENDPOINT:
            raise ValueError(f"Unsupported endpoint: {endpoint!r}.")
        if provider is not None and provider not in get_args(Provider):
            raise ValueError(f"Unsupported provider: {provider!r}.")
        resolved_provider = provider or DEFAULT_PROVIDER_BY_ENDPOINT[endpoint]
        return resolved_provider

    def _upstream_client(
        self,
        endpoint: Endpoint,
        provider: Provider,
        *,
        chat_reasoning_field: ChatReasoningField | None = None,
        extra_content_namespace: str | None = None,
        api_key: str | None,
        base_url: str | None,
        extra_body: Mapping[str, Any] | None,
        extra_headers: Mapping[str, str] | None,
    ) -> tuple[BaseClient, ClientCapabilities]:
        """Select a registered client and resolve its translation capabilities."""
        client_type = CLIENTS.get((provider, endpoint))
        if client_type is None:
            raise ValueError(
                f"Unsupported upstream endpoint {endpoint!r} for provider {provider!r}."
            )
        if chat_reasoning_field is not None and chat_reasoning_field not in get_args(
            ChatReasoningField
        ):
            raise ValueError("chat_reasoning_field must be 'reasoning' or 'reasoning_content'.")
        if extra_content_namespace is not None and not extra_content_namespace.strip():
            raise ValueError("extra_content_namespace must be a nonempty namespace.")
        upstream = client_type(
            self._http_client,
            api_key=self._resolve_api_key(client_type, provider, api_key),
            base_url=base_url,
            extra_body=extra_body,
            extra_headers=_upstream_headers(extra_headers),
            chat_reasoning_field=chat_reasoning_field,
            extra_content_namespace=extra_content_namespace,
        )
        return upstream, upstream.capabilities

    async def responses(
        self,
        body: OpenAIResponsesCreateRequest | dict[str, Any],
        endpoint: Endpoint = "responses",
        provider: Provider | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        *,
        chat_reasoning_field: ChatReasoningField | None = None,
        extra_content_namespace: str | None = None,
    ) -> MoltoStream[OpenAIResponsesStreamEvent] | OpenAIResponsesResponse:
        """
        Consume OpenAI Responses request and return Responses output.
        The upstream format can be OpenAI Responses, OpenAI Chat Completions,
        or Anthropic Messages.

        Args:
            body: Request dictionary or OpenAIResponsesCreateRequest.
            endpoint: Upstream wire protocol. Defaults to "responses".
            provider: Implementation serving the protocol; with `endpoint`, selects the client.
                Defaults to the canonical provider for the endpoint.
            api_key (str | None, optional): API key for the provider. Defaults to None (infer from provider).
            base_url (str | None, optional): HTTP destination. Defaults to the client's native URL.
            extra_body: Additional fields merged into the upstream request body.
            extra_headers: Additional upstream headers. Client credentials and transport
                headers are removed before the provider request.
            chat_reasoning_field: Preferred Chat reasoning alias during translation.
                Set to "reasoning_content" for older vLLM servers.
            extra_content_namespace: Chat `extra_content` key that carries the thought
                marker and opaque signatures, such as "google" for Gemini.
        """
        resolved_provider = self._resolve_provider(endpoint, provider)
        if not isinstance(body, (dict, OpenAIResponsesCreateRequest)):
            raise TypeError("body must be a dictionary or OpenAIResponsesCreateRequest.")
        upstream, capabilities = self._upstream_client(
            endpoint,
            resolved_provider,
            chat_reasoning_field=chat_reasoning_field,
            extra_content_namespace=extra_content_namespace,
            api_key=api_key,
            base_url=base_url,
            extra_body=extra_body,
            extra_headers=extra_headers,
        )

        if endpoint == "responses":
            body = request_to_dict(body)
            adapter = OpenAIResponsesAdapter(capabilities)
            if body.get("stream") is True:
                return await _prefetch_stream(
                    adapter.project_native_events(upstream.native_events(body)),
                    upstream.response_headers,
                )
            return await adapter.project_native_response(upstream.native_response(body))

        request = OpenAIResponsesCreateRequest.model_validate(body)
        adapter = OpenAIResponsesAdapter(capabilities)
        normalized_request = adapter.normalize_request(request)
        projected_events = adapter.project_events(
            upstream.events(normalized_request.model_copy(update={"stream": True})),
            normalized_request,
        )
        if request.stream is True:
            return await _prefetch_stream(projected_events, upstream.response_headers)
        return await adapter.project_response(projected_events, normalized_request)

    async def chat_completions(
        self,
        body: OpenAIChatCompletionsCreateRequest | dict[str, Any],
        endpoint: Endpoint = "chat/completions",
        provider: Provider | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        *,
        chat_reasoning_field: ChatReasoningField | None = None,
        extra_content_namespace: str | None = None,
    ) -> MoltoStream[OpenAIChatCompletionsStreamChunk] | OpenAIChatCompletionsResponse:
        """Consume a Chat Completions request using any supported upstream protocol.

        `endpoint` selects the wire protocol, `provider` selects the serving
        implementation and its capabilities, and `base_url` selects only the
        HTTP destination.
        """
        resolved_provider = self._resolve_provider(endpoint, provider)
        if not isinstance(body, (dict, OpenAIChatCompletionsCreateRequest)):
            raise TypeError("body must be a dictionary or OpenAIChatCompletionsCreateRequest.")
        upstream, capabilities = self._upstream_client(
            endpoint,
            resolved_provider,
            chat_reasoning_field=chat_reasoning_field,
            extra_content_namespace=extra_content_namespace,
            api_key=api_key,
            base_url=base_url,
            extra_body=extra_body,
            extra_headers=extra_headers,
        )
        if endpoint == "chat/completions":
            body = request_to_dict(body)
            adapter = OpenAIChatCompletionsAdapter(capabilities)
            if body.get("stream") is True:
                return await _prefetch_stream(
                    adapter.project_native_events(upstream.native_events(body)),
                    upstream.response_headers,
                )
            return await adapter.project_native_response(upstream.native_response(body))

        request = OpenAIChatCompletionsCreateRequest.model_validate(body)
        adapter = OpenAIChatCompletionsAdapter(capabilities)
        normalized_request = adapter.normalize_request(request)
        projected_events = adapter.project_events(
            upstream.events(normalized_request.model_copy(update={"stream": True})),
            normalized_request,
        )
        if request.stream is True:
            return await _prefetch_stream(projected_events, upstream.response_headers)
        return await adapter.project_response(projected_events, normalized_request)

    async def messages(
        self,
        body: AnthropicMessagesCreateRequest | dict[str, Any],
        endpoint: Endpoint = "messages",
        provider: Provider | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        citation_policy: CitationPolicy = "drop",
        *,
        chat_reasoning_field: ChatReasoningField | None = None,
        extra_content_namespace: str | None = None,
    ) -> MoltoStream[AnthropicMessagesStreamEvent] | AnthropicMessagesResponse:
        """Consume an Anthropic Messages request using any supported upstream protocol.

        `endpoint` selects the wire protocol, `provider` selects the serving
        implementation and its capabilities, and `base_url` selects only the
        HTTP destination. With Responses upstream, `citation_policy="buffer"`
        withholds text until each part completes to preserve citation boundaries;
        `"auto"` buffers only when normalized tools or history signal possible
        citations, otherwise streaming text without citations. The default `"drop"`
        always streams text without citations. Transport extensions do not inform
        `"auto"`. The policy has no effect with Chat upstream or native Messages.
        """
        resolved_provider = self._resolve_provider(endpoint, provider)
        if not isinstance(body, (dict, AnthropicMessagesCreateRequest)):
            raise TypeError("body must be a dictionary or AnthropicMessagesCreateRequest.")
        upstream, capabilities = self._upstream_client(
            endpoint,
            resolved_provider,
            chat_reasoning_field=chat_reasoning_field,
            extra_content_namespace=extra_content_namespace,
            api_key=api_key,
            base_url=base_url,
            extra_body=extra_body,
            extra_headers=extra_headers,
        )
        if endpoint == "messages":
            body = request_to_dict(body)
            adapter = AnthropicMessagesAdapter(capabilities, citation_policy=citation_policy)
            if body.get("stream") is True:
                return await _prefetch_stream(
                    adapter.project_native_events(upstream.native_events(body)),
                    upstream.response_headers,
                )
            return await adapter.project_native_response(upstream.native_response(body))

        request = AnthropicMessagesCreateRequest.model_validate(body)
        # Chat normalization drops annotations, so buffering cannot recover citations.
        adapter = AnthropicMessagesAdapter(
            capabilities,
            citation_policy="drop" if endpoint == "chat/completions" else citation_policy,
        )
        normalized_request = adapter.normalize_request(request)
        projected_events = adapter.project_events(
            upstream.events(normalized_request.model_copy(update={"stream": True})),
            normalized_request,
        )
        if request.stream is True:
            return await _prefetch_stream(projected_events, upstream.response_headers)
        return await adapter.project_response(projected_events, normalized_request)
