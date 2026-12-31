from asyncio import CancelledError
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from time import time_ns
from typing import Any, Literal, Self, get_args

from httpx import AsyncClient, Headers, Response
from openai import DEFAULT_MAX_RETRIES
from opentelemetry import trace
from opentelemetry.trace import Span, SpanKind, Status, StatusCode
from pydantic import BaseModel

from molto.adapters.anthropic import AnthropicMessagesAdapter, CitationPolicy
from molto.adapters.base import BaseAdapter
from molto.adapters.openai import (
    OpenAIChatCompletionsAdapter,
    OpenAIResponsesAdapter,
    raise_openai_error,
)
from molto.configs import ENV_CONFIG
from molto.providers import (
    DEFAULT_EMBEDDING_PROVIDER,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_RERANK_PROVIDER,
    ChatReasoningField,
    ClientCapabilities,
    EmbeddingEndpoint,
    EmbeddingProvider,
    LLMEndpoint,
    LLMProvider,
    RerankEndpoint,
    RerankProvider,
)
from molto.types.anthropic_messages import (
    AnthropicMessagesCreateRequest,
    AnthropicMessagesResponse,
    AnthropicMessagesStreamEvent,
)
from molto.types.exceptions import StreamClosedError
from molto.types.openai_chat_completions import (
    OpenAIChatCompletionsCreateRequest,
    OpenAIChatCompletionsResponse,
    OpenAIChatCompletionsStreamChunk,
)
from molto.types.openai_embeddings import (
    BaseEmbeddingsCreateRequest,
    OpenAIEmbeddingsResponse,
)
from molto.types.openai_responses import (
    OpenAIResponsesCreateRequest,
    OpenAIResponsesResponse,
    OpenAIResponsesStreamEvent,
)
from molto.types.rerank import BaseRerankRequest, RerankResponse
from molto.upstream.base import BaseHTTPClient, BaseLLMClient, BasePostClient
from molto.upstream.registry import EMBEDDING_CLIENTS, LLM_CLIENTS, RERANK_CLIENTS
from molto.utils.io import request_to_dict
from molto.utils.telemetry import (
    MOLTO_STREAM_OUTCOME,
    ErrorPhase,
    MaybeAttributes,
    ResolvedRoute,
    SpanRecorder,
    StreamOutcome,
    chat_completions_response_attributes,
    embeddings_response_attributes,
    error_attributes,
    exception_event_attributes,
    get_tracer,
    messages_response_attributes,
    observe,
    rerank_response_attributes,
    responses_response_attributes,
    span_name,
    start_attributes,
)

DUMMY_KEY = "DUMMY_KEY"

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


def _upstream_headers(
    extra_headers: Mapping[str, str] | None,
    *,
    provider: str,
    organization: str | None,
    project: str | None,
) -> dict[str, str] | None:
    """Filter forwarded headers before applying explicit OpenAI account selection."""
    if extra_headers is None and organization is None and project is None:
        return None
    if provider != "openai" and (organization is not None or project is not None):
        raise ValueError("organization and project require the OpenAI provider.")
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
    filtered = {name: value for name, value in headers.items() if name.lower() not in excluded}
    if organization is not None:
        filtered["OpenAI-Organization"] = organization
    if project is not None:
        filtered["OpenAI-Project"] = project
    return filtered


def _failure_outcome(error: BaseException) -> StreamOutcome:
    # Cancellation, and any other exit that is not an `Exception` (such as
    # `KeyboardInterrupt`), is the caller stopping the call, not the call failing: it
    # leaves the status UNSET and reports `cancelled` (docs/conversational/observability.md).
    return "error" if isinstance(error, Exception) else "cancelled"


def _finish_span(
    span: Span,
    error: BaseException | None = None,
    phase: ErrorPhase = "setup",
    outcome: StreamOutcome | None = None,
    end_time: int | None = None,
) -> None:
    # Without an SDK, or when sampled out, the span is never exported, so skip
    # building attributes and formatting stack traces for it.
    if span.is_recording():
        if outcome is not None:
            span.set_attribute(MOLTO_STREAM_OUTCOME, outcome)
        if isinstance(error, Exception):
            span.set_status(Status(StatusCode.ERROR))
            span.set_attributes(error_attributes(error, phase))
            span.record_exception(error, attributes=exception_event_attributes(error))
    span.end(end_time=end_time)


class MoltoStream[EventT](AsyncIterator[EventT]):
    """Replay prefetched events, manage the source stream lifecycle, and end its span.

    A span attached with `attach_span` ends exactly once, recording how the stream
    ended: on exhaustion, an error, `aclose()`, or garbage collection of a dropped stream.
    """

    def __init__(
        self,
        events: list[EventT],
        stream: AsyncIterator[EventT],
        response: Response | None,
    ) -> None:
        self._events = events
        self._stream = stream
        self._response = response
        self._closed = False
        self._finished = False
        self._error: BaseException | None = None
        self._span: Span | None = None
        # When the caller last received an event; an abandoned stream's span ends here.
        # The prefetch has just received the first event.
        self._last_event_ns = time_ns()
        self.response_headers = Headers(response.headers if response is not None else None)

    def __aiter__(self) -> AsyncIterator[EventT]:
        return self

    async def __anext__(self) -> EventT:
        if self._closed:
            # A normal end would let a partial answer pass for a complete one.
            raise StreamClosedError("The stream was closed before its end.") from self._error
        if self._events:
            self._last_event_ns = time_ns()
            return self._events.pop()
        try:
            event = await anext(self._stream)
            self._last_event_ns = time_ns()
            return event
        except BaseException as error:
            # `aclose()` from another task closes the response, which ends this read.
            if self._closed and isinstance(error, Exception):
                raise StreamClosedError("The stream was closed before its end.") from error
            self._finished = isinstance(error, StopAsyncIteration)
            self._error = None if self._finished else error
            self._end_span(self._error)
            raise

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self, exc_type: object, error: BaseException | None, traceback: object
    ) -> None:
        # The caller can also be cancelled between two reads, for example while it
        # writes to its own client. `aclose()` alone would report `closed`.
        if isinstance(error, CancelledError):
            self._end_span(error)
        await self.aclose()

    async def aclose(self) -> None:
        if self._closed or self._finished:
            return
        self._closed = True
        self._events.clear()
        close = getattr(self._stream, "aclose", None)
        try:
            # An async generator cannot be closed while another task is reading it.
            # Close the response instead, as the SDK streams do, which ends that read.
            if getattr(self._stream, "ag_running", False) and self._response is not None:
                await self._response.aclose()
            elif close is not None:
                await close()
        except BaseException as error:
            self._end_span(error)
            raise
        # A failed stream has already ended its span, so this records `closed`
        # only for a stream the caller stopped before its end.
        self._end_span(outcome="closed")

    def attach_span(self, span: Span) -> None:
        """Make this stream end `span` when it is exhausted, fails, closes, or is dropped."""
        self._span = span

    def __del__(self) -> None:
        # A dropped, unclosed stream must still be visible (docs/conversational/observability.md,
        # "Streaming lifetime"). `aclose()` cannot be awaited here; the event loop's
        # async-generator finalizer closes the dropped source and releases its response.
        # The span ends at the last event so its duration is not inflated by when
        # garbage collection happens to run.
        if getattr(self, "_span", None) is None:
            return
        try:
            self._end_span(outcome="abandoned", end_time=self._last_event_ns)
        except Exception:
            # Exceptions in `__del__` are only printed, and at interpreter shutdown the
            # SDK or exporter may already be gone; telemetry must not add noise here.
            pass

    def _end_span(
        self,
        error: BaseException | None = None,
        outcome: StreamOutcome = "completed",
        *,
        end_time: int | None = None,
    ) -> None:
        # Exhaustion, an error, `aclose()`, and garbage collection can all reach here;
        # end the span once. A failure decides the outcome over the given one. A failing
        # `aclose()` also reports phase `stream`: it is raised after the stream returned.
        if self._span is not None:
            span, self._span = self._span, None
            final = _failure_outcome(error) if error is not None else outcome
            _finish_span(span, error, "stream", final, end_time)


async def _run_native[EventT, ResponseT: BaseModel](
    adapter: BaseAdapter[Any, EventT, ResponseT],
    upstream: BaseLLMClient[Any, EventT, ResponseT],
    body: dict[str, Any],
    *,
    recorder: SpanRecorder,
    record_event: Callable[[EventT], None],
    response_attributes: Callable[[ResponseT], MaybeAttributes],
) -> MoltoStream[EventT] | ResponseT:
    """Pass a same-protocol request through, recording its native output on the span."""
    if _streams(body, native=True):
        return await _prefetch_stream(
            adapter.project_native_events(observe(upstream.native_events(body), record_event)),
            upstream,
        )
    response = await adapter.project_native_response(upstream.native_response(body))
    recorder.record_response(response_attributes, response)
    return response


def _streams(body: Mapping[str, Any] | BaseModel, *, native: bool) -> bool:
    """Return whether a coordinator streams `body`, by its route's rule.

    Native passthrough follows the SDKs, which stream for any truthy `stream`
    (`stream=stream or False`), so Molto expects the response type the SDK returns.
    Translated routes validate `stream` as `Literal[True, False]`, which compares by
    equality: `1` and `1.0` stream, strings are rejected. The span starts before that
    validation, so it applies the same rule to the raw value.
    """
    stream = body.get("stream") if isinstance(body, Mapping) else getattr(body, "stream", None)
    return bool(stream) if native else stream == True  # noqa: E712


async def _prefetch_stream[EventT](
    stream: AsyncIterator[EventT], upstream: BaseHTTPClient
) -> MoltoStream[EventT]:
    """Start a stream now so setup failures are raised by the coordinator await."""
    try:
        first_event = await anext(stream)
    except StopAsyncIteration:
        return MoltoStream([], stream, upstream.stream_response)
    return MoltoStream([first_event], stream, upstream.stream_response)


async def _traced[ResultT](
    route: ResolvedRoute,
    body: Mapping[str, Any] | BaseModel,
    call: Callable[[SpanRecorder], Awaitable[ResultT]],
) -> ResultT:
    """Run one coordinator call inside its span.

    The span starts in the caller's context, so it parents to the caller's active
    span. It is current only while `call` sends the upstream request (the whole call
    when non-streaming, the prefetch when streaming), so instrumented `httpx` spans
    nest under it. `call` records end attributes through its `SpanRecorder`; a
    returned stream ends the span itself.
    """
    # Embeddings and rerank never stream, whatever `stream` value a native body carries.
    streaming = route.protocol in DEFAULT_LLM_PROVIDER and _streams(
        body, native=route.protocol == route.endpoint
    )
    attributes = start_attributes(route, body, streaming=streaming)
    span = get_tracer().start_span(
        span_name(attributes), kind=SpanKind.CLIENT, attributes=attributes
    )
    recorder = SpanRecorder(span, streaming=streaming)
    try:
        # `_finish_span` sets the status instead of `use_span`, whose ERROR status
        # description would carry the exception message.
        with trace.use_span(span, record_exception=False, set_status_on_exception=False):
            result = await call(recorder)
    except BaseException as error:
        # A streaming call that ends before its first event still reports how it ended.
        _finish_span(span, error, outcome=_failure_outcome(error) if streaming else None)
        raise
    if isinstance(result, MoltoStream):
        # The stream outlives this `await`, so it ends the span itself.
        result.attach_span(span)
    else:
        _finish_span(span)
    return result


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
        body: BaseEmbeddingsCreateRequest | dict[str, Any],
        endpoint: EmbeddingEndpoint = "embeddings",
        provider: EmbeddingProvider | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        organization: str | None = None,
        project: str | None = None,
    ) -> OpenAIEmbeddingsResponse:
        """Create dense embeddings with an OpenAI-shaped request and result.

        `endpoint` selects the wire protocol independently of `provider` and
        `base_url`. The `embeddings` endpoint forwards the body natively.
        `cohere/embed` and `voyage/embeddings` validate it as
        `CohereEmbeddingsCreateRequest` or `VoyageEmbeddingsCreateRequest`,
        which add each provider's task and truncation controls.
        Translated results report the provider's input token count as usage. See
        `docs/embeddings/README.md` for supported forms and evidence limits.
        `organization` and `project` select account IDs for OpenAI requests only.
        `max_retries` limits how many times the provider SDK retries a failed upstream request.
        """
        return await self._run_embeddings_or_rerank(
            "embedding",
            DEFAULT_EMBEDDING_PROVIDER,
            EMBEDDING_CLIENTS,
            "embeddings",
            embeddings_response_attributes,
            body,
            endpoint,
            provider,
            api_key,
            base_url,
            extra_body,
            extra_headers,
            max_retries,
            organization=organization,
            project=project,
        )

    async def rerank(
        self,
        body: BaseRerankRequest | dict[str, Any],
        endpoint: RerankEndpoint = "rerank",
        provider: RerankProvider | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
    ) -> RerankResponse:
        """Rerank documents with a Cohere v2 Rerank request and result.

        `endpoint` selects the wire protocol independently of `provider` and
        `base_url`. The `rerank` endpoint forwards the body natively.
        `voyage/rerank`, `jina/rerank`, and `infinity/rerank` validate it as
        `VoyageRerankRequest`, `JinaRerankRequest`, or `InfinityRerankRequest`,
        and reject Cohere-only controls that the provider cannot apply.
        A typed body must be the selected route's own request model, such as
        `CohereRerankRequest` on `rerank`; `BaseRerankRequest` itself is never accepted,
        as on the embedding routes.
        Results keep the upstream order, indices, and raw relevance scores.
        `max_retries` limits how many times the provider SDK retries a failed upstream request.
        See `docs/rerank/README.md` for supported forms and evidence limits.
        """
        return await self._run_embeddings_or_rerank(
            "rerank",
            DEFAULT_RERANK_PROVIDER,
            RERANK_CLIENTS,
            "rerank",
            rerank_response_attributes,
            body,
            endpoint,
            provider,
            api_key,
            base_url,
            extra_body,
            extra_headers,
            max_retries,
        )

    async def _run_embeddings_or_rerank(
        self,
        family: str,
        defaults: Mapping[Any, Any],
        clients: Mapping[tuple[Any, Any], type[BasePostClient]],
        native_endpoint: Literal["embeddings", "rerank"],
        response_attributes: Callable[[Any], MaybeAttributes],
        body: Any,
        endpoint: str,
        provider: str | None,
        api_key: str | None,
        base_url: str | None,
        extra_body: Mapping[str, Any] | None,
        extra_headers: Mapping[str, str] | None,
        max_retries: int,
        *,
        organization: str | None = None,
        project: str | None = None,
    ) -> Any:
        """Route one embedding or rerank request through its registered `BasePostClient`.

        Both families share this coordinator, because every provider difference lives in
        the client. The route is checked before the body, so an invalid body cannot hide
        an unsupported route. The native endpoint forwards the body unchanged, while a
        translated endpoint validates it as the client's `REQUEST_MODEL`. The span starts
        before that validation, so a rejected request is traced.
        """
        if endpoint not in defaults:
            raise ValueError(f"Unsupported {family} endpoint: {endpoint!r}.")
        if provider is None:
            provider = defaults[endpoint]
        if (provider, endpoint) not in clients:
            raise ValueError(
                f"Provider {provider!r} does not support {family} endpoint {endpoint!r}."
            )
        client_type = clients[provider, endpoint]
        if not isinstance(body, dict | client_type.REQUEST_MODEL):
            raise TypeError(f"body must be a dictionary or {client_type.REQUEST_MODEL.__name__}.")
        upstream = client_type(
            self._http_client,
            api_key=self._resolve_api_key(client_type, api_key),
            base_url=base_url,
            extra_body=extra_body,
            extra_headers=_upstream_headers(
                extra_headers, provider=provider, organization=organization, project=project
            ),
            max_retries=max_retries,
        )

        async def send(recorder: SpanRecorder) -> Any:
            try:
                if endpoint == native_endpoint:
                    response = await upstream.native_response(request_to_dict(body))
                else:
                    request = client_type.REQUEST_MODEL.model_validate(body)
                    response = await upstream.response(request)
            except Exception as error:
                raise_openai_error(error, native=endpoint == native_endpoint)
            recorder.record_response(response_attributes, response)
            return response

        route = ResolvedRoute(native_endpoint, endpoint, provider, upstream.base_url)
        return await _traced(route, body, send)

    @staticmethod
    def _resolve_api_key(client_type: type[BaseHTTPClient], api_key: str | None) -> str:
        if api_key is not None:
            return api_key
        # A client that names no credential serves a self-hosted endpoint, such as vLLM.
        # The SDKs still require a key, so it receives a placeholder that is not a secret.
        if client_type.REQUIRED_API_KEY is None:
            return DUMMY_KEY
        return getattr(ENV_CONFIG, client_type.REQUIRED_API_KEY.lower()).get_secret_value()

    @staticmethod
    def _resolve_provider(endpoint: LLMEndpoint, provider: LLMProvider | None) -> LLMProvider:
        # Validate the endpoint before any adapter normalization so an unknown
        # endpoint cannot surface as an unrelated translation error.
        if endpoint not in DEFAULT_LLM_PROVIDER:
            raise ValueError(f"Unsupported endpoint: {endpoint!r}.")
        if provider is not None and provider not in get_args(LLMProvider):
            raise ValueError(f"Unsupported provider: {provider!r}.")
        resolved_provider = provider or DEFAULT_LLM_PROVIDER[endpoint]
        return resolved_provider

    def _upstream_client(
        self,
        endpoint: LLMEndpoint,
        provider: LLMProvider,
        *,
        organization: str | None,
        project: str | None,
        chat_reasoning_field: ChatReasoningField | None = None,
        extra_content_namespace: str | None = None,
        api_key: str | None,
        base_url: str | None,
        extra_body: Mapping[str, Any] | None,
        extra_headers: Mapping[str, str] | None,
        max_retries: int,
    ) -> tuple[BaseLLMClient, ClientCapabilities]:
        """Select a registered client and resolve its translation capabilities."""
        client_type = LLM_CLIENTS.get((provider, endpoint))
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
            api_key=self._resolve_api_key(client_type, api_key),
            base_url=base_url,
            extra_body=extra_body,
            extra_headers=_upstream_headers(
                extra_headers, provider=provider, organization=organization, project=project
            ),
            max_retries=max_retries,
            chat_reasoning_field=chat_reasoning_field,
            extra_content_namespace=extra_content_namespace,
        )
        return upstream, upstream.capabilities

    async def responses(
        self,
        body: OpenAIResponsesCreateRequest | dict[str, Any],
        endpoint: LLMEndpoint = "responses",
        provider: LLMProvider | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        organization: str | None = None,
        project: str | None = None,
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
                Required for a provider without one, such as vLLM or Bedrock.
            extra_body: Additional fields merged into the upstream request body.
            extra_headers: Additional upstream headers. Client credentials and transport
                headers are removed before the provider request.
            max_retries: How many times the provider SDK retries a failed upstream request.
                Defaults to 2, as in both provider SDKs. Set to 0 when the caller retries itself.
            organization: Organization ID for the OpenAI provider only.
            project: Project ID for the OpenAI provider only.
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
            organization=organization,
            project=project,
            chat_reasoning_field=chat_reasoning_field,
            extra_content_namespace=extra_content_namespace,
            api_key=api_key,
            base_url=base_url,
            extra_body=extra_body,
            extra_headers=extra_headers,
            max_retries=max_retries,
        )
        route = ResolvedRoute("responses", endpoint, resolved_provider, upstream.base_url)
        return await _traced(
            route,
            body,
            lambda recorder: self._run_responses(body, endpoint, upstream, capabilities, recorder),
        )

    @staticmethod
    async def _run_responses(
        body: OpenAIResponsesCreateRequest | dict[str, Any],
        endpoint: LLMEndpoint,
        upstream: BaseLLMClient,
        capabilities: ClientCapabilities,
        recorder: SpanRecorder,
    ) -> MoltoStream[OpenAIResponsesStreamEvent] | OpenAIResponsesResponse:
        if endpoint == "responses":
            body = request_to_dict(body)
            adapter = OpenAIResponsesAdapter(capabilities)
            return await _run_native(
                adapter,
                upstream,
                body,
                recorder=recorder,
                record_event=recorder.record_responses_event,
                response_attributes=responses_response_attributes,
            )

        request = OpenAIResponsesCreateRequest.model_validate(body)
        adapter = OpenAIResponsesAdapter(capabilities)
        normalized_request = adapter.normalize_request(request)
        projected_events = adapter.project_events(
            observe(
                upstream.events(normalized_request.model_copy(update={"stream": True})),
                recorder.record_normalized,
            ),
            normalized_request,
        )
        if request.stream is True:
            return await _prefetch_stream(projected_events, upstream)
        return await adapter.project_response(projected_events, normalized_request)

    async def chat_completions(
        self,
        body: OpenAIChatCompletionsCreateRequest | dict[str, Any],
        endpoint: LLMEndpoint = "chat/completions",
        provider: LLMProvider | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        organization: str | None = None,
        project: str | None = None,
        chat_reasoning_field: ChatReasoningField | None = None,
        extra_content_namespace: str | None = None,
    ) -> MoltoStream[OpenAIChatCompletionsStreamChunk] | OpenAIChatCompletionsResponse:
        """Consume a Chat Completions request using any supported upstream protocol.

        `endpoint` selects the wire protocol, `provider` selects the serving
        implementation and its capabilities, and `base_url` selects only the
        HTTP destination. `organization` and `project` select account IDs for
        OpenAI requests only. `max_retries` limits how many times the provider
        SDK retries a failed upstream request.
        """
        resolved_provider = self._resolve_provider(endpoint, provider)
        if not isinstance(body, (dict, OpenAIChatCompletionsCreateRequest)):
            raise TypeError("body must be a dictionary or OpenAIChatCompletionsCreateRequest.")
        upstream, capabilities = self._upstream_client(
            endpoint,
            resolved_provider,
            organization=organization,
            project=project,
            chat_reasoning_field=chat_reasoning_field,
            extra_content_namespace=extra_content_namespace,
            api_key=api_key,
            base_url=base_url,
            extra_body=extra_body,
            extra_headers=extra_headers,
            max_retries=max_retries,
        )
        route = ResolvedRoute("chat/completions", endpoint, resolved_provider, upstream.base_url)
        return await _traced(
            route,
            body,
            lambda recorder: self._run_chat_completions(
                body, endpoint, upstream, capabilities, recorder
            ),
        )

    @staticmethod
    async def _run_chat_completions(
        body: OpenAIChatCompletionsCreateRequest | dict[str, Any],
        endpoint: LLMEndpoint,
        upstream: BaseLLMClient,
        capabilities: ClientCapabilities,
        recorder: SpanRecorder,
    ) -> MoltoStream[OpenAIChatCompletionsStreamChunk] | OpenAIChatCompletionsResponse:
        if endpoint == "chat/completions":
            body = request_to_dict(body)
            adapter = OpenAIChatCompletionsAdapter(capabilities)
            return await _run_native(
                adapter,
                upstream,
                body,
                recorder=recorder,
                record_event=recorder.record_chat_completions_chunk,
                response_attributes=chat_completions_response_attributes,
            )

        request = OpenAIChatCompletionsCreateRequest.model_validate(body)
        adapter = OpenAIChatCompletionsAdapter(capabilities)
        normalized_request = adapter.normalize_request(request)
        projected_events = adapter.project_events(
            observe(
                upstream.events(normalized_request.model_copy(update={"stream": True})),
                recorder.record_normalized,
            ),
            normalized_request,
        )
        if request.stream is True:
            return await _prefetch_stream(projected_events, upstream)
        return await adapter.project_response(projected_events, normalized_request)

    async def messages(
        self,
        body: AnthropicMessagesCreateRequest | dict[str, Any],
        endpoint: LLMEndpoint = "messages",
        provider: LLMProvider | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        extra_body: Mapping[str, Any] | None = None,
        extra_headers: Mapping[str, str] | None = None,
        citation_policy: CitationPolicy = "drop",
        *,
        max_retries: int = DEFAULT_MAX_RETRIES,
        organization: str | None = None,
        project: str | None = None,
        chat_reasoning_field: ChatReasoningField | None = None,
        extra_content_namespace: str | None = None,
    ) -> MoltoStream[AnthropicMessagesStreamEvent] | AnthropicMessagesResponse:
        """Consume an Anthropic Messages request using any supported upstream protocol.

        `endpoint` selects the wire protocol, `provider` selects the serving
        implementation and its capabilities, and `base_url` selects only the
        HTTP destination. `organization` and `project` select account IDs when
        translating through OpenAI. `max_retries` limits how many times the provider
        SDK retries a failed upstream request.

        With Responses upstream, `citation_policy="buffer"`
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
            organization=organization,
            project=project,
            chat_reasoning_field=chat_reasoning_field,
            extra_content_namespace=extra_content_namespace,
            api_key=api_key,
            base_url=base_url,
            extra_body=extra_body,
            extra_headers=extra_headers,
            max_retries=max_retries,
        )
        route = ResolvedRoute("messages", endpoint, resolved_provider, upstream.base_url)
        return await _traced(
            route,
            body,
            lambda recorder: self._run_messages(
                body, endpoint, upstream, capabilities, citation_policy, recorder
            ),
        )

    @staticmethod
    async def _run_messages(
        body: AnthropicMessagesCreateRequest | dict[str, Any],
        endpoint: LLMEndpoint,
        upstream: BaseLLMClient,
        capabilities: ClientCapabilities,
        citation_policy: CitationPolicy,
        recorder: SpanRecorder,
    ) -> MoltoStream[AnthropicMessagesStreamEvent] | AnthropicMessagesResponse:
        if endpoint == "messages":
            body = request_to_dict(body)
            adapter = AnthropicMessagesAdapter(capabilities, citation_policy=citation_policy)
            return await _run_native(
                adapter,
                upstream,
                body,
                recorder=recorder,
                record_event=recorder.record_messages_event,
                response_attributes=messages_response_attributes,
            )

        request = AnthropicMessagesCreateRequest.model_validate(body)
        # Chat normalization drops annotations, so buffering cannot recover citations.
        adapter = AnthropicMessagesAdapter(
            capabilities,
            citation_policy="drop" if endpoint == "chat/completions" else citation_policy,
        )
        normalized_request = adapter.normalize_request(request)
        projected_events = adapter.project_events(
            observe(
                upstream.events(normalized_request.model_copy(update={"stream": True})),
                recorder.record_normalized,
            ),
            normalized_request,
        )
        if request.stream is True:
            return await _prefetch_stream(projected_events, upstream)
        return await adapter.project_response(projected_events, normalized_request)
