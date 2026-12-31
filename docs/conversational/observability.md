# Observability

Molto emits one OpenTelemetry span for each coordinator call: `Molto.responses()`, `Molto.chat_completions()`, `Molto.messages()`, `Molto.embeddings()`, or `Molto.rerank()`. [Embedding and rerank spans](#embedding-and-rerank-spans) follow the same contract with their own operation names and attributes. The span shows what Molto did with the call: the route it chose, the downstream and upstream protocols it translated between, the provider, token usage, finish reasons, and why a call failed.

Molto depends only on `opentelemetry-api`. It obtains its tracer with `trace.get_tracer("molto", __version__)` and never configures a tracer provider, exporter, sampler, or resource. With no SDK configured, the API returns no-op spans and calls behave identically.

Spans for the application's own work, such as request handling, authentication, guardrails, or billing, belong to the application, not to Molto. Molto does not emit metrics or log events, and does not wrap the OpenAI or Anthropic SDKs with third-party instrumentors.

## Enabling export

This section is for applications that use Molto as a library. The application owns the OpenTelemetry SDK and its configuration:

1. Install `opentelemetry-sdk` and an exporter, such as `opentelemetry-exporter-otlp-proto-http`.
2. Configure a tracer provider once, at application startup.
3. Configure the exporter and resource with the standard `OTEL_*` environment variables, such as `OTEL_SERVICE_NAME` and `OTEL_EXPORTER_OTLP_ENDPOINT`, or in code, for example with `TracerProvider(resource=...)` and `OTLPSpanExporter(endpoint=...)`.

```python
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

provider = TracerProvider()
provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
trace.set_tracer_provider(provider)
```

### HTTP child spans

Molto calls providers through the OpenAI and Anthropic SDKs over `httpx`, and does not create HTTP spans itself. To trace the upstream HTTP requests, install `opentelemetry-instrumentation-httpx` and choose one of the two setups below. Do not use both for the same client. Both wrappers then trace each request, so it gets two nested HTTP spans.

Most applications instrument `httpx` globally:

```python
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

HTTPXClientInstrumentor().instrument()
```

Global instrumentation wraps `httpx`'s network transport, so it covers Molto's default client and any injected `httpx.AsyncClient` that uses that transport, including clients created before `instrument()` is called. It does not see a client built on a custom transport, such as `httpx.MockTransport`.

To instrument only the client Molto uses, or a client with a custom transport, pass an instrumented `httpx.AsyncClient` instead:

```python
from httpx import AsyncClient
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

from molto import Molto

http_client = AsyncClient()
HTTPXClientInstrumentor.instrument_client(http_client)
molto = Molto(http_client=http_client)
```

The SDK call runs while the Molto span is current, so the HTTP spans nest under it, on native and translated routes, streaming and non-streaming.

An `httpx` client span ends when the response headers arrive, not when a stream finishes. For a streaming call it measures only the time to first byte. The Molto span covers the whole generation, and its `molto.first_token` event records the time to first token.

### SDK instrumentors

Applications do not need an OpenAI or Anthropic SDK instrumentor for Molto calls, because the Molto span already records each call. An SDK instrumentor, such as `opentelemetry-instrumentation-openai-v2`, adds a second GenAI span under the Molto span for the same call.

## Span contract

The span follows the [GenAI semantic conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/client-inference.md) for inference spans. Those conventions have Development status, so attribute keys may still change upstream. Attributes for things the conventions do not cover, such as the route and protocols, use Molto's own `molto.*` keys.

| Property | Value                                                                                                                               |
| -------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| Kind     | `CLIENT`                                                                                                                            |
| Name     | `{gen_ai.operation.name} {gen_ai.request.model}`, for example `chat gpt-5`; `{gen_ai.operation.name}` when the request has no model |
| Status   | `UNSET` on success and on cancellation; `ERROR` only on a genuine failure                                                           |
| Parent   | The span active when the coordinator is awaited                                                                                     |

Molto creates no separate spans for adapters, normalizers, upstream clients, or translation. Translation runs interleaved with streaming, event by event, rather than as a separate phase, so a translation span would not isolate its cost.

### Operation name

`gen_ai.operation.name` is `chat` for the three conversational coordinators, so a Messages call is also named `chat {model}`. The attribute holds the operation type, not Molto's protocol name. The conventions define a fixed set of values for it, such as `chat`, `embeddings`, and `text_completion`, and backends use these values to classify spans. Langfuse, for example, records a `chat` span as a generation. A custom value such as `responses` or `messages` is not in that set, so a backend would have to infer the span type from other attributes. The protocols are carried by `molto.downstream.protocol` and `molto.upstream.endpoint`.

### Streaming lifetime

A streaming coordinator returns a `MoltoStream` after prefetching the first event. The span outlives that `await`: it ends exactly once, when the stream is exhausted, fails, is closed with `aclose()`, or is garbage-collected. A failure during prefetch ends the span in the coordinator.

A stream that is neither consumed nor closed holds its upstream HTTP response until it is garbage-collected. `MoltoStream` cannot await `aclose()` then, but the event loop's async-generator finalizer closes the dropped source on its next turns, which releases the response. Use `async with` or `aclose()` to release it as soon as the caller is done. A dropped stream ends its span when it is garbage-collected, with `molto.stream.outcome=abandoned`, at the time of the last event the caller received rather than the collection time. CPython collects an object as soon as its last reference goes, later when it is part of a reference cycle, and possibly never at interpreter shutdown, so an abandoned span, and the release of its response, can come late or not at all.

Every streaming span records how the stream ended in `molto.stream.outcome`:

| Value | When |
| --- | --- |
| `completed` | The caller read the stream to its end. Closing it afterwards keeps `completed`. |
| `closed` | The caller called `aclose()` before the end, for example by leaving `async with` early. Another task may call `aclose()` while a read is waiting for the next event: Molto closes the upstream response, as the SDK streams do. Over HTTP/1.1, which Molto's default client uses, the reading task then gets [`StreamClosedError`](../errors.md#reading-a-closed-stream) at once. A cancellation between two events also reports `closed` if the caller cleans up with `finally: await stream.aclose()`, because `aclose()` cannot see it; use `async with` where the outcome matters. |
| `cancelled` | The caller's task was cancelled before the first event arrived, while reading the stream, or between two events inside its `async with` block. This is how a client hanging up appears. The status stays `UNSET` and the cancellation is re-raised. Any other exception that is not an `Exception`, such as `KeyboardInterrupt`, also reports `cancelled` if it interrupts the call or a read, because it too is the caller stopping the call rather than the call failing; between two events it reports `closed`. If another task cancels the reading task and calls `aclose()` at once, either value is possible. |
| `error` | The call failed, while the caller read the stream or before the first event. `molto.error.phase` says which, and the [error attributes](#errors) describe the failure. |
| `abandoned` | The caller dropped the stream without consuming or closing it. The span ends at the last event received; its upstream response stayed open until garbage collection. |

Non-streaming spans do not carry the attribute.

The span starts in the caller's context, so iterating the stream from another task does not reparent it. The Molto span is current only while the upstream request is sent: for the whole call when non-streaming and for the prefetch when streaming. It is not current while the caller iterates the stream.

### Attributes known at start

Molto resolves these values before transport.

| Key | Value |
| --- | --- |
| `gen_ai.operation.name` | `chat`, or `embeddings` or `rerank` for [those coordinators](#embedding-and-rerank-spans) |
| `gen_ai.provider.name` | Resolved `provider`, with `bedrock` reported as `aws.bedrock` and `gemini` as `gcp.gemini` |
| `gen_ai.request.model` | Request `model` |
| `gen_ai.request.max_tokens`, `gen_ai.request.temperature`, `gen_ai.request.top_p` | Request fields, only when set with the expected type |
| `gen_ai.request.top_k` | Request `top_k`, only when set as an integer |
| `gen_ai.request.frequency_penalty`, `gen_ai.request.presence_penalty` | Request fields, only when set as numbers |
| `gen_ai.request.seed` | Request `seed`, only when set as an integer |
| `gen_ai.request.choice.count` | Request `n`, only when set as an integer other than `1` |
| `gen_ai.request.stream` | Set only when the coordinator streams the call |
| `server.address`, `server.port` | Host and port of the effective `base_url`; the scheme's default port when the URL has none |
| `molto.downstream.protocol` | `responses`, `chat/completions`, `messages`, `embeddings`, or `rerank`, from the coordinator |
| `molto.upstream.endpoint` | Effective `endpoint` |
| `molto.route` | `native` or `translated` |

Native request bodies reach the SDK unvalidated, so a request field becomes an attribute only when it has the convention's type: a non-empty string model, an integer output-token limit, `top_k`, `seed`, and `n`, and numeric `temperature`, `top_p`, and penalty values, reported as doubles. Booleans do not count as numbers. `stream` follows the coordinator's own rule: native passthrough streams for any truthy value, as the OpenAI and Anthropic SDKs do, while translated routes validate it, streaming for `true`, `1`, or `1.0` and rejecting strings. Chat Completions reports `max_completion_tokens`, falling back to the deprecated `max_tokens`. A `base_url` without a host, or one `httpx` cannot parse, omits the server attributes and leaves the error to the SDK.

Molto's request types define `top_k` only on Messages, and `seed`, `n`, and the penalties only on Chat Completions. Native passthrough forwards fields its request type does not define, so these attributes are read from any native body as sent: a native vLLM Chat request with `top_k`, for example, reports it. Translation cannot express these fields, so a translated request that sets one is rejected with `UnsupportedInput`. Its span still carries the attribute, because the span starts before translation, so the rejected call shows the value that caused it.

The conventions also define `gen_ai.request.stop_sequences`. Molto does not record it: stop sequences are caller-written text, and spans carry no request content (see [Content and privacy](#content-and-privacy)).

`bedrock` and `gemini` are reported as their well-known `gen_ai.provider.name` values, `aws.bedrock` and `gcp.gemini`. `fireworks`, `infinity`, `jina`, `openrouter`, `togetherai`, `vllm`, and `voyageai` have no well-known value, so they are reported unchanged; the conventions allow a custom value for other providers. Molto has no separate `molto.provider` attribute, because it would duplicate this value and `server.address` already identifies the host.

### Attributes known at end

| Key | Translated route | Native route |
| --- | --- | --- |
| `gen_ai.response.id` | `ResponseStartEvent` | SDK response or terminal event |
| `gen_ai.response.model` | `ResponseStartEvent` | SDK response or terminal event |
| `gen_ai.response.finish_reasons` | `ResponseEndEvent.termination_reason` | SDK finish or stop reason; for Responses, the incomplete reason or terminal status, including `failed` |
| `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` | `ResponseEndEvent` normalized usage | SDK usage |
| `gen_ai.usage.cache_read.input_tokens`, `gen_ai.usage.cache_write.input_tokens` | Normalized usage details, when non-zero | SDK usage details, when non-zero |
| `gen_ai.usage.reasoning.output_tokens` | Normalized usage details, when non-zero | SDK usage details, when non-zero |
| `molto.usage.web_search_requests` | Normalized usage `web_search_requests`, when non-zero | Responses `tool_usage.web_search.num_requests` or Messages `usage.server_tool_use.web_search_requests`, when non-zero; Chat Completions reports none |
| `error.type`, `http.response.status_code`, `molto.error.phase` | See [Errors](#errors) | See [Errors](#errors) |
| `molto.stream.outcome` | Streaming only; see [Streaming lifetime](#streaming-lifetime) | Same |

Translated spans report Molto's normalized termination reason, such as `stop`, `max_output_tokens`, or `tool_call`. Native spans report the provider's own value, such as Chat Completions `stop` or `length` and Messages `end_turn`. The same call can therefore report different finish reasons on its two routes: an Anthropic call that ends normally reports `["end_turn"]` natively and `["stop"]` through a translated route. Group by `molto.route` to compare them. Responses has no finish-reason field, so a native Responses span reports `incomplete_details.reason` for an incomplete response, such as `max_output_tokens`, and the terminal `status`, such as `completed` or `failed`, otherwise. A native Responses stream records its terminal response from `response.completed`, `response.incomplete`, or `response.failed`. The SDK raises only on a separate `error` event, so a stream that ends in `response.failed` without one returns normally: its span reports `["failed"]` with `molto.stream.outcome=completed` and `UNSET` status, as the same non-streaming response would.

Normalized usage stores a missing detail count as zero, so the cache and reasoning attributes appear only when non-zero, on every route, as the conventions recommend. Native reasoning counts come from Responses `output_tokens_details.reasoning_tokens`, Chat Completions `completion_tokens_details.reasoning_tokens`, and Messages `output_tokens_details.thinking_tokens`. The OpenAI and Anthropic APIs already include reasoning tokens in their output-token counts, as the conventions require for `gen_ai.usage.output_tokens`, so Molto reports both counts unchanged. Native cache counts come from Responses `input_tokens_details.cached_tokens` and `cache_write_tokens`, Chat Completions `prompt_tokens_details.cached_tokens` and `cache_write_tokens`, and Messages `cache_read_input_tokens` and `cache_creation_input_tokens`.

The conventions define no web-search or server-tool usage count, so `molto.usage.web_search_requests` is Molto's own key. It counts the search requests the provider reports. A translated span reports it only when the upstream reports it: a Chat Completions upstream never does.

Molto reports the provider's token counts. The one adjustment is native Messages input: the Anthropic SDK `input_tokens` excludes cached tokens, so a native Messages span reports `input_tokens + cache_creation_input_tokens + cache_read_input_tokens`. This matches the normalized usage a translated route reports for the same call.

`gen_ai.usage.cache_write.input_tokens` is the current spec key. Molto defines attribute keys as its own string constants rather than importing `opentelemetry-semantic-conventions`, which as of 0.67b1 defines only the older `gen_ai.usage.cache_creation.input_tokens`. A backend built on that package may not recognize the new key yet.

A native Chat Completions stream reports usage only when the caller sets `stream_options.include_usage`. Molto never injects that option, because native passthrough forwards the request unchanged, so these spans omit the usage attributes when the stream reports none.

### Errors

On failure, the span status is `ERROR`, the exception is recorded with `record_exception`, and these attributes are set:

| Key | Value |
| --- | --- |
| `error.type` | The normalized `APIException` subclass name when the exception or its `__cause__` is one, for example `ContextLengthExceededError`; otherwise the raw exception class name, for example `RateLimitError` or `UnsupportedInput` |
| `http.response.status_code` | Set only from a real upstream error response with status 400 or higher: the normalized cause's `response` when a Molto cause exists, otherwise the status of an SDK `APIStatusError`. Omitted when no such response exists |
| `molto.error.phase` | `setup` when the failure is raised before the coordinator returns, such as a local rejection, credential error, or HTTP error; `stream` when it is raised after the coordinator returned a stream, while the caller iterates or when `aclose()` fails |

For a recognized upstream failure, the caller receives a downstream SDK exception whose `__cause__` is the normalized Molto exception, so `error.type` checks `__cause__` rather than reporting the caller-specific SDK class. Native and translated routes therefore report the same `error.type` for the same upstream failure. Unknown errors pass through unchanged and have no Molto cause, and `UnsupportedInput` is raised directly, so their own class is the `error.type`. A raw class name such as `RateLimitError` exists in both SDKs; `molto.upstream.endpoint` identifies which SDK raised it. See [Errors](../errors.md) for the cause chain and recognition rules.

`http.response.status_code` is never synthesized. A missing-credentials error carries a synthetic `401` on the outward exception, but no HTTP call occurs and its normalized cause has no response, so the attribute is omitted. A Responses context-length failure during streaming arrives on an HTTP `200` response; the attribute is omitted there too, and `error.type` and `molto.error.phase` describe the failure.

The exception is recorded as one `exception` event without its message, because exception messages can contain request content: a rejected request's validation error quotes its input, and an upstream error can echo a request field. The event's `exception.message` is the exception's class name, and its `exception.stacktrace` lists the class and stack frames of the exception and each `__cause__` in its chain, without any messages. Frame lines show code locations, never runtime values. The type, frames, and error attributes identify the failure without the message, which never appears on an attribute, so `error.type` stays low-cardinality.

### Events

| Event | When |
| --- | --- |
| `molto.first_token` | Streaming only, at the first delta with non-empty content: text, a refusal, reasoning, or tool-call arguments. Translated routes use the first such `PartDeltaEvent`; native routes use the first such delta event of their protocol. |

The event marks the first content delta rather than the first protocol event. Responses `response.created` arrives before any generation, so the first-event time would only repeat the `httpx` span's time to first byte.

Content deltas are, per protocol:

| Route | Content deltas |
| --- | --- |
| Translated | `TextDelta`; `ThinkingDelta` with reasoning or a summary; `ToolCallDelta` with arguments |
| Native Responses | `response.output_text.delta`, `response.refusal.delta`, `response.reasoning_text.delta`, `response.reasoning_summary_text.delta`, `response.function_call_arguments.delta`, `response.custom_tool_call_input.delta`, `response.mcp_call_arguments.delta` |
| Native Chat Completions | A choice delta with `content`, `refusal`, the compatible-provider `reasoning_content` extension, or tool-call `function.arguments` |
| Native Messages | `content_block_delta` with `text_delta`, `thinking_delta`, or `input_json_delta` |

Empty deltas do not count, and neither do deltas that carry no generated content: a reasoning signature, which replaces opaque state, a tool call's name or ID alone, or a role.

## Embedding and rerank spans

`Molto.embeddings()` and `Molto.rerank()` emit one non-streaming span per call. The span has the same kind, name format, parent, status, provider, server, `molto.*` route attributes, and [error attributes](#errors) as a conversational span. It carries none of the sampling, output-token, finish-reason, or streaming attributes. These calls never stream, so a `stream` field in a native body does not set `gen_ai.request.stream`.

Embedding spans follow the [GenAI embeddings conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/main/docs/gen-ai/client-embeddings.md) and are named `embeddings {model}`:

| Key                                 | Value                                                                                      |
| ----------------------------------- | ------------------------------------------------------------------------------------------ |
| `gen_ai.operation.name`             | `embeddings`                                                                               |
| `gen_ai.embeddings.dimension.count` | Request `dimensions`, only when set as an integer                                          |
| `gen_ai.request.encoding_formats`   | Request `encoding_format` as a one-item list, only when set as a string                    |
| `gen_ai.response.model`             | Result `model`. Cohere returns no model, so its result names the effective requested model |
| `gen_ai.usage.input_tokens`         | Result `usage.prompt_tokens`                                                               |

The conventions define no rerank operation yet; [a proposal](https://github.com/open-telemetry/semantic-conventions-genai/issues/253) is open. Rerank spans therefore use the custom operation name `rerank`, are named `rerank {model}`, and report their counts under Molto's own keys:

| Key                                           | Value                                                                                          |
| --------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `gen_ai.operation.name`                       | `rerank`                                                                                       |
| `molto.rerank.document.count`                 | Number of request `documents`, only when they are an array                                     |
| `molto.rerank.top_n`                          | Request `top_n`, only when set as an integer                                                   |
| `gen_ai.response.id`, `gen_ai.response.model` | Result `id` and `model`, when the provider returns them                                        |
| `gen_ai.usage.input_tokens`                   | Result `meta.billed_units.input_tokens`, otherwise the `usage.prompt_tokens` that vLLM returns |
| `molto.usage.search_units`                    | Result `meta.billed_units.search_units`                                                        |

Rerank usage depends on the provider. In the committed recordings, VoyageAI, Jina AI, and vLLM report tokens, Cohere reports only search units, and Infinity reports neither usage nor a model. An unreported value is omitted, never recorded as zero.

A request that a translated route rejects, for example because it has an unknown field, still ends a span with `ERROR` status. An unsupported route, a body that is not a dictionary or the route's request model, a missing required `base_url`, or `organization` or `project` with a provider other than OpenAI raises before the span starts.

## Content and privacy

Spans never carry prompts, completions, tool arguments, embedding inputs, vectors, rerank queries, documents, scores, headers, or credentials. Content capture is not available; an opt-in would be a separate, explicitly approved change.

Telemetry is data, not behavior. Span attributes are derived from values the coordinator already resolved or from events the pipeline already emitted. Instrumentation never changes routing, validation, request construction, projection, or errors, and it never reads the `extra_body` or `extra_headers` request extensions. Native passthrough does not validate upstream output, so a field a provider omits is left off the span rather than raising. If recording still fails on output no extractor expects, Molto drops those attributes, logs the exception class, without its message or traceback, at `DEBUG` level through `loguru`, and the call continues unchanged. Molto's log records are disabled by default. To see them, call `logger.enable("molto")` after importing `molto`.

## Migration notes

- Importing `molto` no longer configures `loguru`. The `MOLTO_LOG_LEVEL_STDERR` setting, `molto.configs.setup_logging()`, and `molto.configs.LOGURU_FORMAT` were removed, and a leftover `MOLTO_LOG_LEVEL_STDERR` entry is ignored. An application that relied on Molto's stderr sink now gets the default `loguru` sink, which starts at `DEBUG` instead of `INFO`. To keep `INFO`, call `logger.remove()` and then `logger.add(sys.stderr, level="INFO")`.
