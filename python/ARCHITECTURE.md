# Molto Architecture

## Current scope

Molto is an LLM protocol translation library and the facade for its public coordinators. Its implemented `Molto.responses()`, `Molto.chat_completions()`, and `Molto.messages()` methods each accept one native protocol and return that same protocol to the caller.

`Molto.embeddings()` accepts an OpenAI embeddings request and returns an OpenAI SDK `CreateEmbeddingResponse`. Its separate non-streaming path supports dense embeddings through OpenAI-compatible, Cohere v2, and VoyageAI protocols. Each supported embedding `(provider, endpoint)` pair selects its own class from `upstream/registry.py`. OpenAI, Infinity, and vLLM subclass the shared `EmbeddingsClient`. Infinity and vLLM require an explicit destination through their client classes and do not inherit OpenAI's credential name; Cohere and VoyageAI keep their protocol-specific clients. The registry also defines the accepted routes, so provider selection never switches protocols. The [embedding matrix](../docs/embeddings/README.md) distinguishes implemented routes, faithful live recordings, and the engine tests that have no recordings.

`Molto.rerank()` accepts a Cohere v2 Rerank request and returns Molto's `RerankResponse`, which has the Cohere v2 Rerank response shape. Its non-streaming path supports Cohere and vLLM natively and translates to VoyageAI, Jina AI, and Infinity, with one registered client per `(provider, endpoint)` pair. See [Reranking](#reranking) for the design and the [rerank matrix](../docs/rerank/README.md) for the recorded evidence.

Three conversational upstream endpoints are implemented:

- `responses`: native Responses passthrough or cross-protocol translation through Responses;
- `chat/completions`: native Chat Completions passthrough or cross-protocol translation through Chat Completions;
- `messages`: native Anthropic Messages passthrough or translated through the normalized representation.

Native and translated routes support streaming and non-streaming requests for text, portable image input, reasoning, tools, conversation history, prompt-cache intent, lifecycle metadata, and usage. See [Reasoning and signatures](../docs/conversational/reasoning.md) for the protocol mapping and continuation contract.

## Route configuration

`endpoint`, `provider`, and `base_url` are independent:

| Concept | Purpose |
| --- | --- |
| `endpoint` | Selects the upstream wire protocol and client: `responses`, `chat/completions`, or `messages`. |
| `provider` | Identifies the implementation serving that protocol and, with `endpoint`, selects its registered client: `openai`, `anthropic`, `vllm`, or an explicit hosted provider. |
| `base_url` | Selects only the HTTP destination. |

Molto never derives provider behavior from a URL hostname. When `provider` is omitted, the coordinator uses the canonical implementation for the selected endpoint as a convenience default: OpenAI for Responses and Chat Completions, and Anthropic for Messages. An explicit provider overrides that default without changing the endpoint, while an explicit base URL changes neither the protocol nor the client.

### Endpoint selection belongs to the coordinator

Each upstream client implements one upstream wire protocol. A client must not switch or override the selected endpoint to accommodate a provider's supported protocols. Implement provider-specific clients only for protocols that the provider supports, reusing the existing protocol client where possible. For example, `GeminiChatCompletionsClient` sends Chat Completions requests; it must not present itself as a Responses client.

Any desired provider-specific endpoint default, forced switch, or override belongs in the `Molto` coordinator. Resolve the effective upstream endpoint before selecting the client and deciding between native passthrough and translation. The coordinator must preserve its downstream protocol contract: a Responses request routed through `GeminiChatCompletionsClient` uses the Responses adapter and normalized translation path.

This defines ownership of any future routing policy; it does not introduce automatic endpoint switching. The current explicit-provider behavior described above remains unchanged.

Each supported `(provider, endpoint)` route has an explicit class in `upstream/registry.py`, including thin subclasses where the shared implementation is sufficient. Prefer Responses for a model and capability it supports, then Messages, then Chat Completions. Together, Fireworks, and Bedrock each have separate Responses and Chat Completions classes; Bedrock also has a Messages class for Claude. OpenRouter uses Responses and Gemini uses Chat Completions. Each class remains single-protocol, and registering a provider does not establish support for its entire model catalog. Existing canonical OpenAI/Anthropic clients and vLLM routes remain available. Native and translated requests require a registered pair, even with an explicit base URL. Unregistered pairs fail before HTTP; registered clients retain their credentials, destination defaults, and explicit overrides. SDK resource paths are appended to the selected base URL unchanged. The coordinator never switches endpoints. Provider classes own their default destination, required credential name, and protocol-specific capability adjustments; the coordinator resolves configured credentials and explicit overrides. The shared protocol clients define no default destination. A client that does not set its own `DEFAULT_BASE_URL`, such as those of regional Bedrock and self-hosted vLLM and Infinity, therefore requires an explicit `base_url`. Bedrock's Messages client reuses the Anthropic protocol implementation with Bedrock API-key authentication and a runtime or Mantle base URL ending in `/anthropic`; the SDK appends `/v1/messages`. Claude thinking-capability lookup recognizes `claude-...` regardless of preceding provider, route, or inference-profile prefixes, leaving the wire model unchanged.

## Architectural goal

The long-term goal is for Molto to be a drop-in protocol and SDK compatibility layer without implementing a translator for every provider pair.

```text
Downstream X protocol
        |
        v
     XAdapter
        |
        v
 NormalizedRequest
        |
        v
     YClient
        |
        v
 Upstream Y protocol

 Upstream Y events
        |
        v
     YClient
        |
        v
 NormalizedEvent stream
        |
        v
     XAdapter
        |
        v
Downstream X events
```

Each downstream protocol has one adapter, and each upstream protocol has a shared client implementation with provider-specific subclasses. The subclasses inherit transport and normalization unless a provider difference requires an override. The shared Responses and Chat Completions implementations are `ResponsesClient` and `ChatCompletionsClient`; the OpenAI clients are provider subclasses like any other. Shared clients ignore output extensions they do not model, and a provider client validates only the extensions and contract it knows. Translation still composes adapters and clients instead of adding pairwise translators.

The native protocol passthrough is an identity optimization to this model. When the two protocols are identical, crossing the IR would only reduce fidelity. Cross-protocol routes still compose adapters and clients through the normalized representation.

Cross-protocol translation follows one governing principle: Molto is strict during input validation but lenient during output handling. Every accepted input field must be effected, and any output stemming from an accepted input set must be tolerated. This yields three architectural rules:

- Normalized requests are closed and lossless-or-rejected, with documented [cache-lifetime approximations](../docs/conversational/prompt-caching.md#lifetimes-and-approximations).
- Normalized outputs are open to provider extensions.
- Retaining unknown output data does not authorize projecting it into another protocol.

Documented exceptions allow omission at protocol boundaries. Chat Completions and Messages may omit optional Responses output-item IDs because they have no equivalent and do not affect model behavior. Messages silently drops caller-defined prompt-cache keys because Anthropic computes cache identity implicitly; dropping a key does not enable caching, and remaining cache options are processed independently. Translated Responses routes may ignore `include=["reasoning.encrypted_content"]` because Molto already preserves any encrypted reasoning present in the response, `include=["web_search_call.action.sources"]` because Molto requests and projects search sources whenever hosted search is declared, and `store=false` because it requests no provider-side state; `store=true` remains unsupported. Responses request normalization also omits the `format="unknown"` label on raw-only reasoning history, which names no encoding; other formats are rejected. Native passthrough forwards these fields unchanged. Responses preserves output-item IDs, including on marked assistant history. Both OpenAI protocols preserve cache keys. Portable call identities such as `ToolCall.tool_call_id` remain lossless-or-rejected.

Every semantic rejection while normalizing or projecting a cross-protocol request raises `UnsupportedInput`, a `ValueError` subclass. Protocol schema validation on translated routes remains owned by the corresponding Pydantic request model and retains its native validation errors. Molto's local public request models inherit from `ExcludeNoneModel` and reject unknown fields by default. Native routes bypass this validation. Output and event validation errors are not `UnsupportedInput`.

The following design rules continue to guide the implementation:

1. Normalize semantic concepts such as text, reasoning, tools, usage, and lifecycle state rather than mirroring a provider schema.
2. Treat streaming as canonical. Derive complete translated responses by projecting the normalized stream into downstream-native events and collecting those events instead of maintaining a second execution implementation.
3. Keep adapters free of transport and clients free of downstream formatting.
4. Keep `Molto` thin: it selects and composes components but does not translate provider fields itself.
5. Preserve unsupported provider output through an explicit escape hatch rather than expanding the IR into a union of every provider schema.
6. Optimize the public boundary for SDK compatibility while keeping the internal semantic model provider-neutral.
7. Add adapters and clients, not classes such as `OpenAIToAnthropicTranslator`.

## Dependency direction

```text
                         normalized types
                         /              \
                        /                \
        downstream adapters          upstream clients
                        \                /
                         \              /
                              Molto
```

The layers have distinct ownership:

| Layer | Owns | Must not own |
| --- | --- | --- |
| `core.py` (`Molto`) | Public orchestration facade, protocol coordinators, route selection, composition, credentials | Provider-specific field transformations |
| `providers.py` | Provider names, default protocol-to-provider selection, the immutable `ClientCapabilities` value, and model-name reasoning classification | Wire-protocol schemas or HTTP destinations |
| `adapters/` | Downstream native request to normalized request; normalized events to downstream-native events; projected native events to a complete downstream-native response | HTTP transport |
| `upstream/` | Explicit provider/protocol client registry, destination/authentication defaults, upstream request construction, provider SDK stream integration, compatibility validation, and upstream response normalization | Downstream response formatting |
| `types/normalized.py` | Provider-neutral schemas and validation for request content, response parts, deltas, lifecycle metadata, and usage | Protocol conversions, transport, or SDK lifecycle objects |
| `types/openai_*.py` | OpenAI request schemas, SDK-native result aliases, and narrow compatibility validators | Cross-protocol orchestration |

Adapters and upstream clients do not depend on each other. Protocol-specific coordinator methods on `Molto` compose them.

`BaseAdapter[NativeRequestT, NativeEventT, NativeResponseT]` owns the lifecycle of translated downstream requests and preserves the concrete downstream request, event, and response types in its interface. A coordinator creates a fresh adapter for each translated request and calls `normalize_request()` before `project_events()` or `project_response()`. Normalization retains the exact validated downstream model as `native_request`, allowing projection to consult native request fields without adding them to the normalized representation. Projection fails if normalization has not established that state. `project_events()` translates normalized output into downstream-native events; `project_response()` consumes that projected native event stream to build the complete downstream-native response. The public projection paths catch failures raised while consuming or projecting output and delegate them to `_handle_error()` so known IR errors can be expressed as downstream-native exceptions. Same-protocol passthrough skips request and output translation, but composes `project_native_events()` or `project_native_response()` around native output so failures reach the same `_handle_error()` contract.

`BaseLLMClient[NativeRequestT, NativeEventT, NativeResponseT]` preserves the concrete upstream-native types. `native_events()` accepts a streaming request dictionary or request model in the upstream protocol and yields that protocol's native SDK events, while `native_response()` accepts the corresponding non-streaming request and returns its native SDK response. Both native paths delegate failures to `_handle_error()`. The public `events()` path accepts a `NormalizedRequest`, yields `ModelResponseStreamEvent` values from `_events()`, and delegates failures to the same `_handle_error()` so native and translated routes share IR error normalization before downstream projection. Concrete clients own these transformations and the provider transport required by those methods.

`BaseHTTPClient` owns shared HTTP transport configuration and URL joining. It holds each client's `REQUEST_MODEL` and splits a native body into SDK parameters and `extra_body`. `BaseLLMClient` adds `ClientCapabilities` and event lifecycle methods.

`BaseLLMClient` declares `_make_sdk_client()` as an abstract method returning `AsyncOpenAI | AsyncAnthropic`. Responses and Chat Completions inherit the `AsyncOpenAI` implementation and `_handle_error()` from `BaseOpenAISDKClient`, which also serves embeddings and rerank. Responses also handles errors raised during streaming. All Messages providers inherit the `AsyncAnthropic` factory from `MessagesClient`, which sends the selected key in `X-Api-Key` and suppresses ambient authentication headers. Only `VLLMMessagesClient` enables `BEARER_AUTH` to send the same key as a bearer token.

Both SDK factories call `BaseHTTPClient._require_api_key()` before constructing `AsyncOpenAI` or `AsyncAnthropic`. If the resolved key is empty, this method raises Molto's `AuthenticationError` directly with a locally constructed SDK error as its cause. It builds the unsent request from the effective base URL and the client's `PATH`. Every SDK wrapper borrows the facade's HTTP client. Only `Molto.aclose()` closes it.

## Error translation

Upstream clients normalize recognized SDK failures as `APIException`; downstream adapters project them into their SDK namespace. Both native and translated routes use this pipeline for streaming and non-streaming requests. See [Errors](../docs/errors.md) for recognition rules, status mappings, and special cases.

## Instrumentation

The coordinator owns spans: only `core.py` creates and ends them, while adapters, normalizers, and upstream clients stay telemetry-free. Telemetry never influences routing or translation. `_traced` in `core.py` starts one span per coordinator call, and `MoltoStream` ends it for streams. The conversational coordinators pass upstream output through `observe` and a `SpanRecorder` (`utils/telemetry.py`), which only read it to add end attributes and the `molto.first_token` event. `_run_embeddings_or_rerank`, which serves embeddings and reranking, never streams, so it records its attributes from the final response. `record_safely` logs and drops a recording failure, so telemetry never fails a call. The [observability contract](../docs/conversational/observability.md) defines the span and its rules.

## Embeddings

Embedding routes have their own `EmbeddingEndpoint` and `EmbeddingProvider` types, separate from the conversational `LLMEndpoint` and `LLMProvider`. `embeddings` selects the OpenAI wire protocol; `cohere/embed` selects Cohere v2 Embed; `voyage/embeddings` selects VoyageAI's embedding protocol. These names select protocols, not literal URL paths. The coordinator selects a client from the embedding provider/protocol registry and rejects unregistered pairs with `ValueError`, as on conversational routes. Infinity and vLLM clients require explicit destinations. It never infers protocol support from a URL or switches endpoints.

`BaseEmbeddingsCreateRequest` tracks the pinned SDK's five body parameters. Strict scalar types preserve strings, batches, token IDs, and token batches without coercion. `OpenAIEmbeddingsCreateRequest`, `CohereEmbeddingsCreateRequest`, and `VoyageEmbeddingsCreateRequest` are sibling subclasses of it. The Cohere and VoyageAI models add each provider's native task and truncation fields, rather than claiming equivalence between similarly named controls. Each embedding client declares its request model as `REQUEST_MODEL`, and the coordinator accepts a dictionary or an instance of that model. Because the models are siblings, a request for one route is never an instance of another route's model.

The native `embeddings` route follows the conversational native routes. A dictionary body is not validated by Molto: unknown top-level properties travel through the SDK's `extra_body`, explicit nulls stay, and the SDK and provider own validation. Translated routes validate the body with their strict request model, which rejects unknown fields so that no option disappears silently. Extra body fields remain request-scoped upstream transport options, applied after projection under the restrictions in the embedding guide.

`BasePostClient` supplies the generic `_post()` transport for operations with one JSON request and one JSON response. `BaseEmbeddingsClient` extends it with the shared embedding output checks. Each protocol and provider has its own module. `EmbeddingsClient` and `OpenAIEmbeddingsClient` are in `openai.py`, `VLLMEmbeddingsClient` is in `vllm.py`, and `infinity.py`, `cohere.py`, and `voyageai.py` hold the other clients.

The native embedding client delegates to `AsyncOpenAI.embeddings.create()` and returns its parsed response directly. In particular, omission of `encoding_format` remains omitted at the method boundary, allowing the SDK to request base64 and decode it to float32 values. Explicit base64 remains a string. Native indices, order, usage, model identity, and provider extensions remain intact. The SDK builds its models without validation, so the client validates each item as an `EmbeddingVector` and requires distinct indices from zero. It does not compare the count or dimensions with the request, because `extra_body` may replace them.

Cohere and VoyageAI clients construct their own wire requests and reuse the SDK's generic HTTP transport, retries, and status exceptions. They send through `AsyncOpenAI.post()` and not `embeddings.create()`, because neither API is the OpenAI Embeddings API. Cohere uses a different path and different request and response shapes. VoyageAI's shape is similar, but `embeddings.create()` would send `base64` when the request omits `encoding_format`, and it would decode every base64 reply as float32, even when `extra_body` selects another `output_dtype`. `CohereEmbedResponse` and `VoyageEmbeddingsResponse` validate the fields that Molto maps and ignore the rest, so malformed output raises a validation error rather than a `KeyError`. Each upstream vector is strictly validated as an `EmbeddingVector`. The clients then return the OpenAI SDK `CreateEmbeddingResponse` directly, so every embedding client has the same return type and no intermediate representation exists. Cohere's response has no model identity, so its effective requested model is retained. An embedding request has no output tokens, so the provider's input token count fills both `prompt_tokens` and `total_tokens`: Cohere's `meta.billed_units.input_tokens` and VoyageAI's `usage.total_tokens`. A response without that count fails validation. Request and result cardinality checks protect input correspondence on translated routes. Unmapped provider fields are not returned, as on the conversational routes.

Embedding clients normalize recognized failures as `APIException`, like the conversational clients. Embeddings have no adapter because their request and response are already in OpenAI form, so the coordinator itself calls `raise_openai_error()` from `adapters/openai.py`, the projection that the OpenAI adapters use.

This path does not tokenize, truncate, split batches, pool vectors, or emulate asynchronous provider jobs. Multimodal inputs, contextual groups, sparse outputs, quantized vectors, and multiple vectors per input are outside the declared dense text contract. The request models cannot express them, and output validation rejects results that are not one dense vector per item. Molto does not inspect `extra_body` for them. It introduces no conversational IR fields or events.

## Reranking

Rerank routes have their own `RerankEndpoint` and `RerankProvider` types and a `RERANK_CLIENTS` registry, separate from the conversational and embedding ones. OpenAI has no rerank API, so the canonical protocol is Cohere v2 Rerank: `rerank` selects it. `Molto.rerank()` and `Molto.embeddings()` share one private coordinator, `_run_embeddings_or_rerank()`, because every provider difference lives in the clients. It rejects unregistered pairs with `ValueError`, accepts a dictionary or the client's `REQUEST_MODEL`, and projects errors with `raise_openai_error()`.

`BaseRerankRequest` tracks the pinned Cohere SDK's `ClientV2.rerank` body parameters, with string documents only. Molto owns `RerankResponse` instead of aliasing the Cohere SDK, which is not a runtime dependency. The `test` extra pins `cohere==7.3.2` so that the matched rerank tests parse their reference with the SDK. Like the Cohere SDK models, the response models keep unmodeled fields, so native provider extensions survive.

`BaseRerankClient` extends `BasePostClient` with the rerank index check: indices must be distinct, non-negative, and within the documents when Molto can count them. Results keep the upstream order, raw scores, and ties. `RerankClient` in `cohere.py` is the shared Cohere v2 wire implementation. It merges `extra_body` into the native body itself and sends it through `AsyncOpenAI.post()`. `CohereRerankClient` adds Cohere's URL and `COHERE_API_KEY`, and `VLLMRerankClient` in `vllm.py` requires an explicit destination and names no key. Translated clients, `VoyageAIRerankClient`, `JinaRerankClient` in `jina.py`, and `InfinityRerankClient` in `infinity.py`, implement `response()`: `_check_translatable()` rejects Cohere-only controls, and `_translated_response()` checks indices and maps provider usage to `meta.billed_units.input_tokens`. `InfinityRerankClient` also requires scores sorted from highest to lowest, then applies `top_n` itself, because Infinity has no top-N field. `BasePostClient._post()` returns any JSON value, such as Infinity's bare result array, for the caller to validate.

## Orchestration facade and coordinators

`Molto` is expected to expose one coordinator method per downstream protocol:

```text
Molto
  |-- responses()         implemented
  |-- chat_completions()  implemented
  |-- messages()          implemented
  `-- chat()              future dispatcher
```

Callers can use a protocol coordinator directly when they need that protocol's native request and SDK-compatible response types. Each coordinator owns its own downstream contract: it selects the route, validates requests requiring translation, composes an upstream client, and projects results back into the same downstream protocol.

A future `Molto.chat()` will be a higher-level dispatcher. It will select one of the underlying protocol coordinators and delegate to it; it should not duplicate their normalization, transport composition, or projection logic. The selection policy may use explicit caller configuration, request type, or capabilities, but that policy is not defined yet.

Each implemented coordinator performs the following work:

1. Select native passthrough or translation from the public method and `endpoint`; validate the public body as its protocol request model only for translation.
2. For a non-streaming request, return the upstream SDK response directly on a same-protocol route or collect downstream-native projected events on a translated route.
3. Resolve `provider` independently of `base_url`.
4. Resolve the API key and injected or default HTTP client.
5. Select the upstream path from `endpoint`.
6. Return either an async iterator of downstream SDK event models or the downstream SDK response model.

Each client declares its reasoning classification as the class variable `THINKING` and its Chat defaults as `REASONING_FIELD` and `EXTRA_CONTENT_NAMESPACE`. The shared protocol clients carry the canonical provider's values, and provider subclasses override only where they differ. `THINKING = None` classifies by model name, for OpenRouter and for Bedrock Responses and Chat, which serve closed and open-weight models on the same endpoints. Bedrock Messages serves only Claude and keeps `summary`. The constructor combines these defaults with the caller's Chat overrides once and exposes the result as `capabilities`. The coordinator passes that same object to the adapter, and both classify with the request's model, so adapter and client always classify reasoning identically.

Every coordinator also accepts request-scoped `extra_body` and `extra_headers` as opaque request extensions sent to the upstream. The selected provider SDK merges them into the final upstream request only after Molto has built it. Molto must never consult these extensions when choosing a route, normalizing input, constructing or translating a request, or projecting output. They must not influence any other Molto logic except the header filtering at the credential boundary described below. Translation guarantees are defined over the normalized request; callers who supply `tools`, `input`, `include`, or `web_search_options` through `extra_body` opt out of those guarantees for those extensions.

The facade filters `extra_headers` once at the credential boundary, removing credential and account-selector headers, hop-by-hop headers, ingress transport headers, and any header named in `Connection` before forwarding. After filtering, `_upstream_headers()` adds only the OpenAI account IDs supplied through the dedicated `organization` and `project` arguments. The resolved provider must be `openai`, regardless of downstream protocol or destination. The IDs stay out of the request body, normalized representation, and spans.

The returned `MoltoStream` exposes a copy of the successful upstream response headers as `response_headers`. Coordinator prefetching opens the SDK stream and captures those headers before returning, including on translated routes. Molto retains all response headers; an HTTP server using Molto remains responsible for filtering connection-specific and framing headers before constructing its downstream response.

Each coordinator selects `_run_native()` or `_run_translated()` based on the downstream protocol and upstream endpoint. For translation, the coordinator validates the request and builds its adapter with `upstream.capabilities`. The shared `_run_translated()` helper normalizes the request and enables streaming on a copy for the upstream client. The original normalized request determines whether Molto streams the projected events or collects them into a complete response.

`Molto` owns the injected or default `httpx.AsyncClient`. Short-lived `AsyncOpenAI` wrappers borrow that client and are not closed independently. Each returned SDK stream is context-managed so its response is released on completion or early termination; `Molto.aclose()` remains the only operation that closes the shared HTTP client.

## Native protocol passthrough

When the downstream and upstream protocols match, Molto skips request and response normalization. The Responses path is:

```text
Responses request
      |
      v
Molto.responses(endpoint="responses")
      |
      v
OpenAIResponsesClient.native_events()
      |
      +-- AsyncOpenAI.responses.create()
      +-- SDK-owned HTTP and SSE processing
      +-- direct SDK event yielding
      +-- narrow completed-usage compatibility normalization
      |
      v
Responses SDK event stream
```

The bypass is intentional. Normalizing a request and response that already use the desired protocol would add no semantic value and could lose provider fields, event variants, JSON representation, or native event fidelity.

Coordinator request bodies are dictionaries or the corresponding Molto request model; callers must serialize custom Pydantic models to dictionaries themselves. Molto retains native request dictionaries without protocol-model validation, preserving unknown properties, nested extensions, and explicit nulls. Molto request models use their normal `model_dump()` behavior, omitting unset and `None` fields without recovering extras discarded by serialization. SDK models nested in native request dictionaries retain SDK serialization. The SDK and upstream provider own validation, and the SDK owns native output models. SDK-local argument errors may occur before HTTP and pass through unchanged unless covered by the error translation contract. Recognized failures still cross the IR on both streaming and non-streaming native paths: the upstream client normalizes the error and the downstream adapter re-projects it, giving native passthrough the same error cause chain as a translated route.

Native passthrough applies this rule to Molto's own `extra_content.anthropic` extensions for search history and redacted reasoning too: native Responses forwards them unchanged, and the provider decides whether to accept them.

The Chat Completions path follows the same shape through `Molto.chat_completions(endpoint="chat/completions")` and `OpenAIChatCompletionsClient.native_events()`. The SDK consumes `[DONE]` as a transport terminator, and Molto exposes the yielded `ChatCompletionChunk` models directly without duplicating SDK validation work.

For a non-streaming native request, the coordinator instead calls the matching client's `native_response()` method and returns the SDK's `Response`, `ChatCompletion`, or `Message` model directly. This path retains native fidelity without introducing normalized response collection.

## Responses through Chat Completions

When `endpoint="chat/completions"`, Molto uses the normalized representation:

```text
Responses request
      |
      v
OpenAIResponsesAdapter.normalize_request()
      |
      v
NormalizedRequest
      |
      v
OpenAIChatCompletionsClient.events()
      |
      +-- construct OpenAIChatCompletionsCreateRequest
      +-- delegate to native_events()
      +-- stream through AsyncOpenAI.chat.completions.create()
      +-- consume ChatCompletionChunk SDK models directly
      +-- emit normalized lifecycle and content events
      |
      v
ModelResponseStreamEvent
      |
      v
OpenAIResponsesAdapter.project_events()
      |
      +-- synthesize Responses lifecycle events
      +-- preserve source-backed metadata and usage
      +-- generate required Responses-only item IDs
      +-- project exact completed and incomplete terminal states
      |
      v
Responses SDK event stream
```

The adapter and client remain independently reusable: the adapter knows the downstream Responses contract, while the client knows the upstream Chat Completions contract.

## Chat Completions through Responses

The reverse route uses the same IR rather than a pair-specific reverse translator:

```text
Chat Completions request
      |
      v
OpenAIChatCompletionsAdapter.normalize_request()
      |
      v
NormalizedRequest
      |
      v
OpenAIResponsesClient.events()
      |
      v
ModelResponseStreamEvent
      |
      v
OpenAIChatCompletionsAdapter.project_events()
      |
      v
ChatCompletionChunk SDK stream
```

Chat accepts `reasoning` and `reasoning_content`. Its selected field name, `extra_content_namespace`, and raw/summary classification are independent settings. The namespace selects where the thought marker, signatures, and redacted thinking payloads are read and written. Responses always uses explicit wire labels. See [Reasoning and signatures](../docs/conversational/reasoning.md).

## Normalized request model

`NormalizedRequest` holds portable request semantics. The implemented adapter normalizes:

- string input;
- text messages with `system`, `developer`, `user`, and `assistant` roles;
- raw reasoning and reasoning summaries in requests and assistant history;
- function tool definitions, tool selection, calls, and successful tool results;
- ordered mixed text/image user messages, including remote URL and data-URL images;
- role-less instructions; each instruction content part produces one `SystemPrompt`, with sequence position preserved (only the Messages projection hoists them into top-level `system`, preserving separate blocks when any system block is marked);
- model and streaming configuration;
- output-token limits, parallel-tool-call setting, reasoning effort, temperature, and `top_p`;
- prompt-cache intent: an affinity key, breakpoint mode, cache lifetime, retention policy, and positional markers on supported content parts.

Assistant conversation history uses one strict `AssistantInput` per source message, containing ordered `Thinking`, `TextOutput`, `ToolCall`, `SearchCall`, and `SearchResult` parts and an optional Responses message ID. Standalone Responses reasoning and function-call items remain top-level `Thinking` and `ToolCall` values. Hosted search calls and linked results can likewise be top-level history parts. `TextOutput` is an assistant part, not a top-level request item. This retains both the enclosing message boundary and its ordered content. `AssistantInput.id` supplies the history message ID; IDs on nested `TextOutput` parts are retained output metadata and are not used when projecting history.

Native request projection always expresses user text as a protocol content-part list: Responses uses `input_text`, Chat Completions uses `text`, and Anthropic Messages uses a `text` block. In the normalized representation, one `UserInput` corresponds to exactly one user message and each child `TextInput` corresponds to one ordered text part. Adapters and clients must not merge or split either boundary. Provider-specific part discriminators remain at the wire boundary. Assistant text parts follow the same rule: multiple text parts remain in one message, and adjacent assistant messages remain separate. Messages can retain any supported assistant part order. Within one explicit assistant message, Chat accepts leading reasoning followed by any interleaving of text and tool-call parts. It groups text and calls into separate fields, preserving order within each field while losing their interleaving. Independent reasoning parts use separate Chat assistant entries; text parts retain their array boundaries and markers, and tool calls retain distinct array entries and IDs. Chat still rejects reasoning after text or calls. This grouping never merges separate explicit assistant messages. Responses has standalone reasoning and call items, so projecting a mixed assistant message emits contiguous text runs as messages interleaved with those items.

Responses and Chat Completions also project every normalized instruction as a `developer` message with one text part, whether or not it has a cache breakpoint. Markers remain attached only to their marked parts.

Tool results follow the same canonical-part rule. `ToolReturn.content` is an ordered list of `TextInput` and `ImageUrlInput` parts. Adapters wrap a native scalar result in one text part. Responses and Messages project both part types directly. Chat Completions tool messages accept only text content, so its upstream client leaves text in the tool message and relocates images into subsequent user messages. It emits every tool response for an assistant's tool-call block contiguously before those user messages, and rejects cache markers whose prefix that relocation would change.

User images follow the same ordered-part rule: a normalized `ImageUrlInput` holds a remote URL or data URL and projects to a Responses `input_image` part, a Chat Completions `image_url` part, or an Anthropic Messages `image` block. `ImageUrlInput.from_bytes(data, media_type, detail=None)` constructs an image input with a base64 data URL from raw bytes, an explicit media type, and optional image fidelity. Chat Completions cannot represent the `original` detail value and Anthropic has no fidelity control at all, so those projections reject an unrepresentable `detail` rather than dropping it.

Responses `phase` is intentionally not normalized or synthesized. Native passthrough preserves a provider-supplied phase, but a translated stream or reconstructed assistant-history item omits it because the normalized text/reasoning sequence does not establish whether an assistant message was commentary or a final answer.

Normalized request models are strict. `NormalizedRequest` and every request-only model nested beneath it reject unknown fields. The output models inherit from `ExtraModel` and retain unknown provider fields in `extra_fields` as an escape hatch. The dual-use `Thinking`, `TextOutput`, `ToolCall`, `SearchCall`, and `SearchResult` models remain lenient when handling output but reject extras when validated as conversation input.

The IR must not become a lowest-common-denominator provider API. Concepts with clear cross-provider meaning belong in normalized fields. A downstream adapter must map every populated native input field into that representation, apply it while projecting downstream output, or reject it before it is lost. An upstream client must likewise map every populated normalized field into its target protocol or reject it explicitly, with the documented omission exceptions and [cache-lifetime approximations](../docs/conversational/prompt-caching.md#lifetimes-and-approximations). Genuinely provider-specific output remains in `extra_fields` until a portable semantic model exists.

Responses output-item IDs are distinct from portable tool-call IDs and do not affect model behavior: Responses preserves them when reconstructing history, including marked assistant text. Chat Completions and Messages omit them because neither protocol has an equivalent input field. Native passthrough preserves IDs unchanged. Portable identifiers such as `ToolCall.tool_call_id` remain required and mapped. The other omission exception is the caller-defined cache key on Messages, described below.

Reasoning effort is the normalized control for Anthropic thinking. The Messages adapter records `output_config.effort` in `NormalizedRequest.reasoning`; the Anthropic client then selects adaptive thinking with explicit effort or manual extended thinking with a preset token budget according to the target model's capabilities. Thinking mode and `budget_tokens` remain provider projections rather than new IR fields.

`NormalizedRequest.prompt_cache` holds request-wide `PromptCache` intent. A strict `CacheBreakpoint` with optional `ttl` lives on `SystemPrompt`, `TextInput`, `ImageUrlInput`, and `TextOutput` as `cache_breakpoint`. `NormalizedRequest.iter_cache_breakpoints()` traverses those markers in input order, including nested user, assistant, and tool-result content. Adapters normalize supported native markers; clients project them as OpenAI content-part `prompt_cache_breakpoint` or Anthropic block `cache_control`.

OpenAI marker presence resolves omitted mode to `implicit` and omitted lifetime to `30m`. Messages maps that minimum to `1h` on both marked blocks and top-level automatic caching; explicit mode omits the top-level control while retaining block markers. Anthropic block-only caching normalizes to explicit mode, while top-level caching selects implicit mode. OpenAI maps every explicit request or block lifetime to request-wide `30m`, retaining modes and marker positions. This rounds `5m` up but weakens a requested `1h` minimum; mixed block lifetimes collapse to one value. Omitted lifetimes remain unspecified unless another explicit lifetime sets that value. Retention is not synthesized to approximate a minimum lifetime. The [shared cache policy](../docs/conversational/prompt-caching.md) documents these default and pricing differences. Messages silently drops keys without enabling caching and rejects retention policies.

Projection validates prefix constraints at the target boundary. Messages forwards all supported markers and leaves breakpoint-count limits to the upstream. It rejects conflicting final explicit/automatic lifetimes and one-hour markers after five-minute markers. It also rejects any mid-conversation instruction when markers are present; marked system blocks remain separate. Chat rejects marked tool returns affected by image relocation, including deferred images from earlier parallel tool returns. Responses attaches assistant markers to `output_text` parts and preserves optional output-item IDs. Anthropic outer tool-result, tool-use, thinking, and tool-definition markers remain unsupported because OpenAI has no corresponding content-part marker.

## Normalized event protocol

The upstream client exposes streaming as its primitive:

```python
async def events(
    request: NormalizedRequest,
) -> AsyncIterator[ModelResponseStreamEvent]: ...
```

The current normalized grammar is:

```text
ResponseStartEvent
PartStartEvent
PartDeltaEvent*
PartEndEvent
ResponseEndEvent
```

`FinalResultEvent` is also part of the union for future result handling.

A translated stream always ends with `ResponseEndEvent` or an exception. When the native stream closes before its terminal event (Messages `message_stop`, a Responses completed or incomplete event, or a Chat finish reason), the upstream client raises `ValueError` instead of ending the normalized stream early. This applies to non-streaming translated calls as well, because they consume the same upstream stream.

For the text, reasoning, and function-tool paths:

- `ResponseStartEvent` carries the upstream response ID, creation time, model, and service tier;
- `PartStartEvent` establishes a `Thinking`, `TextOutput`, or `ToolCall` snapshot at a stable output index; native protocols normally start empty, but an initial function-argument fragment is preserved when present;
- each source reasoning, text, or function-argument chunk becomes one matching `PartDeltaEvent`;
- `PartEndEvent` carries the complete reasoning, text, or function call accumulated from the deltas;
- `ResponseEndEvent` carries terminal metadata, a required provider-neutral `TerminationReason` literal, an optional matched stop sequence, and normalized usage. The literal includes `unknown` for an incomplete response whose cause is unavailable.

Responses preserves empty reasoning items and their IDs. An empty Messages thinking block is deferred until it carries text or state. A Chat chunk without content or a signature does not start a thinking part.

Chat's role chunk starts the first part but its empty content is not emitted as a delta. Reasoning and text may interleave, so each transition between them — in either direction — ends the active part and starts a new one. A finish reason ends the active part. Usage can arrive in a later chunk, so the response ends only after the upstream SDK stream has been consumed.

Chat does not expose an end marker for each indexed tool call. Molto treats calls as contiguous: a new call index closes the preceding call, and a later delta cannot resume a closed index. This keeps normalized, Responses and Messages content-block lifecycles balanced without buffering calls.

`Thinking.content` and `Thinking.summary` are independent. Responses retains both and their separate text lifecycles. A Chat or Messages history builder selects raw content first. Its streaming projector selects the first nonempty representation for each part, including when building a non-streaming response.

Opaque reasoning state is represented as snapshots, not text. `Thinking.signature` carries the state observed at part start or part end, and `ThinkingDelta.signature_delta` replaces the prior snapshot instead of appending to it. Empty Responses `encrypted_content` normalizes to no signature and does not produce a signature delta. Responses exposes three encrypted snapshots for a reasoning item (`output_item.added`, `output_item.done`, and terminal response output), while Messages exposes only a thinking-block start signature and a later signature delta. Molto preserves the first two by mapping `added` to part start and `done` to the replacement delta; a translated terminal Responses item reuses the `done` snapshot rather than buffering the stream to reproduce a third ciphertext.

`Thinking.redacted` marks reasoning that the provider withheld. Such a part has no content or summary, and `signature` holds its opaque payload. The Anthropic client sets it for a `redacted_thinking` block, which arrives complete at its start and has no deltas, and restores that block type from it when building request history. A `thinking` block with empty text and a signature stays unmarked, so both block types keep their own wire form on replay.

Service-tier labels are retained as upstream metadata, but target protocols do not share one vocabulary. Translated Anthropic Messages responses therefore use the target default `standard`, while translated Responses and Chat Completions responses use `default`. Native passthrough remains untouched.

The normalized termination reason maps shared semantics explicitly: normal completion, output limits, stop sequences, tool calls, content filtering, pauses, refusals, context-window exhaustion, and unknown incomplete causes. Responses `response.incomplete` with missing or null `incomplete_details`, or a missing or null `reason`, becomes `unknown`; explicit reasons remain unchanged. Unknown maps to Responses incomplete with null details, Messages `end_turn`, or Chat `stop`. A genuine Messages-source pause remains `pause` and maps to Messages `pause_turn`, Responses incomplete with null details, or Chat `length`; the latter is a documented approximation for unfinished generation. A reason-less Responses incomplete cannot identify a hosted-search pause, so Messages and Chat callers lose that continuation hint. Other reasons without a target representation retain their documented normal-completion coercions.

## Hosted search and citations

`WebSearchTool` and `WebSearchToolChoice` distinguish hosted execution from client functions. Normalized models define schemas and provider-neutral validation only. Adapters normalize native search declarations and validate request-history fields; upstream clients project search declarations and choices into native requests. Both layers use the plain conversion functions in `utils/web_search.py` for shared citation, source, and search-history mappings, while retaining ownership of request assembly, selection, call/result linking, and stream lifecycle.

`SearchCall` and `SearchResult` use the existing part lifecycle and link by call identity. They are assistant history/output parts. An unfinished call may have no result, and a search error does not determine overall termination. Responses folds a call and result into one item; Messages emits separate server-tool blocks.

A Chat projection with signed reasoning requires an `extra_content_namespace`, including during hosted search. Redacted reasoning requires the namespace too. It travels in its own ordered `thought_parts` list, because the signature field holds one string and no block type, and a Chat message has no block order. The projection raises `ValueError` for a redacted block in a position that the message cannot hold, such as after text or a tool call. Search declarations and transport overrides do not select this namespace.

`TextOutput.citations` holds `WebCitation` ranges local to each text part. `CitationDelta` adds attribution, and the final snapshot is authoritative. Citation buffering belongs to the Messages adapter, exposed by the `Molto.messages()` argument `citation_policy`, which accepts `"buffer"`, `"auto"`, or `"drop"`. With Responses upstream, the default `"drop"` streams text and discards attribution; `"buffer"` waits for every text part's completed snapshot, including uncited text, before splitting it at citation boundaries. `"auto"` buffers when the normalized request declares hosted search or carries search calls, search results, or text with citations in its history; otherwise text streams and unexpected citations are dropped. The coordinator selects `"drop"` for Chat upstream regardless of the requested policy, preserving immediate text streaming and chunk boundaries because Chat normalization discards annotations. The policy never changes request construction or native passthrough. The Responses normalizer and Messages projector buffer unresolved search parts in start order, allowing ordinary parts to stream when they reach the front. No upstream client predicts citation buffering, and opaque extensions cannot influence it. The `"auto"` policy inspects only the normalized request; callers supplying search context only through `extra_body` must explicitly select `"buffer"` for attribution. Projection assigns output indices because parts can expand or disappear.

The [hosted-search contract](../docs/conversational/web-search.md) defines supported routes, reductions, failures, usage, and continuation.

The Responses downstream boundary optionally emits typed `extra_content.anthropic` on search sources and URL citations, retaining opaque source content and citation state already held in the IR. The adapter emits the extension whenever the IR holds that state, which in practice only Anthropic produces. Molto does not restrict metadata-bearing history to Anthropic: native Responses forwards it unchanged, translated Messages restores the state for any provider, and the provider decides whether to accept it. Translated Chat rejects all search history before transport. Local history schemas validate the extension eagerly and the adapter restores its existing IR fields. Shared Responses conversion helpers default to standard fields so OpenAI upstream projection does not receive the extension. No conversation store or additional normalized state container is involved.

Translated Messages request construction forwards encrypted source content and citation indices unchanged. It substitutes `"N/A"` only where the IR has no value, because the Messages schema requires both fields. Molto does not validate this state for any provider. Anthropic rejects placeholder state with an `invalid_request_error` that names the field.

The same boundary marks redacted reasoning. A Responses reasoning item carries the opaque payload in `encrypted_content`, which cannot show that the source was a `redacted_thinking` block. The adapter therefore adds `extra_content.anthropic.type = "redacted_thinking"` to the item whenever `Thinking.redacted` is set, and restores `Thinking.redacted` from it in request history. Molto does not restrict this marker to Anthropic either.

## Response collection

Streaming remains the canonical translated execution interface. The cross-protocol non-streaming path is:

```text
YClient.events()
      |
      v
NormalizedEvent stream
      |
      v
XAdapter.project_events()
      |
      v
Downstream-native event stream
      |
      v
XAdapter.project_response()
      |
      v
Downstream-native response
```

The coordinator sets the upstream normalized request to streaming even when the downstream request is non-streaming. This keeps upstream normalization identical for both translated modes. It then passes the resulting normalized events through the same downstream `project_events()` implementation used by a streaming request. Only after translation does the protocol-specific `project_response()` aggregate the projected native events.

Responses returns the inner `Response` from the terminal `response.completed` or `response.incomplete` event. Chat Completions folds projected choice deltas into one assistant message, reconstructs indexed tool calls, and applies the terminal finish reason and usage. Messages accumulates the projected message and content-block lifecycle, including text, thinking, signatures, tool input, terminal stop information, and usage, into one SDK `Message`.

Translated upstream clients do not gain a separate completion implementation, and adapters do not bypass `project_events()` to construct a response directly from normalized events. This keeps streaming and non-streaming translation aligned. Same-protocol non-streaming requests bypass both the normalized and projected-event paths: the matching client's `native_response()` returns the upstream SDK response directly.

## Responses event projection

A normalized event may project to more than one native event. The simple text projection emits:

1. `response.created`;
2. `response.in_progress`;
3. `response.output_item.added`;
4. `response.content_part.added`;
5. one `response.output_text.delta` per normalized text delta;
6. `response.output_text.done`;
7. `response.content_part.done`;
8. `response.output_item.done`;
9. `response.completed`.

The adapter owns Responses sequence numbers, output/content indices, item state, and generated message item IDs. It preserves the Chat response ID, creation time, model, delta boundaries, and mapped usage. It emits the Responses target-default service tier rather than relabeling the Chat source tier.

Chat Completions cannot provide a Responses output-item ID or exact Responses completion timestamp. These are generated or omitted according to the target contract and are not treated as independently recorded server state.

## Usage mapping

Clients normalize usage and adapters project supported fields explicitly:

| Normalized usage | Responses | Chat Completions | Messages |
| --- | --- | --- | --- |
| `input_tokens` | `input_tokens` | `prompt_tokens` | uncached + cache creation + cache read |
| `input_tokens_details.cached_tokens` | `input_tokens_details.cached_tokens` | `prompt_tokens_details.cached_tokens` | `cache_read_input_tokens` |
| `input_tokens_details.cache_write_tokens` | `input_tokens_details.cache_write_tokens` | `prompt_tokens_details.cache_write_tokens` | `cache_creation_input_tokens` |
| `output_tokens` | `output_tokens` | `completion_tokens` | `output_tokens` |
| `output_tokens_details.reasoning_tokens` | `output_tokens_details.reasoning_tokens` | `completion_tokens_details.reasoning_tokens` | `output_tokens_details.thinking_tokens` |
| `total_tokens` | `total_tokens` | `total_tokens` | sum of normalized input and output |
| `web_search_requests` | source: response-level `tool_usage.web_search.num_requests`; not projected | not reported or projected | `usage.server_tool_use.web_search_requests` |

Search counts require reported token usage and use `None` for unknown; an explicit zero remains zero. Repeated provider counts replace earlier snapshots rather than accumulating. Messages projection supplies `web_fetch_requests: 0` for this search-only scope. No search count travels through event or usage extras.

Projection builds the vendor usage object explicitly. Dumping an `ExtraModel` directly would expose its internal `extra_fields` container at the public boundary.

## OpenAI SDK types

Translated requests use local Pydantic wrappers whose fields track the corresponding SDK `create()` signature. Nested parameter types come from the pinned OpenAI SDK. Native request dictionaries bypass these wrappers; callers may still construct them explicitly for local validation.

Compatible Responses providers can return reasoning items and assistant output messages without IDs and accept those items as subsequent-turn input. The pinned SDK marks both IDs as required, so Molto uses two narrow Pydantic history models with optional IDs and eagerly validated fields. Assistant `output_text` also accepts `prompt_cache_breakpoint`, which the live OpenAI API supports but the pinned SDK schema omits. The translated Responses input schema has no untyped dictionary fallback. `web_search_call` sources also accept OpenAI's `api` sources, which the pinned SDK omits; translation rejects them because no other protocol can represent them. See [Non-URL sources](../docs/conversational/web-search.md#non-url-sources).

Response and stream result types are intentional SDK aliases:

- `OpenAIResponsesResponse` aliases `openai.types.responses.Response`;
- `OpenAIResponsesStreamEvent` annotates the SDK `ResponseStreamEvent` union;
- `OpenAIChatCompletionsResponse` aliases the SDK `ChatCompletion`;
- `OpenAIChatCompletionsStreamChunk` aliases the SDK `ChatCompletionChunk`.

SDK result aliases keep native passthrough aligned with the installed SDK. For strict validation of recorded response bodies, `OpenAICompatibleResponsesResponse` accepts an omitted or null cache-write count as `None`. Each Responses event that contains a response uses the same model. The function-call-arguments-done model also accepts an omitted `name`.

Molto does not recreate or expose the OpenAI SDK's transport-bearing `AsyncStream` runtime object. It context-manages the SDK stream internally and exposes a Molto-owned async iterator that yields SDK-native Responses events and Chat Completions chunks directly.

Generated protocol event dictionaries are validated directly with SDK model adapters.

## OpenAI SDK transport

Each OpenAI upstream client constructs a short-lived `AsyncOpenAI` wrapper with:

- Molto's shared `httpx.AsyncClient`;
- the resolved API key;
- an explicit supplied or default base URL, so SDK environment settings cannot redirect the request;
- the `max_retries` value of the call.

An absent key resolves from the setting that the client names in `REQUIRED_API_KEY`. Self-hosted vLLM and Infinity clients name no setting, so they receive the fixed non-secret `DUMMY_KEY` credential. OpenAI organization and project environment settings are suppressed so compatible-provider requests cannot leak OpenAI account metadata.

The SDK owns request serialization, authentication, HTTP, SSE decoding, terminal markers, retries, error types, and native model construction for both protocols. Each coordinator passes its keyword-only `max_retries` argument to the SDK wrapper of the call, so the caller sets only the retry limit; see [Shared routing and lifecycle](../docs/README.md#shared-routing-and-lifecycle). An omitted argument uses `openai.DEFAULT_MAX_RETRIES` on every route, including the Anthropic ones. Recognized errors on every route follow the [error translation](../docs/errors.md) contract; unknown SDK errors pass through unchanged. Native Responses preserves missing cache-write counts.

Translated clients build one validated upstream-native request model and pass it directly to native transport. Serialization at the SDK boundary retains the translated request models' unset/`None` exclusions. Native passthrough retains the supplied request dictionary, including explicit nulls. The Fireworks and Gemini Chat clients, whose input endpoints reject null top-level message fields, omit those fields on native and translated routes and leave nested values unchanged.

Native transport separates SDK body parameters from unknown top-level properties. It sends unknown properties through the SDK's `extra_body`, with explicit coordinator `extra_body` values taking precedence. Names such as `extra_headers`, `extra_body`, `extra_query`, and `timeout` inside the request body remain body properties; they cannot become SDK transport options. Nested request properties pass through the SDK's native serialization without Molto schema filtering.

SDK streams are context-managed, including when iteration ends early. The short-lived SDK wrapper is not closed because doing so would close Molto's injected HTTP client; `Molto.aclose()` owns that client's lifetime. Adapters do not perform HTTP requests; they use `httpx` only to construct the compatibility response required to project local credential failures as SDK authentication errors.

Closure propagates through the complete translated pipeline: adapter wrappers close the projector and its normalized input, client wrappers close the normalizer, and normalizers context-manage their native iterators. This releases the SDK response deterministically on collection failure, cancellation, or explicit early closure without closing the shared HTTP client.

## Replay and parity testing

Tests are playback-only. Normal runs must never record or rewrite cassettes.

Matched cross-protocol fixtures use a scenario-first layout under `tests/cassettes/conversational/matched/{scenario}/`. The [full scenario listing](../tests/cassettes/README.md#matched-cassettes) lives in the cassette README; this section only illustrates the layout:

```text
tests/cassettes/conversational/matched/
  simple_text/
    anthropic-messages-stream-00.yaml
    openai-chat_completions-stream-00.yaml
    openai-responses-stream-00.yaml
  reasoning_raw/
    vllm-messages-stream-00.yaml
    vllm-chat_completions-stream-00.yaml
    vllm-responses-stream-00.yaml
  tool_call/
    anthropic-messages-stream-00.yaml
    openai-chat_completions-stream-00.yaml
    openai-responses-stream-00.yaml
```

The naming pattern is:

```text
tests/cassettes/conversational/matched/{scenario}/{provider}-{endpoint}-{mode}-{turn}.yaml
```

Each fixture is canonical for its own downstream protocol. Matched pairs preserve source-backed values and aligned delta boundaries so translation can be compared deterministically. Responses-only output metadata remains valid native fixture data even when Chat Completions cannot reproduce it. In particular, Chat has no assistant-message `phase` equivalent, so translated event comparison omits that field instead of inferring it from reasoning or text position.

Shared translation policies live in the [conversational overview](../docs/conversational/README.md). Protocol-specific contracts live in the [Responses](../docs/conversational/protocols/openai-responses.md), [Chat Completions](../docs/conversational/protocols/openai-chat-completions.md), and [Anthropic Messages](../docs/conversational/protocols/anthropic-messages.md) guides.

Parity differs by path:

- same-protocol routes assert exact request bodies and parsed SDK stream events or non-streaming responses;
- Chat Completions to Responses compares reconstructible Responses events and validates event ordering, sequence numbers, generated IDs, and function-call identity;
- Responses to Chat Completions compares ordered text, reasoning, and function-argument deltas, finish state, and semantic usage without requiring unavailable fingerprints or identical usage-chunk placement.

Matched public-route conversations carry actual returned SDK output cumulatively into subsequent requests. Test-side SDK collection and explicit input-shape conversion remain independent of Molto's translators and collectors; saved requests supply only new user input/tool results and per-turn settings. History is checked before sending, and outgoing upstream requests remain independently compared. Cache scenarios use separate prefix-changing requests. See the [continuation checks and intentional fixture corrections](../tests/cassettes/README.md#actual-output-continuation).

## Current limitations and extension path

The public paths support text, portable image input, reasoning, client-defined functions, streamed arguments, and successful tool results. Native routes preserve hosted web search. Basic search translation supports Responses and Messages upstreams. Chat output omits hosted activity and structured citations, and requires a signature namespace for signed reasoning. Chat upstreams reject normalized search declarations and history. The implementation does not validate the issuer of opaque state. See [Reasoning and signatures](../docs/conversational/reasoning.md) and [Hosted web search](../docs/conversational/web-search.md).

Function and hosted-search definitions and tool selection use provider-neutral normalized types. Protocol-specific function schemas and tool-choice shapes remain at their adapters and clients.

Full boundary fidelity is a future-work target, not a current guarantee. Beyond the implemented assistant-history container, reaching it would require: (1) an instruction item that retains its original role, content-part grouping, and sequence position; (2) generated-output containers that retain native message and content indexes; (3) an explicit policy for native features that a target protocol cannot represent; and (4) a model- or renderer-level capability profile distinct from the endpoint schema. The current translated representation approximates these, so cross-protocol boundaries are documented in the [comparison guide](../docs/conversational/protocols/comparison.md).

To add another upstream protocol:

1. add a client that converts `NormalizedRequest` to the upstream request;
2. normalize its native stream into `ModelResponseStreamEvent`;
3. compose it from `Molto` without importing a downstream adapter into the client;
4. add cassette-backed parity tests against the downstream SDK contract.

To add another downstream protocol, add an adapter that normalizes its request and projects normalized events without performing transport.

## Hosted compatibility boundaries

Hosted clients inherit the shared protocol implementation and override observed provider differences. Gemini repairs missing tool indices by call ID or the sole known call. Already-indexed native calls pass through. The shared Chat implementation carries signatures through the configured namespace, including the observed Gemini message signature that follows its text. See [hosted providers](../docs/conversational/providers.md).

Provider conversations share `tests/upstream/test_multi_turn.py` and scenario-first `upstream_ir/` cassette names. Tests reuse actual output as history and compare independent SDK semantics. Configuration tests do not establish live provider compatibility.

OpenRouter accepts `format="unknown"` on raw-only Responses items. Other formats and formatted signed or summarized reasoning require an encoding contract. Fireworks uses the shared Responses parser and builder. All Responses clients preserve the explicit raw and summary labels.
