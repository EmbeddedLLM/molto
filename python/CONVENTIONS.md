# Conventions

## General style

- Keep implementations simple and flat.
- Follow the existing style in the file being changed.
- Prefer standard-library or existing project functionality over new abstractions.
- Use built-in collection types such as `list`, `dict`, `set`, and `tuple` in annotations. Use `typing` for constructs such as `Annotated`, `Literal`, `Protocol`, and `TypeVar`.
- Use single backticks for inline code references in Python docstrings, not double backticks.

## Layer ownership

`Molto` is the public orchestration facade. Protocol-specific methods such as `responses()`, `chat_completions()`, and `messages()` are coordinators: each selects the upstream path, validates its downstream request when translation is required, and composes adapters with clients.

- Adapters translate the downstream protocol to and from normalized types. They must not perform HTTP requests.
- Upstream clients construct provider requests, invoke provider SDK transport, apply compatibility validation where required, and normalize provider output. They must not format downstream responses.
- Type modules define schemas and validation. Normalized types must not contain protocol conversions, select routes, or instantiate clients.

Each protocol adapter and upstream client translates individual tool declarations through its `_translate_tool` method. Keep request assembly, selection, call/result linking, buffering, and stream lifecycle in those layers; normalized models contain only schemas and provider-neutral validation.

Cross-layer wire conversions for hosted web search live in `utils/web_search.py`, shared by adapters and upstream clients to prevent duplicated conversions from drifting.

A future `chat()` method is a dispatcher over those coordinators. It should select and delegate to a protocol method rather than duplicate that method's validation, normalization, composition, or projection logic.

Keep same-protocol optimizations visible in the relevant protocol coordinator. Do not hide pair-specific routing inside an adapter or client.

## Endpoint, provider, and transport

Keep these three concepts separate:

- `endpoint` selects the wire protocol and upstream client;
- `provider` identifies the serving implementation and, with `endpoint`, selects its client; and
- `base_url` selects only the HTTP destination.

Do not treat an endpoint or URL hostname as evidence about provider behavior. A coordinator may supply a documented canonical provider when the caller omits one, but an explicit provider must override that convenience default independently of the endpoint and base URL. Declare reasoning classification and Chat defaults as class variables on the client (`THINKING`, `REASONING_FIELD`, `EXTRA_CONTENT_NAMESPACE`). The client builds its `capabilities` in its constructor, and the coordinator passes them to the adapter. Use `THINKING = None`, which classifies by model name, only for hosts that serve both closed and open-weight models.

Add one explicit client per supported provider/protocol pair. Each client implements exactly one protocol. Prefer Responses when it supports the desired model and capabilities, then Messages, then Chat Completions; add separate clients when another protocol is needed for model coverage. Thin subclasses are appropriate when the shared protocol implementation is sufficient. Keep destination and credential defaults on the provider client, while `Molto` resolves configured credentials and request overrides. Set `DEFAULT_BASE_URL` only on the client of a hosted provider, beside `REQUIRED_API_KEY`, and never on a shared protocol client, because every other provider would inherit it. A client without a URL, such as self-hosted vLLM or regional Bedrock, requires an explicit `base_url`. Inherit common protocol behavior and override only demonstrated provider differences. Extend `tests/upstream/test_multi_turn.py` with actual provider recordings instead of creating a parallel conversation suite or replaying another provider's fixtures as provider evidence.

All Responses, Chat, and Messages providers inherit their shared protocol clients: `ResponsesClient`, `ChatCompletionsClient`, and `MessagesClient`. Translate known extensions there when the wire contract is shared. Keep provider-specific format checks, native transport adjustments, and the `REQUIRED_API_KEY` credential name in their provider subclasses. Do not subclass the OpenAI or Anthropic client for another provider: the subclass would inherit that provider's URL and credential name.

Keep upstream clients specific to one supported wire protocol; never switch or override endpoints inside a client. Register each supported embedding `(provider, endpoint)` pair with a distinct client class in `upstream/registry.py`, using thin subclasses of the shared `EmbeddingsClient` when its wire implementation is sufficient. Do not subclass `OpenAIEmbeddingsClient`: the subclass would inherit OpenAI's URL and `OPENAI_API_KEY`. Default destinations, explicit-URL requirements, and credential names belong to those clients. Any desired endpoint override belongs in `Molto`, before client selection and the native-versus-translated route decision. See [endpoint selection ownership](ARCHITECTURE.md#endpoint-selection-belongs-to-the-coordinator).

## Adapter and client base classes

Create a fresh `BaseAdapter[NativeRequestT, NativeEventT, NativeResponseT]` subclass instance for each translated request, specifying its concrete native request, event, and response types. Call its public `normalize_request()` before `project_events()` or `project_response()` so it can retain the validated downstream model as `native_request`. Implement protocol-specific translation in `_normalize_request()`, `_project_events()`, and `_project_response()`: `_project_events()` consumes normalized events and yields downstream-native events, while `_project_response()` consumes that projected native event stream and returns the downstream-native response. Translate known IR failures into downstream-native exceptions in `_handle_error()`. Re-raise errors without a native equivalent. Do not override the public lifecycle methods or bypass their state and error handling. Same-protocol passthrough composes `project_native_events()` or `project_native_response()` so native failures receive the same downstream-native error projection.

Every conversational upstream client must subclass `BaseLLMClient[NativeRequestT, NativeEventT, NativeResponseT]` and specify its concrete native types. Each client must implement or inherit the following methods.

- `_make_sdk_client()` returns the concrete `AsyncOpenAI` or `AsyncAnthropic` wrapper borrowing Molto's HTTP client.
- `native_events()` accepts an upstream-native request dictionary or request model, yields native SDK events, and delegates failures to `_handle_error()`.
- `native_response()` accepts an upstream-native request dictionary or request model, returns a non-streaming SDK response, and delegates failures to `_handle_error()`.
- `_events()` accepts a `NormalizedRequest` and yields normalized events, delegating transport to `native_events()`.
- `_handle_error()` translates known upstream-native exceptions into IR exceptions and re-raises errors without an IR equivalent.

The public `events()` wrapper owns error interception; do not override it. Clients do not retain adapter request state. Pass normalized requests explicitly and keep downstream-native request handling in the adapter.

Embedding clients inherit `BaseHTTPClient`, sharing transport and client ownership without artificial event methods. Keep translated request models, response models, and vectors in the separate embedding types. Native OpenAI embeddings return the SDK result directly. Cohere and VoyageAI clients build the same SDK response from validated vectors, without an intermediate model or unmapped provider fields. Preserve the SDK's omitted-encoding behavior and keep each provider's task fields on its own request model. Translated usage is the provider's input token count; a response without it fails validation. See the [embedding contract](../docs/embeddings/README.md).

Rerank clients inherit `BaseRerankClient`, which shares the single-request transport of `BasePostClient` with the embedding clients. Cohere v2 Rerank is the public contract, and Molto owns its request and response models instead of depending on the Cohere SDK. Keep each route's request model a direct subclass of `BaseRerankRequest`, never of another route's model, so a typed body for another route raises `TypeError`. Register each `(provider, endpoint)` pair with a distinct client, as for embeddings. `VLLMRerankClient` subclasses the shared `RerankClient`, never `CohereRerankClient`, so it cannot inherit Cohere's URL or `COHERE_API_KEY`. A translated client rejects Cohere-only controls with `_check_translatable()` and builds its result with `_translated_response()`, which checks indices and sets only the fields the provider reported. Keep upstream order, raw scores, and ties; never normalize scores or break ties. Set `CONTEXT_LENGTH_PHRASE` only from a recorded provider message. See the [rerank contract](../docs/rerank/README.md).

## Error translation

Follow the [error contract and recognition rules](../docs/errors.md):

- Raise normalized errors from the original SDK exception in the upstream client's `_handle_error()`. Re-raise unknown errors unchanged.
- Recognize upstream categories by error codes and SDK classes, without checking HTTP status. Retain message checks where generic SDK classes and error types cannot distinguish the category. Match provider phrases on OpenAI-compatible routes against the error body, because the openai SDK message omits non-standard error fields.
- Project HTTP errors by preserved status, retaining the upstream request, response, message, body, and `request_id`. On translated routes, copy `request_id` from the upstream SDK exception, because each SDK reads it from a different response header. On native routes, construct a fresh SDK exception; reusing the original cause would create a circular cause chain.
- For recognized stream errors, pass the actual stream response to `_handle_error()` and retain it on the normalized cause. When the SDK's credential-stripped `error.request` differs from the response's request, retain the SDK's `_error_response(response, error.request)` copy instead, which also strips followed redirect hops. Project plain SDK `APIError`, not an HTTP status error.
- Reject an empty resolved key before SDK construction. Raise Molto's `AuthenticationError` with an instance of the upstream SDK's base error class as its cause. Name the provider's `REQUIRED_API_KEY` when defined. Only missing credentials may synthesize HTTP metadata. The upstream client supplies the intended request using SDK URL joining, and the adapter supplies a `401` response. Keep the normalized response and body `None`. Other normalized errors without a response pass through unchanged.
- Document new recognition rules and cover every applicable route with [cassette-backed SDK parity](../tests/cassettes/README.md#error-cassettes). Assert the outward class, message/body, full cause chain, and real transport metadata. For missing credentials, compare against the SDK's own local failure separately. Assert Molto's provider-specific message, exception chain, intended URL, and zero HTTP calls even with unrelated SDK credentials in the environment.

## OpenAI SDK schemas

Use local Pydantic request wrappers when Molto needs a validated request model. Their field set must match the pinned SDK method signature, excluding transport arguments such as `timeout`, `extra_headers`, `extra_query`, and `extra_body`.

Use OpenAI SDK response models as aliases when the SDK already owns the wire schema. Do not copy or subclass them only to give the type a Molto module name. Tests should assert alias identity and schema parity:

```python
assert OpenAIResponsesResponse is Response
assert OpenAIChatCompletionsStreamChunk is ChatCompletionChunk
```

For the Responses event union, compare the wrapped union members with the SDK union rather than asserting that the event classes are Molto-owned.

Do not recreate or expose SDK infrastructure objects such as `AsyncStream`. Context-manage returned SDK streams for cleanup and yield SDK-native models through Molto's iterator.

The exact OpenAI SDK pin in `pyproject.toml` is the schema source of truth. When it changes, recheck request-signature parity, response aliases, event union members, field mappings, and cassette-backed parity.

Treat OpenAI Responses as the canonical behavioral reference when matching other protocols. Match their equivalent semantics and lifecycle behavior to Responses wherever the target protocol can represent them, while preserving genuine protocol-specific differences.

When translation needs a documented or cassette-backed provider extension that the SDK omits, model the narrowest extension possible. For example, extend only assistant messages with `reasoning_content`; do not weaken every translated Chat message to an untyped dictionary. Native request dictionaries retain provider extensions without requiring local schema additions.

Never switch input shapes solely to satisfy SDK or local schema restrictions. Preserve the semantically correct wire representation and supported fields; when verified provider behavior differs from the schema, add a narrow schema extension instead.

Prefer concrete lists over SDK `Iterable` annotations for supported nested request collections. Lists validate content at request construction time and keep repeated serialization from consuming it. Materialize caller-provided iterators before competing union branches can consume them while selecting an input variant.

## Pydantic field metadata

Fields on `ExtraModel` classes must use `Annotated` with a Pydantic `Field`:

```python
content: Annotated[
    str,
    Field(description="The content of the prompt."),
]
```

Use `Field` descriptions for field documentation and keep defaults outside the `Annotated` type:

```python
kind: Annotated[
    Literal["text-content"],
    Field(description="Content type identifier as a discriminator."),
] = "text-content"
```

Keep all field default assignments outside `Annotated`; do not pass defaults such as `default=None` to `Field`.

Local protocol request models inherit from `ExcludeNoneModel`, which rejects unknown fields. Native Molto model inputs and translated upstream requests use their `model_dump()` so unset and `None` values do not become unintended provider parameters. Do not recover extras discarded by model serialization. Native request dictionaries bypass these models and retain unknown fields and explicit nulls. Chat message history also retains explicit nulls when serialized from a Molto model. A provider client whose input endpoint rejects them sets `OMIT_NULL_MESSAGE_FIELDS`, which omits null top-level message fields on native and translated routes and leaves nested values unchanged; only Fireworks and Gemini do.

The cross-protocol contract is: Molto is strict during input validation but lenient during output handling. Every accepted input field must be effected, and any output stemming from an accepted input set must be tolerated. Apply it through these rules:

- Normalized requests are closed and lossless-or-rejected, with documented [cache-lifetime approximations](../docs/conversational/prompt-caching.md#lifetimes-and-approximations).
- Normalized outputs are open to provider extensions.
- Retaining unknown output data does not authorize projecting it into another protocol.

Normalized request-only models inherit from `StrictModel` and reject unknown fields. The dual-use `Thinking`, `TextOutput`, `ToolCall`, `SearchCall`, and `SearchResult` models reject extras when validated as request parts, including within `AssistantInput`. Normalized output models inherit from `ExtraModel`; `extra_fields` is an internal escape hatch for provider-specific output, not a vendor wire field. Never blindly dump a normalized model into a provider response; project supported fields explicitly.

Raise `UnsupportedInput` for semantic failures encountered while normalizing a downstream request or constructing a translated upstream request. It subclasses `ValueError` for compatibility. Do not use it for malformed provider output, invalid event order, or output projection failures; those remain output-side validation errors.

Never raise `UnsupportedInput` from `native_events()` or `native_response()`: these methods forward the selected wire protocol for SDK and provider validation without enforcing Molto's translation restrictions.

## Normalized content and events

Use explicit semantic content types and discriminated unions. In particular, one user message is a `UserInput` containing ordered `TextInput` and `ImageUrlInput` parts. One assistant-history message is an `AssistantInput` containing ordered `Thinking`, `TextOutput`, `ToolCall`, `SearchCall`, and `SearchResult` parts; do not encode roles as content-part metadata. Preserve explicit assistant boundaries and per-part markers. Keep standalone Responses reasoning and function calls as top-level items. A Responses projection emits contiguous text runs from mixed assistant content as messages interleaved with standalone reasoning and calls. Within one explicit assistant message, Chat accepts leading reasoning followed by any interleaving of text and tool calls. It groups text into `content` and calls into `tool_calls`, preserving order within each field but losing their relative order. Keep independent reasoning parts in separate Chat assistant entries; text parts retain their boundaries and markers, and tool calls retain distinct IDs. Never merge separate explicit assistant messages. Reject reasoning text after text or calls within an explicit message; shared text/tool grouping does not relax reasoning-order validation. These request containers do not change the normalized output-event grammar.

Streaming is the primitive. Upstream clients emit normalized lifecycle, part, and delta events; downstream adapters project those events. A single normalized event may produce multiple native lifecycle events.

Complete cross-protocol responses must reuse the complete streaming projection path: pass the upstream normalized event stream through the downstream adapter's `project_events()`, then pass those downstream-native events to `project_response()`. Keep collection protocol-specific because each native event grammar defines how to reconstruct its response. Responses takes the inner response from its terminal completed or incomplete event; Chat Completions accumulates choice, content, reasoning, indexed tool-call, finish, and usage fields; Messages accumulates its message and content-block lifecycle through the terminal stop. Do not collect normalized events into a parallel response representation or add a separate translated provider completion path that can drift from streaming behavior. Native same-protocol requests bypass the normalized path and return the SDK response directly.

Preserve chunk boundaries when they are observable and covered by parity tests. Do not turn an empty role-establishment chunk into a text delta.

Keep raw content, summary text, and opaque reasoning state independent. Use `thinking` only to classify unlabeled Chat or Messages input. Follow explicit Responses labels on input and retain both representations on output. Shared Responses and Messages request builders accept unsigned summaries.

For complete Chat and Messages history parts, use raw content when present and otherwise use the summary. Stream only the first nonempty representation per part. Preserve signature replacement and attachment boundaries independently. See [Reasoning and signatures](../docs/conversational/reasoning.md).

Redacted reasoning is a signature-only part with `Thinking.redacted` set. Emit its `extra_content.anthropic` marker on Responses output whenever the flag is set. In the Chat projection, emit each redacted block once as an indexed `redacted_thinking` entry of the `thought_parts` list under the `extra_content_namespace`, and keep it out of the signature state. When the message also has its own reasoning, emit one `thinking` entry at the position of that reasoning. Raise `ValueError` for an order that a Chat message cannot hold, instead of moving a block. Reject redacted reasoning there without a namespace. Reject it in the Chat and Responses request builders, because the payload is Anthropic state.

Map prompt-cache intent according to the [shared cache policy](../docs/conversational/prompt-caching.md). Keep positional markers in `CacheBreakpoint` on supported content parts, and use `NormalizedRequest.iter_cache_breakpoints()` for shared traversal. OpenAI marker presence resolves omitted mode and lifetime to implicit and `30m`; Messages maps that lifetime to `1h` for blocks and automatic caching. Explicit mode preserves markers while omitting automatic caching. Anthropic block-only input selects explicit mode. OpenAI projects every explicit request or block lifetime as one request-wide `30m` TTL, preserving mode and marker positions. This rounds `5m` up but weakens the requested `1h` minimum and collapses mixed lifetimes. Leave an omitted lifetime unspecified unless another explicit lifetime supplies the shared TTL; do not synthesize retention to approximate a minimum lifetime. Document retention and pricing differences.

Preserve the prefix ending at each marker. Keep marked system blocks separate; reject hoisting mid-conversation instructions when markers exist and marked Chat tool returns affected by image relocation. Validate Messages cache controls after projection: matching final explicit/automatic lifetimes and one-hour markers before five-minute markers. Forward all supported markers and leave breakpoint-count limits to the upstream. Reject Anthropic markers on outer tool-result, tool-use, thinking, and tool-definition objects without corresponding OpenAI parts. Responses assistant history must use `output_text` content, preserving markers and optional output-item IDs. OpenAI rejects assistant `input_text` content even though the SDK easy input-message schema permits it. Messages silently drops caller-defined keys without enabling caching, processes remaining options independently, and rejects retention policies.

Map usage semantically and construct the public usage payload explicitly. This prevents internal `extra_fields` containers and source-only usage details from leaking into the target protocol.

## Same-protocol passthrough

Require an explicitly registered `(provider, endpoint)` pair for native and translated routes, including requests with an explicit base URL. Reject unregistered pairs before HTTP. Preserve the registered client's credentials, destination defaults, and explicit overrides. Do not infer a different endpoint or rewrite an explicit base URL. Gemini repairs only missing native tool indices using call identity; already-indexed chunks bypass Molto index/identity validation, with no guarantee against mixed-stream collisions.

When downstream and upstream use the same protocol, preserve the native protocol instead of round-tripping through the normalized IR.

- Preserve the request dictionary, including unknown properties, nested extensions, and explicit nulls, without validating it against Molto's protocol model.
- Accept dictionaries or the corresponding Molto request model as coordinator bodies. Callers must serialize custom Pydantic models themselves. On native routes, use Molto models' normal `model_dump()` and retain SDK serialization for SDK models nested in dictionaries.
- Yield the SDK's native event or chunk models directly for streaming requests.
- Return the SDK's native response model directly for non-streaming requests.
- Do not route a native event or response through the normalized IR.

The bypass belongs in the relevant coordinator; transport remains in the matching upstream client.

## OpenAI SDK transport

Construct each short-lived `AsyncOpenAI` wrapper with Molto's injected `httpx.AsyncClient`, the resolved API key, an explicit supplied or default base URL, and the `max_retries` value of the call. Resolve an absent API key from the setting named by the client's `REQUIRED_API_KEY`. A client that names none, such as vLLM or Infinity, receives the fixed non-secret `DUMMY_KEY` credential. Suppress OpenAI account IDs from the SDK environment on every route. Apply explicit `organization` and `project` arguments after filtering `extra_headers` and only for the resolved OpenAI provider.

Treat coordinator `extra_body` and `extra_headers` as request-scoped upstream transport options, not native protocol body fields or normalized semantics. Strip client credentials, account selectors, connection-specific fields, request framing, and proxy topology headers before passing `extra_headers` to a provider SDK. Capture successful SDK response headers before consuming events and expose a copy on the returned `MoltoStream`; do not filter response headers in the library, because an HTTP adapter must apply filtering for its own downstream transport.

Pass native request properties recognized as SDK body parameters through the corresponding arguments and route unknown top-level properties through SDK `extra_body`. Explicit coordinator `extra_body` takes precedence. Request-body keys named `extra_headers`, `extra_body`, `extra_query`, or `timeout` remain body properties; never expand them as SDK transport options.

Context-manage every returned SDK stream so completion and early termination release its response. Do not close the short-lived SDK wrapper because it borrows Molto's shared HTTP client; only `Molto.aclose()` closes that client.

Propagate closure through every intermediate iterator as well. An `async for` loop does not close its input when its enclosing generator is closed. Adapter lifecycle wrappers close both the projector and its normalized source; client wrappers and normalizers close their input generators. Collection errors, cancellation, and explicit early closure must release the HTTP response before returning control to the caller. The one exception is `MoltoStream.aclose()` called while a cancelled reading task is still unwinding: that task releases the response when it finishes, which can be shortly after `aclose()` returns.

Let the SDK own request serialization, authentication, HTTP, SSE decoding, terminal markers, retries, non-success responses, and OpenAI exception construction. Preserve the original SDK exception for unknown errors. Map only the known semantic errors covered by the documented error translation contract, on native and translated routes alike; do not add compatibility wrappers for the previous `httpx` errors.

Yield native SDK Responses events and Chat chunks directly. Preserve unknown cache-write counts as `None` throughout translation. Keep an explicit zero distinct.

## Unsupported semantics

Avoid rejecting inputs based on provider restrictions that may change, such as cache-breakpoint counts or model-specific limits. Leave those checks to the upstream when Molto can faithfully forward the input. Local validation should enforce Molto's translation requirements, not duplicate evolving provider policy.

Reject unsupported roles, content parts, request modes, and event types explicitly. Never silently drop a field that changes request meaning. This rule is aspirational for the Messages client's stream loop: it inspects only the six handled `RawMessageStreamEvent` types and silently ignores any other variant (documented in the [Messages guide](../docs/conversational/protocols/anthropic-messages.md)), diverging from the Responses client, which raises for unknown stream events. Tightening the Messages path is tracked future work. Retaining a value in `extra_fields` is not evidence that an upstream protocol supports it.

For cross-protocol requests, a downstream adapter must map each populated native field into `NormalizedRequest`, apply it while projecting the downstream response, or reject it. An upstream client must map each populated normalized field into its native request or reject it when the target protocol cannot preserve the semantics, except under the documented [cache-lifetime approximation policy](../docs/conversational/prompt-caching.md#lifetimes-and-approximations). The documented omission exceptions are optional Responses output-item `id` values on Chat Completions and Messages, caller-defined prompt-cache keys on Messages, the `format="unknown"` label on raw-only Responses reasoning history, and the behavior-neutral Responses settings `include=["reasoning.encrypted_content"]`, `include=["web_search_call.action.sources"]`, and `store=false` on translated routes. Native passthrough forwards these fields unchanged, and `store=true` remains unsupported for translation. Messages computes cache identity implicitly and must not enable caching from a key alone. These exceptions do not apply to portable identifiers such as `ToolCall.tool_call_id`. Keep target-specific compatibility checks with the relevant wire conversion: adapters validate native hosted-search declarations, and upstream clients reject normalized options that their protocol cannot represent.

Prefer semantic normalized types over SDK parameter types. Any SDK type retained inside the normalized IR is transitional coupling and should not spread to new adapters or clients.

## Matched cassettes

For hosted search, compare native SDK values exactly and translated values under the [reduction contract](../docs/conversational/web-search.md). Assert citation associations, sources, call/result linkage, usage, and lifecycle independently of text chunk placement. Synthetic cases supplement recordings; they are not provider evidence.

Read [`tests/cassettes/README.md`](../tests/cassettes/README.md) before adding or updating cassette fixtures. It distinguishes faithful provider recordings from deliberately edited matched cassettes and documents the encrypted-reasoning exception.

If recorded fields fail validation against the pinned SDK, follow the [SDK schema mismatch rule](../tests/cassettes/README.md#sdk-schema-mismatches): request a fresh developer recording and report the affected verification as pending. Do not introduce compatibility defaults or weaken validation solely to make an existing cassette pass.

Matched cross-protocol cassettes use:

```text
tests/cassettes/conversational/matched/{scenario}/{provider}-{endpoint}-{mode}-{turn}.yaml
```

Examples:

```text
tests/cassettes/conversational/matched/simple_text/openai-responses-stream-00.yaml
tests/cassettes/conversational/matched/simple_text/openai-chat_completions-stream-00.yaml
tests/cassettes/conversational/matched/reasoning_raw/vllm-messages-stream-00.yaml
```

Matched cassettes represent semantically equivalent requests expressed in each protocol's native schema, not identical request bodies. When a behavior-changing setting has protocol-specific field names, include its equivalent in every matched request, even if some protocols make it optional. Retain fields required by a protocol; do not remove them merely because a counterpart protocol makes the equivalent optional. For example, match Anthropic `max_tokens` with Responses `max_output_tokens` and Chat Completions `max_completion_tokens`.

Treat each cassette as authoritative native wire data for its own downstream protocol. For cross-protocol matching, the Responses cassette is the canonical behavioral reference. For embeddings, the OpenAI Embeddings cassette is the canonical reference, as described in the [cassette README](../tests/cassettes/README.md#matched-embedding-cassettes). Paired fixtures may align source-backed IDs, timestamps, model, usage, and delta boundaries, but each must remain valid native wire data.

When Responses exposes `added`, `done`, and terminal encrypted snapshots but Messages exposes only a start signature and a later delta, preserve `added` and `done`. Do not buffer a stream solely to retrofit the separately observed terminal ciphertext. A deliberately curated continuation may use the prior turn's `done` snapshot in both native request fixtures when testing this cross-protocol policy; document and test that exception explicitly.

For native passthrough, compare parsed SDK events. For translated streams, compare reconstructible semantics and separately validate target-protocol lifecycle invariants. Do not require metadata or chunk placement that the source protocol cannot represent without buffering.

Responses assistant-message `phase` is source-backed native metadata, not a default that can be recovered from a Chat Completions result. Preserve it on native Responses paths. For Chat-to-Responses event parity, remove it from both sides of the reconstructible comparison; never infer `commentary` or `final_answer` from reasoning presence, message order, or text content.

Never record cassettes during a normal test run. New cassettes must come from an approved recorded source. Moving or renaming a cassette must not alter its bytes.

## Implementing protocol features

Use the following workflow when adding a feature shared by Responses and one or more other protocols:

1. Record semantically equivalent Responses and counterpart protocol conversations into a staging directory such as `/tmp/molto-recordings`, outside pytest, using native SDKs independently of Molto. Use the established scenario-first filenames, such as `upstream_ir/tool_use/togetherai-responses-stream-00.yaml`; no manifest or separate recording corpus is needed. Review all fields for secrets and private content, validate against native SDK types, then promote unchanged originals into the scenario directory and commit them. Create separate matched copies only after this baseline exists; raw captures must never go directly into `matched/`.
2. Add or extend deterministic matching tooling when the current tooling cannot align the new scenario. Use Responses as the canonical input and modify only the non-Responses fixture fields needed to express equivalent native requests, align source-backed response values, and align observable chunk boundaries. Never copy a Responses request body into another protocol or rewrite transport metadata, and keep every transformed fixture valid native wire data.
3. Run the matching tooling on each non-Responses cassette paired with the canonical Responses cassette.
4. Review every resulting cassette diff before implementation. The diff must contain only intentional, representable alignment changes and must not remove meaningful native fields. If it does not, correct the matching logic and repeat the matching and review steps. Commit the reviewed matching-tool and cassette changes before implementation.
5. Add a failing interface test covering all applicable routes: same-protocol passthrough for every participating protocol and both translation directions between Responses and each counterpart protocol. Assert translated upstream request bodies exactly; response parity alone cannot prove that request features reached the upstream protocol.
6. Implement request schemas and native transport support until all same-protocol routes pass without crossing the normalized IR.
7. Add the smallest provider-neutral representation and the required downstream-adapter and upstream-client mappings until all cross-protocol routes pass. Explicitly reject semantics that a target protocol cannot represent, except for the documented omission and cache-lifetime approximation policies above.

Schema-union note: a shared field name does not guarantee an identical nested shape. Validate each nested union before copying a shared-name field into another protocol. For example, Chat only emits non-empty `logprobs` when a request also sets `logprobs: true`, so copying `top_logprobs` alone is insufficient once structured-output or log-probability support is added.

Run all implementation tests in cassette playback mode. Actual translated output may be written to a temporary location for diagnosis, but it must never be promoted automatically to an expected fixture.

## Verification

Public protocol behavior requires cassette-backed parity coverage against parsed OpenAI SDK events.

Keep reusable SDK stream collectors and protocol lifecycle assertions in `molto.utils.test`, with no imports from test modules. Keep scenario-specific expectations in their tests and pytest fixtures and hooks in `conftest.py`.

Log probabilities are not yet transported through the normalized path. Until support lands, `python/molto/utils/test.py` drops empty `logprobs` from reconstructible Chat chunks behind a TODO, so tests must not assert a `logprobs` value; update the helper when log-probability support is implemented. IR and request-mapping unit tests are supplementary, not a replacement.

After changes, run focused replay tests, full `pytest`, and the formatting and lint commands from `.github/workflows/lint.yml`. Report pre-existing failures without changing unrelated files.
