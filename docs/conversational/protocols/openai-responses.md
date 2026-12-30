# OpenAI Responses

Use `Molto.responses()` when your application speaks the OpenAI Responses protocol. Molto returns OpenAI SDK Responses events for a streaming request and an OpenAI SDK `Response` for a non-streaming request, whether the provider exposes Responses, Chat Completions, or Anthropic Messages.

This guide describes the Responses wire contract and both directions of translation. For routing, shared parity rules, and provider capability policy, start with the [conversational overview](../README.md).

## At a glance

| Setting                   | Value                                   |
| ------------------------- | --------------------------------------- |
| Application method        | `Molto.responses()`                     |
| Native upstream endpoint  | `endpoint="responses"`                  |
| Default upstream provider | `openai`                                |
| Translation request model | `OpenAIResponsesCreateRequest`          |
| Stream items returned     | OpenAI SDK `ResponseStreamEvent` models |
| Non-stream response       | OpenAI SDK `Response`                   |
| Supported modes           | Streaming and non-streaming             |
| Other upstream endpoints  | `chat/completions`, `messages`          |

`endpoint` selects the upstream wire protocol, `provider` selects the serving implementation and its registered clients, and `base_url` selects only the HTTP destination. Molto never infers provider behavior from a URL.

## When to use Responses

Use Responses as the application protocol when you want typed output items, explicit item and content lifecycles, separate raw-reasoning and reasoning-summary events, or function calls represented as first-class items. It is also Molto's canonical behavioral reference for cross-protocol parity.

Use same-protocol passthrough when the provider already exposes Responses and you need native features beyond the translated subset. Use a translated route when your application must retain the Responses interface but the provider offers only Chat Completions or Messages.

## Quickstart

### Native Responses passthrough

```python
import asyncio

from molto import Molto


async def main() -> None:
    async with Molto() as molto:
        async with await molto.responses(
            body={
                "model": "gpt-5",
                "input": "Explain why the sky is blue in one paragraph.",
                "stream": True,
            },
            endpoint="responses",
            provider="openai",
        ) as stream:
            async for event in stream:
                print(event)


asyncio.run(main())
```

The matching method and endpoint select native passthrough. Molto preserves the request dictionary for SDK and provider validation; neither it nor the returned SDK events cross Molto's normalized representation.

### Responses over another upstream protocol

Change only the route settings. This example sends a Responses request to an Anthropic Messages endpoint and still yields OpenAI Responses events:

```python
async with Molto() as molto:
    async with await molto.responses(
        body={
            "model": "claude-sonnet-5",
            "input": "Hello!",
            "max_output_tokens": 1024,
            "stream": True,
        },
        endpoint="messages",
        provider="anthropic",
    ) as stream:
        async for event in stream:
            print(event)
```

Use `endpoint="chat/completions"` for a Chat Completions upstream. Context-manage both `Molto` and the returned stream so early termination releases the HTTP response. If context managers are impractical, call `await stream.aclose()` and then `await molto.aclose()` in `finally` blocks.

For a non-streaming result, set `stream=False` or omit it and await the same method normally. A native route returns the provider's SDK `Response` directly. A translated route still executes the upstream streaming path internally, projects OpenAI Responses events, and returns the inner `Response` from its terminal event.

## Native wire contract

### Requests and conversation history

Responses accepts a string `input` or an ordered list of heterogeneous input items. A string is shorthand for one user input. The list can contain message items, reasoning items, function calls, function-call outputs, and other types defined by the pinned OpenAI SDK. Message items can contain ordered content parts.

The pinned SDK accepts `user`, `assistant`, `system`, and `developer` message roles. It does not impose role alternation or require either instruction role to appear first. Schema validity does not imply that every model renderer gives those roles identical precedence.

Top-level `instructions` is separate from `input[]`; it is not a message boundary. Native passthrough preserves this distinction. On translated routes, Molto normalizes it as a leading instruction alongside system and developer messages, so their original source and role identity are not recoverable.

Translated Responses request validation follows the pinned OpenAI SDK schema, with narrow compatibility models for provider history that omits reasoning-item or assistant message IDs and for input images whose default `detail` is omitted. Accepting a field at this boundary does not mean that the normalized path can translate it. Native request dictionaries bypass this validation.

### Output and streaming lifecycle

A Responses stream exposes several nested lifecycles:

1. The response starts with `response.created` and may report `response.in_progress`.
2. Each typed output item has `response.output_item.added` and `response.output_item.done` events at an `output_index`.
3. Text and reasoning inside an item have content or summary lifecycle events and deltas at a `content_index` or `summary_index`.
4. A terminal `response.completed`, `response.incomplete`, or `response.failed` closes the response.

These streaming boundaries describe generated output; they are not request message or model-turn boundaries. Responses output items may also be converted into different model-visible turns by the provider's renderer.

Native Responses can distinguish multiple inner content parts within one output item. Molto's normalized stream represents the output-item index, but not the inner content index. A translated route therefore collapses that distinction and reconstructs a single inner part at index `0`. Projection state is keyed by `output_index`, so interleaved lifecycles are representable in principle. No cassette exercises interleaving, so it is unverified rather than known-broken.

### Assistant phase

An assistant output message may carry `phase="commentary"` or `phase="final_answer"`. This is source-backed Responses metadata. Native passthrough preserves it. Chat Completions and Messages do not expose an equivalent value, so translated Responses results and reconstructed Responses history omit it. Molto never infers phase from reasoning presence, output order, or text.

## Native passthrough

`Molto.responses(endpoint="responses")` performs these operations:

- preserves the request dictionary, including unknown properties, nested extensions, and explicit nulls;
- delegates request serialization, authentication, HTTP, retries, response parsing, and OpenAI exception construction to `AsyncOpenAI.responses.create()`;
- yields the SDK's `ResponseStreamEvent` models directly when streaming; and
- returns the SDK's `Response` directly when non-streaming.

Neither native result path crosses the normalized representation. The stream retains native event variants, fields, item IDs, phases, lifecycle shape, and service tier; the non-streaming path retains the native response model directly. The SDK and provider own request validation. Request bodies may be dictionaries or `OpenAIResponsesCreateRequest` models; models use their normal `model_dump()` behavior. Errors follow the [shared policy](../../errors.md).

Native passthrough forwards `include` and `store` unchanged. Their behavior-neutral treatment described below applies only when Responses is translated to Chat Completions or Messages.

Native passthrough also forwards Ultrafast (`service_tier: "ultrafast"`), Pro mode (`reasoning.mode: "pro"`), and persistent reasoning (`reasoning.experimental.persistent`, the hosted `clock` tool, and the `reasoning_deadline`, `current_time_reminder`, `clock_call`, and `clock_call_output` items), with [recorded parity coverage](../../../tests/cassettes/README.md#native-only-feature-recordings) for each. `OpenAIResponsesCreateRequest.service_tier` uses the SDK `ServiceTier` type, so typed requests also accept `ultrafast`. Translated routes reject any `service_tier`, `reasoning.mode`, `reasoning.experimental`, the `clock` tool, and these four item types with `UnsupportedInput` before sending a request.

Unknown top-level body properties reach the SDK through `extra_body`; explicit caller `extra_body` overrides take precedence. Molto's own `extra_content.anthropic` extensions for search and [redacted reasoning](#redacted-reasoning) are forwarded unchanged, like any other property, and the provider decides whether to accept them. See the [shared input policy](../README.md#cross-protocol-contract) for model serialization and null handling.

Native Responses transport yields the parsed SDK event. Missing or null `input_tokens_details.cache_write_tokens` remains unknown. An explicit zero remains zero.

## When the application speaks Responses

When `endpoint` is `chat/completions` or `messages`, the Responses adapter first normalizes the request. The selected upstream client then emits a normalized event stream, and the same adapter projects that stream into SDK-native Responses events.

```text
Responses request
      |
      v
Normalized request -> selected upstream protocol
      |
      v
Normalized event stream
      |
      v
Responses lifecycle and SDK events
```

For a translated non-streaming request, this projected Responses event stream is passed to `OpenAIResponsesAdapter.project_response()` rather than returned to the application. The upstream request still runs in streaming mode, so both translated result modes share the same normalized events and Responses projection.

### Downstream request normalization

The implemented normalized path accepts:

- string input and text messages with `system`, `developer`, `user`, and `assistant` roles.
- ordered mixed text and image user input, using remote URLs or base64 data URLs. An image part with a `file_id` is rejected, even when it also has an `image_url`.
- raw reasoning and reasoning-summary history. The `format="unknown"` label is accepted and omitted only for raw-only history; named formats and formatted summary/signature state are rejected. Native passthrough preserves the field.
- client-defined function tools, tool choice, parallel-call control, calls, successful results, and streamed JSON argument deltas. A tool or call with `async=true` is rejected.
- `prompt_cache_key`, `prompt_cache_options`, `prompt_cache_retention`, and supported content-part `prompt_cache_breakpoint` markers. Within `prompt_cache_options`, only `mode` and `ttl` are supported; `prewarm=true` and `comparison_response_id` are rejected.
- model, streaming mode, output-token limit, reasoning effort, temperature, `top_p`, and `include_obfuscation` when the upstream protocol has an equivalent stream option.
- within `reasoning`, only `effort` and `summary`. Other populated members, such as `mode`, `context`, and `experimental`, are rejected.
- the behavior-neutral compatibility settings `include=["reasoning.encrypted_content"]`, `include=["web_search_call.action.sources"]`, and `store=false`, which are accepted and omitted from the translated upstream request.

One user message remains one user message, and its ordered text and image parts remain ordered. Consecutive user messages are not merged by Molto, although an upstream provider or model renderer may combine them into one model-visible turn.

System and developer messages both become role-less normalized instructions. A multipart instruction message becomes multiple instruction values, losing its role and enclosing boundary. Each assistant message becomes one `AssistantInput` retaining its optional message ID and ordered text parts, including part markers. Standalone reasoning and function-call items remain separate normalized items; multiple reasoning parts of the same representation are joined within their normalized reasoning value.

Unsupported item types, content parts, non-successful tool outcomes, and populated request-wrapper fields outside the implemented normalization surface are rejected on translated routes. Nested request settings are validated independently; accepting their top-level container does not authorize unsupported members. Documented omissions are optional Responses output-item IDs on Chat Completions or Messages, caller-defined prompt-cache keys on Messages, and `format="unknown"` on raw-only reasoning history. Output-item IDs remain valid normalized history and are preserved by Responses, including marked assistant history; Messages drops cache keys without enabling caching and processes cache options independently. Encrypted-reasoning inclusion is ignored because Molto already preserves any encrypted reasoning returned by the provider, search-source inclusion because Molto requests and projects sources whenever hosted search is declared, while disabled storage is ignored because it requests no provider-side state; `store=true` is rejected. Messages has no obfuscation field, so a Responses obfuscation request is not portable to that endpoint. Supported content-part `prompt_cache_breakpoint` values become normalized positional markers. Assistant markers use `output_text` parts and preserve optional output-item IDs.

### Downstream event projection

For a simple text result, Molto synthesizes this Responses sequence:

```text
response.created
response.in_progress
response.output_item.added
response.content_part.added
response.output_text.delta...
response.output_text.done
response.content_part.done
response.output_item.done
response.completed or response.incomplete
```

One normalized event can produce several Responses events. Molto owns the sequence numbers, item and content lifecycle, output indices, statuses, and any required item IDs. It preserves source-backed response IDs, models, text, reasoning, function-argument delta boundaries, termination semantics, and usage.

The source of metadata depends on the upstream endpoint:

| Responses value       | Chat Completions source                      | Messages source                              |
| --------------------- | -------------------------------------------- | -------------------------------------------- |
| Response ID           | `id`, preserved                              | message `id`, preserved                      |
| `created_at`          | Chat `created`, preserved                    | Local time when `message_start` is observed  |
| Model                 | `model`, preserved                           | message `model`, preserved                   |
| Output-item ID        | Generated unless a normalized item ID exists | Generated unless a normalized item ID exists |
| Sequence number       | Generated monotonically from `0`             | Generated monotonically from `0`             |
| Inner content index   | Reconstructed as `0`                         | Reconstructed as `0`                         |
| `phase`               | Omitted                                      | Omitted                                      |
| Service tier          | Target default `default`                     | Target default `default`                     |
| Exact completion time | Unavailable and omitted                      | Unavailable and omitted                      |

Generated values are valid target structure, not recovered server state. In particular, a Chat tool-call ID maps to Responses `call_id`; it is never reused as the enclosing function-call item's ID. That output-item ID is independent and may need to be generated.

### Downstream non-streaming response projection

`OpenAIResponsesAdapter.project_response()` consumes the already projected Responses SDK events. A terminal `response.completed` and `response.incomplete` event each carry the full response object in their `response` field; the projector returns that inner SDK `Response` unchanged. A projected stream that ends without either terminal event cannot produce a valid non-streaming response and is rejected.

The response projector does not reconstruct output items from normalized events. The terminal event produced by `project_events()` remains the source of truth, so streaming and non-streaming Responses results share IDs, output ordering, status, incomplete details, usage, and request-backed envelope fields.

## When the provider exposes Responses

When another Molto method selects `endpoint="responses"`, the Responses client projects a normalized request to the native Responses schema and normalizes the provider's SDK event stream for the downstream adapter.

### Upstream request projection

The Responses client maps normalized input as follows:

| Normalized value         | Responses request                                                        |
| ------------------------ | ------------------------------------------------------------------------ |
| Instruction              | `developer` message at the same normalized sequence position             |
| User input               | One `user` message with ordered `input_text` and `input_image` parts     |
| Raw reasoning            | Completed `reasoning` item with `reasoning_text` content                 |
| Reasoning summary        | Completed `reasoning` item with summary and any supplied encrypted state |
| Assistant text run       | Completed assistant `message` with ordered `output_text` parts           |
| Function call            | Completed `function_call` item                                           |
| Function result          | `function_call_output` with ordered text and image parts                 |
| Output-token limit       | `max_output_tokens`                                                      |
| Function definition      | Responses function tool                                                  |
| Tool selection           | Responses `auto`, `none`, `required`, or named function choice           |
| Prompt cache             | `prompt_cache_key`, `prompt_cache_options`, `prompt_cache_retention`     |
| Content cache breakpoint | `prompt_cache_breakpoint` on supported text/image parts                  |

Every normalized instruction is emitted as a `developer` message with one `input_text` part; an original `system` role cannot be reconstructed. Contiguous text parts of one assistant input become one assistant message with ordered `output_text` parts. Reasoning or function calls between text parts become standalone items, so they split the surrounding text into separate Responses messages. Assistant `phase` remains omitted.

Responses supports image fidelity controls, including `original`, but the source protocol may not. Images from Messages therefore have no `detail` value. Images from Chat Completions preserve supported detail values; a value that the target counterpart cannot represent is rejected at that counterpart's boundary instead of being silently discarded.

Only successful tool results are portable to OpenAI protocols. Function `call_id`, name, JSON arguments, results, and ordering are preserved. A normalized function call may also retain its Responses output-item `id`, but the portable identity used to pair a result with a call is `call_id`.

If a normalized request came from Messages, Molto sets `stream_options.include_obfuscation=false` because Messages has no obfuscation setting; omitting the field could select a provider default that is not equivalent to Anthropic's stream. More generally, only explicitly normalized request fields are emitted.

Reasoning effort is a portable control. A normalized reasoning effort is carried into the Responses `reasoning` object as-is without per-model clamping; see [Effort and thinking budgets](../reasoning.md#effort-and-thinking-budgets) for how Chat Completions and Messages requests (including `budget_tokens` and `output_config.effort`) map to normalized effort. Responses-only features such as conversation references, previous-response state, hosted tools other than basic web search, and background execution require an explicit mapping or rejection before they can be translated from another protocol.

Reconstructed reasoning history omits the output lifecycle `status` field. The live OpenAI API rejects that field on reasoning input, even though the SDK schema permits it. Raw content, summary text, item IDs, and encrypted state are preserved. The translated history builder uses an empty `content` array when no raw text was supplied. Native passthrough still forwards the caller's request for provider validation.

### Upstream event normalization

The Responses client emits one normalized response start, one part lifecycle per supported output item, each source delta as a matching normalized delta, and one response end. Empty role or lifecycle echoes do not become content deltas. Bedrock Mantle wraps gpt-oss reasoning text in `response.reasoning_part.added` and `response.reasoning_part.done`, which the OpenAI SDK does not define. Translation skips both: the recorded added part was empty, and the done part repeats the text of the preceding `response.reasoning_text.delta` events. Other unknown event types still raise.

Supported output items include assistant text, reasoning, and client function calls. A reasoning item starts immediately, including when it has an ID and no text or encrypted state.

The client recognizes completed and incomplete response terminals. A completed response containing a function call normalizes as `tool_call`; otherwise it normalizes as `stop`. An incomplete response without a reason normalizes as `unknown`. Other terminal events, including `response.failed`, are rejected with `ValueError`. A stream that closes before a completed or incomplete terminal also raises `ValueError` after the events already received, so a dropped connection cannot pass for a complete response. Unsupported stream event variants are rejected unless they are explicitly classified as transport or redundant lifecycle events.

## Semantic mappings

### Reasoning representation

Responses uses the same mapping for every provider, including OpenRouter and Fireworks.

Responses is explicit where Chat Completions and Messages are ambiguous:

| Responses events or item content | Normalized representation               |
| -------------------------------- | --------------------------------------- |
| `response.reasoning_text.*`      | Raw reasoning in `Thinking.content`     |
| `response.reasoning_summary_*`   | Summary in `Thinking.summary`           |
| `encrypted_content`              | Opaque snapshot in `Thinking.signature` |

A single item can carry raw text, a summary, both, or neither, along with optional opaque state. Each text field with data has its own part lifecycle. Unsigned history omits encrypted state. When translated through Chat or Messages, reasoning uses the [single-field projection and continuation rules](../reasoning.md#protocol-mapping).

### Empty reasoning items in history

An empty unsigned reasoning part becomes a reasoning item with empty `summary` and `content` and no `encrypted_content`. For example, a Messages `thinking` block with empty `thinking` and `signature` produces this item. Molto adds an `id` only when the normalized part has one. On November 25, 2026, OpenAI `gpt-5-mini` accepted both of these forms as history:

- `{"type": "reasoning", "summary": [], "content": []}`
- The same item with the `id` of a reasoning item that OpenAI stored

An `id` that OpenAI has not stored fails with HTTP 404 `invalid_request_error` and the message `Item with id '...' not found.` These requests show that OpenAI accepts empty items. They do not show that OpenAI emits empty items.

### Opaque continuation state

Responses can expose three encrypted snapshots for one reasoning item:

| Responses lifecycle                                 | Normalized or Messages lifecycle                         |
| --------------------------------------------------- | -------------------------------------------------------- |
| `response.output_item.added.item.encrypted_content` | Initial part signature or Messages block-start signature |
| `response.output_item.done.item.encrypted_content`  | Full replacement signature delta                         |
| Reasoning item in terminal `response.output`        | No third independent normalized slot                     |

`signature_delta` is a complete replacement snapshot, not text to append. Molto preserves the added and done snapshots to keep streaming incremental. A translated terminal Responses item reuses the done snapshot rather than buffering the stream to reproduce separately observed terminal ciphertext. Exact terminal encrypted parity is therefore intentionally unavailable.

These values are opaque, provider-issued continuation state. Mapping Responses `encrypted_content` to a Messages signature is valid only under the documented same-provider contract used by the OpenAI-owned matched fixtures. Molto currently does not track the issuer and will mechanically project the value across a Responses-to-Messages route. Callers must not reuse that translated state across providers: an OpenAI-issued value is not valid against Anthropic, and an Anthropic-issued signature is not valid OpenAI encrypted content.

### Redacted reasoning

`Molto.responses(endpoint="messages")` translates each `redacted_thinking` block that the Messages upstream returns to one reasoning item:

```json
{
  "id": "<generated item ID>",
  "type": "reasoning",
  "status": "completed",
  "content": [],
  "summary": [],
  "encrypted_content": "<original redacted_thinking data>",
  "extra_content": {
    "anthropic": {
      "type": "redacted_thinking"
    }
  }
}
```

The item has no text lifecycle. `response.output_item.added`, `response.output_item.done`, and the terminal response carry the same `encrypted_content` and marker. Non-streaming responses use that same projection. Several redacted blocks produce several items, in the original order.

Responses has no standard field that separates redacted reasoning from other encrypted reasoning. The `extra_content.anthropic` marker is a Molto extension that records the original Messages block type. It follows the same rules as the [search-history extension](../web-search.md#preserving-anthropic-search-history):

- Replay the complete output items in `body.input`. Do not change `encrypted_content`. Anthropic validates the value and rejects a changed one with HTTP `400`.
- On the next request, Molto sends `{"type": "redacted_thinking", "data": ...}` in the original position and does not forward `extra_content` itself.
- Keep the upstream destination and provider fixed. Molto does not restrict the route: translated Messages restores the block for any provider, native Responses forwards the item unchanged, and the provider decides whether to accept it. A translated Chat Completions route raises `UnsupportedInput` before transport, with or without an `extra_content_namespace`.
- On translated routes, unknown marker keys and values fail request validation. A marked item that also has summary or raw reasoning text, or that has no `encrypted_content`, is rejected.

If a client drops the marker but keeps `encrypted_content`, Molto cannot identify the item as redacted. It then sends a `thinking` block with empty text and that value as the `signature`. Molto cannot reject the unmarked item before transport, because signature-only reasoning from other issuers has the same shape on a translated Messages route, such as OpenAI encrypted reasoning and Gemini thought signatures. Anthropic does not document that it accepts this form, and a provider error for this request does not mention the marker, so clients must keep the marker.

An [independent continuation recording](../../../tests/cassettes/README.md#anthropic-redacted-thinking-recordings) confirms HTTP `200` with `end_turn` after replaying three redacted blocks through this extension.

### Text, images, and message boundaries

One normalized user input maps to exactly one Responses user message. Each ordered text or image value maps to exactly one `input_text` or `input_image` part, preserving order. Tool-result parts follow the same explicit-list policy.

Assistant-history text parts remain in their original message, and adjacent assistant messages remain separate. When another protocol supplies one assistant message containing interleaved text, reasoning, or calls, the Responses client emits each contiguous text run as one message and reasoning or calls as standalone items, preserving order. Responses cannot retain their shared source container. Generated-output translation still does not retain native assistant containers or the original Responses inner `content_index`; instruction translation also loses the distinction between `system` and `developer`. Provider rendering can cause further model-visible changes after Molto has constructed a valid wire request. See [boundaries and ordering](comparison.md#boundaries-and-ordering) and [provider and model renderers](comparison.md#provider-and-model-renderers).

### Tools and identifiers

Responses client-defined functions map to the provider-neutral function name, description, JSON schema, and strictness. Named choices and `auto`, `none`, and `required` are preserved where the target has an equivalent. Messages maps `required` to `any` and represents `parallel_tool_calls` by inverting `disable_parallel_tool_use`.

On translated Responses requests, omitted or `null` function-tool `strict` defaults to `true`; explicit `false` is preserved. For existing callers, `strict: null` previously became upstream `false` and now becomes `true`. Chat Completions input retains its non-strict default. Molto sends the supplied parameter schema unchanged and does not reproduce native Responses' automatic schema normalization or non-strict fallback. For OpenAI strict mode, each object needs `additionalProperties: false` and every property must be required; optional values can use a nullable type. Incompatible schemas or unsupported strict mode may be rejected upstream. Set `strict: false` to request best-effort arguments. Native Responses passthrough leaves omission and explicit values to the provider. See the [hosted provider policy](../providers.md#provider-differences).

Function-call history preserves call IDs, function names, JSON arguments, successful results, and ordering. Keep these two identifiers distinct:

- `call_id` is the portable identity that pairs a function call with its result.
- The Responses function-call item `id` identifies the enclosing output item and has no Chat Completions equivalent.

Hosted tools other than basic web search, custom-text tools, and failed client-function result semantics outside Messages are not currently portable.

### Prompt caching

Responses and Chat Completions share `prompt_cache_key`, `prompt_cache_options`, and `prompt_cache_retention`. Both also normalize content-part `prompt_cache_breakpoint` into positional `CacheBreakpoint` values. Responses projects markers on system/developer text, user text/images, assistant text, and function-output text/images. Assistant history uses `output_text` parts, preserving markers and optional output-item IDs. Live OpenAI requests accept assistant `output_text` with cache markers and reject assistant `input_text` parts.

With markers present, omitted OpenAI mode resolves to `implicit` and omitted lifetime to `30m`. Messages maps that minimum to `1h` on marked blocks and top-level automatic caching; explicit mode suppresses only the top-level control. Without markers, implicit mode with no lifetime retains the Anthropic five-minute default. A key alone never enables Messages caching: the key is silently dropped, and retention policies are rejected. Explicit Anthropic request and block lifetimes map to Responses' shared `30m` TTL: `5m` rounds up, while `1h` loses its one-hour minimum guarantee. Mixed lifetimes collapse to that value without moving markers or changing mode; omission leaves the TTL unspecified unless another explicit lifetime sets it. See [Prompt caching](../prompt-caching.md) for pricing, supported positions, and prefix-preservation limits.

### Usage, service tier, and termination

Molto constructs Responses usage explicitly from normalized semantic fields:

| Responses usage                           | Normalized meaning                  |
| ----------------------------------------- | ----------------------------------- |
| `input_tokens`                            | Total model input tokens            |
| `input_tokens_details.cached_tokens`      | Cache-read input tokens             |
| `input_tokens_details.cache_write_tokens` | Cache-write input tokens            |
| `output_tokens`                           | Generated output tokens             |
| `output_tokens_details.reasoning_tokens`  | Reasoning or thinking output tokens |
| `total_tokens`                            | Total input plus output tokens      |

For strict validation of a complete response body, `molto.types.openai_responses.OpenAICompatibleResponsesResponse.model_validate(body)` accepts omitted or null cache-write counts. The Responses event adapter applies the same schema to every response snapshot. Native transport returns the SDK's own parsed objects.

Chat maps prompt, completion, cache, and reasoning counts directly to these meanings. Messages input totals combine uncached input, cache creation, and cache reads before projection. Source-only audio, prediction, cache TTL, inference geography, and server-tool usage are not synthesized.

All translated Responses results report `service_tier="default"`. The source tier can remain normalized metadata, but tier vocabularies are not treated as portable. Native Responses passthrough preserves the provider value. Translated routes reject any request `service_tier`, including `ultrafast`, with `UnsupportedInput` instead of forwarding it.

Termination projection is:

| Normalized reason               | Responses result                           |
| ------------------------------- | ------------------------------------------ |
| `stop`                          | `response.completed`                       |
| `max_output_tokens`             | `response.incomplete` with the same reason |
| `content_filter`                | `response.incomplete` with the same reason |
| `stop_sequence`                 | `response.completed`, coerced              |
| `tool_call`                     | `response.completed`, coerced              |
| `model_context_window_exceeded` | `response.completed`, coerced              |
| `pause`                         | `response.incomplete` with null details    |
| `unknown`                       | `response.incomplete` with null details    |
| `refusal`                       | `response.completed`, coerced              |

Molto retains the more specific source reason in the normalized stream. Reasons without a corresponding Responses termination value use the coercions above.

An upstream `response.incomplete` with missing or null `incomplete_details`, or a missing or null `reason`, normalizes to `unknown`. Explicit `max_output_tokens` and `content_filter` reasons are preserved. Both `unknown` and a Messages-source `pause` project to incomplete Responses with null details, but only the explicit Messages `pause_turn` signal establishes a pause.

## Hosted web search

Declare `{"type":"web_search"}` in `tools`. Translation to Messages supports allowed domains, approximate location, and search budgets; explicit context size is rejected.

Messages search calls and results become `web_search_call` items, and citations become local URL ranges. When a Messages upstream returns encrypted search state, as Anthropic does, sources and URL citations also carry the typed `extra_content.anthropic` extension, preserving that state and source metadata for continuation. Clients must retain it when replaying output in `input`. Translated Messages and native Responses routes forward the history to any provider, which decides whether to accept it. A translated Chat upstream still rejects all search history. The extension is not forwarded in standard OpenAI upstream requests. Search errors mark the linked item as failed; `pause_turn` produces an incomplete response. See [Hosted web search](../web-search.md) for extension fields, mappings, attribution losses, and continuation limits.

Translated Messages history sends `"N/A"` for missing search-source and citation state and leaves validation to the provider. Anthropic rejects that placeholder. Retain the provider metadata or explicitly use text-only history.

## Errors

Recognized errors use the OpenAI SDK namespace and the [shared cause chain and status policy](../../errors.md).

A Responses stream can fail after HTTP `200`: the SDK raises `APIError` on the context-length SSE `error` event before yielding `response.failed`. Molto retains `ContextLengthExceededError` as its cause and the real response on that cause. See [failures during streaming](../../errors.md#responses-failures-during-streaming); catching only `response.failed` is insufficient.

## Fidelity

### Preserved on translated routes

- supported model and generation controls;
- prompt-cache intent under the [shared mapping policy](../prompt-caching.md), including silent key omission and `30m` to `1h` mapping on Messages;
- user-message boundaries and ordered text and image parts;
- source-backed response ID, model, text, reasoning, and function argument deltas;
- raw reasoning versus reasoning summary after client classification;
- function `call_id`, name, arguments, successful results, and ordering;
- normalized termination distinctions and supported semantic usage; and
- balanced Responses item and content lifecycles with stable generated IDs and monotonic sequence numbers.

### Generated, defaulted, or omitted

- Responses item IDs are generated when the source has no corresponding ID.
- Responses sequence numbers and lifecycle envelope are generated.
- Messages-to-Responses `created_at` is captured locally at `message_start`.
- Translated service tier is the target default `default`.
- Inner content and summary indices are reconstructed as `0`.
- Exact completion timestamps, assistant `phase`, and independent server state are omitted because the source cannot reconstruct them. Responses `created` is not `completed_at`.
- The terminal encrypted snapshot reuses the part-done snapshot when only two normalized lifecycle slots are available.
- Empty target-only containers required by the Responses schema, such as `annotations: []` and `logprobs: []`, are generated when the source has no value.
- Request-backed envelope echoes are taken from the downstream request: `max_output_tokens`, `reasoning`, `tools`, `tool_choice` (or `"auto"`), and `parallel_tool_calls` (defaulting to `True`), while `usage` stays `null` until the terminal event.

### Coerced or structurally changed

- `system` and `developer` become one instruction concept and project as `developer` when Responses is upstream.
- Mixed assistant-history containers split into contiguous text messages and standalone reasoning or call items. Multipart text stays together; generated-output containers can still split or flatten.
- Termination reasons without a Responses incomplete equivalent become normal completion.
- A provider renderer may merge or relocate model-visible turns after receiving the translated wire request.

## Current limitations

The following are implementation gaps, not general claims that the source data cannot exist:

- multiple Chat Completions choices; the current translated client reads only `choices[0]`;
- signed reasoning projection into Chat without a configured `extra_content_namespace`;
- refusals as content, hosted tools other than basic search, failed client-function result semantics, structured output, non-web annotations, moderation, and image or other multimodal output;
- log probability transport across the normalized representation;
- Chat audio and accepted or rejected prediction-token details;
- Responses conversation references, previous-response state, background execution, and other Responses-only server state;
- preservation of original instruction role and placement when the target protocol cannot represent it;
- preservation of an output item's multiple inner content indices; and
- regression coverage of interleaved Responses output-item lifecycles; state is keyed by `output_index`, so interleaving is unverified rather than known-broken.
- enforcement of the same-provider requirement for opaque reasoning state; callers must keep continuation state with its issuing provider.

Fields accepted by `OpenAIResponsesCreateRequest` but not listed as supported must be treated as unsupported on translated routes until they have an explicit mapping or rejection and cassette-backed parity coverage. Same-protocol passthrough retains the broader native SDK surface.

## Compatibility and references

Responses is the canonical input for Molto's matched cross-protocol fixtures. Same-protocol tests compare parsed SDK events. Translated tests compare every reconstructible field and delta boundary, then separately validate target lifecycle invariants such as sequence order, generated-ID consistency, balanced parts, usage, and terminal state. Generated IDs, phase, unavailable timestamps, and provider-owned ciphertext are never copied from an independent expected recording to manufacture equality.

Cassette tests are replay-only. Read the repository's [cassette policy](../../../tests/cassettes/README.md) before reviewing or changing fixtures.

Implementation and maintenance references:

- [Architecture](../../../python/ARCHITECTURE.md)
- [Conventions](../../../python/CONVENTIONS.md)
- [Responses request types](../../../python/molto/types/openai_responses.py)
- [Responses adapter](../../../python/molto/adapters/openai.py)
- [Responses upstream client](../../../python/molto/upstream/openai.py)
- [Interface parity tests](../../../tests/core/test_interface.py)
- [OpenAI cassette matcher](../../../scripts/match_openai_cassette_events.py) and its reconstructable Responses canonicalization helper, `reconstructable_responses_event` in [`molto/utils/test.py`](../../../python/molto/utils/test.py)
- [Chat Completions protocol guide](openai-chat-completions.md)
- [Anthropic Messages protocol guide](anthropic-messages.md)
- [Cross-protocol comparison](comparison.md)
