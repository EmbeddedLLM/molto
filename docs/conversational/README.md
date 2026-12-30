# Conversational APIs

## TL;DR

- **Pick your downstream protocol with the method** (`Molto.responses()`, `Molto.chat_completions()`, or `Molto.messages()`) and your upstream protocol with `endpoint` (`responses`, `chat/completions`, or `messages`).
- **Same protocol = native passthrough:** request dicts (including unknown fields and explicit nulls) pass through unchanged, returning native SDK events or responses.
- **Different protocols = translated through IR:** strict input validation (unsupported fields raise `UnsupportedInput`) and lenient output handling. Streaming and non-streaming both work; translated non-streaming collects the projected stream.
- **Key requirement:** targeting `endpoint="messages"` always requires an output-token limit (`max_output_tokens` from Responses, `max_completion_tokens` from Chat, or `max_tokens` from Messages).

Molto translates between OpenAI Responses, OpenAI Chat Completions, and Anthropic Messages without giving up native SDK compatibility. An application speaks one protocol through a `Molto` method while targeting any of the three protocols with `endpoint`.

- **Any-to-any translation** crosses a provider-neutral intermediate representation (IR).
- **Native passthrough** bypasses translation when the downstream method and upstream `endpoint` use the same protocol, preserving native requests, events, and responses under the [shared error contract](../errors.md).

Streaming and non-streaming requests are supported on both native and translated routes. Streaming is the translated execution primitive; translated non-streaming responses collect the downstream-native event stream produced by the same event projector.

## Choose a protocol

The public method selects the protocol returned to your application, while `endpoint` selects the protocol sent upstream to the provider:

| Application protocol | Molto method | Native endpoint | Stream values | Non-stream value | Guide |
| --- | --- | --- | --- | --- | --- |
| OpenAI Responses | `Molto.responses()` | `responses` | OpenAI Responses SDK events | OpenAI SDK `Response` | [OpenAI Responses](protocols/openai-responses.md) |
| OpenAI Chat Completions | `Molto.chat_completions()` | `chat/completions` | OpenAI `ChatCompletionChunk` values | OpenAI SDK `ChatCompletion` | [OpenAI Chat Completions](protocols/openai-chat-completions.md) |
| Anthropic Messages | `Molto.messages()` | `messages` | Anthropic Messages SDK events | Anthropic SDK `Message` | [Anthropic Messages](protocols/anthropic-messages.md) |

Choose Responses when your application benefits from typed output items and a rich streaming lifecycle, Chat Completions when you want the widely supported `messages` and choice-delta interface, or Messages when you need the Anthropic SDK contract and its content-block model. Regardless of which public method you pick, the upstream `endpoint` can be any of the three protocols.

See [Cross-protocol comparison](protocols/comparison.md) for side-by-side format, boundary, role-placement, and model-renderer comparisons.

## Routing and providers

When `provider` is omitted on a conversational call, the endpoint supplies its canonical default (`openai` for `responses` and `chat/completions`, and `anthropic` for `messages`), while an explicit `provider` overrides that default without changing the endpoint or an explicit `base_url` (though it can change the default host or require an explicit `base_url`, as with Bedrock and vLLM). Both native and translated routes require an explicit registration in `LLM_CLIENTS` for the selected `(provider, endpoint)` pair, and a custom `base_url` does not bypass this requirement.

While Responses labels raw reasoning text and summaries explicitly on the wire, Chat and Messages leave them unlabeled, so the selected client classifies that text—by model name on hosts that serve mixed model families.

See [Hosted providers](providers.md) for provider keys, default destinations, history constraints, replay evidence, and live smoke checks.

## Cross-protocol contract

> For cross protocol, Molto is strict during input validation but lenient during output handling. Every accepted input field must be effected, and any output stemming from an accepted input set must be tolerated.

Three rules make this principle concrete:

- Normalized requests are closed and lossless-or-rejected, with documented [cache-lifetime approximations](prompt-caching.md#lifetimes-and-approximations).
- Normalized outputs are open to provider extensions.
- Retaining unknown output data does not authorize projecting it into another protocol.

"Closed" applies recursively to nested request models, and "lossless-or-rejected" means every populated input field must either affect the normalized or target request or be rejected. Translated routes omit the following inputs without rejecting them:

- On Chat Completions and Messages upstreams:
  - the optional `id`, `phase`, and `status` of Responses messages and reasoning items. A message with `status="incomplete"` is therefore sent like a complete one, so that a truncated answer can be replayed.
  - the optional `id` and `status="completed"` of Responses function calls and their outputs. Any other status is rejected.
  - `logprobs` on Responses `output_text` parts.
  - the summary of a reasoning item that also has raw text. See [Reasoning](reasoning.md).
- On Messages upstreams:
  - caller-defined prompt-cache keys.
  - Responses `open_page` and `find_in_page` calls. See [Web search](web-search.md#non-url-sources).
  - `tool_choice="auto"`, `tool_choice="none"`, and `parallel_tool_calls` in a request without tools, and `parallel_tool_calls` next to `tool_choice="none"`.
- On every translated route:
  - the `format="unknown"` label on raw-only Responses reasoning history.
  - the `index` of collected Chat tool calls.
  - the `parsed_output` that the Anthropic SDK adds to text blocks.
  - the behavior-neutral Responses settings `include=["reasoning.encrypted_content"]`, `include=["web_search_call.action.sources"]`, and `store=false`.

The [feature guides](#feature-guides) describe approximations that belong to one feature, such as hosted-search metadata and reasoning summaries.

Native passthrough forwards all of these fields unchanged, except that the Anthropic SDK itself removes `parsed_output` from its own block models, whereas `store=true`, named reasoning formats, and formatted summary/signature state remain rejected on translated routes. Responses still preserves output-item IDs (including on marked assistant history), both OpenAI protocols preserve cache keys, and portable call identities such as `tool_call_id` are never silently dropped. Shared Chat history groups text and tool calls into separate fields, preserving order within each kind and retaining explicit assistant-message boundaries while losing their interleaving.

The rule covers the translated request body. `extra_body` is outside it: Molto forwards it unchanged without validating it, and callers who use it take responsibility for its effect on the request and the result.

Cross-protocol semantic input rejections raise `molto.types.exceptions.UnsupportedInput` (a `ValueError` subclass), while schema validation on translated routes surfaces the validation errors from the protocol's Pydantic request model. Molto's local public request models reject unknown top-level fields. Nested fields follow their declared schemas, and translation also rejects [unknown fields on Messages content blocks](protocols/anthropic-messages.md).

Native same-protocol routes preserve request dictionaries—including unknown properties, nested extensions, and explicit nulls—without validating them against Molto's protocol models, leaving validation to the SDK and upstream provider. Explicit `extra_body` overrides take precedence over fields supplied in `body`, including Molto's own [Anthropic search metadata extension](web-search.md#preserving-anthropic-search-history).

Native coordinators select streaming when `body["stream"]` is truthy, the same rule the OpenAI and Anthropic SDKs use (`stream=stream or False`), so Molto always expects the response type the SDK returns. The value is forwarded unchanged for provider validation; `1` or `"false"` therefore streams, and a provider that rejects the value raises its own error.

Each coordinator accepts either a dictionary or its corresponding Molto request model, so caller-defined Pydantic models should be serialized to dictionaries first. On native routes, Molto request models use their normal `model_dump()` behavior, which omits unset and `None`-valued fields and can discard unknown fields (including extras accepted via `extra="allow"`); pass a dictionary when you need to preserve unknown fields or explicit nulls. SDK models nested inside native request dictionaries retain their own SDK serialization behavior.

### Parity classes

The protocol guides describe **target parity requirements**: their tables state what a correct translation must produce, not what Molto necessarily produces today. A section documents current behavior only when it says so explicitly. Likewise, a field accepted through an SDK-backed request wrapper is not an implementation promise; it must be mapped or rejected before it is treated as supported.

Cross-protocol parity means preserving semantics that the target can represent; it does not mean reproducing an independently generated response or identical SSE bytes. Every mapped value belongs to one of these classes:

| Class | Required behavior |
| --- | --- |
| Source-backed | Preserve the upstream request or result value after the documented schema transformation. |
| Request-backed | Retain a downstream request value when the target result contract must echo it. |
| Target-default | Emit a documented target value when source and target vocabularies are not equivalent. |
| Translator-generated | Generate required target structure using a stable, internally consistent policy. |
| Provider-owned | Translate only under an explicit contract that the same provider owns both representations. |
| Unsupported input | Reject before translation, except for documented omissions and [cache-lifetime approximations](prompt-caching.md#lifetimes-and-approximations). |
| Unavailable output | Preserve, omit, coerce, or expose through a documented extension; never claim exact parity. |

Normalized output models retain unknown values in `extra_fields` so output from any accepted input set remains tolerable. Request constructors and event projectors still map supported fields explicitly; retained output data is not evidence that another protocol can represent it.

Parsed event parity is also different from raw transport parity. Parsing and serialization may change JSON key order, number spelling, whitespace, SSE framing, and chunk placement. Native request dictionaries preserve omitted fields versus explicit nulls; translated requests still use request-model serialization that excludes unset and `None` values.

## How translation works

A translated request crosses a provider-neutral intermediate representation:

```text
application protocol request
        |
        v
downstream protocol adapter
        |
        v
normalized request
        |
        v
upstream protocol client
        |
        v
provider protocol request

provider protocol events
        |
        v
upstream protocol client
        |
        v
normalized event stream
        |
        v
downstream protocol adapter
        |
        v
application protocol events
```

The public `Molto` facade resolves routing and transport configuration, validates the downstream body when translation is required, and composes the adapter and client. Adapters own downstream request normalization, downstream event projection, and collection of projected native events into native responses. Upstream clients own provider request construction, SDK transport, and upstream event normalization.

When the application and provider protocols match, Molto skips the normalized representation and local request-schema validation. Native passthrough retains the request's properties and returns the SDK-native event stream or non-streaming response. Errors follow the [shared policy](../errors.md).

Streaming is the execution primitive. The normalized event grammar is:

```text
ResponseStartEvent
PartStartEvent
PartDeltaEvent*
PartEndEvent
ResponseEndEvent
```

For a translated non-streaming request, the coordinator runs the selected upstream client in streaming mode and reuses the complete downstream event projection before collecting a response:

```text
normalized upstream event stream
        |
        v
downstream adapter.project_events()
        |
        v
downstream-native event stream
        |
        v
downstream adapter.project_response()
        |
        v
downstream-native response
```

Collection follows the downstream protocol's native event grammar. Responses returns the inner `Response` carried by the terminal `response.completed` or `response.incomplete` event. Chat Completions accumulates projected choice deltas, including content, reasoning, indexed tool calls, finish reason, and usage, into one `ChatCompletion`. Messages accumulates the projected message and content-block lifecycle through `message_stop` into one `Message`.

Native same-protocol non-streaming requests take a separate fidelity-preserving fast path and return the matching client's SDK response directly without streaming or crossing the normalized representation.

## Current feature support

The translated path currently supports:

- streaming and non-streaming requests;
- string input and ordered text messages;
- ordered mixed text and image user input using remote URLs or base64 data URLs;
- system prompts and supported assistant history;
- raw reasoning, summaries, and provider-specific continuation state across the three protocols;
- client-defined function tools, selection, parallel-call control, calls, successful results, history, and streamed argument deltas;
- basic [hosted web search](web-search.md), URL attribution between Responses and Messages, and mandatory search with text output for downstream Chat; signed Chat projections require an `extra_content_namespace`;
- model, output-token limit, reasoning effort, temperature, and `top_p`;
- prompt-cache settings and supported text/image breakpoints under the [shared mapping policy](prompt-caching.md), including silent omission of caller-defined keys on Messages;
- response identity, model, lifecycle metadata, termination, and semantic token usage; and
- native protocol passthrough that remains outside the normalized path.

The shared translated path does not currently implement image output, hosted tools other than basic web search, non-web citations, refusals as content blocks, structured output, multiple candidates, moderation, or log probabilities. Anthropic client-function error results remain representable inside Messages but cannot be translated to OpenAI protocols without losing the error outcome. Fields accepted by a local request wrapper are not supported cross-protocol until an adapter and client implement their mapping, documented omission, or rejection.

Protocol guides distinguish these current implementation gaps from information that the target protocol can never represent faithfully.

## Feature guides

- [Reasoning](reasoning.md): effort and thinking-budget mapping, field selection, classification, signature attachments, opaque continuation state, and SDK stream collection.
- [Prompt caching](prompt-caching.md): request-wide options, content breakpoints, lifetime approximations, and prefix constraints.
- [Hosted web search](web-search.md): tool selection, URL attribution, citation policies, failures, pauses, and Anthropic continuation metadata.
- [Observability](observability.md): one OpenTelemetry span per call, using only `opentelemetry-api`; its attributes, events, error recording, and content policy.
- [Cross-protocol comparison](protocols/comparison.md): boundary fidelity, format comparison, role placement, and provider/model renderers.

## Shared field policies

### Service tiers

Service-tier labels are not portable across providers: native passthrough preserves the provider value, while translated results always emit target defaults:

| Downstream result       | Target value                        |
| ----------------------- | ----------------------------------- |
| OpenAI Responses        | `default`                           |
| OpenAI Chat Completions | `default`                           |
| Anthropic Messages      | `standard` in `message_start.usage` |

Request `service_tier` is not forwarded across protocols: translated routes reject it with `UnsupportedInput`, including the Responses-only `ultrafast` tier. Anthropic request values and response values also use different vocabularies and must not be treated as direct aliases.

A caller that knows the upstream provider accepts a tier can send it through `extra_body`, for example `extra_body={"service_tier": "priority"}` on a Chat Completions call routed to the OpenAI Responses endpoint. Molto forwards `extra_body` unchanged and does not check the value against the provider, so an unsupported tier fails or is ignored upstream. The translated result still reports the target default from the table above, not the tier the provider applied.

### Termination

Molto first preserves a provider-neutral termination reason, then projects it into the target protocol:

| Normalized reason               | Messages        | Chat Completions | Responses                       |
| ------------------------------- | --------------- | ---------------- | ------------------------------- |
| `stop`                          | `end_turn`      | `stop`           | completed                       |
| `max_output_tokens`             | `max_tokens`    | `length`         | incomplete: `max_output_tokens` |
| `stop_sequence`                 | `stop_sequence` | `stop`           | completed                       |
| `tool_call`                     | `tool_use`      | `tool_calls`     | completed                       |
| `model_context_window_exceeded` | same value      | `stop`           | completed                       |
| `pause`                         | `pause_turn`    | `length`         | incomplete with null details    |
| `unknown`                       | `end_turn`      | `stop`           | incomplete with null details    |
| `refusal`                       | `refusal`       | `stop`           | completed                       |
| `content_filter`                | `end_turn`      | `content_filter` | incomplete: `content_filter`    |

Values shown as normal completion for a target that lacks the source distinction are deliberate coercions. A matched Anthropic stop sequence is retained separately.

A Responses `response.incomplete` with missing or null `incomplete_details`, or a missing or null `reason`, normalizes to `unknown`. Explicit `max_output_tokens` and `content_filter` reasons retain their mappings. A Messages `pause_turn` normalizes to `pause`; search activity alone does not establish a pause.

### Usage

Usage is mapped by meaning rather than by field spelling:

| Normalized usage | Responses | Chat Completions | Messages |
| --- | --- | --- | --- |
| Input tokens | `input_tokens` | `prompt_tokens` | uncached + cache creation + cache read |
| Cached input | `input_tokens_details.cached_tokens` | `prompt_tokens_details.cached_tokens` | `cache_read_input_tokens` |
| Cache writes | `input_tokens_details.cache_write_tokens` | `prompt_tokens_details.cache_write_tokens` | `cache_creation_input_tokens` |
| Output tokens | `output_tokens` | `completion_tokens` | `output_tokens` |
| Reasoning tokens | `output_tokens_details.reasoning_tokens` | `completion_tokens_details.reasoning_tokens` | `output_tokens_details.thinking_tokens` |
| `web_search_requests` | source: response-level `tool_usage.web_search.num_requests`; omitted on translated output | omitted | `usage.server_tool_use.web_search_requests` |

When projecting Messages, Molto recovers uncached input by subtracting cache reads and writes from normalized total input. Terminal Messages usage is authoritative; start usage is zero when a source protocol cannot provide final counts without buffering. Unsupported provider-specific usage details are not synthesized.

Normalized `Usage.web_search_requests` holds the reported search count whenever token usage is available, treating `None` as unknown while preserving an explicit zero, with repeated snapshots replacing earlier counts rather than adding to them. Translated Messages supplies `web_fetch_requests: 0` alongside a known search count, and if upstream token usage is absent, Molto does not synthesize normalized usage or a search count. See [hosted-search usage](web-search.md#failures-pauses-and-usage) for the accounting limits.

### Errors

Recognized failures expose a downstream SDK exception with a normalized Molto cause; unknown errors pass through unchanged. See [Errors](../errors.md) for the cause chain, recognition rules, status mappings, and the streaming and missing-credentials cases.

## Primary references

- [OpenAI Responses API](https://developers.openai.com/api/reference/resources/responses)
- [OpenAI Chat Completions create reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- [Anthropic Messages create reference](https://platform.claude.com/docs/en/api/messages/create)
- [Anthropic mid-conversation system messages](https://platform.claude.com/docs/en/build-with-claude/mid-conversation-system-messages)
- [Anthropic streaming Messages](https://platform.claude.com/docs/en/build-with-claude/streaming)
- [vLLM OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/)
- [vLLM Responses conversion utilities](https://docs.vllm.ai/en/latest/api/vllm/entrypoints/openai/responses/utils/)
- [vLLM Anthropic serving conversion](https://docs.vllm.ai/en/latest/api/vllm/entrypoints/anthropic/serving/)
- [SGLang Anthropic-compatible API](https://docs.sglang.io/docs/basic_usage/anthropic_api)
- [SGLang OpenAI-compatible Chat Completions](https://docs.sglang.io/docs/basic_usage/openai_api_completions)
- [vLLM Hugging Face renderer](https://docs.vllm.ai/en/latest/api/vllm/renderers/hf/)
- [vLLM Kimi K3 renderer](https://docs.vllm.ai/en/latest/api/vllm/renderers/kimi_k3/)
- [Qwen chat-template concepts](https://github.com/QwenLM/Qwen3/blob/main/docs/source/getting_started/concepts.md#chat-template)
- [Muse Glimmer chat template](https://huggingface.co/meta-models/Muse-Glimmer-30B/raw/main/chat_template.jinja)
