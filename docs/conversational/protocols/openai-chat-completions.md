# OpenAI Chat Completions

Use `Molto.chat_completions()` when your application speaks the OpenAI Chat Completions protocol. Molto returns OpenAI SDK `ChatCompletionChunk` values for a streaming request and an OpenAI SDK `ChatCompletion` for a non-streaming request, whether the provider exposes Chat Completions, Responses, or Anthropic Messages.

This guide describes the Chat Completions wire contract and both directions of translation. For routing, shared parity rules, and provider capability policy, start with the [conversational overview](../README.md).

## At a glance

| Setting                   | Value                                |
| ------------------------- | ------------------------------------ |
| Application method        | `Molto.chat_completions()`           |
| Native upstream endpoint  | `endpoint="chat/completions"`        |
| Default upstream provider | `openai`                             |
| Translation request model | `OpenAIChatCompletionsCreateRequest` |
| Stream items returned     | OpenAI SDK `ChatCompletionChunk`     |
| Non-stream response       | OpenAI SDK `ChatCompletion`          |
| Supported modes           | Streaming and non-streaming          |
| Other upstream endpoints  | `responses`, `messages`              |

`endpoint` selects the upstream wire protocol, `provider` selects the serving implementation and its registered clients, and `base_url` selects only the HTTP destination. Molto never infers provider behavior from a URL.

## When to use Chat Completions

Use `chat_completions()` when the application already uses the OpenAI Chat Completions message, chunk, and response contracts, or when it depends on native Chat features that should remain intact on a same-protocol route. Select another upstream endpoint when the application must keep that contract but the serving provider exposes Responses or Messages instead.

Prefer native passthrough for protocol-specific features outside Molto's shared translation surface. Cross-protocol translation currently focuses on text, portable image input, reasoning, client-defined function tools, usage, and termination semantics. It is not a general emulation of every Chat field.

## Quickstart

The native route sends Chat Completions to Chat Completions and yields SDK-native chunks:

```python
import asyncio

from molto import Molto


async def main() -> None:
    async with Molto() as molto:
        async with await molto.chat_completions(
            body={
                "model": "gpt-5",
                "messages": [{"role": "user", "content": "Hello!"}],
                "stream": True,
            },
            endpoint="chat/completions",
            provider="openai",
        ) as stream:
            async for chunk in stream:
                print(chunk)  # openai.types.chat.ChatCompletionChunk


asyncio.run(main())
```

To keep the same application-facing chunks while changing the upstream wire protocol, change only the route settings:

```python
# OpenAI Responses upstream
stream = await molto.chat_completions(
    body=body,
    endpoint="responses",
    provider="openai",
)

# Anthropic Messages upstream
stream = await molto.chat_completions(
    body=body,
    endpoint="messages",
    provider="anthropic",
)
```

Context-manage the stream, or call `await stream.aclose()` in a `finally` block when managing it manually. Close `Molto` separately with its context manager or `await molto.aclose()`.

For a non-streaming result, set `stream=False` or omit it and await the same method normally. A native route returns the provider's SDK `ChatCompletion` directly. A translated route runs the selected upstream protocol as a stream internally, projects Chat chunks, and accumulates them into the returned `ChatCompletion`.

## Native wire contract

### Requests and conversation history

Chat Completions represents a conversation as an ordered `messages[]` array. Each element is a native wire-message boundary. The schema includes `developer`, `system`, `user`, `assistant`, `tool`, and legacy `function` messages. It does not impose a positional restriction on system or developer messages. Newer OpenAI reasoning models use developer instructions in place of the older system-message mechanism, but the model or renderer ultimately determines the model-visible instruction behavior.

User messages can contain a string or an ordered content-part array, including text and image parts supported by Molto. Assistant messages can contain text, tool calls, and provider extensions such as `reasoning_content`. Chat tool messages identify the call with `tool_call_id` and carry text content; they do not have a portable image-result representation.

An assistant message containing `tool_calls` must be followed immediately by the complete contiguous block of corresponding `tool` messages before any other role. This ordering requirement also applies to parallel tool calls.

### Streaming chunks

A Chat stream represents one generated assistant message per choice. Each `ChatCompletionChunk` carries an indexed `choices[]` list whose deltas can establish the assistant role, append reasoning or text, append partial function arguments, or report a `finish_reason`. Usage can arrive in a late chunk, often with an empty choices list when `stream_options.include_usage` is enabled.

`[DONE]` is an SSE transport terminator, not a `ChatCompletionChunk`. The OpenAI SDK consumes it and Molto yields only parsed SDK chunk models. Chat does not have native output-part start/end events or per-part statuses; those structures must be synthesized when translating into a richer lifecycle protocol.

Transport chunk boundaries are observable but are not conversation-message boundaries. See [Boundaries and ordering](comparison.md#boundaries-and-ordering) for the shared distinction.

## Native passthrough

When both sides use Chat Completions, Molto preserves the request dictionary and calls the OpenAI SDK's `chat.completions.create()` without local protocol-model validation. Unknown properties, nested extensions, and explicit nulls are retained for SDK and provider validation. The exception is the Gemini and Fireworks Chat clients, which omit null top-level message fields and `stream_options.include_obfuscation` because their endpoints reject them; nested values are unchanged. See [provider differences](../providers.md#provider-differences). It yields `ChatCompletionChunk` objects directly for a streaming request and returns the SDK `ChatCompletion` directly for a non-streaming request. Neither path crosses Molto's normalized representation.

This path preserves system and developer instruction arrays, native choices, result fields, event order, usage placement, service tier, and provider extensions accepted by the pinned SDK. Errors follow the [shared policy](../../errors.md). Passthrough is typed SDK processing rather than a byte proxy: Molto does not promise the original JSON or SSE byte representation.

Request bodies may be dictionaries or `OpenAIChatCompletionsCreateRequest` models. Models use their normal `model_dump()` behavior. Unknown top-level dictionary properties reach the SDK through `extra_body`, with explicit caller `extra_body` overrides taking precedence. See the [shared input policy](../README.md#cross-protocol-contract) for model serialization and null handling.

## When the application speaks Chat Completions

For `endpoint="responses"` or `endpoint="messages"`, the downstream adapter normalizes the Chat request and later projects normalized provider events back to Chat chunks.

```text
Chat request -> normalized request -> upstream protocol
Chat chunks <- normalized events  <- upstream stream
```

For a translated non-streaming request, those projected Chat chunks are consumed by `OpenAIChatCompletionsAdapter.project_response()` instead of being returned to the application. The upstream call still runs in streaming mode, so both translated result modes share the same normalized and projected events.

### Downstream request normalization

The translated path currently maps these request semantics:

| Chat input                           | Normalized behavior                                                                      |
| ------------------------------------ | ---------------------------------------------------------------------------------------- |
| `model`, `stream`                    | Preserved                                                                                |
| `max_completion_tokens`              | Becomes the portable output-token limit                                                  |
| Deprecated `max_tokens`              | Becomes the portable output-token limit; supplying both limits is rejected               |
| `reasoning_effort`                   | Becomes portable reasoning effort                                                        |
| `temperature`, `top_p`               | Preserved                                                                                |
| `parallel_tool_calls`                | Preserved; Messages later expresses it by inverting `disable_parallel_tool_use`          |
| Function `tools`                     | Preserves name, description, parameters, and strict validation                           |
| `tool_choice`                        | Preserves `auto`, `none`, `required`, or a named function through target-specific shapes |
| `stream_options.include_obfuscation` | Preserved where the upstream represents it; the Gemini and Fireworks clients omit it     |
| `prompt_cache_*`                     | Becomes the portable prompt-cache intent                                                 |

One user message becomes one normalized user input. Ordered text and image parts remain ordered, and consecutive user messages remain separate. Scalar user text becomes one text part.

System and developer messages accept scalar text or ordered text-part lists and become role-less instructions. Their sequence position and part markers are retained while targeting Responses or Chat, but their original role identity is lost. A later Chat projection emits every normalized instruction as `developer`. Messages projects instructions into top-level `system`, retaining separate blocks when any system block is marked. With any cache markers present, mid-conversation instructions are rejected because hoisting would change the cached prefix.

Each assistant-history message becomes one `AssistantInput` containing ordered reasoning, text, and tool-call parts. Its enclosing message boundary is retained. The adapter accepts assistant scalar text or ordered text-part lists, optional string `reasoning` or `reasoning_content`, and function tool calls. A function call can carry the `index` that translated results and streams collected with the OpenAI SDK contain; Molto uses the list order and ignores `index`. A null `annotations` or `tool_calls` counts as absent, so a complete result can be sent back with a plain `model_dump()`; for a stream collected with the SDK, use `model_dump(exclude_none=True)`, because the SDK also adds a null `parsed_arguments` inside each call. Text-part markers remain attached to their normalized assistant text items. When a Chat request carries `reasoning_effort`, Molto requests a detailed summary (`reasoning.summary="detailed"` unless the effort is `none`, which disables reasoning) so a Responses or Messages target receives a completed summarized reasoning value.

Tool messages normalize scalar text or ordered text parts as successful tool results. Chat tool messages containing image parts are rejected on translated routes. The downstream adapter does not reinterpret such input as an image tool result. User text/images and tool-result text retain supported `prompt_cache_breakpoint` values as positional normalized markers.

Recognized fields outside the implemented translation surface are rejected. These include a populated message `name` and the assistant fields `refusal`, `audio`, and `function_call`. Null `refusal`, `audio`, and `function_call` values, which serialized SDK messages contain, are accepted. Native passthrough is the appropriate route when a provider-specific field must be preserved.

### Projection back to Chat chunks

Normalized output is projected as choice index `0` in one Chat assistant stream. Molto emits the assistant role once, then preserves supported reasoning, text, and function-argument delta boundaries. A normalized part start can contribute its non-empty initial snapshot; later part starts do not create new assistant messages, and part-end events have no Chat equivalent.

Reasoning and text therefore share one projected assistant message even when the source protocol models them as separate items or blocks. Function calls use stable per-stream Chat tool indexes and preserve the normalized call ID, name, and partial JSON arguments.

The terminal chunk contains the projected `finish_reason` and semantic usage. Molto always emits `service_tier="default"` and `logprobs=None` on translated Chat chunks. It does not invent a `system_fingerprint`.

### Projection to a non-streaming Chat completion

`OpenAIChatCompletionsAdapter.project_response()` consumes the already projected `ChatCompletionChunk` stream through the OpenAI SDK's stream accumulator. It folds choice-zero reasoning and content deltas into one assistant message, groups tool-call fragments by their projected indexes, concatenates each call's JSON argument fragments, and applies the terminal finish reason and usage. It preserves projected top-level metadata and validates the dumped snapshot as one SDK `ChatCompletion` with one completed choice. The collected message omits the `parsed` and `parsed_arguments` fields that the accumulator adds, because the request schema rejects them in history. It keeps the tool-call `index`. A stream without a finish reason cannot produce a complete response and is rejected.

The accumulator does not consume normalized events directly. Because it uses the output of `project_events()`, the non-streaming completion retains the same projected response metadata, target-default service tier, content, reasoning, tool calls, finish mapping, and semantic usage as the streaming route.

## When the provider exposes Chat Completions

An upstream Chat client converts another downstream protocol's normalized request into Chat wire messages, consumes native chunks, and emits normalized events for the downstream adapter.

### Upstream request construction

| Normalized input            | Chat request                                                                                                       |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| Instruction                 | `developer` message at the same sequence position                                                                  |
| User input                  | One `user` message with an explicit ordered content-part array                                                     |
| Portable image              | `image_url` part, preserving URL or data URL and optional detail                                                   |
| Assistant history message   | One or more assistant messages retaining separate reasoning parts, ordered text, and call IDs                      |
| Adjacent assistant messages | Separate assistant messages                                                                                        |
| Function call               | Assistant `tool_calls[]` entry                                                                                     |
| Successful text tool result | `tool` message with the original `tool_call_id`                                                                    |
| Output-token limit          | `max_completion_tokens`                                                                                            |
| Reasoning effort            | `reasoning_effort` forwarded as-is; see [Effort and thinking budgets](../reasoning.md#effort-and-thinking-budgets) |
| Streaming usage             | `stream_options.include_usage=true`                                                                                |
| Prompt cache                | `prompt_cache_key`, `prompt_cache_options`, `prompt_cache_retention`                                               |
| Content cache breakpoint    | `prompt_cache_breakpoint` on supported text/image parts                                                            |

The client rejects normalized settings that Chat cannot represent: hosted search declarations, selections, and search history; `max_tool_calls`; a `concise` reasoning summary; and tool-result names, such as the optional `name` on a Responses `function_call_output`.

The client keeps explicit assistant messages separate. Consecutive reasoning parts can use separate assistant entries so independent reasoning and signatures survive. Text and tool-call parts may interleave. The shared builder groups them into `content` and `tool_calls`, preserving order within each field. Multiple text parts retain their individual markers. A single unmarked text part uses scalar content.

These examples apply within one explicit assistant message:

| Ordered parts                             | Chat projection                                                                           |
| ----------------------------------------- | ----------------------------------------------------------------------------------------- |
| `Thinking("First") -> Thinking("second")` | Preserved as separate assistant entries.                                                  |
| `Thinking("") -> Thinking("second")`      | Preserved as separate assistant entries; the first has an empty reasoning field.          |
| `Text("First") -> Text("Second")`         | Accepted as two ordered parts in one `content` array; each part retains its cache marker. |
| `ToolCall(id="a") -> ToolCall(id="b")`    | Accepted as two entries in one `tool_calls` array; IDs `a` and `b` remain distinct.       |
| `Text -> Thinking`                        | Rejected: Chat has no slot for reasoning after text.                                      |
| `ToolCall -> Thinking`                    | Rejected: Chat has no slot for reasoning after tool calls.                                |
| `ToolCall -> Text`                        | Accepted as `tool_calls` plus `content`; their relative order is lost.                    |
| `Text A -> Call 1 -> Text B -> Call 2`    | Accepted as text `[A, B]` and calls `[1, 2]`; their interleaving is lost.                 |

A signature-only part can carry message state or prefix a tool call. Text and tool interleaving is lost because Chat stores them in separate fields. A reasoning-only message uses the configured reasoning field. An empty unsigned reasoning part, such as an empty Responses reasoning item, keeps its boundary as that field with an empty string, for example `{"role": "assistant", "reasoning_content": ""}`.

OpenAI Chat tool messages cannot carry images. For a normalized image tool result, Molto leaves a text notice in the `tool` message and emits the image in a later `user` message labeled with the call ID. This relocation follows the approach in [github/copilot-sdk#1922](https://github.com/github/copilot-sdk/issues/1922). It first emits every tool response belonging to the preceding assistant call block, then emits all relocated image prompts. For two parallel calls, the valid order is:

```text
assistant, tool A, tool B, user image A, user image B
```

Interleaving `user image A` before `tool B` would violate Chat's tool-response ordering contract. Non-successful tool outcomes are rejected because OpenAI protocols cannot preserve that semantic distinction. Marked tool returns are also rejected when image relocation would move content past a marker, including a marked later parallel result while earlier images remain deferred.

This relocation matches how vLLM itself handles a `tool_result` image through its Anthropic Messages endpoint, which is likewise a conversion to Chat: text stays in `tool` and the image is remapped to a later `user` prompt. SGLang's Messages-to-Chat conversion instead embeds the `image_url` parts inside the `tool` message's content array. See [Provider and model renderers](comparison.md#provider-and-model-renderers).

### Upstream stream normalization

Translated streams read the choice with index zero, even when the server sends other choices in separate chunks. Native streams retain all choices. A transition between reasoning and visible text closes the active part. Tool-call deltas use their call index. The first chunk for a call supplies its ID and function name. See [Chat fields and signatures](../reasoning.md#chat-fields-and-signatures) for reasoning aliases, Google thought markers, and signature attachments.

Select the provider matching the server. The base URL only sets its destination.

The first native chunk supplies response ID, creation time, model, and source service-tier metadata. A supported `finish_reason` closes active parts, while a late usage chunk can update semantic usage before the normalized response ends. The stream must contain at least one chunk and a supported finish reason.

## Semantic mappings

### Roles, content, and assistant structure

| Chat concept                         | Cross-protocol behavior                                                               |
| ------------------------------------ | ------------------------------------------------------------------------------------- |
| User message boundary                | Preserved by Molto                                                                    |
| Ordered user text and image parts    | Preserved                                                                             |
| `system` versus `developer` identity | Collapsed into one instruction type                                                   |
| Instruction position                 | Preserved for Responses and Chat targets; hoisted for Messages                        |
| Assistant message container          | Preserved as one `AssistantInput`; Responses splits text around reasoning and calls   |
| `reasoning_content` followed by text | Retained as adjacent reasoning and text; commonly reconstructed into one Chat message |
| Multiple assistant text items        | Retained as ordered text parts of one assistant message                               |
| Chat choice index                    | Only index `0` is currently normalized                                                |

The provider or model renderer can still merge, move, or reinterpret accepted wire messages before tokenization. Those model-visible transformations are outside the endpoint schema and are covered in the [provider and renderer discussion](comparison.md#provider-and-model-renderers).

### Reasoning and continuation state

Chat has one reasoning text field per message. Apps can configure the field name and signature extension independently of classification. The [reasoning guide](../reasoning.md) describes streaming selection, continuation, and SDK accumulation across signature runs.

### Redacted thinking

`Molto.chat_completions(endpoint="messages")` puts the `redacted_thinking` blocks that the Messages upstream returns in an ordered list on the assistant message. The call must set an `extra_content_namespace`, which names the key:

```json
{
  "role": "assistant",
  "content": "<answer text>",
  "reasoning_content": "<reasoning text>",
  "extra_content": {
    "anthropic": {
      "thought_signature": "<signature of the reasoning>",
      "thought_parts": [
        { "index": 0, "type": "redacted_thinking", "data": "<data of block 1>" },
        { "index": 1, "type": "thinking" },
        { "index": 2, "type": "redacted_thinking", "data": "<data of block 3>" }
      ]
    }
  }
}
```

The `thought_parts` list is a Molto extension, because Chat has no standard field for these blocks and no block order. It holds the thinking blocks that come before the text and tool calls of the message, in the order that Anthropic returned them:

- A `redacted_thinking` entry holds the `data` value of one block. The blocks do not appear in the reasoning text field. They also do not use `thought_signature`: that field holds one string and no block type, so it would keep only the last block.
- A `thinking` entry marks the position of the message's own reasoning, which stays in the reasoning text field and in `thought_signature`. Molto writes this entry only when the message also has a redacted block. A list without this entry puts the reasoning before the redacted blocks.

The replay rules are:

- A stream sends each entry once. A chunk holds one entry, or the `thinking` entry together with the redacted entry that follows it. Each entry has an `index`, which the OpenAI SDK needs to append list entries when it collects a stream. A client that reads raw chunks must append the entries in the same way.
- Without an `extra_content_namespace`, output with redacted thinking raises `ValueError`, as signed reasoning does.
- Replay the assistant message with its `extra_content` unchanged. On the next request, Molto sends the blocks in list order: one `{"type": "redacted_thinking", "data": ...}` block for each redacted entry, and the reasoning of the message at its `thinking` entry. Molto uses the list order and ignores `index`.
- A Chat message holds these blocks only before its text and tool calls, and it has one reasoning text field. Output in an order that the message cannot hold raises `ValueError("Chat Completions cannot preserve this redacted thinking order.")` instead of moving a block:
  - a `redacted_thinking` block after text or a tool call;
  - reasoning on both sides of a `redacted_thinking` block.
- In direct API tests on 2026-12-15, Anthropic returned HTTP 400 when a `redacted_thinking` block that followed text came back next to an earlier thinking block. It returned HTTP 200 when the request left out the search blocks and kept the order of the other blocks.
- Only the assistant message accepts the key. Its value must be a list of `redacted_thinking` entries with a nonempty `data` string, and at most one `thinking` entry. Text parts and tool calls reject it.
- The payload is Anthropic state. A Responses upstream rejects this history with `UnsupportedInput` before transport. Native Chat passthrough forwards the message unchanged, and the provider decides whether to accept it.

For the recorded conversation, the Chat route builds the same continuation request that Anthropic accepted in the [independent continuation recording](../../../tests/cassettes/README.md#anthropic-redacted-thinking-recordings). A second conversation was recorded through the Chat route with `web_search_options`. Anthropic returned the `redacted_thinking` blocks after the search result and before the text, and it accepted the continuation, which holds the blocks in their order without the search blocks. No recording has a `thinking` block next to a `redacted_thinking` block, so synthetic tests cover the `thinking` entry and the rejected orders.

### Tools and tool results

Function definitions preserve their portable schema fields. Named selection maps to a named target function or tool, `required` maps to Messages `any`, and parallel-call control maps to each target's native setting. Tool-call IDs are portable call identities; they must not be confused with Responses output-item IDs, which are a separate structure. When Responses history is projected to Chat, those output-item IDs are accepted and omitted under the documented identity-metadata exception. The separate cache-key omission applies only to Messages upstreams.

Successful text tool results preserve call ID, content order, and conversation order. Image results require the upstream-Chat relocation described above. Failed client-function results, hosted tools other than basic web search, and general custom tool types do not have a complete cross-protocol mapping.

### Prompt caching

Both OpenAI protocols preserve the shared request-level cache fields and supported content-part markers. Chat projects markers on system/developer text, user text/images, assistant text, and tool-result text; marked system and assistant text use content-part lists. Tool-image relocation is rejected whenever it would change a marker's prefix.

With markers present, omitted OpenAI mode resolves to `implicit` and omitted lifetime to `30m`. Messages maps that minimum to `1h` for both blocks and automatic caching. Explicit mode disables only the automatic control, retaining marked blocks. Without markers, implicit mode with no lifetime uses Anthropic's five-minute default. Messages silently drops caller-defined keys without enabling caching and rejects retention policies. Explicit Anthropic request and block lifetimes map to Chat's shared `30m` TTL: `5m` rounds up, while `1h` loses its one-hour minimum guarantee. Mixed lifetimes collapse to that value without moving markers or changing mode; omission leaves the TTL unspecified unless another explicit lifetime sets it. See [Prompt caching](../prompt-caching.md) for pricing and the remaining translation limits.

### Termination and usage

| Chat `finish_reason`                   | Normalized reason   | Projection back to Chat |
| -------------------------------------- | ------------------- | ----------------------- |
| `stop`                                 | `stop`              | `stop`                  |
| `length`                               | `max_output_tokens` | `length`                |
| `tool_calls` or legacy `function_call` | `tool_call`         | `tool_calls`            |
| `content_filter`                       | `content_filter`    | `content_filter`        |

A normalized `pause` uses `length`, and other normalized reasons use `stop` when Chat has no exact finish reason. This keeps the stream consumable but loses the source distinction. Native Chat passthrough does not apply this coercion.

Usage maps semantically rather than by dumping provider objects:

| Normalized usage | Chat usage                                   |
| ---------------- | -------------------------------------------- |
| Input tokens     | `prompt_tokens`                              |
| Cached input     | `prompt_tokens_details.cached_tokens`        |
| Cache writes     | `prompt_tokens_details.cache_write_tokens`   |
| Output tokens    | `completion_tokens`                          |
| Reasoning output | `completion_tokens_details.reasoning_tokens` |
| Total tokens     | `total_tokens`                               |

An omitted cache-write count remains unknown. When Messages is the source, normalized input includes uncached input, cache creation, and cache reads. Audio usage and prediction-token details have no normalized mapping.

Translated Chat Completions always includes terminal usage, matching the other translated protocols. A cross-protocol request may omit `stream_options.include_usage` or set it to `true`; setting it to `false` is rejected.

Translated Chat chunks always use target-default `service_tier="default"`; an upstream tier label is not relabeled as a cross-provider equivalent. Request `service_tier` is not forwarded across protocols. See [Service tiers](../README.md#service-tiers) for the shared rationale.

Chat stream options expose `include_obfuscation`, but the generated `ChatCompletionChunk` and `ChoiceDelta` models declare no `obfuscation` field. Preserving obfuscation parity would therefore require retaining raw chunk data rather than relying on the SDK models, which Molto does not currently do.

## Errors

Recognized errors use the OpenAI SDK namespace and the [shared error contract](../../errors.md). A Responses upstream's [mid-stream context-length failure](../../errors.md#responses-failures-during-streaming) remains a plain `openai.APIError`; only [missing SDK credentials](../../errors.md#missing-sdk-credentials) receive a synthetic `401`.

## Fidelity

### Preserved on translated routes

- One boundary per supported user message and the order of its text and image parts.
- Choice-zero text, classified reasoning, and function-argument delta boundaries.
- Response ID, creation time when supplied by the source, model, supported finish semantics, and semantic token usage.
- Prompt-cache intent under the [shared mapping policy](../prompt-caching.md), including silent key omission and `30m` to `1h` mapping on Messages.
- Function names, JSON argument bytes, call IDs, successful text results, selection, and parallel-call intent.

### Generated, defaulted, or unavailable

- Projected Chat uses choice index `0`, target-default `service_tier="default"`, and `logprobs=None`. Streaming chunks use `object="chat.completion.chunk"`; the collected response uses `object="chat.completion"`.
- A Messages upstream has no creation timestamp, so its normalized client captures local wall-clock time and that generated value becomes Chat `created`.
- Responses has no Chat `system_fingerprint`; translated Chat output omits it.
- Chat has no output-item IDs, content indices, item statuses, assistant `phase`, or exact response-completion timestamp. Opaque reasoning state requires an `extra_content_namespace`. A richer downstream protocol must generate, omit, or reject those values according to its own guide.
- Parsing and serialization can change key order, omitted versus explicit null, whitespace, SSE framing, and provider chunk placement. Cross-protocol parity is semantic, not byte-for-byte wire equality.

## Hosted web search

Native Chat routes forward `web_search_options` from the request or `extra_body` and preserve the provider's response fields, including structured citations. Molto keeps the requested model, which must support search.

Use `web_search_options: {}` with a Responses or Messages upstream to require hosted search. Translated routes targeting a Chat upstream reject hosted search before transport.

Chat projects signed search reasoning through the configured `extra_content_namespace`. Without one, signed output raises a translation error.

For representable output, translated Chat retains answer text and inline links while omitting hosted activity and structured citations. See [Hosted web search](../web-search.md) for tool selection, option mappings, and continuation limits.

## Current implementation limitations

These are implementation gaps rather than inherent claims about the Chat protocol:

- Translated Chat requests reject `n`, so Molto never requests multiple choices. An upstream Chat stream that still returns them, for example through `extra_body`, is read only from `choices[0]`; additional choices are not rejected and are lost.
- Signed reasoning uses the configured `extra_content_namespace`. Each choice has one message-level signature field when the SDK collects a response. Anthropic [redacted thinking](#redacted-thinking) uses a separate ordered list under the same namespace. The list keeps every block and its position among the reasoning before the text and tool calls. A redacted block after text or a tool call raises `ValueError`.
- Refusals, hosted tools other than basic web search, structured output, moderation, non-web annotations, image output, audio, prediction output, and log probabilities are not carried through the normalized path. Hosted-search structured annotations are deliberately omitted from translated Chat output.
- Chat text chunks therefore use `logprobs=None`, even when another protocol could theoretically represent compatible token log probabilities.
- Chat has no normalized per-part status. Target lifecycle and status fields are synthesized where required, and pauses map to `finish_reason="length"`; other terminal reasons without an exact Chat mapping become `finish_reason="stop"`.
- The downstream adapter rejects image content in native Chat tool messages. Image relocation exists only when Chat is the upstream target.
- Cross-protocol request forwarding is limited to the fields listed in this guide. Accepted fields such as `metadata`, `service_tier`, `store`, `top_logprobs`, and `verbosity` must not be assumed to work on translated routes.
- There is no focused regression coverage for role-preserving instruction round trips, multiple choices, or model-template-specific role rewriting. On the Responses/Chat translated paths, mid-sequence and multipart instruction messages also lack focused coverage; those cases are covered only for top-level system blocks and for the Messages path.

## Compatibility and references

The pinned OpenAI SDK in `pyproject.toml` is the schema source of truth. Molto's request wrapper mirrors the SDK method parameters, while streaming and non-streaming results use the SDK's `ChatCompletionChunk` and `ChatCompletion` models. Local compatibility message types replace the SDK's iterable annotations with concrete lists for system, developer, user, assistant, and tool content arrays, `allowed_tools` choices, and `prediction` content, keeping nested validation eager and serialization repeatable. Changing the SDK requires reviewing request parity, extension fields, result mappings, and cassette-backed behavior.

Same-protocol tests compare validated SDK chunks. Translated tests assert the upstream request body and compare reconstructible ordered chunks, including delta boundaries, finish state, semantic usage, and target-default tier. A finish-and-usage chunk is considered semantically equivalent to separate finish and usage chunks because upstream protocols expose usage at different lifecycle points. Tests always replay committed cassettes and never record during normal verification.

Repository references:

- [Architecture and route composition](../../../python/ARCHITECTURE.md)
- [Implementation conventions](../../../python/CONVENTIONS.md)
- [Chat request types](../../../python/molto/types/openai_chat_completions.py)
- [Chat downstream adapter](../../../python/molto/adapters/openai.py)
- [Chat upstream client](../../../python/molto/upstream/openai.py)
- [Protocol coordination](../../../python/molto/core.py)
- [Interface parity tests](../../../tests/core/test_interface.py)
- [OpenAI cassette matcher](../../../scripts/match_openai_cassette_events.py) and its reconstructable Chat Completions canonicalization helper, `reconstructable_chat_completions_chunks` in [`molto/utils/test.py`](../../../python/molto/utils/test.py)
- [Cassette policy](../../../tests/cassettes/README.md)
- [Cross-protocol comparison](comparison.md)

External protocol references:

- [OpenAI Chat Completions create reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create)
- [vLLM OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/)

## Hosted extensions

See [hosted providers](../providers.md) for Google `extra_content` at message/part/call attachments, Gemini missing index repair, and native history preservation. Native acceptance does not establish translated portability. On translated input, populated opaque state rejects where there is no lossless mapping; on output, only a client that models an extension validates it.
