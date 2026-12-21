# Cross-protocol comparison

This guide collects the side-by-side views across the conversational protocols: boundaries and ordering, request/output formats, role placement, and provider/model-renderer behavior. It is a comparison lens over the per-protocol contracts, not an independent source of truth. For routing, the normalized representation, parity classes, termination, usage, and service-tier policy, see the [conversational overview](../README.md). For protocol-specific wire contracts, see the [Responses](openai-responses.md), [Chat Completions](openai-chat-completions.md), and [Anthropic Messages](anthropic-messages.md) guides.

## Boundaries and ordering

Conversation behavior has three distinct kinds of boundary:

1. A wire-message boundary is an element of Responses `input[]`, Chat Completions `messages[]`, or Messages `messages[]` and its content blocks.
2. A model-visible turn is produced after a provider or model renderer applies role, merging, and chat-template rules.
3. A streaming boundary describes generated output items, parts, blocks, choices, and deltas. It is not an arbitrary conversation-message boundary.

Molto preserves each normalized user message and its ordered text or image parts. Assistant history likewise retains each source message and its ordered reasoning, text, and tool-call parts, including text-part cache markers. Adjacent explicit assistant messages are not merged. Messages preserves these ordered parts directly; Chat rejects ordering that its reasoning, content, and tool-call fields cannot represent within one message. Responses projects mixed assistant content as contiguous text messages interleaved with standalone reasoning and function-call items because its protocol has no shared container for them. Same-protocol passthrough retains more native structure.

Wire preservation does not guarantee a distinct model-visible turn. Anthropic may combine consecutive messages with the same role, and open-model renderers may merge, move, or rewrite instructions.

Every row below holds for a translated route (one protocol to another through the normalized representation) unless it says "native passthrough".

| Fidelity aspect | Across translated routes | Source of value | Protocol exception |
| --- | --- | --- | --- |
| One normalized user input → one wire message | Preserved | User message model | Provider renderer may merge consecutive same-role messages into one model-visible turn |
| Ordered user text parts | Preserved | Ordered text parts | Chat `string` content mode can join text parts with newlines and lose individual identity |
| Ordered image parts | Preserved | Remote URL or base64 data URL | Chat tool messages cannot carry images; image tool results are relocated |
| Consecutive user messages | Not merged by Molto | One `UserInput` per message | Upstream provider or renderer may combine them |
| `system` versus `developer` identity | Lost; one instruction concept | Role-less `SystemPrompt` | Native passthrough preserves the distinction |
| Instruction position | Preserved for Responses and Chat targets; hoisted for Messages | `SystemPrompt` sequence position | Messages uses top-level `system`, keeps marked system blocks separate, and rejects mid-conversation instructions when markers exist |
| Multipart instruction boundaries | Lost | One `SystemPrompt` per instruction part | Text-part content and markers survive; the enclosing instruction-message boundary does not |
| Assistant-history message container | Preserved where the target can represent it | One `AssistantInput` per source message | Responses separates reasoning and calls from text messages; Chat rejects incompatible part ordering |
| Ordered assistant-history parts | Preserved, including multipart text and markers | Ordered `AssistantInput.content` | Responses emits each contiguous text run as one message interleaved with standalone reasoning and calls; generated-output containers remain a separate limitation |
| Raw versus summary reasoning | Responses preserves both explicit labels. Chat and Messages use one text field. | Independent raw and summary fields | The selected client classifies unlabeled text at ingestion. |
| Function `call_id`, name, args, results, ordering | Preserved | Portable call identity | Responses output-item `id` is a separate structure with no Chat equivalent |
| Termination reason | Projected per the shared table | Provider-neutral termination | Pauses retain unfinished generation; other unrepresentable reasons use the documented coercions |
| Semantic token usage | Preserved | Mapped by meaning, not field spelling | Source-only audio, prediction, cache TTL, geographic, server-tool details are not synthesized; known Responses [search counts](../web-search.md#failures-pauses-and-usage) become Messages `server_tool_use.web_search_requests` |
| Prompt-cache intent | Projected under the [shared policy](../prompt-caching.md) | `PromptCache` plus positional `CacheBreakpoint` | Messages silently drops keys and maps `30m` minimum lifetime to `1h` on blocks and automatic caching; key-only requests do not enable caching; supported text/image markers preserve position; retention and unsupported marker positions are rejected; OpenAI collapses explicit request/block lifetimes to `30m`, rounding `5m` up and weakening the `1h` minimum |
| Response ID and model | Preserved | Source response | A Messages upstream has no creation timestamp; `created_at` is captured locally |
| Exact response-completion timestamp | Unavailable and omitted | None | Responses `created` is not `completed_at` |
| Assistant `phase` | Not normalizable | None | Native Responses passthrough retains it; Chat and Messages omit it |
| Opaque reasoning state | Not portable across providers | Provider-owned | Mapped only under an explicit same-provider contract (OpenAI owns both endpoints) |

Full boundary fidelity would require more than the current normalized representation can hold; the design reasoning for that is in the [architecture's boundary-fidelity commentary](../../../python/ARCHITECTURE.md#current-limitations-and-extension-path).

## Formats at a glance

| Concern | Responses (downstream target) | Chat Completions (downstream target) | Messages (downstream target) |
| --- | --- | --- | --- |
| Application method | `Molto.responses()` | `Molto.chat_completions()` | `Molto.messages()` |
| Native endpoint | `responses` | `chat/completions` | `messages` |
| Request input | String `input` or heterogeneous `input[]` | Ordered `messages[]` | Ordered `messages[]` + top-level `system` |
| Output identity | Typed output items with IDs and lifecycles | Chunks in `choices[]`, index `0` only | One message with indexed content blocks |
| Streaming events | `ResponseStreamEvent` lifecycles | `ChatCompletionChunk` deltas | `RawMessageStreamEvent` blocks |
| `created_at` | Source-backed or, from Messages, local `message_start` time | Source-backed; local time from Messages upstream | Captured locally when required by a downstream protocol |
| Termination | `completed` / `incomplete` with reason | `finish_reason` | `message_delta.stop_reason` |
| Reasoning representation | Explicit `reasoning_text.*` vs `reasoning_summary_*` | Unlabeled `reasoning` or `reasoning_content`, client-classified | Ambiguous `thinking_delta`, client-classified |
| Service tier (translated) | Target default `default` | Target default `default` | `standard` in `message_start.usage` |
| Keepalive | None specific on translated output | None specific on translated output | `ping` is transport-only, filtered by the SDK, never synthesized |
| Multiple candidates | Not supported | Only `choices[0]` normalized; translated requests reject `n` | Not supported |
| Tools | `function_call` items | `tool_calls[]` in assistant messages | `tool_use` / `tool_result` blocks |
| Request prompt caching | `prompt_cache_key`, `prompt_cache_options`, per-part `prompt_cache_breakpoint` | `prompt_cache_key`, `prompt_cache_options`, per-part `prompt_cache_breakpoint` | top-level or per-block `cache_control` |

Responses is the richer lifecycle protocol. Translating into Responses requires synthesizing output-item IDs, sequence numbers, item/content lifecycles, and empty target-only containers; translating into Chat or Messages flattens that lifecycle into deltas or blocks. The conversion is not symmetric: a native result must be mapped, defaulted, generated, or rejected rather than copied.

## Hosted-search fidelity

Responses and Messages translate basic search calls, results, and URL attribution. Messages-to-Responses preserves excerpts and opaque citation references in `extra_content.anthropic` for continuation. Chat output retains answer text and inline links while omitting hosted activity and structured citations. A signed Chat projection requires a signature namespace. See [Hosted web search](../web-search.md).

## Role and placement

The normalized representation has one instruction type (role-less `SystemPrompt`), so `system` and `developer` identity is not recoverable across protocols. What happens to a mid-conversation instruction depends on the translation target:

| Translation target | Mid-sequence `system` | Mid-sequence `developer` | Qualification |
| --- | --- | --- | --- |
| Native passthrough | Preserved with its role and position | Preserved with its role and position | Same-protocol identity optimization retains native structure |
| Responses (translated) | Emitted as role-less instruction; projects as `developer` at the same position | Instruction; projects as `developer` | Original `system` identity is not reconstructible |
| Chat Completions (translated) | Emitted as role-less instruction with position retained | Instruction with position retained | Projection re-emits every instruction as `developer`; text-part arrays and markers are supported |
| Messages (translated) | Hoisted to top-level `system` only when no markers exist; otherwise rejected | Hoisted to top-level `system` only when no markers exist; otherwise rejected | Unmarked hoisting loses placement, priority, and block boundaries |

## Provider and model renderers

An endpoint schema describes accepted wire data, not necessarily the turns shown to the model. This is especially important for vLLM-style open-weight serving, where Responses, Chat Completions, and Messages endpoints all construct a conversation for the selected model renderer. Molto never infers these capabilities from `endpoint`, `provider`, or `base_url` alone.

For Responses, vLLM converts input and output items into chat messages before rendering. Reasoning and tool-call items can belong to one reconstructed chat message, so Responses item boundaries are not necessarily model-turn boundaries. For Chat Completions, `openai` content mode retains structured parts inside one message, while `string` mode joins text parts with newlines and loses their individual identities.

The Hugging Face renderer has a developer compatibility fallback. If a template does not explicitly support `developer`, vLLM converts developer messages to system messages and may consolidate all system messages at the beginning. A Messages conversion can similarly extract and merge inline system messages when a template requires system-first ordering. These transformations sacrifice instruction role, placement, and message boundaries for template compatibility.

Tool-result images are also constrained by the server's Chat Completions substrate. Both vLLM and SGLang implement the Anthropic Messages `/v1/messages` endpoint as a conversion to their own Chat Completions protocol, and OpenAI Chat `tool` messages carry only text content, so a `tool_result` that returns an image has no native Chat representation. The two servers resolve this differently:

- vLLM keeps the text in the `tool` message and remaps the image parts into a later `user` content array, converting base64 sources to data URIs. A returned image therefore reaches the model as a follow-up user prompt. This is the same relocation that Molto's Chat-carrying routes perform. Older vLLM silently discarded such images (it stringified the content list); current vLLM preserves them, but still relocates because native Chat `tool` messages with `image_url` parts remain unsupported by at least some renderers.
- SGLang instead embeds the `image_url` parts inside the `tool` message's own content array next to the text, because its Chat backend accepts multimodal content arrays in tool messages. A tool-result image therefore stays tied to its tool call instead of being moved to a user turn.

Molto's Chat-carrying route always uses the vLLM-style form (a text notice in the `tool` message and the image relocated to a later user message), which is compatible with both servers: vLLM expects relocated images, and SGLang also accepts images in user messages.

Model-specific behavior includes:

- Kimi K3 uses vLLM's dedicated Python XTML renderer rather than a generic Jinja chat template. Structural markers encode the conversation, and user or tool text is kept as ordinary text rather than re-tokenized as structure. It preserves ordinary conversation order but may reorder consecutive tool results to match the preceding assistant tool-call order. A distinct `developer` instruction level is not documented.
- Qwen uses ChatML turn markers and documents `system`, `user`, and `assistant` roles; no `developer` level is documented. Tokenizing the literal word `developer` is not proof of an instruction role; vLLM generally applies its developer-to-system fallback when the template lacks explicit support. Some Qwen templates explicitly require the system message to be first. Tool results render as special user messages, and Qwen3 does not insert a default system message.
- Muse Glimmer's official ATEM template branches for `system`, `user`, `tool`, and `assistant` and has no `developer` branch. It emits four structural marker kinds: start, message, end-of-message, and end-of-turn. A supplied system message is rendered at its position, and the template inserts a default leading system message when none is supplied. Supplied system messages carry reasoning, tool-definition, and valid-recipient metadata. Because the template lacks a `developer` branch, vLLM's Hugging Face fallback converts a developer message to system, and direct template application would render no developer message at all.

For open-weight models, the selected renderer or chat template is the most authoritative description of model-visible roles and boundaries.
