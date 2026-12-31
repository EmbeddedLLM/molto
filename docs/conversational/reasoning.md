# Reasoning

On translated routes, Molto normalizes both reasoning controls (effort, summaries, and thinking budgets) and reasoning output/history (`Thinking.content` for raw reasoning, `Thinking.summary` for summaries, and `Thinking.signature` for opaque continuation state). Text deltas append to their corresponding field, whereas a signature delta replaces the previous value for its attachment. Because opaque continuation state is provider-issued, always return it to the provider that produced it. Native same-protocol requests bypass reasoning translation.

## Effort and thinking budgets

### TL;DR

- **Use your downstream protocol's native control:** `reasoning.effort` (Responses), `reasoning_effort` (Chat Completions), or `thinking` and `output_config.effort` (Messages). Same-protocol calls pass through untouched.
- **Portable effort scale:** `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, and `max`.
- **Targeting Anthropic Messages:** Molto selects adaptive thinking (`output_config.effort`) or manual extended thinking (`budget_tokens`) from the Claude model ID, ignoring vendor or Bedrock prefixes. Adaptive models map `minimal` to `low`, and `xhigh` to `xhigh` (or `max` when unsupported). Manual-budget models map effort to fixed token budgets (`1,024` to `32,768`), and `budget_tokens` must be strictly less than `max_tokens` or Molto rejects the call before transport.
- **Targeting OpenAI Responses or Chat Completions:** Molto forwards the normalized effort as-is without per-model clamping. A Messages `budget_tokens` value rounds up to the next effort tier (`> 32,768` becomes `max`); `output_config.effort` takes precedence if both are set. If the target OpenAI model does not support that tier, OpenAI rejects the request at runtime.
- **Constraints:** Messages `thinking.display` must be `"summarized"` (or omitted), and `summary="concise"` is supported only when targeting Responses.

Normalized requests represent reasoning controls with `Reasoning.effort` (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or omitted) and optional `Reasoning.summary` (`auto`, `concise`, `detailed`, or omitted).

### Incoming normalization (protocol to IR)

| Source protocol | Request fields | Normalized representation |
| --- | --- | --- |
| Responses | `reasoning.effort`, `reasoning.summary` | Preserved directly. Other populated `reasoning` members raise `UnsupportedInput`, including `mode` (such as Pro mode's `"pro"`), `context`, and `experimental` (persistent reasoning). Native Responses requests forward them unchanged. |
| Chat Completions | `reasoning_effort` | Preserved as `effort`; sets `summary="detailed"` unless `reasoning_effort="none"`, which disables reasoning without a summary. |
| Messages | `thinking`, `output_config.effort` | `thinking.type="disabled"` becomes `effort="none"`. `thinking.type="adaptive"` or `"enabled"` sets `summary="detailed"` and requires `display="summarized"` (or omitted; other `display` values raise `UnsupportedInput`). Without `thinking`, `output_config.effort` sets `effort` and no `summary`. |

Disabled thinking keeps reasoning off even when `output_config.effort` is set. With `thinking` omitted, an effort still selects the target model's reasoning control. The provider rejects an effort that the model does not support, and a model that reasons can return a `thinking` block with empty text before its answer.

When a Messages request enables adaptive or manual thinking:

- If `output_config.effort` is set, Molto preserves it directly as normalized `effort`, taking precedence over `thinking.budget_tokens` or the adaptive default.
- Otherwise, `thinking.type="adaptive"` defaults to `effort="high"`.
- Otherwise, `thinking.type="enabled"` normalizes `thinking.budget_tokens` by rounding **up** to the smallest effort preset that is at least the requested budget, rather than the nearest preset:

| Messages `budget_tokens` | Normalized effort |
| ------------------------ | ----------------- |
| `<= 1,024`               | `minimal`         |
| `1,025` to `2,048`       | `low`             |
| `2,049` to `10,000`      | `medium`          |
| `10,001` to `16,384`     | `high`            |
| `16,385` to `32,768`     | `xhigh`           |
| `> 32,768`               | `max`             |

### Outgoing projection (IR to protocol)

- **OpenAI Responses:** Forwards normalized `reasoning` (`effort` and `summary`) as-is.
- **OpenAI Chat Completions:** Forwards normalized `effort` as `reasoning_effort` as-is. Accepts `summary` values `None`, `"auto"`, and `"detailed"`; rejects `"concise"` with `UnsupportedInput`.
- **Anthropic Messages:** Accepts `summary` values `None`, `"auto"`, and `"detailed"`; rejects `"concise"` with `UnsupportedInput`. Selects adaptive thinking or manual extended thinking (`budget_tokens`) from the target model ID:
  - Any prefix before `claude-` (vendor names, route names, or Bedrock inference profiles) is ignored for capability lookup while keeping the original model ID on the wire.
  - Known Claude model IDs use the installed Anthropic model profile.
  - `claude-mythos-preview` and any `claude-{fable,haiku,mythos,opus,sonnet}-<major>=5+` model ID are force-treated as adaptive and `xhigh`-capable even when the pinned model table has no entry yet.
  - Non-Claude model IDs on Messages-compatible endpoints default to adaptive thinking and `xhigh` support.

| Normalized effort                | Messages adaptive `output_config.effort` | Messages manual `budget_tokens` |
| -------------------------------- | ---------------------------------------- | ------------------------------- |
| `none`                           | `thinking.type="disabled"`               | `thinking.type="disabled"`      |
| `minimal`                        | `low`                                    | `1,024`                         |
| `low`                            | `low`                                    | `2,048`                         |
| `medium`                         | `medium`                                 | `10,000`                        |
| `high`                           | `high`                                   | `16,384`                        |
| Omitted (with reasoning history) | `high`                                   | `10,000`                        |
| `xhigh`                          | `xhigh` when supported, otherwise `max`  | `32,768`                        |
| `max`                            | `max`                                    | `32,768`                        |

Adaptive Messages requests always emit `thinking={"type": "adaptive", "display": "summarized"}` with an explicit `output_config.effort`. Manual Messages requests emit `thinking={"type": "enabled", "budget_tokens": <N>, "display": "summarized"}` and require `budget_tokens` to be strictly less than `max_tokens` (derived from `max_output_tokens` on Responses or `max_completion_tokens` on Chat); Molto rejects invalid budgets before transport with `UnsupportedInput`. When a Messages request omits reasoning configuration but carries reasoning history, Molto enables thinking using `high` effort for adaptive models or the default `10,000`-token manual budget.

On OpenAI Responses and Chat Completions upstreams, Molto does not clamp effort values per model or convert effort to token budgets. If a target OpenAI model does not support a forwarded effort level (such as `max` or `xhigh`), the provider rejects the request at runtime.

## Protocol mapping

| Protocol | Protocol to IR | IR to protocol |
| --- | --- | --- |
| Responses | `reasoning_text` supplies raw content, `summary_text` supplies a summary, and `encrypted_content` supplies the signature. | Preserve both text fields and any signature independently, including an item whose only populated field is its ID. |
| Chat Completions | Classify unlabeled reasoning text using the client's classification. Read the thought marker and signatures from the configured `extra_content` namespace. | Emit one text representation in the selected Chat field. Carry signatures at their message or tool-call attachment when a namespace is configured. |
| Messages | Classify `thinking` text using the client's classification. Preserve the block signature independently. | Emit one text representation in a thinking block and preserve any signature. |

A complete history part sent to Chat or Messages uses nonempty raw content first, then the summary. When projecting a stream, the first nonempty representation wins for that part. If one snapshot supplies both, raw content wins. For example, summary A, raw B, summary C produces A and C. A signature or an empty start leaves the choice open. Each new part selects independently. Translated non-streaming responses collect the same projected stream.

Responses and Messages request builders accept unsigned summaries and omit absent signature state. Endpoint and model requirements still apply. A provider that requires its original signature may reject unsigned history.

## Reasoning classification

Each upstream client declares how it classifies text that Chat or Messages leaves unlabeled. The classification applies to provider output and to application-supplied continuation. The OpenAI, Anthropic, Gemini, and Bedrock Messages clients use `summary`; Bedrock's Messages API serves only Claude. The vLLM, Together, and Fireworks clients use `raw`.

OpenRouter, and Bedrock Responses and Chat, serve closed and open-weight models on the same endpoints, so their clients classify by the request's model name:

- A name containing `gpt-oss` is raw.
- A name containing `claude`, `gemini`, or `gpt`, or an OpenAI o-series name such as `o3`, `openai/o4-mini`, `openai:o3`, or the OpenRouter variant `openai/o3:nitro`, is a summary.
- Any other name is raw. This includes names that hide the model family, such as a Bedrock application inference profile ARN.

The selected client and the model determine the classification. A base URL does not select it.

A Responses summary projected into Chat or Messages loses its wire label. If it returns as history through a raw classification, the next Responses request carries that text as `reasoning_text`. This applies to Fireworks and to open-weight models on OpenRouter. Molto preserves the text without inferring how the provider will use it.

## Chat fields and signatures

Chat accepts both `reasoning_content` and `reasoning`. The configured nonempty field takes precedence when both occur. vLLM and Bedrock Chat default to `reasoning`. Other Chat clients default to `reasoning_content`. Set `chat_reasoning_field="reasoning_content"` on the Molto call for an older vLLM server. The selected spelling controls translated output and outgoing Chat history.

When `extra_content.<namespace>.thought` is `true` under the configured namespace, its associated content is reasoning. False or absent markers, and markers under any other namespace, leave the text visible. The OpenAI Chat client is stricter: OpenAI's API defines no `extra_content`, so it raises `UnsupportedInput` for `extra_content` outside the configured namespace in output as well as history. Literal `<reasoning>` tags in normal content remain visible text.

Use `extra_content_namespace` to select the issuer's Chat extension. For example, `extra_content_namespace="google"` maps `extra_content.google.thought` and `extra_content.google.thought_signature`. Translated history rejects `extra_content` under any other key, so history marked for one namespace cannot reach a client configured for another. Gemini selects `google` by default. The namespace identifies the wire field. It does not establish that another provider accepts the token. Signed history or output projected into Chat requires a namespace.

Within a contiguous reasoning run, Molto holds the latest message signature and keeps streaming reasoning text. It emits the signature at the next text or tool boundary, or at normal completion. Empty metadata does not close a run. A signature-only IR part directly before a tool call supplies that call’s signature. If two signature-only parts precede the call, the first carries message state. A message-only prefix immediately before an unsigned call uses the same position as a call signature and cannot distinguish those two attachments. Recorded Gemini tool calls supply their signature with the arguments. Gemini also sends a message signature after the last visible text chunk. Molto emits this trailing state at completion and restores it on the assistant message when it builds continuation. Text and tool output stream without waiting for a late message signature.

Chat history can carry independent reasoning parts in separate assistant messages. Chat output has one message per choice. Streaming delivers the final signature for each run separately. OpenAI SDK 3.74.0 concatenates strings at the same extension path when it collects a choice, even across intervening text. Two runs that emit message signatures `B` and `D` therefore appear as `BD` in an SDK-collected message, including translated non-streaming Chat. Raw chunk iteration retains each value. Separate tool indices retain separate attachment paths.

Chat carries Anthropic [redacted thinking](protocols/anthropic-messages.md#redacted-thinking) as ordered entries in `extra_content.<namespace>.thought_parts` on the assistant message. The signature field holds one string and no block type, so it would keep only the payload of the last block. A `thinking` entry in the list marks the position of the message's own reasoning among the redacted blocks. Without a namespace, output with redacted thinking raises a translation error, as signed output does. See [Redacted thinking](protocols/openai-chat-completions.md#redacted-thinking) for the message shape and the replay rules.

See [hosted providers](providers.md#replay-evidence) for the models, settings, and continuation evidence.

## Opaque continuation state

Responses `encrypted_content` and a Messages thinking `signature` are opaque, provider-issued continuation state that applications should neither inspect nor synthesize. Although Molto currently carries these values through the normalized representation without tracking or validating their issuer, they are not generally portable across providers, so callers should not reuse translated continuation state with a different provider. Matched fixtures map them only under the explicit assumption that OpenAI owns both endpoints.

The `data` value of an Anthropic `redacted_thinking` block is continuation state of the same kind. On a Messages-to-Responses route it travels in `encrypted_content`, with an `extra_content.anthropic` marker that lets Molto restore the original block on replay. See [Redacted reasoning](protocols/openai-responses.md#redacted-reasoning). On a Messages-to-Chat route it travels in the `extra_content.<namespace>.thought_parts` list on the assistant message. See [Redacted thinking](protocols/openai-chat-completions.md#redacted-thinking). Translated routes do not send it to an OpenAI-protocol upstream.

Opaque state is modeled as replacement snapshots rather than append-only text, so a Messages `signature_delta` replaces the block-start signature. Where Responses exposes three encrypted snapshots and Messages exposes two corresponding slots, translated streams preserve the Responses `added` and `done` snapshots and reuse `done` at terminal projection instead of buffering for a third value.
