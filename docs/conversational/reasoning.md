# Reasoning and signatures

On translated routes, Molto stores raw reasoning in `Thinking.content`, a summary in `Thinking.summary`, and opaque continuation state in `Thinking.signature` as three independent fields. Text deltas append to their corresponding field, whereas a signature delta replaces the previous value for its attachment. Because opaque continuation state is provider-issued, always return it to the provider that produced it.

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

Native same-protocol requests bypass reasoning translation.

## Chat fields and signatures

Chat accepts both `reasoning_content` and `reasoning`. The configured nonempty field takes precedence when both occur. vLLM and Bedrock Chat default to `reasoning`. Other Chat clients default to `reasoning_content`. Set `chat_reasoning_field="reasoning_content"` on the Molto call for an older vLLM server. The selected spelling controls translated output and outgoing Chat history.

When `extra_content.<namespace>.thought` is `true` under the configured namespace, its associated content is reasoning. False or absent markers, and markers under any other namespace, leave the text visible. The OpenAI Chat client is stricter: OpenAI's API defines no `extra_content`, so it raises `UnsupportedInput` for `extra_content` outside the configured namespace in output as well as history. Literal `<reasoning>` tags in normal content remain visible text.

Use `extra_content_namespace` to select the issuer's Chat extension. For example, `extra_content_namespace="google"` maps `extra_content.google.thought` and `extra_content.google.thought_signature`. Translated history rejects `extra_content` under any other key, so history marked for one namespace cannot reach a client configured for another. Gemini selects `google` by default. The namespace identifies the wire field. It does not establish that another provider accepts the token. Signed history or output projected into Chat requires a namespace.

Within a contiguous reasoning run, Molto holds the latest message signature and keeps streaming reasoning text. It emits the signature at the next text or tool boundary, or at normal completion. Empty metadata does not close a run. A signature-only IR part directly before a tool call supplies that call’s signature. If two signature-only parts precede the call, the first carries message state. A message-only prefix immediately before an unsigned call uses the same position as a call signature and cannot distinguish those two attachments. Recorded Gemini tool calls supply their signature with the arguments. Gemini also sends a message signature after the last visible text chunk. Molto emits this trailing state at completion and restores it on the assistant message when it builds continuation. Text and tool output stream without waiting for a late message signature.

Chat history can carry independent reasoning parts in separate assistant messages. Chat output has one message per choice. Streaming delivers the final signature for each run separately. OpenAI SDK 2.53.0 concatenates strings at the same extension path when it collects a choice, even across intervening text. Two runs that emit message signatures `B` and `D` therefore appear as `BD` in an SDK-collected message, including translated non-streaming Chat. Raw chunk iteration retains each value. Separate tool indices retain separate attachment paths.

Chat carries Anthropic [redacted thinking](protocols/anthropic-messages.md#redacted-thinking) as ordered entries in `extra_content.<namespace>.thought_parts` on the assistant message. The signature field holds one string and no block type, so it would keep only the payload of the last block. A `thinking` entry in the list marks the position of the message's own reasoning among the redacted blocks. Without a namespace, output with redacted thinking raises a translation error, as signed output does. See [Redacted thinking](protocols/openai-chat-completions.md#redacted-thinking) for the message shape and the replay rules.

See [hosted providers](providers.md#replay-evidence) for the models, settings, and continuation evidence.

## Opaque continuation state

Responses `encrypted_content` and a Messages thinking `signature` are opaque, provider-issued continuation state that applications should neither inspect nor synthesize. Although Molto currently carries these values through the normalized representation without tracking or validating their issuer, they are not generally portable across providers, so callers should not reuse translated continuation state with a different provider. Matched fixtures map them only under the explicit assumption that OpenAI owns both endpoints.

The `data` value of an Anthropic `redacted_thinking` block is continuation state of the same kind. On a Messages-to-Responses route it travels in `encrypted_content`, with an `extra_content.anthropic` marker that lets Molto restore the original block on replay. See [Redacted reasoning](protocols/openai-responses.md#redacted-reasoning). On a Messages-to-Chat route it travels in the `extra_content.<namespace>.thought_parts` list on the assistant message. See [Redacted thinking](protocols/openai-chat-completions.md#redacted-thinking). Translated routes do not send it to an OpenAI-protocol upstream.

Opaque state is modeled as replacement snapshots rather than append-only text, so a Messages `signature_delta` replaces the block-start signature. Where Responses exposes three encrypted snapshots and Messages exposes two corresponding slots, translated streams preserve the Responses `added` and `done` snapshots and reuse `done` at terminal projection instead of buffering for a third value.
