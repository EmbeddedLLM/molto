# Prompt caching

## TL;DR

- **Same-protocol calls** pass all native cache settings and lifetimes through unchanged.
- **OpenAI -> Messages:** `prompt_cache_key` is silently dropped (and alone does not enable caching); `prompt_cache_retention` is rejected with `UnsupportedInput`. OpenAI's `30m` minimum lifetime maps to Anthropic `1h` (2x cache-write pricing instead of 1.25x for `5m`).
- **Messages -> OpenAI:** all explicit request and block lifetimes (`5m`, `30m`, `1h`) collapse to a single request-wide `prompt_cache_options.ttl: "30m"`, preserving mode and marker positions.
- **Marker constraints:** Messages requires `1h` markers to precede `5m` markers and rejects mid-conversation instructions whenever any cache marker is present.

Prompt caching can reduce cost and latency when input prefixes are reused, without altering model-visible content or conversation history (a one-off request can still pay the cache-write premium). Because Anthropic computes cache identity implicitly, Messages silently drops caller-defined cache keys without enabling caching or discarding the remaining options.

## Field mapping

`NormalizedRequest.prompt_cache` carries request-wide intent; `CacheBreakpoint` on supported content parts carries the position and optional lifetime of an explicit marker:

| Normalized field | Responses and Chat Completions | Anthropic Messages |
| --- | --- | --- |
| `PromptCache.key` | `prompt_cache_key` | Silently dropped |
| `PromptCache.mode` | `prompt_cache_options.mode` | `implicit` enables top-level automatic `cache_control`; `explicit` caches only marked blocks |
| `PromptCache.ttl` | `5m`, `30m`, and `1h` map to request-wide `prompt_cache_options.ttl: "30m"` | `30m` maps to `1h`; `5m` and `1h` pass through |
| `PromptCache.retention` | `prompt_cache_retention` | Rejected |
| Content `cache_breakpoint` | `prompt_cache_breakpoint: {"mode": "explicit"}` | Block `cache_control: {"type": "ephemeral", "ttl": ...}` |

A key-only request or an empty options object without markers does not enable Messages caching. Setting `implicit` mode—or specifying a lifetime without a mode—enables automatic caching, defaulting to Anthropic's five-minute lifetime when no markers or lifetime are given. In contrast, `explicit` mode omits top-level automatic caching while keeping marked blocks intact. When projecting normalized input to Messages, a block-level lifetime overrides the normalized request lifetime, and an omitted block lifetime inherits it.

## Lifetimes and approximations

When an OpenAI request has any content marker, normalization resolves omitted mode to `implicit` and omitted lifetime to OpenAI's `30m` default. Messages therefore uses `1h` for both marked blocks and automatic caching, unless the caller selected explicit mode to disable the latter. An Anthropic request with only block markers normalizes to explicit mode; adding top-level `cache_control` selects implicit mode while retaining the blocks.

OpenAI defines `30m` as a minimum lifetime, so Molto maps it to Anthropic `1h`. This selects longer retention and cache-write pricing of 2x the base input-token price, compared with 1.25x for Anthropic's five-minute default. It is a documented mapping policy, not exact lifetime or pricing equivalence. See [OpenAI cache lifetime](https://developers.openai.com/api/docs/guides/prompt-caching#cache-lifetime) and [Anthropic cache pricing](https://platform.claude.com/docs/en/build-with-claude/prompt-caching).

On translated routes, Molto accepts only `30m` as an OpenAI request or marker `ttl`. It rejects `12h` with `UnsupportedInput` instead of shortening the requested lifetime.

In the reverse direction, Molto sends only `30m` in `prompt_cache_options.ttl`. Molto maps every explicit normalized request or block lifetime (`5m`, `30m`, or `1h`) to that request-wide value. This rounds `5m` up but approximates `1h` with a shorter minimum: an OpenAI target does not guarantee the requested hour. Mixed block lifetimes collapse to one `30m` value for automatic caching and all explicit breakpoints, while mode and marker positions remain intact. This is a documented exception to the lossless-or-rejected input contract. Molto does not synthesize `prompt_cache_retention: "24h"`: retention is a separate maximum policy and does not establish a one-hour minimum.

An omitted Anthropic lifetime stays unspecified unless another request or block lifetime sets the shared OpenAI TTL; otherwise OpenAI's `30m` default applies, and Molto does not invent an explicit five-minute requirement from Anthropic's default. Native passthrough retains the original provider lifetimes unchanged.

## Marker positions and constraints

Supported marker positions are system/developer text, user text/images, assistant text, and nested tool-result text/images. Chat tool messages support only text. Translation rejects markers that cannot retain their prefix:

- Anthropic outer `tool_result`, `tool_use`, thinking blocks, and tool definitions have no corresponding OpenAI content-part marker.
- Messages rejects a different automatic and final explicit lifetime. One-hour breakpoints must precede five-minute breakpoints.
- Messages rejects mid-conversation instructions whenever any marker is present, because hoisting would change the cached prefix.
- Chat rejects marked tool returns when image relocation would move content past a marker, including a marked later parallel tool return with earlier images still waiting to be emitted.

Messages forwards all supported markers, keeps system blocks separate whenever any system block is marked, and leaves breakpoint-count limits to the upstream. Responses projects assistant history as `output_text` parts so both markers and optional output-item IDs are preserved, while native passthrough forwards provider-native cache fields unchanged.
