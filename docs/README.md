# Molto documentation

Molto is a Python library for calling LLM, embedding, and reranking APIs through native SDK types, with protocol translation when the application and provider speak different wire formats.

## API families

Molto exposes three API families through the `Molto` client:

| API family | Methods | Execution model | Guide |
| --- | --- | --- | --- |
| Conversational APIs | `Molto.responses()`, `Molto.chat_completions()`, `Molto.messages()` | Any-to-any translation across three protocols, or native passthrough; streaming and non-streaming | [Conversational APIs](conversational/README.md) |
| Embeddings API | `Molto.embeddings()` | OpenAI-shaped dense embeddings with native OpenAI-compatible transport and Cohere/VoyageAI translation; single non-streaming request | [Embeddings API](embeddings/README.md) |
| Reranking API | `Molto.rerank()` | Cohere v2-shaped document reranking with native Cohere/vLLM transport and VoyageAI/Jina AI/Infinity translation; single non-streaming request | [Reranking API](rerank/README.md) |

### Conversational guides

- [Conversational overview](conversational/README.md): protocol selection, cross-protocol contract, translation flow, current feature support, and shared policies (service tiers, termination, usage).
- Protocol contracts: [OpenAI Responses](conversational/protocols/openai-responses.md), [OpenAI Chat Completions](conversational/protocols/openai-chat-completions.md), [Anthropic Messages](conversational/protocols/anthropic-messages.md), and [Cross-protocol comparison](conversational/protocols/comparison.md) (boundaries, formats, role placement, and model renderers).
- Feature guides: [Reasoning](conversational/reasoning.md), [Prompt caching](conversational/prompt-caching.md), [Hosted web search](conversational/web-search.md), and [Observability](conversational/observability.md) (one OpenTelemetry span per call, including embeddings and reranking; the application configures export).
- Providers: [Hosted providers](conversational/providers.md) (Together AI, Fireworks, OpenRouter, Bedrock, and Gemini).

### Embeddings guide

- [Embeddings API](embeddings/README.md): public contract, five-provider support matrix (OpenAI, Cohere, VoyageAI, Infinity, and vLLM), encodings, task and truncation controls, modality limits, and replay sources.

### Reranking guide

- [Reranking API](rerank/README.md): Cohere v2 public contract, five-provider support matrix (Cohere, VoyageAI, Jina AI, Infinity, and vLLM), translation rules, response fidelity, and replay sources.

## Shared routing and lifecycle

Every `Molto` method separates protocol selection, provider behavior, and HTTP destination:

| Concept         | Responsibility                                                                                    |
| --------------- | ------------------------------------------------------------------------------------------------- |
| Public method   | Selects the downstream request and SDK event or response contract exposed to the application.     |
| `endpoint`      | Selects the upstream wire protocol and upstream client.                                           |
| `provider`      | Selects the serving implementation and its registered clients.                                    |
| `base_url`      | Selects only the HTTP destination.                                                                |
| `api_key`       | Overrides the configured provider credential.                                                     |
| `extra_body`    | Merges opaque upstream body extensions after request projection.                                  |
| `extra_headers` | Adds request-scoped upstream headers after Molto strips client credentials and transport headers. |
| `max_retries`   | Sets how many times the provider SDK retries a failed upstream request. Defaults to 2.            |

For the OpenAI provider, [`organization` and `project`](conversational/providers.md#openai-account-selection) select the account for one request. Molto filters both account headers from `extra_headers`.

Molto never infers provider behavior from a hostname. When `provider` is omitted, `endpoint` supplies its canonical default, and an explicit `provider` overrides that default without changing the endpoint or an explicit `base_url` (though changing `provider` can change the default host or require an explicit `base_url`, as with Bedrock, Infinity, and vLLM). Both native and translated routes require an explicit registration for the selected `(provider, endpoint)` pair—supplying a custom `base_url` does not bypass this requirement.

Every method sends its request through a provider SDK, which retries a connection error, a timeout, and a `408`, `409`, `429`, or `5xx` response, unless the response forbids it. The keyword-only `max_retries` argument sets the limit for one call. It defaults to 2, the default of both SDKs, so a failing call can send up to three upstream requests. An application that retries failed calls itself should pass `max_retries=0`, because each of its attempts otherwise sends up to three requests.

`Molto` owns a shared `httpx.AsyncClient` that closes when you exit its `async with` block or call `await molto.aclose()`. Conversational streams likewise release their underlying HTTP response when their context exits, including after early termination.

## Shared error contract

Recognized failures expose a downstream SDK exception with a normalized Molto `APIException` cause; unknown errors pass through unchanged. See [Errors](errors.md) for recognition rules, HTTP status mappings, mid-stream Responses failures, missing-credential handling, and embedding and reranking errors.

## Compatibility and maintenance

OpenAI request wrappers track the exact SDK version pinned in `pyproject.toml`, with narrow Responses schema extensions that accept an omitted cache-write count as `None` and an omitted function name on argument completion, while native transport preserves the SDK result directly.

Responses is the canonical behavioral reference for matched conversational cassettes, OpenAI Embeddings plays the same role for matched embedding cassettes, and Cohere v2 Rerank defines the canonical contract for rerank recordings. Same-protocol tests compare native request bodies alongside parsed SDK events or responses, whereas translated tests compare reconstructable semantics and separately validate lifecycle ordering, generated identifiers, target defaults, and exact upstream request construction. Normal test runs only replay committed cassettes and never record or rewrite them.

Contributor and maintenance references:

- [Python architecture](../python/ARCHITECTURE.md)
- [Python conventions](../python/CONVENTIONS.md)
- [Cassette policy](../tests/cassettes/README.md)

## Roadmap

- [Codex server roadmap](roadmap/codex-server.md): proposed stateless `python -m molto.server` entry point exposing Molto as an OpenAI Responses-compatible HTTP server for Codex CLI (not yet implemented).
