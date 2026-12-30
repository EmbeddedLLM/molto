# Reranking API

## TL;DR

- **Canonical contract:** `await Molto.rerank(body, endpoint=..., provider=...)` accepts a Cohere v2 Rerank request (`model`, `query`, string `documents`, optional `top_n`) and returns Molto's `RerankResponse` without requiring the Cohere SDK.
- **Supported routes:** native `rerank` for Cohere and vLLM; translated `voyage/rerank` (VoyageAI), `jina/rerank` (Jina AI), and `infinity/rerank` (Infinity). Self-hosted vLLM and Infinity require an explicit `base_url`.
- **Scope:** single non-streaming request. Molto preserves each provider's result order and raw relevance scores without normalizing scores, chunking documents, or breaking ties.
- **Translated constraints:** Cohere-only fields (`max_tokens_per_doc`, `relevant_spans`, `priority`) raise `UnsupportedInput` on translated routes; structured documents are rejected on typed requests.

`await Molto.rerank(...)` accepts a Cohere v2 Rerank request and returns a Cohere v2-shaped `RerankResponse`. Because OpenAI has no rerank API, Cohere v2 Rerank serves as Molto's canonical contract without requiring the Cohere SDK as a dependency. Molto does not stream, split batches, chunk documents, normalize scores, or break ties: each call sends one upstream request through the OpenAI SDK transport (which may retry a failed request up to `max_retries` times; see [Shared routing and lifecycle](../README.md#shared-routing-and-lifecycle)).

This guide covers all five implemented routes: native Cohere v2 Rerank for Cohere and vLLM, and translated `voyage/rerank`, `jina/rerank`, and `infinity/rerank` routes for VoyageAI, Jina AI, and Infinity. Cohere, VoyageAI, and Jina AI are verified against live recordings (`rerank-v3.5`, `rerank-2.5-lite`, and `jina-reranker-v2-base-multilingual`), while Infinity and vLLM are verified against recordings from local Infinity 3.0.0 (CPU) and vLLM 0.33.0 (GPU) servers running `BAAI/bge-reranker-base`.

## Public contract

```python
from molto import Molto

async with Molto() as molto:
    result = await molto.rerank(
        {
            "model": "rerank-v3.5",
            "query": "What is the capital of France?",
            "documents": ["Berlin is in Germany.", "Paris is the capital of France."],
            "top_n": 1,
        }
    )
    best = result.results[0]
    print(best.index, best.relevance_score)
```

The request mirrors `ClientV2.rerank` from `cohere==7.3.2`: required `model`, `query`, and `documents` (strings only), plus optional `top_n`, `max_tokens_per_doc`, `relevant_spans`, and `priority`. `CohereRerankRequest` is available from `molto.types.rerank`. Because Cohere v2 does not define `return_documents`, `rank_fields`, or structured documents, typed requests reject them and never stringify structured inputs.

On the native `rerank` endpoint, a dictionary body is forwarded unchanged—just like the conversational and embedding native routes—preserving unknown fields and explicit nulls for the provider to validate. A typed body must be an instance of the selected route's own request model (`CohereRerankRequest` on `rerank`); passing another route's model or any other Pydantic model raises `TypeError`.

| Argument | Meaning |
| --- | --- |
| `endpoint` | Selects the wire protocol: `rerank` (default, Cohere v2 Rerank), `voyage/rerank`, `jina/rerank`, or `infinity/rerank`. These are protocol identifiers, not literal URL paths. |
| `provider` | Selects `cohere` or `vllm` on `rerank`, `voyageai` on `voyage/rerank`, `jina` on `jina/rerank`, or `infinity` on `infinity/rerank`. When omitted, defaults to the endpoint's canonical provider. |
| `base_url` | Overrides only the HTTP destination. vLLM and Infinity require it explicitly (for example, `http://localhost:8000/v2` for vLLM or `http://localhost:7997` for Infinity); Molto appends `/rerank`. |
| `api_key` | Overrides the configured provider key. Self-hosted vLLM and Infinity routes default to the non-secret `DUMMY_KEY` credential when omitted; pass the server's key if it was started with `--api-key`. |
| `extra_body` | Merges upstream body fields after projection, replacing body fields with the same name. Molto does not validate them. |
| `extra_headers` | Adds request-scoped upstream headers after Molto strips client credentials, account selectors, connection headers, and ingress transport headers. |
| `max_retries` | Optional keyword argument that sets how many times the SDK retries a failed upstream request; see [Shared routing and lifecycle](../README.md#shared-routing-and-lifecycle). |

Each supported `(provider, endpoint)` pair maps to an explicit client class in `RERANK_CLIENTS`. `CohereRerankClient` and `VLLMRerankClient` are thin subclasses of the shared `RerankClient`, so only `CohereRerankClient` reads `COHERE_API_KEY` and vLLM never receives Cohere's key. `VoyageAIRerankClient` reads `VOYAGE_API_KEY`, and `JinaRerankClient` reads `JINA_API_KEY`. An unregistered `(provider, endpoint)` pair raises `ValueError` before any HTTP request is sent.

## Evidence and support matrix

The captures under `tests/cassettes/rerank/`, in `recorded/` for successful scenarios and `errors/` for requests meant to fail, were recorded on 2026-12-10, except the Infinity truncation and multi-model captures, which were recorded on 2026-12-16. They use the same query and four documents across all five providers, with the most relevant document placed third so reordering is visible. Each capture establishes only the listed model and options, not every value the provider accepts.

| Provider | Endpoint and route | Authentication | Model and version evidence | Covered boundary |
| --- | --- | --- | --- | --- |
| Cohere | `rerank`; `https://api.cohere.com/v2/rerank` | Bearer; `COHERE_API_KEY` | Live `rerank-v3.5`, API v2 | Exact result parity for default, `top_n`, duplicate documents, `max_tokens_per_doc`, and an over-limit document that Cohere truncated. Errors: unknown model `404`, invalid key `401`, `top_n: 0` `400`. |
| VoyageAI | `voyage/rerank`; `https://api.voyageai.com/v1/rerank` | Bearer; `VOYAGE_API_KEY` | Live `rerank-2.5-lite` | Default, `top_n` as `top_k`, duplicate documents, usage. Errors: unknown model `400`, invalid key `401`, over-limit with `truncation: false` `400` as `ContextLengthExceededError`. |
| Jina AI | `jina/rerank`; `https://api.jina.ai/v1/rerank` | Bearer; `JINA_API_KEY` | Live `jina-reranker-v2-base-multilingual` | Default, `top_n`, duplicate documents, usage, and an over-limit document that Jina truncated. Errors: unknown model `422`, invalid key `401`. |
| Infinity | `infinity/rerank`; caller-supplied base, then `/rerank` | Configured bearer or `DUMMY_KEY` | Local Infinity **3.0.0** (`infinity_v3:cpu-3.0.0`) with `BAAI/bge-reranker-base`; one server with `--auto-truncate=false`, and one that also serves `cross-encoder/ms-marco-MiniLM-L-6-v2` | Default, duplicate documents, an unknown model name that a single-model server ignored, `top_n` applied by Molto, an over-limit document truncated with `truncate` omitted or set to `true`, and each model selected by name on the two-model server. Errors: invalid key `401`, over-limit `413` with `truncate: false` or with `truncate` omitted on the `--auto-truncate=false` server, unknown model `400` on the two-model server. |
| vLLM | `rerank`; caller-supplied base ending in `/v2`, then `/rerank` | Configured bearer or `DUMMY_KEY` | Local vLLM **0.33.0** (`vllm/vllm-openai:v0.33.0`, `--dtype half`) with `BAAI/bge-reranker-base` | Exact result parity for default, `top_n`, `top_n: 0` (every document), duplicate documents, and `max_tokens_per_doc`, including vLLM's echoed `document`, `model`, and `usage`. Errors: unknown model `404`, invalid key `401`, over-limit `400` as `ContextLengthExceededError`. |

In every recording, duplicate documents received equal scores and each provider kept them in its own order; Molto preserves that order without breaking ties.

## Translated routes

On all three translated routes (`voyage/rerank`, `jina/rerank`, and `infinity/rerank`), Cohere-only controls (`max_tokens_per_doc`, `relevant_spans`, and `priority`) have no upstream equivalent and raise `UnsupportedInput` before HTTP instead of being silently dropped. Native fields from other protocols and structured documents fail request validation. `extra_body` is applied last and can override any projected field.

### VoyageAI (`voyage/rerank`)

`voyage/rerank` validates the body as `VoyageRerankRequest` (the Cohere v2 fields plus VoyageAI's optional `truncation` boolean). Molto forwards `model`, `query`, `documents`, and `truncation`, and maps `top_n` to Voyage's `top_k`.

In the response, Voyage's `data` items become `results` with each index and raw score preserved, `usage.total_tokens` maps to `meta.billed_units.input_tokens`, and `model` is kept as an extension field when present (Molto never copies the requested model name when omitted). Because Voyage returns no response ID, `id` is `None`.

### Jina AI (`jina/rerank`)

`jina/rerank` validates the body as `JinaRerankRequest` (Cohere v2 fields only) and forwards `model`, `query`, `documents`, and `top_n` unchanged. Because Jina returns every document's text by default—which Cohere v2 never does—Molto also sends `return_documents: false`.

In the response, Jina's `results` keep their indices and raw scores, `usage.total_tokens` maps to `meta.billed_units.input_tokens`, `model` is retained when reported, and `id` is `None`. Jina truncates documents that exceed the model's context window and returns `200`, so this route never raises `ContextLengthExceededError`.

### Infinity (`infinity/rerank`)

`infinity/rerank` validates the body as `InfinityRerankRequest` (Cohere v2 fields only), forwarding `model`, `query`, and `documents` as Infinity's `texts`. When the request omits `truncate`, Infinity applies the server's `--auto-truncate` setting, which defaults to `true` in Infinity 3.0.0, so an over-limit document is truncated and returns `200`. A request-level `truncate` overrides that setting in either direction. Pass `extra_body={"truncate": False}` to make Infinity reject an over-limit document with a `413` instead.

Because Infinity has no top-N parameter and returns every document sorted by score, Molto validates that the returned scores are sorted descending and slices the first `top_n` items itself. An unsorted response raises `ValueError` (slicing it would keep the wrong documents), and `top_n < 1` raises `UnsupportedInput` before HTTP.

Infinity returns a bare JSON array of `{index, score}` entries with no usage, ID, or model, so each `score` becomes `relevance_score` while `meta`, `id`, and `model` remain absent. A single-model server ignores the requested `model` name: the recorded unknown-model request returned `200` with the served model's scores. A multi-model deployment uses `model` to select the served model, and rejects an unknown name with a `400` that passes through as `BadRequestError`.

## Response fidelity

`RerankResponse` mirrors Cohere's `V2RerankResponse` (`id`, `results` of `{index, relevance_score}`, and optional `meta`) while preserving unmodeled fields just like the Cohere SDK models—so vLLM's echoed `document`, `model`, and `usage`, as well as Cohere's `relevant_spans`, pass through unchanged.

For Cohere, `RerankResponse` reproduces the exact recorded body, including `meta.api_version`. Cohere truncates over-limit documents instead of rejecting them and returns `400` for `top_n: 0`; Molto still accepts `top_n: 0` on the native route and lets the provider decide because vLLM 0.33.0 returns all documents for it.

Results always preserve upstream order and raw scores. Each `index` refers to the request's `documents` list (including duplicates and `top_n` subsets), and responses with duplicate, negative, or out-of-range indices raise `ValueError`. Non-list native document forms, such as vLLM multimodal content, are left to the provider to validate.

## Errors and lifecycle

Rerank routes share the OpenAI SDK HTTP transport, retry behavior, and error normalization used by embeddings. Upstream failures surface in the OpenAI SDK exception namespace with their original status, body, and URL preserved; see [Errors](../errors.md#reranking) for exact recognition rules (including `ContextLengthExceededError` phrase matching on VoyageAI, vLLM, and Infinity, and Jina AI `422`). Missing hosted credentials fail locally before HTTP with `openai.AuthenticationError`, while self-hosted routes require an explicit `base_url` and default to `DUMMY_KEY`. All routes borrow `Molto`'s shared `httpx.AsyncClient` and close with `Molto.aclose()`.

Each call emits one OpenTelemetry span; see [Embedding and rerank spans](../conversational/observability.md#embedding-and-rerank-spans).

## Sources and replay

- [Cohere Rerank API v2](https://docs.cohere.com/reference/rerank) and `cohere==7.3.2` (`ClientV2.rerank`) define the public contract.
- [Voyage rerank API](https://docs.voyageai.com/reference/reranker-api) defines `top_k`, `truncation`, and usage.
- [Jina AI Reranker API](https://jina.ai/reranker/) defines `top_n`, `return_documents`, and usage.
- [Infinity 3.0.0 OpenAPI schema](https://github.com/michaelfeil/infinity/blob/09acbe5cc421b2981d4385f0dbacc868bccd3ae7/libs/infinity-v3/docs/openapi.json) pins the self-hosted protocol reference.
- vLLM 0.33.0 (commit `4ba787e`) serves the Cohere-compatible `/v2/rerank` route.

`scripts/record_rerank_cassettes.py` sends raw wire bodies through `scripts/recorder_proxy.py` outside pytest, independently of Molto. Tests only replay the committed recordings, verifying exact upstream request construction and comparing Molto's output against each provider's own recorded response (scores are never compared across providers). See [Rerank evidence](../../tests/cassettes/README.md#rerank-evidence).
