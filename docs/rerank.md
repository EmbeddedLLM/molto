# Reranking

`await Molto.rerank(...)` accepts a Cohere v2 Rerank request and returns a Cohere v2 Rerank result as Molto's `RerankResponse`. OpenAI has no rerank API, so Cohere v2 Rerank is the canonical contract. Molto does not stream, split document batches, chunk documents, normalize scores, or break ties. One call sends one upstream HTTP request. The route uses the OpenAI SDK transport, which may retry a failed request.

This guide covers the routes implemented so far: the native Cohere v2 Rerank protocol for Cohere and vLLM, and the translated `voyage/rerank`, `jina/rerank`, and `infinity/rerank` routes for VoyageAI, Jina AI, and Infinity. The Cohere, VoyageAI, and Jina AI routes are tested against live recordings of `rerank-v3.5`, `rerank-2.5-lite`, and `jina-reranker-v2-base-multilingual`. The Infinity route is tested against recordings of a local Infinity 3.0.0 CPU server running `BAAI/bge-reranker-base`. The vLLM route has no recording yet.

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

The request has the fields of the pinned Cohere SDK (`cohere==7.3.2`) `ClientV2.rerank`: required `model`, `query`, and `documents`, and optional `top_n`, `max_tokens_per_doc`, `relevant_spans`, and `priority`. `CohereRerankRequest` is available from `molto.types.rerank`. Documents are strings. Cohere v2 has no `return_documents`, `rank_fields`, or structured documents, so a typed request rejects them, and they are never stringified.

On the native `rerank` endpoint, a dictionary body is forwarded unchanged, as on the other native routes. Unknown fields and explicit nulls stay, and the provider validates the request. A typed body must be a `CohereRerankRequest`; any other Pydantic model raises `TypeError`.

| Argument | Meaning |
| --- | --- |
| `endpoint` | Selects the wire protocol. `rerank` is Cohere v2 Rerank and is the default. `voyage/rerank`, `jina/rerank`, and `infinity/rerank` translate to VoyageAI Rerank, the Jina AI Reranker API, and Infinity's rerank API. It is a protocol identifier, not a literal URL path. |
| `provider` | Selects `cohere` or `vllm` on `rerank`, `voyageai` on `voyage/rerank`, `jina` on `jina/rerank`, and `infinity` on `infinity/rerank`. When omitted, defaults to the endpoint's own provider. |
| `base_url` | Overrides only the destination. vLLM and Infinity require it, for example `http://localhost:8000/v2` for vLLM or `http://localhost:7997` for Infinity. Molto appends `/rerank`. |
| `api_key` | Overrides the configured provider key. vLLM and Infinity use the non-secret `DUMMY_KEY` credential when omitted. Pass the server's key when it was started with `--api-key`. |
| `extra_body` | Applies upstream body fields after the body, and replaces body fields with the same name. Molto does not validate them. |
| `extra_headers` | Adds request-scoped upstream headers after Molto removes credentials, account selectors, connection headers, and ingress transport headers. |

Each provider/protocol pair has an explicit client class in the upstream registry. `CohereRerankClient` and `VLLMRerankClient` are thin subclasses of the shared `RerankClient`. Only the Cohere client reads `COHERE_API_KEY`, so vLLM never receives the Cohere key. `VoyageAIRerankClient` reads `VOYAGE_API_KEY`, and `JinaRerankClient` reads `JINA_API_KEY`. An unregistered provider/endpoint pair raises `ValueError` before any HTTP request.

## VoyageAI translation

The `voyage/rerank` endpoint validates the body as `VoyageRerankRequest`: the Cohere v2 fields plus VoyageAI's `truncation` boolean. Molto sends `model`, `query`, `documents`, and `truncation`, and sends `top_n` as Voyage's `top_k`. `extra_body` is applied last and can replace any of them.

`max_tokens_per_doc`, `relevant_spans`, and `priority` have no VoyageAI equivalent. A request that sets one raises `UnsupportedInput` before HTTP, instead of being sent without it. Native Voyage fields such as `top_k` and `return_documents`, and structured documents, fail validation.

The response maps Voyage's `data` to `results`, with each index and raw score unchanged. Voyage's `usage.total_tokens` becomes `meta.billed_units.input_tokens`, and Voyage's `model` is kept as an extension field. Voyage sends no response id, so `id` is `None`.

## Jina AI translation

The `jina/rerank` endpoint validates the body as `JinaRerankRequest`, which has only the Cohere v2 fields. Molto sends `model`, `query`, `documents`, and `top_n` unchanged. Jina returns every document's text by default, which Cohere v2 never does, so Molto also sends `return_documents: false`. `extra_body` is applied last and can replace any of them.

As on VoyageAI, `max_tokens_per_doc`, `relevant_spans`, and `priority` raise `UnsupportedInput` before HTTP. Native Jina fields such as `return_documents`, and structured documents, fail validation.

The response keeps Jina's `results`, with each index and raw score unchanged. Jina's `usage.total_tokens` becomes `meta.billed_units.input_tokens`, and Jina's `model` is kept as an extension field. Jina sends no response id, so `id` is `None`.

Jina truncates a document that is longer than the model's context instead of rejecting it. The recorded over-limit request returned `200` with a score for the truncated document, so the Jina route never raises `ContextLengthExceededError`.

## Infinity translation

The `infinity/rerank` endpoint validates the body as `InfinityRerankRequest`, which has only the Cohere v2 fields. Molto sends `model`, `query`, and the documents as Infinity's `texts`. `extra_body` is applied last, for example `{"truncate": False}` to turn off Infinity's default truncation.

Infinity has no top-N field. It returns every document, sorted by score, so Molto keeps the first `top_n` results itself. A response that is not sorted by score fails with `ValueError`, because slicing it would keep the wrong documents. A `top_n` below 1 raises `UnsupportedInput` before HTTP. As on the hosted routes, `max_tokens_per_doc`, `relevant_spans`, and `priority` raise `UnsupportedInput`.

Infinity returns a bare array of `{index, score}`. Each `score` becomes `relevance_score`, unchanged. Infinity reports no usage, response id, or model, so the result has no `meta`, `id`, or `model`. An Infinity server serves one model and ignores the requested `model`: the recorded request with an unknown model name returned `200` with the served model's scores.

## Response fidelity

`RerankResponse` mirrors Cohere's `V2RerankResponse`: optional `id`, `results` of `index` and `relevance_score`, and optional `meta`. Like the Cohere SDK models, it keeps fields it does not model, so vLLM's echoed `document`, `model`, and `usage`, and Cohere's `relevant_spans`, are returned unchanged.

For Cohere, the recordings show that `RerankResponse` returns the exact body Cohere sent, including `meta.api_version`. Cohere truncates a document longer than the model's context instead of rejecting it, and rejects `top_n: 0` with a `400`. Molto accepts `top_n: 0` and lets the provider decide, because the vLLM 0.33.0 source treats it as "return every document". No vLLM recording confirms this yet.

Results keep the upstream order and raw scores. Each `index` refers to the request's `documents`, including duplicate texts and `top_n` subsets. A response with a duplicate or negative index fails with `ValueError`. When the effective `documents` is a list, an index outside it also fails. Other native document forms, such as vLLM multimodal content, are validated by the provider.

## Errors

Errors use the OpenAI SDK exception classes, as on the embedding routes. A missing Cohere, VoyageAI, or Jina AI key fails before HTTP with `openai.AuthenticationError`, and never falls back to another key. An upstream `401` becomes `openai.AuthenticationError` with Molto's `AuthenticationError` as its cause, and a `404` has `ResourceNotFoundError` as its cause. See [errors](errors.md). A VoyageAI `400` whose message says the document "does not fit" the context window has `ContextLengthExceededError` as its cause. Its other `400` errors, such as an unknown model, keep no normalized cause. Jina AI reports an unknown model as a `422`, which becomes `openai.UnprocessableEntityError` without a normalized cause. With truncation turned off, Infinity rejects a document over the model's token limit with a `413`. The OpenAI SDK has no class for `413`, so the caller receives a plain `openai.APIStatusError` without a normalized cause.
