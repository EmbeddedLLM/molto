# Reranking

`await Molto.rerank(...)` accepts a Cohere v2 Rerank request and returns a Cohere v2 Rerank result as Molto's `RerankResponse`. OpenAI has no rerank API, so Cohere v2 Rerank is the canonical contract. Molto does not stream, split document batches, chunk documents, normalize scores, or break ties. One call sends one upstream HTTP request. The route uses the OpenAI SDK transport, which may retry a failed request.

This guide covers the routes implemented so far: the native Cohere v2 Rerank protocol for Cohere and vLLM, and the translated `voyage/rerank` route for VoyageAI. Jina AI and Infinity are tracked in [issue #94](https://github.com/EmbeddedLLM/molto/issues/94). The VoyageAI route is tested against live recordings of `rerank-2.5-lite`.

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
| `endpoint` | Selects the wire protocol. `rerank` is Cohere v2 Rerank and is the default. `voyage/rerank` translates to VoyageAI Rerank. It is a protocol identifier, not a literal URL path. |
| `provider` | Selects `cohere` or `vllm` on `rerank`, and `voyageai` on `voyage/rerank`. When omitted, defaults to the endpoint's own provider. |
| `base_url` | Overrides only the destination. vLLM requires it, for example `http://localhost:8000/v2`. Molto appends `/rerank`. |
| `api_key` | Overrides the configured provider key. vLLM uses the non-secret `DUMMY_KEY` credential when omitted. |
| `extra_body` | Applies upstream body fields after the body, and replaces body fields with the same name. Molto does not validate them. |
| `extra_headers` | Adds request-scoped upstream headers after Molto removes credentials, account selectors, connection headers, and ingress transport headers. |

Each provider/protocol pair has an explicit client class in the upstream registry. `CohereRerankClient` and `VLLMRerankClient` are thin subclasses of the shared `RerankClient`. Only the Cohere client reads `COHERE_API_KEY`, so vLLM never receives the Cohere key. `VoyageAIRerankClient` reads `VOYAGE_API_KEY`. An unregistered provider/endpoint pair raises `ValueError` before any HTTP request.

## VoyageAI translation

The `voyage/rerank` endpoint validates the body as `VoyageRerankRequest`: the Cohere v2 fields plus VoyageAI's `truncation` boolean. Molto sends `model`, `query`, `documents`, and `truncation`, and sends `top_n` as Voyage's `top_k`. `extra_body` is applied last and can replace any of them.

`max_tokens_per_doc`, `relevant_spans`, and `priority` have no VoyageAI equivalent. A request that sets one raises `UnsupportedInput` before HTTP, instead of being sent without it. Native Voyage fields such as `top_k` and `return_documents`, and structured documents, fail validation.

The response maps Voyage's `data` to `results`, with each index and raw score unchanged. Voyage's `usage.total_tokens` becomes `meta.billed_units.input_tokens`, and Voyage's `model` is kept as an extension field. Voyage sends no response id, so `id` is `None`.

## Response fidelity

`RerankResponse` mirrors Cohere's `V2RerankResponse`: optional `id`, `results` of `index` and `relevance_score`, and optional `meta`. Like the Cohere SDK models, it keeps fields it does not model, so vLLM's echoed `document`, `model`, and `usage`, and Cohere's `relevant_spans`, are returned unchanged.

Results keep the upstream order and raw scores. Each `index` refers to the request's `documents`, including duplicate texts and `top_n` subsets. A response with a duplicate or negative index fails with `ValueError`. When the effective `documents` is a list, an index outside it also fails. Other native document forms, such as vLLM multimodal content, are validated by the provider.

## Errors

Errors use the OpenAI SDK exception classes, as on the embedding routes. A missing Cohere or VoyageAI key fails before HTTP with `openai.AuthenticationError`, and never falls back to another key. An upstream `401` becomes `openai.AuthenticationError` with Molto's `AuthenticationError` as its cause, and a `404` has `ResourceNotFoundError` as its cause. See [errors](errors.md). A VoyageAI `400` whose message says the document "does not fit" the context window has `ContextLengthExceededError` as its cause. Its other `400` errors, such as an unknown model, keep no normalized cause.
