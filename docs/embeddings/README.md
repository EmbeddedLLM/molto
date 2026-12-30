# Embeddings API

## TL;DR

- **Canonical contract:** `await Molto.embeddings(body, endpoint=..., provider=...)` accepts an OpenAI embeddings request and returns a parsed OpenAI SDK `CreateEmbeddingResponse`.
- **Supported routes:** native `embeddings` for OpenAI, Infinity, and vLLM (`base_url` is required for self-hosted Infinity and vLLM); translated `cohere/embed` for Cohere and `voyage/embeddings` for VoyageAI.
- **Scope:** single non-streaming request returning one dense vector per input. Molto never splits batches, truncates over-length inputs, or handles multimodal/contextual embeddings.
- **Translated constraints:** Cohere requires `input_type` (`CohereEmbeddingsCreateRequest`), and both Cohere and VoyageAI reject token-ID inputs and `user`.

`await Molto.embeddings(...)` accepts an OpenAI-shaped embedding request and returns an OpenAI SDK `CreateEmbeddingResponse`. It supports dense text embeddings through five explicit provider integrations. It does not stream, split batches, tokenize, truncate, pool vectors, or submit asynchronous jobs. An ordinary asynchronous Python call returns one upstream HTTP response. Every route uses the OpenAI SDK transport, which may retry a failed request; see [Limits, errors, and lifecycle](#limits-errors-and-lifecycle).

The implementation and offline coverage extend beyond the available live evidence. OpenAI, Cohere, and VoyageAI have successful live recordings. Matched OpenAI, Cohere, and VoyageAI recordings, aligned to the OpenAI result, also verify each translated request and result. Infinity and vLLM have matched recordings from local servers, aligned in the same way, plus pinned schema references and SDK parity tests that build engine-shaped responses in code for the forms the recordings do not cover. These gaps remain part of [issue #93](https://github.com/EmbeddedLLM/molto/issues/93).

## Public contract

```python
from molto import Molto

async with Molto() as molto:
    result = await molto.embeddings(
        {
            "model": "text-embedding-3-small",
            "input": ["A document about planets", "A document about stars"],
            "dimensions": 256,
        }
    )
    vectors_by_input = {item.index: item.embedding for item in result.data}
```

The request body has the same body fields as the pinned OpenAI SDK: required `model` and `input`, and optional `dimensions`, `encoding_format`, and `user`. `OpenAIEmbeddingsCreateRequest` is available from `molto.types.openai_embeddings`. Inputs may be a string, a list of strings, one list of token IDs, or a batch of token-ID lists. On the native `embeddings` endpoint, a dictionary body is forwarded as the OpenAI SDK would send it, as on the conversational native routes. Unknown top-level fields travel through the SDK's `extra_body`, explicit nulls stay, and the SDK and provider validate the request. On the Cohere and VoyageAI endpoints, the body is validated as `CohereEmbeddingsCreateRequest` or `VoyageEmbeddingsCreateRequest` from `molto.types.embeddings`. Token IDs must then be integers; Molto does not coerce strings, floats, or booleans into IDs, and unknown fields are rejected. Cohere and VoyageAI support only the text forms in this coordinator. A typed body must be an instance of its own route's model; a request model for another route, or any other Pydantic model, raises `TypeError`.

`endpoint`, `provider`, and `base_url` have separate responsibilities:

| Argument | Meaning |
| --- | --- |
| `endpoint` | Selects `embeddings`, `cohere/embed`, or `voyage/embeddings`; defaults to `embeddings`. These are protocol identifiers, not literal URL paths. |
| `provider` | Selects `openai`, `cohere`, `voyageai`, `infinity`, or `vllm`. When omitted, defaults to the canonical provider for the endpoint. |
| `base_url` | Overrides only the destination and may include a deployment path prefix. Infinity and vLLM require it explicitly. |
| `api_key` | Overrides the configured provider key. Self-hosted routes use the non-secret `DUMMY_KEY` credential when omitted. |
| `organization`, `project` | Optional keyword arguments for [OpenAI account selection](../conversational/providers.md#openai-account-selection) on this call. Other embedding providers reject either argument with `ValueError`. |
| `extra_body` | Applies upstream body extensions after request projection. Molto does not validate them; a caller who changes the input or output form through `extra_body` gives up Molto's guarantees for it. |
| `extra_headers` | Adds request-scoped upstream headers after Molto removes credentials, account selectors, connection headers, and ingress transport headers. |
| `max_retries` | Optional keyword argument that sets how many times the SDK retries a failed upstream request; see [Shared routing and lifecycle](../README.md#shared-routing-and-lifecycle). |

Each supported provider/protocol pair has an explicit client class selected through the upstream registry. OpenAI, Infinity, and vLLM are thin subclasses of the shared `EmbeddingsClient`. Infinity and vLLM require an explicit destination. Only the OpenAI client reads `OPENAI_API_KEY`; Infinity and vLLM use the non-secret `DUMMY_KEY` key unless the caller passes one.

Changing a provider never silently changes the endpoint. For example, `provider="cohere"` requires `endpoint="cohere/embed"`. A custom URL does not imply compatibility with a different provider or protocol. OpenAI account environment headers are suppressed on compatible routes, and explicit credentials cannot be replaced through `extra_headers`.

## Evidence and support matrix

The live captures under `tests/cassettes/embeddings/recorded/` and `errors/` were recorded on 2026-12-09. A schema reference is not a claim that its server release or any model was executed. The engine tests use small made-up vectors that test transport and parsing; they are not embedding-quality evidence.

| Provider | Endpoint and route | Authentication | Model and version evidence | Covered boundary |
| --- | --- | --- | --- | --- |
| OpenAI | `embeddings`; `https://api.openai.com/v1/embeddings` | Bearer; `OPENAI_API_KEY` | Live `text-embedding-3-small`; parsed SDK 3.74.0 | Scalar/batched text, single/batched token IDs, omitted/float/base64 encoding, default 1536 and explicit 8 dimensions, `user`, native usage, 400/404 errors. |
| Cohere | `cohere/embed`; `https://api.cohere.com/v2/embed` | Bearer; `COHERE_API_KEY` | Live `embed-v4.0`, API v2; official native response schema | Text query/document, classification/clustering, `truncate` values `NONE`/`START`/`END`, 256 dimensions, float/base64, billed-unit token counts, and recorded 404 model, 401 key, and 400 context-length errors. |
| VoyageAI | `voyage/embeddings`; `https://api.voyageai.com/v1/embeddings` | Bearer; `VOYAGE_API_KEY` | Live recordings with `voyage-4-lite`: query/default/document intent, float/base64, dimensions, an unsupported-model 400, and a 401 key error; a 400 context-length error with `voyage-2` | Text query/document intent, dimensions, float/base64, truncation, and token totals. |
| Infinity | `embeddings`; caller-supplied base ending in `/v1`, then `/embeddings` | Configured bearer or `DUMMY_KEY` | Schema pinned to **3.0.0**, commit `09acbe5`. Matched recordings on CPU with `Snowflake/snowflake-arctic-embed-m-v1.5` cover single and batch text at 256 dimensions, as float and base64. Separately, a reviewer's local run with `all-MiniLM-L6-v2` on CPU, not recorded, matched the parsed OpenAI SDK result for single, batch, base64, and token input | SDK parity, with engine-shaped responses built in the tests, for dense text and token-ID forms, dimensions, encoding defaults/overrides, `user`, usage, and native errors. In the local run, `dimensions=8` returned 8-wide vectors, and over-length input was truncated by the server. |
| vLLM | `embeddings`; caller-supplied base ending in `/v1`, then `/embeddings` | Configured bearer or `DUMMY_KEY` | Schema pinned to **0.33.0**, commit `4ba787e`. Matched recordings on CUDA with `Snowflake/snowflake-arctic-embed-m-v1.5` cover single and batch text at 256 dimensions, as float and base64. Separately, a reviewer's local run with `all-MiniLM-L6-v2` on CUDA, not recorded, matched the parsed OpenAI SDK result for single, batch, base64, and token input, except the per-response `id` and `created` | SDK parity, with engine-shaped responses built in the tests, for dense text and token-ID forms, dimensions, encoding defaults/overrides, special-token/truncation controls, native indices, usage, IDs, timestamps, and errors. In the local run, `dimensions` returned a `400` because the model does not support shortened vectors (it is not Matryoshka), and over-length input returned a `400` unless `truncate_prompt_tokens` was passed in `extra_body`. |

The live captures establish only the listed model/options, not every value accepted by the schema. Cohere accepted all three truncation options, but these short inputs do not demonstrate actual truncation outcomes, other dimensions, or model limits.

The engine tests use `schema-test-model` deliberately. This is not a downloadable model or a server configuration example. Choose a deployed dense embedding model and verify its dimensionality, tokenizer, input limits, and task preparation against that deployment before relying on it.

## Encodings and response fidelity

On OpenAI-compatible routes, the SDK owns response parsing and Molto returns its response object directly. Omitted `encoding_format` follows the parsed SDK contract: the SDK requests base64 on the wire and decodes float32 data into Python floats. Explicit `float` preserves float vectors; explicit `base64` preserves the encoded strings. An `extra_body` encoding override changes the wire request but preserves SDK parsing behavior: when the typed `encoding_format` argument was omitted, the SDK still decodes base64 to floats; an explicit typed encoding disables that automatic decoding. For example, omitted typed encoding plus `extra_body={"encoding_format": "base64"}` still returns floats, while typed `encoding_format="float"` with that same override returns strings, just like the SDK.

Cohere and VoyageAI use their native wire formats. Molto maps only dense vectors into the OpenAI-shaped result. Omitted or explicit `float` returns float vectors; explicit `base64` returns base64 strings. On these translated routes, the effective encoding after `extra_body` overrides determines the output representation. Binary, sparse, tensor, and multiple-vector results fail output validation rather than being coerced into dense float vectors. On every route, each returned item must be one dense vector: numbers, or base64 that decodes to whole float32 values.

Each vector retains its input index. Native indexed responses retain their response order and original indices, even if the upstream returns indices out of order; use `item.index` to associate vectors with inputs. Cohere's ordered vector list receives corresponding zero-based indices. Molto does not automatically split requests or combine inputs.

Native responses preserve the returned model, usage, and SDK extension fields. Translated results contain only the mapped OpenAI fields; other provider fields, such as Cohere's response ID, are not returned, as on the conversational routes. When a native response omits the model name, as Cohere does, its result identifies the effective requested model; Molto does not invent a resolved model revision.

Translated results always report usage. An embedding request has no output tokens, so the provider's input token count is both `prompt_tokens` and `total_tokens`. For Cohere, the count is `meta.billed_units.input_tokens`. For VoyageAI, it is `usage.total_tokens`. A translated response without that count raises an output validation error rather than returning unknown or zero usage. Do not infer that vectors from different models inhabit the same space.

## Native task and truncation controls

```python
from molto import Molto
from molto.types.embeddings import VoyageEmbeddingsCreateRequest

async with Molto() as molto:
    cohere_result = await molto.embeddings(
        {
            "model": "embed-v4.0",
            "input": ["A document about planets"],
            "dimensions": 256,
            "input_type": "search_document",
            "truncate": "NONE",
        },
        endpoint="cohere/embed",
    )
    voyage_result = await molto.embeddings(
        VoyageEmbeddingsCreateRequest(
            model="voyage-3.5",
            input=["A document about planets"],
            input_type="document",
            truncation=False,
        ),
        endpoint="voyage/embeddings",
    )
```

Live Voyage recordings verify this request shape with `voyage-4-lite`.

`CohereEmbeddingsCreateRequest` adds Cohere's native `input_type`: `search_query`, `search_document`, `classification`, or `clustering`. An input type is required. `truncate` accepts `NONE`, `START`, or `END`; omission leaves the upstream default. The input string or list becomes `texts`, `dimensions` becomes `output_dimension`, and the requested encoding selects one `embedding_types` entry.

`VoyageEmbeddingsCreateRequest` adds optional `input_type="query"` or `"document"` and optional boolean `truncation`. A field from the other provider fails validation. Molto preserves the input string/list shape, maps `dimensions` to `output_dimension`, and requests float output data. It does not treat Voyage's boolean truncation as equivalent to Cohere's directional truncation. Omitted options leave the provider defaults intact. Both translated routes reject `user` and token-ID input because no supported semantic mapping exists.

Over-length input is handled by each provider, and Molto never truncates it:

- OpenAI has no truncation option and rejects an input longer than the model limit.
- Cohere follows `truncate`. With `NONE`, recorded over-length input returns a `400`. When `truncate` is omitted, the Cohere default applies.
- VoyageAI follows `truncation`. With `false`, recorded over-length input returns a `400`. When `truncation` is omitted, the Voyage default applies.
- Infinity truncated over-length input itself in a reviewer's local run.
- vLLM returned a `400` in a reviewer's local run, unless `truncate_prompt_tokens` was passed in `extra_body`.

To make the result independent of the provider default, set `truncate` or `truncation` explicitly.

On vLLM, compatible native extensions such as `add_special_tokens`, `truncate_prompt_tokens`, and `truncation_side` may be supplied in `extra_body`; they are forwarded unchanged. This is provider-specific transport, not a portable query/document abstraction. Molto never inserts textual query prefixes, prepends titles, or changes token sequences to imitate an option. Unknown native extensions remain the upstream service's responsibility.

## Modality and contextual boundaries

This coordinator supports one dense vector per text or supported token-ID input. It does not claim complete modality coverage for any provider. Molto accepts only OpenAI embedding requests, and that request has no image or other non-text input, so the multimodal input of Cohere and VoyageAI cannot be reached through it.

| Provider | Modes outside this coordinator |
| --- | --- |
| OpenAI | Image, audio, file, conversation, and contextual-group input are not part of the embedding request contract. |
| Cohere | Embed v4 image-only and mixed text/image `inputs`, including multiple content parts combined into one vector, are unsupported here. Binary/integer outputs and multiple simultaneous representations are unsupported. |
| VoyageAI | Multimodal and contextual embedding endpoints, document/chunk grouping, file metadata, and integer/binary output types are unsupported. |
| Infinity | Conversation `messages`, multimodal content, tensor and multiple-vector outputs, and separate sparse/token-level endpoints are unsupported. |
| vLLM | Conversation/multimodal embeddings, token embeddings, late chunking, binary-response modes, and alternate embedding data types are unsupported. |

The translated request models reject non-text content objects and nested contextual string groups. Molto does not inspect `extra_body` for unsupported modes. Output validation rejects vector matrices, tensor objects, and sparse structures without flattening or pooling them. An unrecognized provider extension is not a support claim for a new modality.

## Limits, errors, and lifecycle

Providers and models own batch-size, token, dimension, and truncation limits. Molto forwards supported requests as one request and preserves upstream errors; it does not enforce a stale local model catalog or silently split an oversized batch. OpenAI currently documents 8192 tokens per input, at most 2048 inputs, and 300000 tokens across a request. Cohere documents at most 96 texts per call. Voyage limits depend on the model and request token total. Self-hosted limits depend on the selected model and server configuration. Consult the linked API references for current values.

All five integrations, including Cohere and VoyageAI, send requests through the OpenAI SDK transport, which retries a failed request up to `max_retries` times; see [Shared routing and lifecycle](../README.md#shared-routing-and-lifecycle). Molto returns the last response or raises its error.

OpenAI-compatible and translated Cohere/VoyageAI HTTP failures surface in the OpenAI error namespace with their real upstream status and body preserved, using the [shared error contract](../errors.md#embeddings). Missing credentials fail locally before HTTP with the same synthetic-401 convention. Self-hosted routes require an explicit base URL and use `DUMMY_KEY` when none is supplied. An unregistered provider/endpoint pair raises `ValueError`, a typed body for another route raises `TypeError`, a missing or foreign task field fails request validation, unsupported translation raises `UnsupportedInput`, and malformed output raises an output validation error.

All routes borrow Molto's shared HTTP client and respect its lifecycle. `Molto.aclose()` closes that client. Configure HTTP timeouts on the injected `httpx.AsyncClient`. There is no embedding stream to close and no background job to poll.

Each call emits one OpenTelemetry span; see [Embedding and rerank spans](../conversational/observability.md#embedding-and-rerank-spans).

## Sources and replay

- [OpenAI embedding API](https://developers.openai.com/api/reference/resources/embeddings/methods/create) and the repository-pinned OpenAI SDK define the public baseline.
- [Cohere Embed API v2](https://docs.cohere.com/reference/embed) defines its native task, encoding, and billing fields.
- [Voyage embeddings API](https://docs.voyageai.com/reference/embeddings-api) defines text embedding options and usage.
- [Infinity 3.0.0 OpenAPI schema](https://github.com/michaelfeil/infinity/blob/09acbe5cc421b2981d4385f0dbacc868bccd3ae7/libs/infinity-v3/docs/openapi.json) pins the self-hosted protocol reference.
- [vLLM 0.33.0 embedding protocol](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/entrypoints/pooling/embed/protocol.py), [shared request options](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/entrypoints/pooling/base/protocol.py), and [token embedding protocol](https://github.com/vllm-project/vllm/blob/4ba787ec9959e566d3b587a796dff07673324da5/vllm/entrypoints/pooling/token_embed/protocol.py) distinguish supported dense requests from excluded modes.

Fixtures live under `tests/cassettes/embeddings/`. `recorded/` holds unedited live captures, and `errors/` holds those whose request is meant to fail. They were made outside pytest through `scripts/recorder_proxy.py`, independently of Molto, and reviewed for secrets. `matched/` holds live captures that are aligned, not raw: their Cohere, VoyageAI, Infinity, and vLLM vectors, model, and token counts are copied from the OpenAI capture, so they are not real provider output. Infinity and vLLM have no unedited fixtures: `tests/core/test_embedding_engines.py` builds their other responses and error bodies in code, from each engine's source at the pinned version. Tests only replay fixtures or these engine-shaped responses, assert exact upstream bodies, and compare compatible results against parsed OpenAI SDK responses using the same fixture. They never compare independently generated vectors across providers or replace expected output with Molto's own output.
