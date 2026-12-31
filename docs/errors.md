# Errors

For conversational requests, Molto translates recognized upstream SDK errors into exceptions from the SDK for the API you called. Native and translated routes use the same cause chain.

```text
downstream SDK exception
    caused by normalized Molto APIException
    caused by original upstream SDK exception
```

For example, suppose Anthropic rejects the API key with HTTP `401` when you run `await molto.responses(body, endpoint="messages")`. You catch `openai.AuthenticationError` because you called the OpenAI Responses API.

```text
openai.AuthenticationError
    caused by molto.types.exceptions.AuthenticationError
    caused by anthropic.AuthenticationError
```

If you catch the exception as `error`, `error.__cause__` is Molto's normalized error and `error.__cause__.__cause__` is the original Anthropic exception. Unknown errors pass through unchanged.

Native routes check credentials before calling the SDK. With a key present, the SDK and provider validate the request. Invalid arguments may therefore raise a local SDK error before HTTP, such as Anthropic's `TypeError` for missing or null `max_tokens`. These failures are not converted to Pydantic `ValidationError` or synthesized HTTP errors.

## Recognition rules

Recognition uses error codes and SDK classes (`isinstance`, including subclasses), without checking HTTP status codes. Specific OpenAI error codes take precedence over broader SDK class fallbacks. Anthropic's generic error types do not distinguish context overflow or missing models, so those categories retain their message checks and precede broader SDK class fallbacks. Cohere and VoyageAI embedding errors, and VoyageAI, vLLM, and Infinity rerank errors, have no `context_length_exceeded` code. For these providers, an `openai.APIStatusError` of any status is a context overflow when its error body contains a phrase from the provider's recorded message. The body is searched instead of the SDK message, because openai 3.x builds the message only from an `error.message` or top-level `message` field, while Voyage AI sends `detail` and Infinity sends a string `error`.

| Normalized exception | Upstream protocol | Upstream SDK exception | Recognition rule |
| --- | --- | --- | --- |
| `AuthenticationError` | all | protocol `AuthenticationError` | SDK class |
| `ContextLengthExceededError` | OpenAI Responses and Chat Completions | `openai.APIStatusError` | `code == "context_length_exceeded"` |
| `ContextLengthExceededError` | OpenAI Responses | `openai.APIError` excluding `APIStatusError` | `code == "context_length_exceeded"`, with the stream response supplied for preservation |
| `ContextLengthExceededError` | Anthropic Messages | `anthropic.BadRequestError` | SDK error message containing `prompt is too long:` |
| `ContextLengthExceededError` | Cohere v2 Embed | `openai.APIStatusError` | error body containing `too long` |
| `ContextLengthExceededError` | VoyageAI Embeddings and Rerank | `openai.APIStatusError` | error body containing `does not fit` |
| `ContextLengthExceededError` | vLLM Rerank | `openai.APIStatusError` | error body containing `maximum context length` |
| `ContextLengthExceededError` | Infinity Rerank | `openai.APIStatusError` | error body containing `must have less than` |
| `ModelNotFoundError` | OpenAI Responses and Chat Completions | `openai.APIStatusError` | `code == "model_not_found"` |
| `ModelNotFoundError` | Anthropic Messages | `anthropic.NotFoundError` | error message containing `model:` |
| `ResourceNotFoundError` | all | protocol `NotFoundError` | SDK class |

The current Responses model-not-found recordings return HTTP `404` in both streaming and non-streaming mode. A streaming request can fail with an HTTP error before an event stream opens.

## HTTP errors

Molto preserves the upstream status, request, response, message, body, and `request_id`. Translated routes select the downstream SDK class from that status, not the normalized category. For example, an Anthropic model-not-found `404` becomes an OpenAI `NotFoundError` with the original Anthropic body.

For recognized HTTP errors on translated routes, select the outward class from the preserved upstream status:

| Downstream SDK | Status `400`      | Status `401`          | Status `404`    | Other statuses   |
| -------------- | ----------------- | --------------------- | --------------- | ---------------- |
| OpenAI         | `BadRequestError` | `AuthenticationError` | `NotFoundError` | `APIStatusError` |
| Anthropic      | `APIStatusError`  | `AuthenticationError` | `NotFoundError` | `APIStatusError` |

The normalized category carries portable meaning; the outward class reflects status. Native routes construct a fresh exception of the original SDK class, except for [missing credentials](#missing-sdk-credentials).

## Responses failures during streaming

A Responses request can succeed with HTTP `200` and then fail during stream iteration. In the recorded context-length case, the SDK raises plain `openai.APIError` on the SSE `error` event with `code="context_length_exceeded"`, before yielding `response.failed`. Watching only for `response.failed` misses this failure.

Molto exposes the downstream SDK's plain `APIError`, preserving request, message, and body. Its `ContextLengthExceededError` cause retains the HTTP `200` stream response at `error.__cause__.response`; the outward error has no `status_code` or `response`. The openai SDK removes credential headers such as `Authorization` from the request it stores on `APIError.request`. When that request differs from the one the stream response holds, the cause carries the copy that the SDK builds for its own status errors with its `_error_response` helper. The copy keeps the status, headers, and extensions, points at the stripped request, and also strips followed redirect hops and their `next_request`, so the error never exposes the API key. No failure status is synthesized. Catch errors while opening and consuming streams, and use the normalized category to decide whether to shorten context.

To retain the stream response, `native_events()` passes `stream.response` to `_handle_error()` even though the SDK's plain `APIError` has no response.

## Reading a closed stream

Reading a stream after `aclose()` stopped it before its end raises `molto.types.exceptions.StreamClosedError`. This also applies to a read that is still waiting when another task calls `aclose()`. A partial answer therefore cannot pass for a complete one. `error.__cause__` is the error from the interrupted read, or the failure that had already ended the stream before `aclose()`. It is `None` when the stream was closed between two reads.

A stream already read to its end keeps ending normally after `aclose()`. Leaving `async with` or `async for` early raises nothing, because nothing reads the stream again.

Two limits apply when another task calls `aclose()`:

- If the last event has arrived but the reader has not yet reached the end of the stream, its next read still raises `StreamClosedError`, although the answer is complete.
- Over HTTP/2, which callers must enable on their own `httpx.AsyncClient`, a waiting read does not wake up. It raises `StreamClosedError` only when its read timeout expires. Cancelling the reading task ends the read at once. Neither tells the provider to stop, so it may keep generating.

## Missing SDK credentials

Molto checks the resolved API key before constructing the SDK client. If the key is empty, Molto raises its own `AuthenticationError` and the downstream adapter converts it to the caller's SDK exception. No HTTP call occurs, even if the environment supplies `OPENAI_ADMIN_KEY` or authentication headers through `ANTHROPIC_CUSTOM_HEADERS`.

- For a hosted provider, the message names the provider's credential setting. For example, Bedrock reports `Missing credentials. Set AWS_BEARER_TOKEN_BEDROCK or pass api_key.`
- For a self-hosted route, omitting the key selects the non-secret placeholder. Passing `api_key=""` explicitly raises `Missing credentials. Pass api_key.`

Catch `openai.AuthenticationError` for Responses, Chat Completions, embeddings, and rerank, or `anthropic.AuthenticationError` for Messages. This also applies to calls routed through Bedrock Messages. The exception carries a synthetic `401` response and an unsent `POST` request targeting the effective upstream URL, preserving the base path and trailing slashes.

`error.__cause__` is `molto.types.exceptions.AuthenticationError` with no response or body. Molto constructs `error.__cause__.__cause__` locally using the upstream SDK's base error type, `anthropic.AnthropicError` for Messages or `openai.OpenAIError` for all other routes. This innermost exception has no traceback because Molto never raises it separately. All three exceptions carry the same message.

## Embeddings

Embedding clients reuse OpenAI SDK HTTP transport for all three wire protocols. Errors therefore use OpenAI SDK classes, including native Cohere and VoyageAI responses. The provider status, body, response bytes, and URL remain intact. As with conversational requests, the native `embeddings` and `rerank` routes keep the original SDK class, while translated routes [select it from the status](#http-errors). Codes `model_not_found` and `context_length_exceeded` use their corresponding normalized categories; SDK authentication and not-found classes use `AuthenticationError` and `ResourceNotFoundError`. A Cohere or VoyageAI error whose message contains the provider's recorded context-length phrase uses `ContextLengthExceededError`, whatever its status. The recorded Cohere and VoyageAI context-length errors are `400`. An unknown provider error is not classified by guessed message text. Other SDK errors, including rate limits and transport failures, pass through unchanged.

Missing embedding keys fail locally before the SDK can fall back to an unrelated OpenAI environment key, using the same synthetic-401 convention above. Self-hosted routes require an explicit base URL and use the non-secret `DUMMY_KEY` key when none is supplied. On translated routes, a missing or foreign task field fails request validation, and token-ID input or `user` raises `UnsupportedInput`, both before HTTP. A typed body for another route raises `TypeError`. Malformed output or inconsistent vector correspondence raises output-side validation errors.

Embedding replay covers real OpenAI invalid-dimensions/missing-model errors, and Cohere and VoyageAI invalid-model, invalid-key, and context-length errors. A Cohere or VoyageAI `401` becomes `AuthenticationError`, and a Cohere `404` becomes `ResourceNotFoundError`. Neither provider sends an error code, so the context-length `400` is recognized by its recorded message phrase. The caller receives the SDK's `BadRequestError` with `ContextLengthExceededError` as its cause. Other `400` errors pass through as the SDK's `BadRequestError`. If a provider changes the wording, its context-length error also stays a plain `BadRequestError`. The Infinity and vLLM error bodies are built in the engine tests from each engine's source at a pinned version; they are not live verification. See the [embedding evidence matrix](embeddings/README.md).

## Reranking

Rerank clients use the same OpenAI SDK transport and error normalization as the embedding clients. Errors keep the OpenAI SDK classes and the provider's status, body, and URL. A `401` uses `AuthenticationError` and a `404` uses `ResourceNotFoundError`. An error whose message contains the provider's recorded context-length phrase uses `ContextLengthExceededError`, whatever its status: "does not fit" for VoyageAI, "maximum context length" for vLLM, and "must have less than" for Infinity. The recorded VoyageAI and vLLM errors are `400`; vLLM 0.33.0 sends `code: 400`, not `context_length_exceeded`. The recorded Infinity error is a `413`, so `ContextLengthExceededError` is the cause of a plain `APIStatusError`, because the OpenAI SDK has no class for `413`. The phrase is required because Infinity also returns `413` for batch-size validation errors. Other provider errors keep no normalized cause: a VoyageAI unknown-model `400`, a Jina AI unknown-model `422` (`UnprocessableEntityError`), an unknown-model `400` from a multi-model Infinity server, and a Cohere `top_n: 0` `400`.

Cohere and Jina AI truncate an over-limit document instead of returning an error, so they never produce a context-length error. Infinity truncates by default as well, because its `--auto-truncate` server setting defaults to `true`. Its `413` occurs only when the request sets `truncate: false` through `extra_body`, or when the server was started with `--auto-truncate=false` and the request omits `truncate`.

Missing hosted keys fail locally before HTTP, as on the embedding routes. Self-hosted routes require an explicit base URL and use `DUMMY_KEY` when no key is supplied. On translated routes, Cohere-only controls (`max_tokens_per_doc`, `relevant_spans`, `priority`) raise `UnsupportedInput` before HTTP, and native fields of another protocol fail request validation. A response with a duplicate, negative, or out-of-range index, or unsorted Infinity scores, raises `ValueError`. Molto does not validate the number of documents: an empty `documents` list is sent unchanged, and the provider decides whether to reject it. Rate limits (`429`, `openai.RateLimitError`) and transport failures pass through unchanged, after the OpenAI SDK's own retries. No rerank recording covers an empty document list or a rate limit. Rerank replay covers the recorded Cohere, VoyageAI, Jina AI, Infinity, and vLLM errors. See the [rerank evidence matrix](rerank/README.md#evidence-and-support-matrix).

## Implementation and verification

See [error translation conventions](../python/CONVENTIONS.md#error-translation) for implementation and [error cassettes](../tests/cassettes/README.md#error-cassettes) for replay requirements. Cassette-backed coverage includes streaming and non-streaming requests across native and translated routes for every error scenario. Non-streaming tests use non-streaming recordings and compare provider SDK exceptions and their normalized cause chains; translated calls still stream upstream internally. Missing-credential tests cover both result modes and assert that no HTTP request is sent.
