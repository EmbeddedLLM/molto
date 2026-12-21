# Test cassettes

These YAML files capture sanitized HTTP requests and provider responses for deterministic test playback. Most cassettes are faithful recordings apart from secret masking and the filtering of unstable transport metadata.

Non-SSE responses have one `response.body`: parsed JSON, UTF-8 text for non-JSON or malformed JSON, or YAML binary data when the body is not UTF-8. Replay serializes JSON bodies and forwards text or binary bodies directly. JSON whitespace and original serialization are not retained. Streaming responses use ordered `response.sse` lines instead.

On November 18, 2026, the duplicate `response.body_bytes` field was removed from 59 committed non-streaming recordings at the developer's request. Each removed byte copy was verified to parse to the existing JSON body; all remaining cassette data and formatting were preserved. The provenance descriptions below refer to the original imports, with this storage-only removal applied afterward.

Normal test runs are playback-only. Do not record or rewrite cassettes during a test run. Pytest has no recording option or cassette manager; its default async HTTP transport is blocked unconditionally. Approved recordings use standalone tooling such as `scripts/recorder_proxy.py`, which masks authorization. The proxy forwards each request once, without retries, so each recording is one real upstream exchange. A failed attempt, such as a `429`, is recorded as-is; discard it and record again. Recording drivers must also disable SDK retries, because each SDK retry would become a separate recording. The header whitelist and masking live in the recorder and are covered by `tests/test_recorder_proxy.py`.

## Layout

Each API family has its own folder: `conversational/` for Responses, Chat Completions, and Messages, then `embeddings/` and `rerank/`. Inside a family folder, cassettes sit in a folder for their kind, such as `matched/` or `errors/`, and then in a folder per scenario. The conversational sections below give paths relative to `conversational/`, so `matched/simple_text/` means `tests/cassettes/conversational/matched/simple_text/`.

## Conversation discovery

Public-route and matcher tests discover files directly inside scenario directories using `{provider}-{endpoint}-{mode}-{turn}.yaml`. The filename endpoint `chat_completions` maps to `chat/completions`. Conversations are grouped by scenario, provider, endpoint, and mode, with turns ordered numerically from zero. Adding a provider cannot overwrite another provider's turn with the same number.

Discovery has separate purposes for each root:

- `matched/` supplies compatible protocol conversations and Responses-referenced translation checks.
- `native/` holds [native-only feature recordings](#native-only-feature-recordings) and optionally faithful provider-deviation recordings, for native SDK parity in supported scenarios. They do not require matched counterparts. Generic discovery replays them on native routes only. A focused test can replay one as the upstream of a translated route.
- `errors/` supplies only the explicitly registered `ERROR_SCENARIOS`. The Responses-only incomplete-result recordings retain their focused interface tests.
- `upstream_ir/` retains its separate projection and continuation runner; archives and legacy provider directories do not join generic discovery.

Generic discovery of `matched/` and `native/` accepts only `openai`, `anthropic`, and `vllm` recordings. Its runners use each SDK's default URL and pass the recorded body to the SDK unchanged, so recordings that need a recorded URL or request extensions, such as Bedrock and OpenRouter, belong in `upstream_ir/`.

Each additional matched upstream provider runs against the canonical downstream companion and Responses reference, preferring the endpoint's default provider or requiring a unique available conversation. Native routes use that upstream provider's own request and SDK result. This preserves the existing routes without taking a cross-product of providers. Both native SDK runners pass the discovered provider explicitly. The existing native SDK baseline scenarios remain selected; other supported matched scenarios retain their native public-route assertions.

Malformed filenames, duplicate numeric identities, missing turns or required counterparts, unsupported scenarios/modes, and reasoning classifications incompatible with the provider's registered clients fail collection with the affected identity. Matched scenarios retain their required two-turn conversations, three-turn sequential tool exchanges, and single-turn unknown-error cases. A new error category or unsupported scenario still needs explicit assertions. Raw reasoning requires raw classification; encrypted matched fixtures retain the single-issuer assumption described below, including the existing `anthropic` Messages filename label. Filenames select replay behavior; they do not establish live provider support or provenance.

## Embedding evidence

`embeddings/recorded/{scenario}/` and `embeddings/errors/{scenario}/` contain independent native HTTP captures, one file per provider named `{provider}-{endpoint}.yaml` as in `matched/`. As in the conversational `errors/`, a scenario whose request is meant to fail sits under `errors/`. They were recorded on 2026-12-09 by `scripts/record_embedding_cassettes.py --sets recorded`, outside pytest, through `scripts/recorder_proxy.py`, so they have the format of the conversational cassettes. The script defines every request.

- OpenAI requests were recorded with `OpenAI.embeddings.create()` from openai 2.53.0, because the native route must match the SDK. The parity tests take the SDK arguments from each recorded request body. The SDK requests base64 when `encoding_format` is omitted, so `tests/core/test_embeddings.py` names `default_dimensions` as the recording made without it.
- Cohere and VoyageAI requests post the exact wire body that Molto's translated route sends, with httpx. The Voyage SDK always requests base64, so it cannot send a float request.

Retries are disabled. Tests replay each `response.body` as JSON with its `content-type`, and compare exact request bodies. No vector values are matched across independently generated models.

OpenAI captures include text and token-ID inputs, single inputs and batches, omitted/float/base64 encoding, explicit/default dimensions, and real request errors. Public native replay compares against the parsed pinned OpenAI SDK on the same evidence. Cohere v2 captures cover query/document/classification/clustering tasks, dimensions, float/base64, and a missing-model error. VoyageAI captures use `voyage-4-lite` and cover default/query/document intent, dimensions, float/base64, and an unsupported-model `400`. Each Voyage vector item includes `text: null`, which the translated response does not carry. Both providers also have a `401` from an invalid key and a `400` from over-length input with no truncation. The `invalid_api_key` requests send a placeholder key, not a real one. The `context_length_exceeded` requests use `embed-english-v3.0` and `voyage-2`, which have short context windows. After recording, their repeated `Hello` input was shortened to a single `x`, as in the conversational `errors/context_length_exceeded/`, to keep the fixtures small. The recorded responses, including the token counts in their messages, are unchanged. These shortened requests test error handling through replay; they no longer cause the error against a live provider. `scripts/record_embedding_cassettes.py` still sends the full input, so shorten a new recording in the same way.

Infinity and vLLM have only the matched cassettes described below. `tests/core/test_embedding_engines.py` builds their other responses and error bodies in code, from each engine's source at a pinned version, and checks SDK parity, not live server or model compatibility. The live Voyage captures always return indices in order, so `test_voyage_translation_keeps_reordered_vectors` reverses the recorded data to test out-of-order indices. The [support matrix](../../docs/embeddings/README.md) records the remaining access and deployment gaps. Existing conversational cassettes are unchanged.

### Matched embedding cassettes

`embeddings/matched/{scenario}/{provider}-{endpoint}.yaml` holds deliberately edited embedding fixtures. The endpoint name replaces `/` with `_`. OpenAI Embeddings is the canonical reference. Each scenario sends the same inputs, 256 dimensions, the same vector encoding, and no truncation through each provider's official SDK:

- `query_float` and `documents_float` cover OpenAI and Cohere.
- `query_base64` and `documents_base64` cover OpenAI, Cohere, and VoyageAI. The Voyage SDK always requests base64 on the wire and decodes it locally, so it cannot produce the float scenarios. The faithful `voyageai-voyage_embeddings.yaml` recordings under `embeddings/recorded/` cover Voyage float output.
- Every scenario also covers Infinity and vLLM. They were recorded on 2026-12-11 with the OpenAI SDK 2.53.0 from local Docker servers: `ghcr.io/michaelfeil/infinity_v3:cpu-3.0.0` on CPU and `vllm/vllm-openai:v0.33.0` on CUDA. Both served `Snowflake/snowflake-arctic-embed-m-v1.5` at revision `e58a8f7`, whose config declares 256-dimension Matryoshka vectors; vLLM rejects `dimensions` for a model without them. The `record_embedding_cassettes.py` docstring has the server commands.

`scripts/record_embedding_cassettes.py --sets matched` records the scenarios through `scripts/recorder_proxy.py`, with SDK retries disabled. The unchanged recordings are committed first. `scripts/match_embedding_cassettes.py` then copies the requested model, the vectors, the response model, and the input token count from the OpenAI cassette into each Cohere, Voyage, Infinity, and vLLM cassette. Every other field stays as recorded, including vLLM's `id`, `created`, and `completion_tokens`. An engine request must equal the OpenAI request apart from `model`. The script rejects a pair whose inputs, dimensions, or encoding differ.

`tests/test_embedding_matched.py` sends each OpenAI request through every route. It asserts the exact upstream request against the provider cassette and compares the result with the OpenAI SDK's parsed reference response. An engine result is compared with the SDK's parse of the engine cassette, because vLLM adds its own fields, and its vectors and model with the OpenAI reference.

## Rerank evidence

`rerank/recorded/{scenario}/` and `rerank/errors/{scenario}/` contain independent native HTTP captures, one file per provider named `{provider}-{endpoint}.yaml`, such as `cohere-rerank.yaml` or `jina-jina_rerank.yaml`. The endpoint is Molto's `endpoint` value with `/` replaced by `_`; vLLM uses `rerank`, its Cohere-compatible route. As in the conversational `errors/`, a scenario whose request is meant to fail sits under `errors/` with every provider's capture, including providers that accepted it. They were recorded by `scripts/record_rerank_cassettes.py`, outside pytest, through `scripts/recorder_proxy.py`. The script sends raw wire bodies, so no provider SDK is involved. Every provider receives the same query and four documents, with the most relevant document third, so a reordered result is visible.

- Cohere uses `rerank-v3.5`, VoyageAI uses `rerank-2.5-lite`, and Jina AI uses `jina-reranker-v2-base-multilingual`.
- Infinity is a local Infinity 3.0.0 CPU container (`ghcr.io/michaelfeil/infinity_v3:cpu-3.0.0`) serving `BAAI/bge-reranker-base`, started with `--api-key molto-engine-key`. That key is not a secret. The recorded `upstream_url` is the container's local address.
- The captures were recorded on 2026-12-10, except the six Infinity truncation and multi-model captures, which were recorded on 2026-12-16. `recorded/truncate_omitted` came from the default container. The behavior that depends on how the server was started came from two more Infinity 3.0.0 CPU containers with the same key, one at a time, because three servers did not fit in memory. One was started with `--auto-truncate=false`. The other also served `cross-encoder/ms-marco-MiniLM-L-6-v2` through a second `--model-id`. Each records its own local port in `upstream_url`, so the replay tests take the base URL from the cassette.
- vLLM is a local vLLM 0.33.0 GPU container (`vllm/vllm-openai:v0.33.0`) serving the same model with `--dtype half` and the same non-secret key, on its Cohere-compatible `/v2/rerank` route.
- Each provider has `recorded/default`, `recorded/duplicates`, `errors/model_not_found`, `errors/invalid_api_key`, and `errors/context_length_exceeded` captures. VoyageAI and Jina AI also have `recorded/top_n`. Cohere and vLLM also have `recorded/top_n`, `recorded/max_tokens_per_doc`, and `errors/top_n_zero`. Infinity has no top-N field, so Molto's `top_n` is tested by slicing the `default` capture. Infinity also has `recorded/truncate_omitted` from the default server, `recorded/truncate_override` and `errors/auto_truncate_disabled` from the `--auto-truncate=false` server, and `recorded/multi_model_first`, `recorded/multi_model_second`, and `errors/multi_model_not_found` from the two-model server.
- The `invalid_api_key` requests send a placeholder key, not a real one.
- The `context_length_exceeded` requests send one long document. VoyageAI asks for `truncation: false`, and Infinity asks for `truncate: false`. Infinity rejects a request over 128000 characters before it counts tokens, so its document is shorter: 2000 words, still over the model's 512-token limit.
- After recording, the 40000-word Cohere, VoyageAI, Jina AI, and vLLM `context_length_exceeded` documents were shortened to the single word `Paris`, as for the embedding `context_length_exceeded` captures, to keep the fixtures small. The recorded responses are unchanged, including the truncated scores and the VoyageAI error. These requests test replay only; they no longer exceed a live context window. `scripts/record_rerank_cassettes.py` still sends the full document, so shorten a new recording in the same way. The 12 KB Infinity documents, including those in the truncation captures, are unchanged.

`tests/test_rerank_recorded.py` compares the native route with each recorded Cohere and vLLM response. `tests/test_rerank_translation.py` asserts each translated request against the VoyageAI, Jina AI, and Infinity captures, and compares Molto's result with that provider's own recorded result. These tests never compare recorded scores across providers.

### Matched rerank cassettes

`rerank/matched/{scenario}/{provider}-{endpoint}.yaml` holds deliberately edited rerank fixtures. Cohere v2 Rerank is the canonical reference. The `default`, `duplicates`, and `top_n` recordings were copied unchanged from `rerank/recorded/`, because every provider there already received the same query, documents, and top-N limit. Infinity has no `top_n` copy, because Infinity has no top-N field.

The unchanged copies are committed first. `scripts/match_rerank_cassettes.py` then copies the Cohere ranking into each vLLM, VoyageAI, Jina AI, and Infinity cassette: the result order by document index and each result's score. Every other field stays as recorded, including each provider's model, usage, response IDs, and vLLM's echoed `document`. The script rejects a pair whose query, documents, top-N limit, or ranked indices differ. The faithful rankings, including each provider's own tie order, remain in `rerank/recorded/`.

`tests/test_rerank_matched.py` sends the Cohere query, documents, and top-N limit through every route, each with its provider's own model. It asserts the exact upstream request against the provider cassette and compares the ranking with the Cohere reference as parsed by the `cohere==7.3.2` SDK, which the `test` extra pins. Only the ranking is compared, because translated routes cannot produce Cohere's `id` or search-unit billing, and vLLM's native route keeps its echoed documents. The native Cohere route must also return exactly the SDK-parsed response.

## Recorded cassettes

Faithful originals live under `native/`, `upstream_ir/`, or `errors/`, according to their test purpose. Authorization is masked and API-key headers are excluded. The recorder masks known header/query credentials, including exact echoed values, but arbitrary body or query content is not automatically safe. The known non-secret self-hosted placeholder `DUMMY_KEY` is excluded from echo replacement so ordinary body text remains intact; its credential header/query fields are still masked. Real credentials are masked even when short. Use controlled prompts and review every persisted field before promotion; retain required opaque continuation state or withhold the capture. Only selected headers are retained.

For each provider deviation or native-only feature recording, a nearby README must identify the source provider, endpoint, model and server version when available, response mode, purpose, and recording provenance. Retain the complete sanitized conversation. Native tests compare requests and SDK-parsed results with that original, asserting the observed deviation separately from any documented Molto adjustment. If translation is affected, retain the difference in the upstream replay and compare against Responses-referenced expectations; matching must not erase the deviation under test.

The matched `reasoning_raw` omission regression separately checks that the OpenAI SDK observes `cache_write_tokens` as `None` and Molto preserves this unknown value. It has no verified faithful original establishing the omission's provider provenance. Its filename selects the raw-reasoning profile; this regression does not establish live deployment behavior. Replay verifies the saved wire contract, while live provider acceptance requires approved source evidence.

Recorded headers are informational. In particular, `content-length` is not guaranteed to match the serialized body after sanitization or other approved cassette edits and must not be used as a fixture integrity check.

Treat these files as provider evidence. Do not edit a recorded value merely to make an implementation pass a test. If a committed recording is demonstrably wrong, document the correction and review its diff explicitly.

### SDK schema mismatches

When a cassette fails validation against the pinned SDK because a recorded field is missing or incompatible, identify the cassette path, SDK version, and validation error, and ask the developer to record a fresh cassette from an approved source. Do not synthesize missing values, add compatibility defaults or coercions, weaken runtime or test-helper validation, or fabricate fields in the fixture solely to make that recording pass. The supported exception for Responses cache writes accepts an omitted or null count as unknown. Other SDK fields retain their validation rules.

Preserve the original evidence, continue unaffected work, and report dependent verification as awaiting the new recording. New recordings must be sanitized, reviewed, and committed before matching edits; normal test runs remain replay-only. If a fresh recording reproduces the mismatch, establish the supported provider contract with the developer before implementing compatibility behavior.

### Multi-turn upstream IR recordings

The 10 Bedrock Messages recordings in `text_chat` and `tool_use` were captured on November 16, 2026 with the native Anthropic SDK 0.121.0 through `scripts/recorder_proxy.py`, outside pytest. They use `global.anthropic.claude-haiku-4-5-20251001-v1:0` at `https://bedrock-runtime.ap-southeast-1.amazonaws.com/anthropic/v1/messages`, a 512-token output cap, no thinking configuration, and zero retries. All responses returned HTTP 200 and all five streams reached `message_stop`. Each subsequent request retains actual SDK content blocks; sequential tools compute 2 + 3, then 5 + 7, and finish with 12. Captures retain recorded response bodies/SSE and were imported unchanged after credential scanning and SDK validation. These establish native text/tool continuation for this model and endpoint, not Mantle, other models, reasoning, images, or parallel tools. The global inference profile does not establish execution in Singapore.

Bedrock Messages transport tests in `tests/test_hosted_providers.py` also reuse existing matched Messages and OpenAI fixtures for offline cross-protocol SDK parity. Those matched fixtures verify request projection and returned protocol semantics; only the provider-owned recordings establish live Bedrock acceptance.

`upstream_ir/{scenario}/{provider}-{endpoint}-{mode}-{turn}.yaml` contains independent, unchanged provider recordings for `tests/upstream/test_multi_turn.py`. The scenarios are two-turn `text_chat`, `text_image_chat`, and `consecutive_user_text`, plus three-turn `tool_use` and `tool_use_reasoning`. Text, multimodal input, consecutive user messages, and tool use cover the three canonical upstream clients; reasoning tool use covers Responses and Messages.

Provider cases use their own recordings under the same scenario directories and naming convention, such as `tool_use/fireworks-responses-stream-00.yaml`. Bedrock, Together, Fireworks, and Gemini also have independent Chat Completions text/tool captures such as `tool_use/togetherai-chat_completions-stream-00.yaml`, covering both native modes. Bedrock Responses and Chat Completions captures retain the explicit regional runtime URL; replay takes the destination from the recorded exchange. `tests/upstream/test_multi_turn.py` covers independent SDK parity, native actual-output continuation, normalized continuation, and representable downstream output. Expected request copies account only for normalized wire representations and omitted optional metadata; the recorded request and response values remain unchanged. Unsupported reasoning is covered by explicit rejection cases.

The Chat Completions captures use Bedrock `global.openai.gpt-5.6-luna` through Singapore runtime, Together `Qwen/Qwen3.5-9B`, and Fireworks `accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b`, with reasoning disabled. They establish these model/settings combinations, not provider-wide model coverage. Native continuation uses SDK-parsed assistant output. Together repeats the streamed role, which the SDK accumulator concatenates; the caller restores `assistant` before reuse. Fireworks history omits null output-only fields that its input endpoint rejects. Replay follows those same caller choices without modifying recorded responses or production passthrough behavior.

Gemini `gemini-3.1-flash-lite` text/tool captures use `reasoning_effort="minimal"` and preserve Google thought signatures on assistant messages and function calls. They were recorded on a [GitHub-hosted runner](https://github.com/EmbeddedLLM/molto/actions/runs/42160882628) and imported byte for byte. Caller history restores the single assistant role after SDK accumulation of repeated role deltas and removes only top-level null fields and SDK output-only metadata; nested opaque state remains intact. The independent SDK reference supplies index zero for recorded single-call chunks that omit an index, matching the documented Gemini repair. Native replay verifies complete output and actual-signature continuation. Normalized replay verifies trailing message signatures after text and same-chunk call signatures immediately before the signed call; public Responses and Messages replay checks unchanged `encrypted_content`/`signature` values against independent SDK output and restores the original message/tool attachments on subsequent requests in both downstream modes. These tests reuse the unchanged recordings.

`text_image_chat` sends text, an image, and trailing text in one user message on each turn, using the existing `tests/files/github.png` and `tests/files/xlsx.jpg` fixtures as data URLs. `consecutive_user_text` sends two adjacent user messages, each with two text parts, before each assistant response. Both scenarios retain actual assistant output as history and assert that the input IR is not mutated. They also inspect outgoing message roles and content grouping independently of cassette equality, so the expected fixtures cannot silently permit merged user messages or split multimodal parts. These are upstream-client projection checks; incoming request normalization remains covered by the adapter tests.

These requests were recorded outside pytest through `scripts/recorder_proxy.py`, forwarding to the official OpenAI and Anthropic APIs. A standalone driver used `httpx.ASGITransport(app=recorder_proxy.app)` to call the recording proxy in process; the proxy's HTTP client performed the live requests. Each response's completed IR parts became assistant history for the next request. Tool results referenced the returned call IDs, and reasoning continuations retained the returned opaque state. The proxy files were renamed without changing their bytes. Authorization is masked, and Anthropic API-key headers are excluded by the recorder's header whitelist.

Replay asserts exact outgoing request bodies and provider-neutral invariants: balanced event lifecycles, reconstruction from deltas, valid tool arguments and call identities, consistent usage, terminal reasons, and preserved reasoning signatures. Generated answer wording and chunk counts are not fixed expectations. These recordings are not matched across providers, and opaque reasoning state is only replayed to its original provider. Existing SDK parity tests remain in `tests/core/test_interface.py`.

The 10 Gemini cassettes contain four tool-only responses with signatures attached directly to the tool calls (`tool_use` turns 00 and 01 in both modes), and six text-only responses with message-level signatures (`text_chat` turns 00 and 01 plus `tool_use` turn 02 in both modes). None contains an unsigned tool call followed by a message-level signature. That disputed shape is synthetic test input, not observed provider output in this corpus.

### Complex function arguments

This scenario keeps only the matched cassettes on `main`. The [first commit of PR #111](https://github.com/EmbeddedLLM/molto/tree/99e33939e58e747a06ac86682c9ce32397d1f725/tests/cassettes/matched/tool_call_complex) contains all 12 original exchanges recorded on 2026-12-09. The OpenAI SDK 2.53.0 called the official Responses and Chat Completions endpoints with `gpt-5.6-luna`. The Anthropic SDK 0.121.0 called the official Messages endpoint with `claude-haiku-4-5-20251001`. Both SDKs used the standalone recorder with zero retries and a 1,024-token output limit. The servers did not report a version.

Each endpoint ran the same two-turn conversation in streaming and non-streaming modes. The first turn requested a named function, `submit_sample`, with string, boolean, integer, fractional number, array, nested object, and nullable string parameters. The caller checked the returned values, including an explicit null, and sent back `Sample accepted.` with the returned call ID. The final reply repeated the result. All 12 requests returned HTTP 200, and all six streams reached their terminal event.

The Responses tool-call stream omits `name` from `response.function_call_arguments.done`. OpenAI SDK 2.53.0 yields the event during streaming. Calling `ResponseFunctionCallArgumentsDoneEvent.model_validate()` on the saved payload reports `name: Field required`. The completed function call names `submit_sample`. Both the original and the matched reference preserve the omission.

Native SDK parity and all nine route tests replay `matched/tool_call_complex/`. Its four Responses references are byte-identical to the originals. The Chat Completions and Messages checks compare Molto with the native SDKs on fixtures edited to match those references. Non-streaming callers on native routes replay JSON responses. On translated routes, Molto assembles the non-streaming response from the upstream stream. Translated comparisons check cache-read and cache-write totals. The Responses cache-write lifetime breakdown and a null Messages `diagnostics` field are provider-specific metadata.

### Native-only feature recordings

`native/` holds unchanged OpenAI and Anthropic recordings for features that have no matched cross-protocol fixtures. The OpenAI request features have no translation contract. Four scenarios are also the upstream of focused translated-route tests: `web_search_api_source`, `web_search_history`, `redacted_thinking`, and `redacted_thinking_search`. `NATIVE_SCENARIO_PROTOCOLS` in `tests/cassette_discovery.py` registers every scenario below for its native endpoint only and rejects it under any other root, so none can become matched cross-protocol evidence:

| Scenario | Endpoint | Model | Behavior covered |
| --- | --- | --- | --- |
| `response_format_json_object` | Chat | `gpt-4.1-nano` | `response_format: json_object` returns a JSON object |
| `response_format_json_schema` | Chat | `gpt-4.1-nano` | A strict JSON-schema `response_format` returns exactly the schema's required fields |
| `text_format_json_schema` | Responses | `gpt-4.1-mini` | A strict JSON-schema `text.format` is echoed with a verbosity and returns exactly the schema's required fields |
| `model_settings` | Chat | `gpt-4.1-nano` | Explicit penalty, sampling, prompt-cache, storage, and log-probability settings are forwarded; token logprobs return with the requested `top_logprobs` alternatives |
| `model_settings` | Responses | `gpt-5.1` | Explicit sampling, limit, tool-choice, prompt-cache, safety, service-tier, storage, and truncation settings are echoed; requested text logprobs and URL web search sources are returned |
| `web_search_tool_options` | Responses | `gpt-5-nano` | Web search context size, domain filters, and user location are echoed; sources are omitted when not requested |
| `web_search_api_source` | Responses | `gpt-5.1` | A weather search returns only the non-URL source `{"type": "api", "name": "oai-weather"}`, and a second turn replays that output as history |
| `conversation_id` | Responses | `gpt-5-nano` | A provider-managed `conversation` ID is forwarded and returned, and the reply uses its stored history |
| `tool_choice_required` | Chat, Responses | `gpt-4.1-nano`, `gpt-4.1-mini` | `tool_choice: required` returns a call to a requested function |
| `service_tier_ultrafast` | Responses | `gpt-6.1-sol` | `service_tier: ultrafast` is echoed on the response |
| `reasoning_mode_pro` | Responses | `gpt-6.2-sol` | `reasoning.mode: pro` is echoed with the requested effort |
| `persistent_reasoning` | Responses | `gpt-6.3-astra` | A 24-hour persistent reasoning deadline with the hosted `clock` tool returns `reasoning_deadline`, `current_time_reminder`, `clock_call`, and `clock_call_output` items, and a second turn replays them with encrypted reasoning as history |
| `web_search_history` | Messages | `claude-sonnet-4-6` | A hosted search returns search inputs, citations, and search usage, and a second turn continues with the original source and citation state; see [Anthropic hosted-search recordings](#anthropic-hosted-search-recordings) |
| `redacted_thinking` | Messages | `claude-sonnet-5-5` | Anthropic returns `redacted_thinking` blocks, and a second turn replays them unchanged; see [Anthropic redacted-thinking recordings](#anthropic-redacted-thinking-recordings) |
| `redacted_thinking_search` | Messages | `claude-sonnet-4-6` | A hosted search returns `redacted_thinking` blocks after the search result, and a second turn replays them in order without the search blocks; see [Anthropic redacted-thinking recordings](#anthropic-redacted-thinking-recordings) |

`native/input_image_base64/openai-chat_completions-non_stream-00.yaml` reuses the shared scenario name. It adds a non-streaming native Chat recording with a base64 image input, which the streaming-only matched image scenarios do not provide. `matched/tool_call_choice` covers only a named-function choice and `none`, so `tool_choice_required` adds the `required` choice in both modes.

Every other scenario has one `stream` and one `non_stream` turn per endpoint, with these exceptions: `web_search_api_source` and `persistent_reasoning` have two turns per mode, and `web_search_history`, `redacted_thinking`, and `redacted_thinking_search` each have two streaming turns and no non-streaming recording. The generic native runners in `tests/core/test_interface.py` assert the exact outgoing request and SDK-parsed parity for every file. The `test_native_chat_*` and `test_native_responses_*` tests assert the OpenAI behavior above, and the focused tests named in the two Anthropic sections assert the Messages behavior. The OpenAI scenarios remain native passthrough features, apart from the translated regression for `web_search_api_source` described below. Streaming image input is already covered by the matched image scenarios.

The Chat files were recorded from the official OpenAI API with `AsyncOpenAI/Python 2.30.0` by the former cassette manager; the server version was not recorded. Authorization is masked, and the retained headers are a subset of the `scripts/recorder_proxy.py` whitelist. They were restored byte-for-byte from `openai/chat_completions/{test_response_format,test_model_settings,test_messages,test_tools}/` at commit `acf4abe`, and renamed by scenario. The former `*-non-stream-sse.yaml` companions are not restored. They captured independent streamed generations that the removed non-streaming implementation consumed internally, and native non-streaming passthrough replays the genuine JSON recording.

The Responses files were recorded on 2026-11-10 from the official OpenAI API with `AsyncOpenAI/Python 2.53.0`, outside pytest, through `scripts/recorder_proxy.py` called in process with `httpx.ASGITransport`; the server version was not recorded. The proxy allowed up to five upstream attempts for HTTP 429, 502, 503, and 504, honoring `Retry-After` with exponential backoff as a fallback. The recording driver's SDK `max_retries` setting was not recorded. The proxy files were renamed without changing their bytes. Their request bodies are those of the deleted `openai/responses/{test_text_config,test_model_settings,test_tools,test_conversation}/` recordings at `acf4abe`, with three exceptions: `gpt-4.1-nano` is replaced by `gpt-4.1-mini` because the API now rejects the former as deprecated, each `conversation` is the ID of the new setup conversation described below, and `model_settings` replaces the weather `instructions` and the `Who are you?` input. The `model_settings` files were re-recorded the same way on 2026-11-11, so the general settings scenario does not depend on the weather edge case. Its `instructions` are now `Use web search with this exact query: site:python.org Python 3.13.0 release date.` and its input is `When was Python 3.13.0 released?`. In discarded attempts that day with the original input, which were not retained, the required tool call made the model search `calculator: 1+1`, which returned another non-URL source, `{"type": "api", "name": "oai-calculator"}`. The legacy Responses recordings were not restored because they omit the `cache_write_tokens` count required by the pinned SDK.

Each `conversation_id` mode used its own conversation. `native/conversation_id/setup/openai-conversations-{mode}.yaml` keeps the `POST /v1/conversations` recording that created it, with a two-item joke history; its returned ID is the `conversation` sent by the matching response cassette. The setup directory sits below the scenario directory, so discovery does not replay it.

The `web_search_api_source` recordings are a provider deviation kept as an edge case, recorded on 2026-11-11 the same way. Each first turn's `web_search_call` returns only `{"type": "api", "name": "oai-weather"}`, while `openai==2.53.0` declares only `url` sources, so `Response.model_validate` rejects them. This is long-standing provider behavior rather than an API change. A live request on 2026-11-11, not retained as a cassette, replayed a source of type `bogus` and was rejected with `Invalid value: 'bogus'. Supported values are: 'url' and 'api'.` The SDK parses responses without validation and keeps the value, and native passthrough preserves it unchanged. Dumping these parsed responses emits Pydantic serializer warnings for that source. Each second turn sends the first turn's input and output back as history with the follow-up `And tomorrow?`; OpenAI accepted it and searched again. Molto supports the source as a [documented extension](../../docs/conversational/web-search.md#non-url-sources).

The streaming first turn is also the upstream for the translated Messages and Chat regressions. Its request is the one Molto sent when translating the Messages weather request in `test_translated_search_tolerates_recorded_api_source`. Chat translates the same prompt to that request without `stream_options.include_obfuscation`, the documented execution-mode difference. The non-streaming first turn sends the same request without `stream_options`. The streaming `web_search_tool_options`, `model_settings`, and `web_search_api_source` recordings also announce the search call without an action at `response.output_item.added`, as described under [Hosted search](#hosted-search).

The streaming Responses `tool_choice_required` recording omits `name` from `response.function_call_arguments.done`, which `openai==2.53.0` requires. Every committed matched Responses tool-call stream has the same omission. The SDK keeps the parsed event without it, the completed response still names the call, and passthrough preserves the event unchanged.

The `service_tier_ultrafast`, `reasoning_mode_pro`, and `persistent_reasoning` files were recorded on 2026-12-21 from the official OpenAI API by `scripts/record_openai_responses_native_cassettes.py`, outside pytest, with `OpenAI/Python 3.74.0` and `max_retries=0`. The driver ran `scripts/recorder_proxy.py` as a local subprocess and moved each proxy file to its scenario path without changing its bytes; the server version was not recorded. Every request set `max_output_tokens` and returned HTTP 200 with a completed response, and every stream reached `response.completed`. The persistent requests omit `reasoning.effort`, set `store: false`, and include `reasoning.encrypted_content`. Each second turn sends the first turn's input and complete output back as history, followed by a new user message. Besides the documented persistent items, every persistent turn returns `current_time_reminder` items, which `openai==3.74.0` parses. The streamed second turn returned no reasoning item and reported zero reasoning tokens. Translated routes reject these features before any request, as covered by `test_translated_responses_reject_native_only_features` in `tests/core/test_request_validation.py`.

### Anthropic hosted-search recordings

These unmodified Anthropic `claude-sonnet-4-6` recordings provide independent provider evidence:

- `native/web_search_history/*-00.yaml`: streamed search inputs, citations, and search usage.
- `native/web_search_history/*-01.yaml`: successful continuation of the same search with original source and citation state restored.

The generic native runner in `tests/core/test_interface.py` verifies the exact outgoing request and SDK parity for both turns. `tests/core/test_anthropic_web_search.py` verifies SDK parity and exact history replay in both response modes. See the [provider metadata contract](../../docs/conversational/web-search.md#preserving-anthropic-search-history).

### Anthropic redacted-thinking recordings

These unmodified Anthropic `claude-sonnet-5-5` recordings provide independent provider evidence for `redacted_thinking` blocks:

- `native/redacted_thinking/anthropic-messages-stream-00.yaml`: a streamed response with three `redacted_thinking` blocks and one text block. The user message is Anthropic's documented test string that triggers redacted thinking.
- `native/redacted_thinking/anthropic-messages-stream-01.yaml`: the accepted continuation. Its request replays the three blocks unchanged, followed by the text block and a new user message.

Both were recorded on 2026-12-14 from the official Anthropic API with `AsyncAnthropic/Python 0.121.0`, outside pytest, through `scripts/recorder_proxy.py` called in process with `httpx.ASGITransport`; the server version was not recorded. A standalone driver sent the two translated Responses requests with Molto, so each request body is the one that Molto builds for the Messages endpoint. Molto builds its `AsyncAnthropic` client without `max_retries`, so the driver set `max_retries=0` on each client that Molto built. The driver started with an empty output directory and required exactly two saved files, one for each request. Both responses returned HTTP `200`, and both streams reached `message_stop` with `end_turn`. The driver confirmed that the continuation request contains the first turn's `redacted_thinking` blocks unchanged. The proxy files were renamed without changing their bytes. Authorization is masked, and Anthropic API-key headers are excluded by the recorder's header whitelist.

These unmodified Anthropic `claude-sonnet-4-6` recordings provide the same evidence for a hosted-search turn on the Chat Completions route:

- `native/redacted_thinking_search/anthropic-messages-stream-00.yaml`: a streamed response with one `server_tool_use` block, one `web_search_tool_result` block, 63 `redacted_thinking` blocks, and three text blocks, in that order. The user message asks for one web search and ends with Anthropic's test string.
- `native/redacted_thinking_search/anthropic-messages-stream-01.yaml`: the accepted continuation. Its request replays the 63 blocks unchanged and in order, followed by one text block that joins the three recorded text blocks, and a new user message. It holds no search blocks, because a Chat message does not carry them.

Both were recorded on 2026-12-15 the same way, except that the driver sent two translated Chat Completions requests with `web_search_options: {}`, `reasoning_effort: "high"`, and `extra_content_namespace="anthropic"`. Each request body is the one that Molto builds for the Messages endpoint, and the second request holds the assistant message that the OpenAI SDK collected from the first stream. The driver set `max_retries=0`, started with an empty output directory, and saved two files. Both responses returned HTTP `200`, and both streams reached `message_stop` with `end_turn`. Molto translates `web_search_options` to the tool choice `{"type": "tool", "name": "web_search"}`. On 2026-12-15, `claude-sonnet-5-5` rejected that tool choice with HTTP `400` and the message `tool_choice: type "tool" and "any" are not supported for this model.`, so these recordings use `claude-sonnet-4-6`.

The number of redacted blocks is not stable between requests, so tests read it from the recording. The test string redacts all thinking; no recording contains `thinking` and `redacted_thinking` blocks together.

The generic native runner in `tests/core/test_interface.py` verifies the exact outgoing request and SDK parity for both turns. `tests/core/test_anthropic_redacted_thinking.py` verifies the translated Responses and Chat Completions output in both response modes, exact history replay on both routes, exact Chat history replay of the hosted-search turn, the other routes that the marker reaches, and the routes that reject redacted thinking. See the [Responses contract](../../docs/conversational/protocols/openai-responses.md#redacted-reasoning) and the [Chat Completions contract](../../docs/conversational/protocols/openai-chat-completions.md#redacted-thinking).

## Error cassettes

The cassettes under `errors/{scenario}/` preserve the native request and error response for each participating protocol:

```text
errors/{scenario}/{provider}-{endpoint}-{mode}-{turn}.yaml
```

`errors/incomplete_response/` contains HTTP `200` Responses recordings that stop at `max_output_tokens`. These are incomplete results, not API exceptions, so they are covered in `tests/core/test_interface.py` rather than `ERROR_SCENARIOS`. The tests cover native Responses and Responses-to-Chat translation in both downstream modes, comparing partial text and token usage with SDK-parsed recordings and asserting incomplete/length termination. Native non-streaming replay uses `openai-responses-non_stream-00.yaml`; native streaming and both translated modes share `openai-responses-stream-00.yaml`, because translated non-streaming calls still consume an upstream stream.

No recording covers a translated stream that closes before its terminal event. Instead, `test_translated_upstream_stream_without_terminal_event_raises` in `tests/core/test_interface.py` copies each `matched/simple_text/*-stream-00.yaml` recording to a temporary file. The copy keeps only the event records before `message_stop`, the Responses completed event, or the Chat finish-reason chunk. The test asserts that all six translated routes raise in both downstream modes. The committed cassettes are unchanged, and the truncated copies are synthetic regression cases derived from real recordings, not provider observations.

The streaming file was freshly recorded on November 2, 2026 through `scripts/recorder_proxy.py` against the official OpenAI Responses API, outside pytest. The developer approved changing only `model` from retired `gpt-4.1-nano` to `gpt-4.1-mini`; both prompts, `max_output_tokens: 20`, `stream: true`, and all other request-body fields remain unchanged. The sanitized recording was copied without further edits. Its terminal response includes the SDK-required `cache_write_tokens: 0` directly from the provider; no usage fields were synthesized.

Unlike matched success cassettes, equivalent errors are not rewritten to share a status code, message, or body shape. Those differences are the behavior under test. Cross-protocol tests combine the request from the downstream protocol's cassette with the response from the upstream protocol's cassette. Add error categories to `ERROR_SCENARIOS` in `tests/core/test_exceptions.py`. The shared test replays streaming requests through the native SDK and every Molto route, asserting SDK error parity, the normalized cause chain, and preservation of the upstream response. It consumes returned streams to cover errors delivered after successful HTTP headers as well as immediate HTTP failures.

Non-streaming error tests use the `non_stream` recordings for every error scenario across all three protocols, covering 12 native and 24 translated cases. Match the Chat Completions and Messages requests to the canonical Responses request with the request-only scripts before adding route coverage. Tests compare the matched model and input directly. The SDK reference replays each cassette in its recorded mode. Molto still streams translated calls upstream, so the expected request accounts only for the execution-mode differences: `stream=true`, Chat Completions usage reporting, and disabled obfuscation when translating from Messages. Recorded HTTP error responses and transport metadata remain unchanged.

Match error-cassette requests before adding a scenario; streaming route tests compare request bodies directly without model or streaming-option adjustments. Use the Responses request as the canonical input, with `stream_options.include_obfuscation: false` when matching Messages routes. The matching scripts support `--request-only` to align counterpart requests while preserving error responses and transport metadata:

```bash
python scripts/match_openai_cassette_events.py <chat-cassette> <responses-cassette> --request-only
python scripts/match_anthropic_cassette_events.py <messages-cassette> <responses-cassette> --request-only
```

The context-length streaming requests use the same model and equivalent streaming settings after matching. The Anthropic model in these replay requests is therefore a matching value, not a model to send to the live Anthropic endpoint. Recorded error bodies and SSE events remain unchanged.

The streaming and non-streaming recordings under `errors/context_length_exceeded/` have their repeated request text shortened to a single `x` to keep fixtures small and replay fast. The original instruction and recorded responses, including token counts and SSE events, are preserved. These shortened requests test error handling through replay; they no longer reproduce context overflow against a live provider.

An error delivered inside an HTTP `200` stream is recorded under `response.sse`, retaining status `200`; it must not be rewritten as an HTTP `400` error. The OpenAI SDK may raise a plain `APIError` for such an event without attaching an HTTP status to the exception. If the SDK disconnects before the upstream stream finishes, the recorder saves the SSE lines received so far without inventing terminal events. New captures include `stream_status` (`complete`, `disconnected`, or `transport_error`), `terminal_event`, and `error_event`. HTTP EOF does not prove model completion; an absent terminal marker remains visible. Legacy captures without these fields may be partial. SSE lines are normalized event evidence, not original TCP chunks or newline bytes.

## Matched cassettes

The cassettes under `matched/` are deliberately edited fixtures, not untouched recordings. Each scenario contains semantically equivalent native requests and responses for multiple protocols. A correct translator should be able to translate between any pair while preserving every representable semantic value and generating protocol-required structure according to the documented parity policy.

They use the scenario-first naming pattern:

```text
matched/{scenario}/{provider}-{endpoint}-{mode}-{turn}.yaml
```

Responses is the canonical behavioral reference. A matched Chat Completions or Anthropic Messages cassette remains valid native wire data, but selected values are aligned with the corresponding Responses cassette. Intentional edits include:

- using each protocol's equivalent request fields and lifecycle values;
- aligning observable delta boundaries, model and usage values, and other representable response state; and
- replacing Chat Completions (CC) chunk IDs and the Messages message ID with the corresponding Responses response ID.

These edits make translation errors observable without requiring unrelated provider-generated values to coincide by chance.

### Comparison checks

Request expectations are compared independently of Molto's translator. For encrypted Messages-to-Responses requests, the comparison allows only the documented missing output-item IDs/phase, `include=["reasoning.encrypted_content"]`, `store=false`, and SSE padding option `stream_options.include_obfuscation=false`. It treats omitted reasoning `content` as an empty list and an implicit message `type` as `message`. Scalar assistant text is equivalent to one completed `output_text` part with empty annotations and log probabilities; it cannot stand in for multiple parts or messages. Output-only reasoning `status` is removed from the expected history, and reconstructed input must omit it. Call IDs, opaque state, input/part order, token limits, and cache settings remain compared.

Responses stream checks validate each output index and item ID before generated IDs are removed from cross-protocol comparisons. Every item update must occur between that item's start and completion. Completed and incomplete terminal responses must contain the completed items in output-index order. Translated terminal reasoning and search sources retain their `done` snapshots; native Responses may expose separate terminal snapshots for these fields and remains covered by exact SDK parity. Search identities, statuses, and queries remain compared across snapshots.

Non-streaming comparisons retain ordered supported output items and part boundaries, all reasoning items and opaque snapshots, terminal state, and semantic token usage. The incomplete-stream helper tests use an SDK-parsed recording to check `incomplete_details`, partial output, and final usage. The fresh streaming recording supplies the SDK-required cache-write count, allowing the incomplete-result comparison and its five negative cases to reach their assertions. A separate regression verifies that an omitted count remains unknown. Negative checks cover altered requests, item identities, output order, incomplete reasons, and usage. These checks do not add incomplete-route coverage beyond the routes described above or establish arbitrary interleaved-item support.

### Actual-output continuation

Matched public-route conversations start with the first saved request and carry its input forward cumulatively. Later calls append the actual returned assistant output and only the next saved user input or tool results, retaining that turn's settings. Before sending, the harness compares the complete carried history against the next cassette; the replay transport independently checks the outgoing upstream request. This applies to the existing streaming text, reasoning, image, and tool conversations and the existing non-streaming text/encrypted cases. Cache scenarios remain independent prefix-changing requests.

Collection is independent of Molto's adapters and collectors: Responses uses the terminal SDK response output, Chat uses the SDK's `ChatCompletionStreamState`, and Messages uses the pinned SDK's `accumulate_event`. Complete responses use the same test-side input conversion. The conversion removes reasoning's output-only `status`, streaming tool indexes, SDK parser properties, empty Chat annotations, the default Messages direct caller, and empty unsigned-thinking signatures. It does not recursively discard unknown fields. Unknown or unsupported meaningful fields must still fail comparison or public request validation.

Responses history comparison permits optional output-item ID omissions, omitted/empty reasoning content, implicit message types, and scalar assistant text equivalent to one structured output part. Empty text annotations/log probabilities are equivalent to their omission. Native fixtures may omit the optional `final_answer` phase; native commentary remains exact, while translated comparison omits phase because other protocols cannot represent it. Actual returned IDs and phase remain in the carried request wherever supplied. Portable call IDs, arguments, text/reasoning order, part boundaries, and opaque snapshots remain exact. First requests retain the original request assertions; these continuation equivalences apply only to later requests.

Negative public-replay checks change returned call IDs and opaque snapshots and require rejection before the next call. A three-turn check verifies that earlier actual output, including generated IDs absent from the fixture, remains in later requests.

### Encrypted reasoning

For encrypted reasoning from closed-source models, matched Responses and Messages cassettes assume that OpenAI serves both endpoints. Under that same-provider fixture contract, Responses `encrypted_content` and a Messages thinking `signature` are two protocol representations of the same OpenAI-issued opaque state. The Messages cassette is therefore edited to carry the encrypted content or signature from the Responses cassette. This does not imply that an OpenAI-issued value is valid against Anthropic's API, or that opaque reasoning state is portable across providers.

Responses exposes three encrypted snapshots for one reasoning item:

1. `response.output_item.added.item.encrypted_content`;
2. `response.output_item.done.item.encrypted_content`; and
3. the reasoning item's `encrypted_content` inside `response.completed.response.output`.

A Messages stream has only two corresponding signature slots: the thinking block start and a later replacement `signature_delta`. The matched Responses cassette therefore edits the terminal `response.completed` encrypted content to equal the `response.output_item.done` value. This lets tests assert the terminal state while keeping translation incremental; reproducing a separately observed third value would require buffering the entire stream.

The `signature_delta` is a complete replacement snapshot, not text to append to the initial signature.

In the current recordings the three ciphertexts cover the same number of reasoning tokens, but their byte differences may reflect opaque envelope metadata such as a version, timestamp, or nonce. This equivalence is empirical and non-contractual: applications must not inspect or synthesize these values. Matthew Green's [“Let's talk about encrypted reasoning”](https://blog.cryptographyengineering.com/2026/05/29/fooling-around-with-encrypted-reasoning-blobs/) provides cryptographic background on treating the blobs as opaque authenticated ciphertext and on the metadata their lengths can reveal; it does not establish equivalence among the three snapshots.

### Scenario listing

The `matched/{scenario}/` directories currently exercise these scenarios. One scenario may span several turns, so each turn subfile carries `-00`, `-01`, and so on:

| Scenario | What it exercises |
| --- | --- |
| `simple_text` | Two plain-text turns over every protocol pair, carrying actual returned history. |
| `sampling_tests` | Two plain-text turns carrying `temperature` and then `top_p` across all three protocols. |
| `reasoning_raw` | Raw reasoning projected through Chat and Messages as well as Responses. Uses `vllm-*` filenames (`provider="vllm"`); see below. |
| `reasoning_encrypted` | A summarized reasoning item whose continuation is opaque encrypted state, exercising the encrypted-snapshot mapping. |
| `input_image_base64` | Base64-data-URL image user input. |
| `input_image_remote_url` | Two remote-URL image turns over all nine protocol pairs, preserving the URL and text/image order in actual continued history. |
| `input_image_with_reasoning_encrypted` | An image user turn followed by encrypted reasoning continuation. |
| `tool_call` | Three turns: a function call, then a result plus another call, then a result plus final text; exercises tool-call history over translated routes. |
| `tool_call_choice` | Named tool selection (`tool_choice: {name: read_file}`) followed by a disabled tool use (`tool_choice: none`). |
| `tool_call_complex` | A function call with all seven JSON Schema types, followed by a linked tool result and final text. All nine route pairs replay the conversation with streaming and non-streaming callers. The Chat and Messages companions match the Responses reference for their mode. See the [original recordings](#complex-function-arguments). |
| `tool_call_parallel` | Two function calls and results with `parallel_tool_calls` enabled. |
| `tool_call_image_result_parallel` | Two parallel calls followed by image results and a final answer, replayed over Responses/Messages routes and Responses or Messages callers using Chat upstream. All results precede relocated images, with linked call IDs and preserved image order. |
| `tool_call_with_reasoning_encrypted` | A tool call whose conversation carries encrypted reasoning continuation across three turns. |
| `prompt_cache_implicit` | Two requests with automatic caching of a user prefix. |
| `prompt_cache_explicit` | Two requests with an explicit breakpoint on a system prefix and a changing user suffix. |
| `error-invalid_request_error` | A native invalid-request error scenario (`error-invalid_request_error`) used to exercise native error passthrough on the relevant route. |
| `web_search` | Search and URL attribution between Responses and Messages, native Chat parity, and rejection of signed reasoning on translated Chat routes in both modes; covered by `tests/core/test_web_search.py`. |

The `reasoning_raw` scenario is named with `vllm-*` filenames and its test derives `provider="vllm"` from that filename prefix, selecting the raw reasoning profile across all three protocols. A base URL never selects either behavior.

### Image and request projection checks

The Chat streaming matcher converts image-bearing Responses tool results into text-only tool messages followed by labeled user image messages. All parallel tool results stay contiguous before any relocated image, and images retain their source order within and across results. Constructed matcher tests assert contiguous results with multiple images and verify repeat matching on temporary files without rewriting recordings.

The two Chat companions in `matched/tool_call_image_result_parallel/` are edited replay fixtures aligned with Responses. Request-only matching aligns the model, output-token limit, streaming options, and history; event matching aligns reasoning effort, portable call IDs and their history/labels, response IDs, creation times, response model, target-default service tier, text/tool-argument deltas, finish state, and semantic usage with Responses. The first matched stream has 7 chunks and the second has 23. Matching preserves transport headers, recording timestamps, and source identifiers. The matched model is a replay value, not evidence that these edited requests were sent live. Matcher tests rematch both saved companions into temporary files, validate native SDK schemas, and verify byte idempotence while preserving both input fixtures. These stability checks do not require separate original recordings; transformation behavior is covered by the synthetic cases described above.

Focused public request tests check Responses and Messages callers using Chat upstream with images in the first, last, or both parallel results. They compare complete expected requests, including linked call IDs, result order, and image order. These tests reuse SDK-parsed text responses to check output parity; they do not establish live acceptance or replace full Chat image-result conversation replay.

Additional mocked request checks cover `required`/Messages `any` tool selection with parallel calls enabled and disabled, and nonempty Responses top-level `instructions` translated ahead of existing instructions. Replayed responses in these checks do not establish provider acceptance of the modified requests.

### Hosted search

The Responses recordings are unchanged canonical source data. The matched Messages fixtures project source URLs and citation ranges with the documented empty-title and `"N/A"` placeholders; these fixtures do not establish valid Anthropic continuation state. The Responses and Messages streaming fixtures retain opaque reasoning state, so their translation to Chat must raise `ValueError` rather than erase that state. Both streaming and non-streaming translated calls consume these upstream streams. The Chat streaming fixture remains a native SDK parity reference, not a faithful projection of the signed-reasoning streams. The non-streaming Responses recording contains no reasoning and remains representable by the Chat response matcher. Chat translation is also covered separately with unsigned raw reasoning. Native parity still compares each fixture's complete parsed SDK representation.

For independent provider evidence, see [Anthropic hosted-search recordings](#anthropic-hosted-search-recordings).

Both Messages cassette matchers reject request history containing multi-query searches, matching runtime translation. A pooled source result cannot complete each expanded server call in replayed history. Response output still expands query batches into separate calls with one pooled result linked to the first call.

The Responses stream exposes 13 sources at item completion and a fourteenth URL in the terminal snapshot. Messages stream matching uses the item-completion snapshot, as does incremental translation. Its reasoning signature likewise follows the item-completion snapshot rather than a later terminal ciphertext. Translated comparisons reduce only those unavailable differences and separately assert text/citation association, sources, placeholders, linkage, usage, and lifecycle. Do not erase these fields globally to force equality.

The SDK parses an actionless search item at `response.output_item.added`; strict model reconstruction would require the action that only appears at item completion. Retain the real event and use SDK-parsed native parity. Existing recordings have ASCII citations and successful searches. In-memory Unicode, failed/paused-search, browsing, query-cardinality, and history/error variants are synthetic regression cases, not new provider observations or edited recordings.

Responses recordings can explicitly report zero searches even outside hosted-search scenarios, while the matched Messages fixture omits search usage. Translated Messages parity takes this count from the canonical Responses terminal snapshot when token usage is reported. It compares the projected count, including zero, without rewriting the counterpart fixture or dropping search usage from comparisons.

### Prompt caching

`matched/prompt_cache_implicit/` and `matched/prompt_cache_explicit/` each contain two streaming requests per protocol, numbered `-00` and `-01` in recording order. Responses remains unmodified and supplies the canonical request content, response ID, model, text deltas, and token counts. Chat also carries the Responses creation timestamp; Messages has no timestamp field.

Both OpenAI protocols use `30m`; matching projects that lifetime to Messages' `1h` under the translation policy, including in the implicit scenario. Automatic caching stays at the request level, and the explicit system breakpoint retains its marked block boundary. Both OpenAI counterparts represent every instruction as a text-part list, including unmarked instructions.

All four canonical Responses streams report cache hits and zero cache writes. The matched counterparts use those counts, including Messages' separate uncached input count and cache-creation lifetime breakdown. These fixtures cover warm-cache replay; positive cache creation is covered separately by synthetic usage tests.

## Specifications and tooling

The detailed contracts are documented in:

- [Python conventions](../../python/CONVENTIONS.md#matched-cassettes), including naming, maintenance, and verification rules;
- [Python architecture](../../python/ARCHITECTURE.md#replay-and-parity-testing), including how parity assertions differ by route;
- the [shared translation contract](../../docs/conversational/README.md#cross-protocol-contract);
- the [Responses fidelity contract](../../docs/conversational/protocols/openai-responses.md#fidelity) and [Chat Completions fidelity contract](../../docs/conversational/protocols/openai-chat-completions.md#fidelity); and
- the [Anthropic Messages opaque thinking policy](../../docs/conversational/protocols/anthropic-messages.md#opaque-thinking-state), including the encrypted-reasoning lifecycle policy.

Use `scripts/match_openai_cassette_events.py` and `scripts/match_anthropic_cassette_events.py` to align streaming SSE fixtures. Use `scripts/match_openai_cassette_responses.py` and `scripts/match_anthropic_cassette_responses.py` to align non-streaming JSON response fixtures. Start from approved recordings, keep the original recordings committed before editing, review every transformed diff, and ensure each result still validates as native wire data for its protocol.

The non-streaming Messages matcher maps cache writes using the matched request's automatic and block cache controls. Null controls are absent, and an omitted control lifetime defaults to `5m`. With mixed lifetimes, an existing observed breakdown is retained when its sum matches the canonical write total; a different positive total is rejected because Responses supplies no lifetime split. Zero writes clear both lifetime counts.

Relevant test entry points and canonicalization helpers:

- `python/molto/utils/test.py` defines the deterministic comparison helpers `reconstructable_responses_event`, `reconstructable_chat_completions_chunks`, and `reconstructable_anthropic_event`;
- `tests/test_match_openai_cassette_events.py`, `tests/test_match_anthropic_cassette_events.py`, `tests/test_match_openai_cassette_responses.py`, and `tests/test_match_anthropic_cassette_responses.py` verify the matcher scripts against committed cassettes; and
- `tests/utils/test_test_utils.py` covers the canonicalization helpers themselves.

When a matcher changes an SSE payload discriminator, update the corresponding `event:` header as part of the same change. Keep JSON key order and whitespace stable unless the changed value requires reserialization; this keeps fixture diffs focused on intentional semantic alignment.

## Hosted reasoning continuation evidence

Each conversation in `upstream_ir/tool_use_reasoning_low/` carries provider-issued reasoning and call IDs through two tool results to a final answer. The original November 17, 2026 recordings used native SDKs, zero retries, a 2,048-token cap, and the standalone recorder.

| Provider | Endpoint and model | Recorded reasoning |
| --- | --- | --- |
| Together | Responses and Chat, `zai-org/GLM-5.2` | Low effort, three turns in each response mode on both endpoints. |
| Fireworks | Responses and Chat, `accounts/fireworks/models/nemotron-lightning-3p5-30b-a3b` | Low effort, three turns in each mode on both endpoints. Responses reported `summary_text` and omitted the cache-write count in all six exchanges. The normalized replay preserves both facts. Chat and Messages continuation reclassifies the unlabeled text as raw. |
| Bedrock | Oregon Mantle Chat, `openai.gpt-oss-20b` | Low effort, three turns in each mode. The response and continuation use `reasoning`. |
| Bedrock | Singapore runtime Messages, `global.anthropic.claude-haiku-4-5-20251001-v1:0` | Enabled thinking and a 1,024-token budget, three turns in each mode. The first turn supplies signed thinking. |

Gemini's `reasoning_text` and `tool_use_reasoning` captures used `gemini-3.1-flash-lite`, medium thinking, `include_thoughts=true`, and a 2,048-token cap. Complete replies marked their content with `extra_content.google.thought=true`. The native caller carried that content as `reasoning_content` with the original message or tool signature. The streaming replies delivered unmarked text or tool calls and genuine signatures. All ten original requests completed both conversations. [Hosted recording](https://github.com/EmbeddedLLM/molto/actions/runs/44276479795)

The five `mixed` captures in those directories begin with a complete, marked reply and carry its actual reasoning into a streaming follow-up. The tool conversation completes both calls and returns 9. The text conversation takes half of 72. Public Responses and Messages replay uses each marked first reply and compares the reconstructed outgoing Gemini history against its recorded follow-up in both public response modes. [Mixed-mode recording](https://github.com/EmbeddedLLM/molto/actions/runs/44277431390)

The four turn-01 files in `reasoning_combined_control/` and `reasoning_combined/` use the two first replies from `reasoning_text/` as their sources. Both arms retained the visible answer and message signature from the streamed reply. The combined arm added the marked text from the independent complete reply as `reasoning_content`. Both histories returned 36 in streaming and non-streaming calls. Each file is the original response to its recorded request. The combined message was deliberately constructed. [Hosted comparison](https://github.com/EmbeddedLLM/molto/actions/runs/44280209744)

`reasoning_text/bedrock-responses-stream-00.yaml` was recorded on December 8, 2026 against Bedrock Mantle Responses in `us-west-2` (`https://bedrock-mantle.us-west-2.api.aws/v1/responses`) with `openai.gpt-oss-20b`, the native OpenAI SDK 2.53.0, zero retries, and the standalone recorder called in process, outside pytest. Its request is the exact body that `chat_completions(provider="bedrock", endpoint="responses")` sends for one user question with `reasoning_effort="low"` and a 2,048-token cap. Bedrock returned HTTP 200 and a stream ending with `response.completed`, holding raw `reasoning_text` and the answer. The stream sends `data:` lines without `event:` lines, so the recorder left `terminal_event` null. It also contains `response.reasoning_part.added` and `.done`, which the OpenAI SDK does not define. The generic Bedrock Responses replay tests and a public Chat and Messages projection test in `tests/upstream/test_multi_turn.py` use it. Three uncommitted continuation attempts carried that reply back as history:

- The body Molto builds from Chat history, with the reply as `reasoning_text`, returned HTTP 400 `validation_error` for the `input` list.
- The same body with `summary_text` returned the same error, so the reasoning label does not cause it.
- The first body with the recorded item IDs passed that check, then ended with an `invalid_prompt` error from the model server whose 218 validation errors all concerned the assistant message (reporting `id` and `status` as missing even though the request sent both). The reasoning item was accepted.

Responses continuation for this model on Mantle therefore remains unsupported by the provider, as summarized in the [provider matrix](../../docs/conversational/providers.md).

Additional hosted-provider capture provenance:

- **Bedrock GPT-5.6 Luna**: recorded against `https://bedrock-runtime.ap-southeast-1.amazonaws.com/openai/v1` with manual actual-output history, zero retries, `store=false` on Responses, and `reasoning_effort="none"` on Chat Completions. An earlier Mantle `openai.gpt-oss-20b` Responses attempt stalled after `response.created` and `response.in_progress` for over five minutes and remained in staging. A Chat Completions attempt with `mistral.ministral-3-3b-instruct` returned HTTP 400 on runtime and timed out after 75 seconds on Mantle; neither is successful replay evidence.
- **Bedrock Messages**: recorded on November 16, 2026 with Anthropic SDK 0.121.0 at `https://bedrock-runtime.ap-southeast-1.amazonaws.com/anthropic/v1/messages` (10 HTTP 200 requests, 512-token cap, zero retries), followed on November 17 by six signed-thinking requests (1,024-token thinking budget, 2,048-token cap). The global inference profile does not establish the execution region.
- **Gemini earlier runs**: initial captures came from the [GitHub-hosted recording run](https://github.com/EmbeddedLLM/molto/actions/runs/42160882628) (native OpenAI SDK, recorder proxy, zero retries, 90-second deadlines; streamed tool calls omit `index`, so independent SDK references assign index zero for those single-call responses). A [probe run](https://github.com/EmbeddedLLM/molto/actions/runs/44128342414) tested medium effort with `include_thoughts=true` and stopped after the first turns because it expected `reasoning_content`.
- **OpenRouter**: retained captures use an explicit `:free` model, disabled provider fallbacks, zero price caps, no plugins, and manual `store=false` Responses history.
- **Chat Completions history helpers**: Together and Gemini repeat `delta.role`, so the recording caller and replay helper restore a single `assistant` role before reuse. Fireworks and Gemini recording callers omit null top-level message fields while preserving nested Google state. Native parity sends input copies without empty output-only annotations, null `reasoning_content`/`tool_calls`, or stream-only tool indices, while checking recorded source history against actual SDK output.

`empty_reasoning_history/openai-responses-stream-00.yaml` was recorded on November 25, 2026 against the official OpenAI Responses API with `gpt-5-mini`, the native OpenAI SDK 2.53.0, zero retries, and the standalone recorder outside pytest. Its request is the exact body that `messages(endpoint="responses")` sends when the caller replays an empty `thinking` block with an empty signature. The history therefore contains a reasoning item with empty `summary` and `content`, and no ID or `encrypted_content`. This history was deliberately constructed: `gpt-5-mini` returned `encrypted_content` in its own replies, so no recorded reply supplied the empty item. OpenAI returned HTTP 200 and a completed stream. The recording establishes acceptance of this history for this model. It does not show that OpenAI emits empty reasoning items. `tests/upstream/test_multi_turn.py` checks the exact outgoing request and the Messages projection against the OpenAI SDK in both response modes.

## Provider recording workflow

`scripts/recorder_proxy.py` defaults to `/tmp/molto-recordings`, binds localhost, and makes one upstream attempt. Native SDK recording callers must also use `max_retries=0`. Non-SSE responses retain only `response.body`, using the JSON, text, or binary representation described above. Replay reconstructs the response from that value; successful response matching updates it on deliberately modified copies. Request-only error matching preserves the complete response unchanged.

Record native SDK conversations through `scripts/recorder_proxy.py`, outside pytest, with `max_retries=0`. Carry actual SDK output into subsequent requests and append only caller input or tool results. Validate completion and preserve incomplete captures in staging for investigation. Promote only the exchanges needed by a regression or shared scenario, using the existing `{provider}-{endpoint}-{mode}-{turn:02}.yaml` filenames. No sidecar manifests, source snapshots, or duplicate historical corpus are required.

For OpenRouter free-model recordings, use an explicit verified `:free` model, disabled provider fallbacks, zero price caps, and no plugins. Check current model availability before recording. Inspect all staged fields for credentials and private content before promotion. Never generate expected fixtures from Molto output or run pytest in recording mode.

See the [provider support matrix](../../docs/conversational/providers.md) for the selected protocols, recorded models, and remaining coverage gaps.
