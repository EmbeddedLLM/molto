# Molto

[![Lint](https://github.com/EmbeddedLLM/molto/actions/workflows/lint.yml/badge.svg?branch=main&event=push)](https://github.com/EmbeddedLLM/molto/actions/workflows/lint.yml?query=branch%3Amain+event%3Apush) [![CI](https://github.com/EmbeddedLLM/molto/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/EmbeddedLLM/molto/actions/workflows/ci.yml?query=branch%3Amain+event%3Apush) [![OpenAI schema](https://github.com/EmbeddedLLM/molto/actions/workflows/weekly-provider-tests.yml/badge.svg?branch=main&event=schedule)](https://github.com/EmbeddedLLM/molto/actions/workflows/weekly-provider-tests.yml?query=branch%3Amain+event%3Aschedule)

A Python library for translating between LLM, embedding, and reranking API protocols without giving up native SDK compatibility.

## Design goals

- **Any conversational protocol to any conversational protocol.** Accept OpenAI Responses, OpenAI Chat Completions, or Anthropic Messages and translate to any of those upstream protocols through a provider-neutral representation.
- **Native when no translation is needed.** When the downstream and upstream protocols match, Molto preserves request dictionaries, including unknown properties and explicit nulls, and leaves request validation to the SDK and provider. Returned events and responses remain native SDK classes and objects.
- **Strict translation inputs, lenient outputs.** Cross-protocol requests are closed and lossless-or-rejected, with documented [cache-lifetime approximations](docs/conversational/prompt-caching.md#lifetimes-and-approximations). Normalized outputs tolerate provider extensions; retaining unknown output data does not authorize projecting it into another protocol.
- **OpenAI-shaped dense embeddings.** Accept OpenAI embeddings requests through `Molto.embeddings()` for OpenAI, Infinity, vLLM, Cohere, and VoyageAI, returning parsed OpenAI SDK responses.
- **Cohere v2-shaped document reranking.** Accept Cohere v2 Rerank requests through `Molto.rerank()` for Cohere, VoyageAI, Jina AI, Infinity, and vLLM, returning Molto's `RerankResponse`.

Start with the [Molto documentation](docs/README.md) for conversational, embedding, and reranking guides, translation guarantees, and provider support. See [Molto Architecture](python/ARCHITECTURE.md) for the internal translation and native-passthrough design.

## Quickstart

### Conversational APIs

Use the method for the protocol your application speaks and select the upstream protocol with `endpoint`. With `ANTHROPIC_API_KEY` set, this accepts an OpenAI Responses request and sends it to an Anthropic Messages endpoint:

```python
import asyncio

from molto import Molto


async def main() -> None:
    # Using context managers
    async with Molto() as molto:
        async with await molto.responses(
            body={
                "model": "claude-sonnet-5",
                "input": "Hello!",
                "max_output_tokens": 1024,
                "stream": True,
            },
            endpoint="messages",
        ) as stream:
            async for event in stream:
                print(event)  # Native OpenAI Responses event

    # Manual cleanup
    molto = Molto()
    try:
        stream = await molto.responses(
            body={
                "model": "claude-sonnet-5",
                "input": "Hello!",
                "max_output_tokens": 1024,
                "stream": True,
            },
            endpoint="messages",
        )
        try:
            async for event in stream:
                print(event)  # Native OpenAI Responses event
        finally:
            await stream.aclose()
    finally:
        await molto.aclose()


asyncio.run(main())
```

Use the same protocol for both the method and `endpoint` to get native SDK passthrough, and read `MoltoStream.response_headers` when you need successful upstream HTTP headers (for example, in a proxy server). See the [conversational APIs guide](docs/conversational/README.md) for protocol guides, cross-protocol guarantees, and provider support.

### Embeddings API

`Molto.embeddings()` accepts an OpenAI embeddings body and returns the parsed OpenAI SDK response. With `OPENAI_API_KEY` configured:

```python
async with Molto() as molto:
    result = await molto.embeddings(
        {"model": "text-embedding-3-small", "input": ["A document", "A question"]}
    )
    for item in result.data:
        print(item.index, len(item.embedding))
```

The [embedding guide and support matrix](docs/embeddings/README.md) covers OpenAI, Cohere, VoyageAI, Infinity, and vLLM, including native task options and evidence limitations. OpenAI, Cohere, and VoyageAI have successful live recordings; Infinity and vLLM require further live verification. Embeddings use one ordinary asynchronous request, without streaming or automatic batching.

### Reranking API

`Molto.rerank()` accepts a Cohere v2 Rerank body and returns Molto's `RerankResponse` in the Cohere v2 shape. With `COHERE_API_KEY` configured:

```python
async with Molto() as molto:
    result = await molto.rerank(
        {
            "model": "rerank-v3.5",
            "query": "Which city is the capital of France?",
            "documents": ["Berlin is in Germany.", "Paris is the capital of France."],
        }
    )
    for item in result.results:
        print(item.index, item.relevance_score)
```

The [rerank guide and support matrix](docs/rerank/README.md) covers Cohere, VoyageAI, Jina AI, Infinity, and vLLM, with live recordings for the hosted providers and local-server recordings for Infinity and vLLM. Results keep each provider's order and raw scores.

### Shared route options

Conversational methods, `Molto.embeddings()`, and `Molto.rerank()` accept the same independent route options:

- `endpoint` selects the upstream wire protocol.
- `provider` (optional) selects the serving implementation and its capabilities.
- `base_url` (optional) selects only the HTTP destination.
- `extra_body` (optional) merges provider extensions into the projected upstream body.
- `extra_headers` (optional) adds upstream headers after Molto removes client credentials and transport-specific fields.

## Error handling

Molto exposes recognized errors in the downstream SDK namespace, with a normalized Molto cause for portable classification. HTTP errors preserve their upstream status and body.

For example, an Anthropic missing-model `404` becomes an OpenAI `NotFoundError` with its original Anthropic body:

```python
import openai

from molto.types.exceptions import ModelNotFoundError

try:
    async for event in stream:
        ...
except openai.APIStatusError as error:
    if isinstance(error.__cause__, ModelNotFoundError):
        print("The upstream provider does not recognize this model.")
```

Unknown errors pass through unchanged. See the [shared error contract](docs/errors.md) for HTTP mappings, Responses failures during streaming, and the deliberate synthetic `401` for missing SDK credentials.

## Test coverage

CI runs the offline replay suite on multiple Python versions and posts a coverage comment for each version on pull requests. Each comment includes test results and coverage details for changed files, and is updated on subsequent runs. Comment posting is best-effort because fork pull requests may have read-only tokens; a posting failure does not hide test failures.

After installing `.[test]`, generate the same reports locally with:

```bash
python -m pytest --cov=python/molto --cov-report=term-missing \
  --cov-report=xml:coverage.xml --junitxml=junit/pytest.xml
```

## Release wheels

Molto is distributed as wheels attached to [GitHub releases](https://github.com/EmbeddedLLM/molto/releases), not through PyPI. The `publish_wheel` job of the [CI workflow](.github/workflows/ci.yml) publishes one release for every push to `main`, after the offline replay suite passes for the pushed commit on every Python version. A commit that a newer merge supersedes still gets its own release, because a push to `main` does not cancel the CI run of an earlier push.

The version is `<YYYYMMDD>.<N>`. The date is the UTC date on which the job reserves the version, and `N` starts at 1 and increases with each version reserved on that date. `N` follows the order of reservation, not the order of commits: when the CI runs of two pushes overlap, the later push can reserve the lower counter. The release tag is `wheel-<version>` and the wheel is `molto-<version>-py3-none-any.whl`. The job stamps the version only into its own checkout, so the committed `python/molto/version.py` keeps the version of an unreleased source checkout.

Before publishing, the job installs the wheel into a clean environment and checks that `import molto` works and that the installed version is the release version. The release notes give the commit, the SHA-256 of the wheel, and a requirement line that pins the wheel by URL and hash:

```text
molto @ https://github.com/EmbeddedLLM/molto/releases/download/wheel-20261221.1/molto-20261221.1-py3-none-any.whl#sha256=<64 hex digits>
```

A published tag, release, or wheel is never replaced or deleted, because consumers pin the wheel by hash. When the job fails after it reserved a version, the tag stays without a published release, and a rerun reserves a new version, so that counter is skipped.

## OpenAI schema monitoring

The [OpenAI OpenAPI compatibility workflow](.github/workflows/weekly-provider-tests.yml) runs weekly on Tuesdays at 09:00 UTC from the default branch. It compares a pinned OpenAPI snapshot against upstream `main` for Chat Completions and Responses. It needs no API credentials and makes no model requests.

The check reports programmatic schema changes, including additions, while ignoring documentation changes. A failure signals upstream drift to review; it does not by itself prove a runtime regression. Update `BASELINE_OPENAPI_URL` to a new immutable commit only after reviewing the differences and verifying affected Molto behavior. Advancing this reference acknowledges existing drift without changing SDK dependencies or adding support for new API features. Offline cassette tests remain a separate CI check.
