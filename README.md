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
- `extra_headers` (optional) adds upstream headers after Molto removes client credentials, account selectors, and transport-specific fields.

For OpenAI requests, pass `organization` and `project` as optional keyword arguments to select an account for a single call. See [OpenAI account selection](docs/conversational/providers.md#openai-account-selection).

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

CI builds a wheel from the source distribution and runs the offline replay suite against the installed wheel on multiple Python versions. It posts a coverage comment for each version on pull requests. Each comment includes test results and coverage details for changed files, and is updated on subsequent runs. Comment posting is best-effort because fork pull requests may have read-only tokens; a posting failure does not hide test failures.

After installing `.[test]`, generate the same reports locally with:

```bash
molto_dir="$(python -c 'import molto; print(molto.__path__[0])')"
python -m pytest --cov="$molto_dir" --cov-report=term-missing \
  --cov-report=xml:coverage.xml --junitxml=junit/pytest.xml
```

## Publishing to PyPI

The [Release Molto workflow](.github/workflows/release.yml) runs manually on `main`.

### Create the GitHub `pypi` environment

Configure the [environment](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments) before the first publishing run. If the workflow creates it automatically, it starts without approval or branch restrictions.

1. As a repository admin, open [Molto → Settings → Environments](https://github.com/EmbeddedLLM/molto/settings/environments). Select **New environment**, enter `pypi` and click **Configure environment**. If `pypi` already exists, open it.
2. Enable **Required reviewers** and add a release maintainer or team. Enable **Prevent self-review** only if another reviewer is available to approve the run. Click **Save protection rules**.
3. Under **Deployment branches and tags**, choose **Selected branches and tags**. Click **Add deployment branch or tag rule**, set **Ref type** to **Branch**, enter `main` and click **Add rule**. Verify that `main` is the only allowed branch and there are no tag rules. The workflow runs from `main` even after it creates the release tag.
4. In [Molto's PyPI publishing settings](https://pypi.org/manage/project/molto/settings/publishing/), choose **GitHub**. Enter owner `EmbeddedLLM`, repository `molto`, workflow filename `release.yml` and environment `pypi`. Click **Add**. [Trusted Publishing](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) uses short-lived credentials, so no PyPI token is needed in GitHub secrets.

Separately, protect `v*` tags against updates and deletion in the repository rulesets.

### Release a version

1. Bump `__version__` in [python/molto/version.py](python/molto/version.py) in a pull request. After merging, wait for CI and lint to pass on `main`.
2. In **Actions → Release Molto → Run workflow**, select `main` and enter the version without the `v` prefix (for example, `0.1.0` or `0.1.0rc1`). Leave **Publish** unchecked to build and check the wheel and source distribution without tagging or publishing.
3. To release, run again with **Publish** checked. Each run builds from the commit at the tip of `main` when the run starts. Review the commit and file hashes in the run summary before approving the `pypi` deployment. The workflow reserves the tag before approval, uploads the checked files to PyPI, then creates a GitHub Release.

If the upload fails, check which files reached PyPI. If neither file was uploaded, use **Re-run failed jobs** to reuse the original build. If only the GitHub Release failed, rerun that job. Never move a release tag to another commit.

## OpenAI schema monitoring

The [OpenAI OpenAPI compatibility workflow](.github/workflows/weekly-provider-tests.yml) runs weekly on Tuesdays at 09:00 UTC from the default branch. It compares a pinned OpenAPI snapshot against upstream `main` for Chat Completions and Responses. It needs no API credentials and makes no model requests.

The check reports programmatic schema changes, including additions, while ignoring documentation changes. A failure signals upstream drift to review; it does not by itself prove a runtime regression. Update `BASELINE_OPENAPI_URL` to a new immutable commit only after reviewing the differences and verifying affected Molto behavior. Advancing this reference acknowledges existing drift without changing SDK dependencies or adding support for new API features. Offline cassette tests remain a separate CI check.
