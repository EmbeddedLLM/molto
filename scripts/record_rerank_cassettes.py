#!/usr/bin/env python3
"""
Record rerank cassettes through `scripts/recorder_proxy.py`.

Run outside pytest from the repository root, as a module so that it can reuse
the embedding recorder's proxy helpers. The `test` extra provides the proxy's FastAPI:

```bash
uv run --extra test python -m scripts.record_rerank_cassettes \
    --infinity-url http://localhost:7997 --vllm-url http://localhost:8000 \
    --infinity-no-auto-truncate-url http://localhost:7998 \
    --infinity-multi-model-url http://localhost:7999
```

The two extra Infinity servers capture behavior that depends on how Infinity was started.
Start one with `--auto-truncate=false`, and one with a second `--model-id`
for `INFINITY_SECOND_MODEL`. Each loads its own model, so they can run one at a time.

Hosted API keys come from Molto's `ENV_CONFIG`, which reads the environment and `.env`.
Start every local engine with `--api-key molto-engine-key`, so that the `invalid_api_key`
scenarios can record a real authentication failure. That key is not a secret.

Every request is the exact wire body that Molto sends, posted with httpx,
so no provider SDK is needed. Each provider gets its own proxy process.
The proxy and the clients do not retry, so each cassette is one real upstream exchange.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

from scripts.record_embedding_cassettes import (
    PLACEHOLDER_KEY,
    api_key,
    paced,
    post,
    record_provider,
)

OUTPUT_DIR = Path("tests/cassettes/rerank")
# The engines are started with this key. It is not a secret.
ENGINE_KEY = "molto-engine-key"
ENGINE_MODEL = "BAAI/bge-reranker-base"  # 512 tokens

QUERY = "Which city is the capital of France?"
# The most relevant document is not first, so that reordering is visible.
DOCUMENTS = [
    "Berlin is the capital of Germany.",
    "The Eiffel Tower is in Paris.",
    "Paris is the capital of France.",
    "France borders Spain.",
]
# Equal texts at different positions must keep their own indices and may tie.
DUPLICATES = [DOCUMENTS[2], DOCUMENTS[0], DOCUMENTS[2], DOCUMENTS[3]]
# Longer than every recorded model's context window.
LONG_TEXT = " ".join(["Paris"] * 40000)


def _scenarios(model: str, top_n_field: str | None, extra: dict) -> dict[str, dict]:
    """The scenarios that every rerank protocol shares, in its own top-N field."""
    base = {"model": model, "query": QUERY, "documents": DOCUMENTS, **extra}
    scenarios = {
        "default": base,
        "duplicates": {**base, "documents": DUPLICATES},
        "model_not_found": {**base, "model": "molto-invalid-rerank-model"},
        "invalid_api_key": base,
        "context_length_exceeded": {**base, "documents": [LONG_TEXT]},
    }
    if top_n_field is not None:
        scenarios["top_n"] = {**base, top_n_field: 2}
    return scenarios


def _cohere_v2(model: str) -> dict[str, dict]:
    """The Cohere v2 scenarios, shared by Cohere and vLLM's Cohere-compatible route."""
    base = {"model": model, "query": QUERY, "documents": DOCUMENTS}
    return {
        **_scenarios(model, "top_n", {}),
        "max_tokens_per_doc": {**base, "max_tokens_per_doc": 4},
        "top_n_zero": {**base, "top_n": 0},
    }


COHERE_RECORDED = _cohere_v2("rerank-v3.5")
VLLM_RECORDED = _cohere_v2(ENGINE_MODEL)
# Voyage truncates over-long input by default; Molto's request asks it not to.
VOYAGE_RECORDED = _scenarios("rerank-2.5-lite", "top_k", {})
VOYAGE_RECORDED["context_length_exceeded"] |= {"truncation": False}
# Jina returns documents by default; Molto's translated request turns that off.
JINA_RECORDED = _scenarios(
    "jina-reranker-v2-base-multilingual", "top_n", {"return_documents": False}
)
# Infinity has no top-N field, so Molto slices the sorted `default` result instead.
INFINITY_RECORDED = {
    name: {"model": body["model"], "query": body["query"], "texts": body["documents"]}
    for name, body in _scenarios(ENGINE_MODEL, None, {}).items()
}
# Infinity rejects a request over 128000 characters before it counts tokens.
# This shorter text still exceeds the engine model's 512-token context, so it reaches that check.
INFINITY_LONG = {**INFINITY_RECORDED["default"], "texts": [" ".join(["Paris"] * 2000)]}
# Infinity truncates by default (`--auto-truncate` defaults to true),
# so the context-length request sets `truncate: false` to get the 413.
INFINITY_RECORDED["context_length_exceeded"] = {**INFINITY_LONG, "truncate": False}
# Without `truncate`, the default server truncates the same document and returns 200.
INFINITY_RECORDED["truncate_omitted"] = INFINITY_LONG
# On a server started with `--auto-truncate=false`, an omitted `truncate` follows the server
# and returns 413, while `truncate: true` overrides it and returns 200.
INFINITY_NO_AUTO_TRUNCATE_RECORDED = {
    "auto_truncate_disabled": INFINITY_LONG,
    "truncate_override": {**INFINITY_LONG, "truncate": True},
}
# A server with two models selects one by `model` and rejects an unknown name with a 400.
INFINITY_SECOND_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
INFINITY_MULTI_MODEL_RECORDED = {
    "multi_model_first": INFINITY_RECORDED["default"],
    "multi_model_second": {**INFINITY_RECORDED["default"], "model": INFINITY_SECOND_MODEL},
    "multi_model_not_found": INFINITY_RECORDED["model_not_found"],
}


# Each request in these scenarios is meant to fail, so its cassettes go under `errors/`.
# A provider that accepts the request still records into the same folder.
ERROR_SCENARIOS = {
    "invalid_api_key",
    "model_not_found",
    "context_length_exceeded",
    "top_n_zero",
    "auto_truncate_disabled",
    "multi_model_not_found",
}
# The cassette file of each recording run: the provider,
# then the Molto endpoint it is recorded against, with `/` replaced by `_`.
# The extra Infinity servers record under Infinity's own name.
CASSETTE_FILES = {
    "cohere": "cohere-rerank.yaml",
    "voyageai": "voyageai-voyage_rerank.yaml",
    "jina": "jina-jina_rerank.yaml",
    "infinity": "infinity-infinity_rerank.yaml",
    "infinity_no_auto_truncate": "infinity-infinity_rerank.yaml",
    "infinity_multi_model": "infinity-infinity_rerank.yaml",
    "vllm": "vllm-rerank.yaml",
}


def calls(
    provider: str, path: str, recorded: dict[str, dict], key: str, *, pace: bool = False
) -> dict[Path, Callable[[str], object]]:
    """Post each scenario, sending a placeholder key for `invalid_api_key`."""
    result = {}
    for name, body in recorded.items():
        call = post(path, PLACEHOLDER_KEY if name == "invalid_api_key" else key, body)
        kind = "errors" if name in ERROR_SCENARIOS else "recorded"
        cassette = Path(kind, name, CASSETTE_FILES[provider])
        result[cassette] = paced(call) if pace else call
    return result


# provider: (target URL or engine option, key name or None for an engine, path, scenarios)
PROVIDERS = {
    "cohere": ("https://api.cohere.com", "COHERE_API_KEY", "/v2/rerank", COHERE_RECORDED),
    "voyageai": ("https://api.voyageai.com", "VOYAGE_API_KEY", "/v1/rerank", VOYAGE_RECORDED),
    "jina": ("https://api.jina.ai", "JINA_API_KEY", "/v1/rerank", JINA_RECORDED),
    "infinity": ("infinity_url", None, "/rerank", INFINITY_RECORDED),
    "infinity_no_auto_truncate": (
        "infinity_no_auto_truncate_url",
        None,
        "/rerank",
        INFINITY_NO_AUTO_TRUNCATE_RECORDED,
    ),
    "infinity_multi_model": (
        "infinity_multi_model_url",
        None,
        "/rerank",
        INFINITY_MULTI_MODEL_RECORDED,
    ),
    "vllm": ("vllm_url", None, "/v2/rerank", VLLM_RECORDED),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--infinity-url", help="Root URL of a local Infinity 3.0.0 server.")
    parser.add_argument("--vllm-url", help="Root URL of a local vLLM 0.33.0 server.")
    parser.add_argument(
        "--infinity-no-auto-truncate-url",
        help="Root URL of a local Infinity 3.0.0 server started with --auto-truncate=false.",
    )
    parser.add_argument(
        "--infinity-multi-model-url",
        help="Root URL of a local Infinity 3.0.0 server that also serves INFINITY_SECOND_MODEL.",
    )
    parser.add_argument("--providers", nargs="+", choices=list(PROVIDERS), default=list(PROVIDERS))
    args = parser.parse_args()

    # Resolve every destination and key before any request, so a run never stops halfway.
    selected = {}
    for offset, (provider, (target, key_name, path, recorded)) in enumerate(PROVIDERS.items()):
        if provider not in args.providers:
            continue
        if key_name is None:
            # A self-hosted engine: `target` names the option that holds its URL.
            url = getattr(args, target)
            if not url:
                sys.exit(f"Recording {provider} needs --{target.replace('_', '-')}.")
            target, key = url, ENGINE_KEY
        else:
            key = api_key(key_name)
        selected[provider] = (offset, target, key, path, recorded)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for provider, (offset, target, key, path, recorded) in selected.items():
        record_provider(
            target=target,
            port=args.port + offset,
            output_dir=args.output_dir,
            calls=calls(provider, path, recorded, key, pace=provider == "voyageai"),
            secret=key,
        )


if __name__ == "__main__":
    main()
