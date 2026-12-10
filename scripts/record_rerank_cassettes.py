#!/usr/bin/env python3
"""
Record rerank cassettes through `scripts/recorder_proxy.py`.

Run outside pytest from the repository root, as a module so that it can reuse
the embedding recorder's proxy helpers. The `test` extra provides the proxy's FastAPI:

```bash
uv run --extra test python -m scripts.record_rerank_cassettes \
    --infinity-url http://localhost:7997 --vllm-url http://localhost:8000
```

Hosted API keys come from Molto's `ENV_CONFIG`, which reads the environment and `.env`.
Start both engines with `--api-key molto-engine-key`, so that the `invalid-key`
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

OUTPUT_DIR = Path("tests/cassettes/rerank/recorded")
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
        "invalid-model": {**base, "model": "molto-invalid-rerank-model"},
        "invalid-key": base,
        "over-limit": {**base, "documents": [LONG_TEXT]},
    }
    if top_n_field is not None:
        scenarios["top-n"] = {**base, top_n_field: 2}
    return scenarios


COHERE_RECORDED = {
    **_scenarios("rerank-v3.5", "top_n", {}),
    "max-tokens-per-doc": {
        "model": "rerank-v3.5",
        "query": QUERY,
        "documents": DOCUMENTS,
        "max_tokens_per_doc": 4,
    },
    "top-n-zero": {"model": "rerank-v3.5", "query": QUERY, "documents": DOCUMENTS, "top_n": 0},
}
VLLM_RECORDED = {
    **_scenarios(ENGINE_MODEL, "top_n", {}),
    "max-tokens-per-doc": {
        "model": ENGINE_MODEL,
        "query": QUERY,
        "documents": DOCUMENTS,
        "max_tokens_per_doc": 4,
    },
    "top-n-zero": {"model": ENGINE_MODEL, "query": QUERY, "documents": DOCUMENTS, "top_n": 0},
}
# Voyage truncates over-long input by default; Molto's request asks it not to.
VOYAGE_RECORDED = _scenarios("rerank-2.5-lite", "top_k", {})
VOYAGE_RECORDED["over-limit"] = {**VOYAGE_RECORDED["over-limit"], "truncation": False}
# Jina returns documents by default; Molto's translated request turns that off.
JINA_RECORDED = _scenarios(
    "jina-reranker-v2-base-multilingual", "top_n", {"return_documents": False}
)
# Infinity has no top-N field, so Molto slices the sorted `default` result instead.
INFINITY_RECORDED = {
    name: {
        "model": body["model"],
        "query": body["query"],
        "texts": body["documents"],
        **({"truncate": False} if name == "over-limit" else {}),
    }
    for name, body in _scenarios(ENGINE_MODEL, None, {}).items()
}
# Infinity rejects a request over 128000 characters before it counts tokens.
# This shorter text still exceeds the engine model's 512-token context, so it reaches that check.
INFINITY_RECORDED["over-limit"]["texts"] = [" ".join(["Paris"] * 2000)]


def calls(
    provider: str, path: str, recorded: dict[str, dict], key: str, *, pace: bool = False
) -> dict[Path, Callable[[str], object]]:
    """Post each scenario, sending a placeholder key for `invalid-key`."""
    result = {}
    for name, body in recorded.items():
        call = post(path, PLACEHOLDER_KEY if name == "invalid-key" else key, body)
        result[Path(provider, f"{name}.yaml")] = paced(call) if pace else call
    return result


# provider: (target URL or engine option, key name or None for an engine, path, scenarios)
PROVIDERS = {
    "cohere": ("https://api.cohere.com", "COHERE_API_KEY", "/v2/rerank", COHERE_RECORDED),
    "voyageai": ("https://api.voyageai.com", "VOYAGE_API_KEY", "/v1/rerank", VOYAGE_RECORDED),
    "jina": ("https://api.jina.ai", "JINA_API_KEY", "/v1/rerank", JINA_RECORDED),
    "infinity": ("infinity_url", None, "/rerank", INFINITY_RECORDED),
    "vllm": ("vllm_url", None, "/v2/rerank", VLLM_RECORDED),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--infinity-url", help="Root URL of a local Infinity 3.0.0 server.")
    parser.add_argument("--vllm-url", help="Root URL of a local vLLM 0.33.0 server.")
    parser.add_argument("--providers", nargs="+", choices=list(PROVIDERS), default=list(PROVIDERS))
    args = parser.parse_args()

    # Resolve every destination and key before any request, so a run never stops halfway.
    keys = {}
    for provider, (target, key_name, _, _) in PROVIDERS.items():
        if provider not in args.providers:
            continue
        if key_name is None and not getattr(args, target):
            sys.exit(f"Recording {provider} needs --{target.replace('_', '-')}.")
        keys[provider] = ENGINE_KEY if key_name is None else api_key(key_name)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for offset, (provider, (target, key_name, path, recorded)) in enumerate(PROVIDERS.items()):
        if provider not in keys:
            continue
        key = keys[provider]
        record_provider(
            target=target if key_name else getattr(args, target),
            port=args.port + offset,
            output_dir=args.output_dir,
            calls=calls(provider, path, recorded, key, pace=provider == "voyageai"),
            secret=key,
        )


if __name__ == "__main__":
    main()
