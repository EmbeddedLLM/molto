#!/usr/bin/env python3
"""
Record embedding cassettes through `scripts/recorder_proxy.py`.

Run outside pytest from the repository root. API keys come from Molto's `ENV_CONFIG`,
which reads the environment and `.env`. The Cohere and Voyage SDKs are not project
dependencies, so add them for this run only. The `test` extra provides the proxy's FastAPI:

```bash
uv run --extra test --with cohere==7.3.2 --with voyageai==0.6.0 \
    python scripts/record_embedding_cassettes.py
```

Two sets are recorded, and `--sets` selects them:

- `matched` sends the same scenarios through each provider's SDK into `matched/<scenario>/`.
  `scripts/match_embedding_cassettes.py` then aligns them with the OpenAI cassettes.
- `recorded` writes independent captures into `recorded/<scenario>/`, or `errors/<scenario>/`
  for a request that is meant to fail.
  It needs no Cohere or Voyage SDK.

Infinity and vLLM are recorded only in the matched set, through the OpenAI SDK,
from local servers that serve `ENGINE_MODEL` at `--infinity-url` and `--vllm-url`.
The model must support 256-dimension Matryoshka vectors, because vLLM rejects `dimensions` otherwise:

```bash
docker run -d -p 127.0.0.1:7997:8000 ghcr.io/michaelfeil/infinity_v3:cpu-3.0.0 \
    --model-id Snowflake/snowflake-arctic-embed-m-v1.5 \
    --revision e58a8f756156a1293d763f17e3aae643474e9b8a --hostname 0.0.0.0 --port 8000
docker run -d --gpus all -p 127.0.0.1:8000:8000 vllm/vllm-openai:v0.33.0 \
    --model Snowflake/snowflake-arctic-embed-m-v1.5 \
    --revision e58a8f756156a1293d763f17e3aae643474e9b8a --gpu-memory-utilization 0.6
```

Each provider gets its own proxy process. The proxy and the clients do not retry,
so each cassette is one real upstream exchange. A failed request is reported and left on disk.
"""

from __future__ import annotations

import argparse
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import yaml

from molto.configs import ENV_CONFIG
from molto.core import DUMMY_KEY

OUTPUT_DIR = Path("tests/cassettes/embeddings")
QUERY = ["Where do penguins live?"]
DOCUMENTS = ["Penguins live in the Southern Hemisphere.", "Polar bears live in the Arctic."]
DIMENSIONS = 256
ENGINE_MODEL = "Snowflake/snowflake-arctic-embed-m-v1.5"
# The unbilled Voyage tier allows 3 requests per minute.
VOYAGE_PACING_SECONDS = 21
# The `invalid_api_key` scenarios send this placeholder instead of a real key.
PLACEHOLDER_KEY = "molto-invalid-api-key"

# Every matched request asks for no truncation: OpenAI rejects over-long input,
# so Cohere and Voyage are asked to do the same.
SCENARIOS = {
    "query_float": (QUERY, "float", "search_query", "query"),
    "query_base64": (QUERY, "base64", "search_query", "query"),
    "documents_float": (DOCUMENTS, "float", "search_document", "document"),
    "documents_base64": (DOCUMENTS, "base64", "search_document", "document"),
}

# The arguments of each OpenAI SDK call. The native route must match the SDK,
# so these captures are made with it.
OPENAI_RECORDED = {
    "batch_float": {
        "model": "text-embedding-3-small",
        "input": ["A query about documents.", "Documents answer the query."],
        "dimensions": 8,
        "encoding_format": "float",
        "user": "molto-public-embedding-fixture",
    },
    "batch_base64": {
        "model": "text-embedding-3-small",
        "input": ["A query about documents.", "Documents answer the query."],
        "dimensions": 8,
        "encoding_format": "base64",
    },
    "token_array_float": {
        "model": "text-embedding-3-small",
        "input": [9906, 1917],
        "dimensions": 8,
        "encoding_format": "float",
    },
    "token_batch_base64": {
        "model": "text-embedding-3-small",
        "input": [[9906, 1917], [791, 407]],
        "dimensions": 8,
        "encoding_format": "base64",
    },
    "default_dimensions": {
        "model": "text-embedding-3-small",
        "input": "A small public recording.",
    },
    "invalid_dimensions": {
        "model": "text-embedding-3-small",
        "input": "A small public recording.",
        "dimensions": 0,
        "encoding_format": "float",
    },
    "model_not_found": {
        "model": "molto-missing-embedding-model",
        "input": "A small public recording.",
        "encoding_format": "float",
    },
}

# The exact wire bodies that Molto's translated routes send. They are posted with httpx,
# because the Voyage SDK always requests base64 and so cannot send a float request.
# Each `context_length_exceeded` request uses a model with a short context window,
# so that the over-length input keeps the cassette small.
COHERE_RECORDED = {
    "single_query": {
        "model": "embed-v4.0",
        "texts": QUERY,
        "input_type": "search_query",
        "embedding_types": ["float"],
        "output_dimension": DIMENSIONS,
        "truncate": "NONE",
    },
    "batch_document": {
        "model": "embed-v4.0",
        "texts": DOCUMENTS,
        "input_type": "search_document",
        "embedding_types": ["float"],
        "output_dimension": DIMENSIONS,
        "truncate": "NONE",
    },
    "batch_base64": {
        "model": "embed-v4.0",
        "texts": DOCUMENTS,
        "input_type": "search_document",
        "embedding_types": ["base64"],
        "output_dimension": DIMENSIONS,
        "truncate": "NONE",
    },
    "classification": {
        "model": "embed-v4.0",
        "texts": DOCUMENTS[:1],
        "input_type": "classification",
        "embedding_types": ["float"],
        "output_dimension": DIMENSIONS,
        "truncate": "END",
    },
    "clustering": {
        "model": "embed-v4.0",
        "texts": DOCUMENTS[:1],
        "input_type": "clustering",
        "embedding_types": ["float"],
        "output_dimension": DIMENSIONS,
        "truncate": "START",
    },
    "model_not_found": {
        "model": "molto-invalid-embedding-model",
        "texts": ["Hello"],
        "input_type": "search_query",
        "embedding_types": ["float"],
    },
    "invalid_api_key": {
        "model": "embed-v4.0",
        "texts": ["Hello"],
        "input_type": "search_query",
        "embedding_types": ["float"],
    },
    "context_length_exceeded": {
        "model": "embed-english-v3.0",  # 512 tokens
        "texts": [" ".join(["Hello"] * 600)],
        "input_type": "search_query",
        "embedding_types": ["float"],
        "truncate": "NONE",
    },
}
VOYAGE_RECORDED = {
    "single_default": {
        "model": "voyage-4-lite",
        "input": QUERY[0],
        "output_dimension": DIMENSIONS,
        "output_dtype": "float",
        "truncation": False,
    },
    "single_query": {
        "model": "voyage-4-lite",
        "input": QUERY[0],
        "input_type": "query",
        "output_dimension": DIMENSIONS,
        "output_dtype": "float",
        "truncation": False,
    },
    "batch_document": {
        "model": "voyage-4-lite",
        "input": DOCUMENTS,
        "input_type": "document",
        "output_dimension": DIMENSIONS,
        "output_dtype": "float",
        "truncation": False,
    },
    "batch_base64": {
        "model": "voyage-4-lite",
        "input": DOCUMENTS,
        "input_type": "document",
        "output_dimension": DIMENSIONS,
        "output_dtype": "float",
        "encoding_format": "base64",
        "truncation": False,
    },
    "model_not_found": {
        "model": "molto-invalid-embedding-model",
        "input": "Hello",
        "output_dtype": "float",
    },
    "invalid_api_key": {"model": "voyage-4-lite", "input": "Hello", "output_dtype": "float"},
    "context_length_exceeded": {
        "model": "voyage-2",  # 4,000 tokens
        "input": " ".join(["Hello"] * 4500),
        "output_dtype": "float",
        "truncation": False,
    },
}


def api_key(name: str | None) -> str:
    if name is None:  # Self-hosted engines take the non-secret placeholder.
        return DUMMY_KEY
    key = getattr(ENV_CONFIG, name.lower()).get_secret_value()
    if not key:
        sys.exit(f"{name} is not set in the environment or .env.")
    return key


def port_in_use(port: int) -> bool:
    with socket.socket() as sock:
        return sock.connect_ex(("127.0.0.1", port)) == 0


def wait_for_proxy(proxy: subprocess.Popen, port: int, timeout: float = 30) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        # A proxy that failed to start must stop the run. Otherwise a request with
        # a real key could reach another process that listens on the same port.
        if proxy.poll() is not None:
            raise RuntimeError(f"Recorder proxy exited before it listened on port {port}.")
        if port_in_use(port):
            return
        time.sleep(0.2)
    raise TimeoutError(f"Recorder proxy did not start on port {port}.")


def wait_for_recording(incoming: Path, timeout: float = 30) -> Path:
    """Return the one recording in `incoming`, which the proxy saves after a stream has ended."""
    deadline = time.monotonic() + timeout
    while not (recordings := list(incoming.glob("*.yaml"))):
        if time.monotonic() >= deadline:
            raise TimeoutError(f"The proxy did not save a recording within {timeout} seconds.")
        time.sleep(0.05)
    (recording,) = recordings
    return recording


def record_provider(
    *,
    target: str,
    port: int,
    output_dir: Path,
    calls: dict[Path, Callable[[str], object]],
    secret: str,
) -> None:
    """Run one proxy for `target` and move each new recording to its path under `output_dir`."""
    if port_in_use(port):
        raise RuntimeError(f"Port {port} is already in use. Choose another with --port.")
    incoming = Path(tempfile.mkdtemp(prefix=".incoming-", dir=output_dir))
    proxy = subprocess.Popen(
        [
            sys.executable,
            "scripts/recorder_proxy.py",
            *("--target", target),
            *("--output-dir", str(incoming)),
            *("--host", "127.0.0.1"),
            *("--port", str(port)),
        ]
    )
    try:
        wait_for_proxy(proxy, port)
        for path, call in calls.items():
            try:
                call(f"http://127.0.0.1:{port}")
            except Exception as error:  # The proxy also saves a failed exchange.
                print(f"{path}: {type(error).__name__}")
            recording = wait_for_recording(incoming)
            raw = recording.read_bytes()
            # An explicit check, because `python -O` removes assertions.
            if secret.encode() in raw:
                raise RuntimeError(f"{path}: the recording contains the API key.")
            status = yaml.safe_load(raw)["response"]["status_code"]
            destination = output_dir / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            # A move keeps the recorded bytes unchanged.
            shutil.move(recording, destination)
            print(f"{path}: {status}")
    finally:
        proxy.terminate()
        proxy.wait(timeout=30)
        shutil.rmtree(incoming)


def post(path: str, key: str, body: dict) -> Callable[[str], object]:
    """Send `body` unchanged. A key is not sent for the `invalid_api_key` scenarios."""
    return lambda base: httpx.post(
        f"{base}{path}", json=body, headers={"authorization": f"Bearer {key}"}, timeout=60
    )


def paced(call: Callable[[str], object]) -> Callable[[str], object]:
    def wait_then_call(base: str) -> object:
        time.sleep(VOYAGE_PACING_SECONDS)
        return call(base)

    return wait_then_call


# Each request in these scenarios is meant to fail, so its cassettes go under `errors/`.
ERROR_SCENARIOS = {
    "invalid_api_key",
    "model_not_found",
    "context_length_exceeded",
    "invalid_dimensions",
}


def recorded_path(name: str, filename: str) -> Path:
    """The cassette path of a `recorded` set scenario: under `errors/` or `recorded/`."""
    return Path("errors" if name in ERROR_SCENARIOS else "recorded", name, filename)


def sdk_create(key: str, arguments: dict) -> Callable[[str], object]:
    from openai import OpenAI

    return lambda base: OpenAI(
        api_key=key, base_url=f"{base}/v1", max_retries=0
    ).embeddings.create(**arguments)


def matched_sdk_calls(provider: str, model: str, key: str) -> dict[Path, Callable[[str], object]]:
    """Send each matched scenario as an OpenAI Embeddings request for `model`."""
    return {
        Path("matched", name, f"{provider}-embeddings.yaml"): sdk_create(
            key,
            {
                "model": model,
                "input": texts,
                "dimensions": DIMENSIONS,
                "encoding_format": encoding,
            },
        )
        for name, (texts, encoding, _, _) in SCENARIOS.items()
    }


def openai_calls(sets: list[str], key: str) -> dict[Path, Callable[[str], object]]:
    calls = {}
    if "matched" in sets:
        calls.update(matched_sdk_calls("openai", "text-embedding-3-small", key))
    if "recorded" in sets:
        for name, arguments in OPENAI_RECORDED.items():
            calls[recorded_path(name, "openai-embeddings.yaml")] = sdk_create(key, arguments)
    return calls


def engine_calls(provider: str) -> Callable[[list[str], str], dict[Path, Callable[[str], object]]]:
    def calls(sets: list[str], key: str) -> dict[Path, Callable[[str], object]]:
        return matched_sdk_calls(provider, ENGINE_MODEL, key) if "matched" in sets else {}

    return calls


def cohere_calls(sets: list[str], key: str) -> dict[Path, Callable[[str], object]]:
    calls = {}
    if "matched" in sets:
        import cohere

        def embed(texts, encoding, input_type):
            return lambda base: cohere.ClientV2(api_key=key, base_url=base).embed(
                texts=texts,
                model="embed-v4.0",
                input_type=input_type,
                embedding_types=[encoding],
                output_dimension=DIMENSIONS,
                truncate="NONE",
                request_options={"max_retries": 0},
            )

        for name, (texts, encoding, input_type, _) in SCENARIOS.items():
            calls[Path("matched", name, "cohere-cohere_embed.yaml")] = embed(
                texts, encoding, input_type
            )
    if "recorded" in sets:
        for name, body in COHERE_RECORDED.items():
            calls[recorded_path(name, "cohere-cohere_embed.yaml")] = post(
                "/v2/embed", PLACEHOLDER_KEY if name == "invalid_api_key" else key, body
            )
    return calls


def voyage_calls(sets: list[str], key: str) -> dict[Path, Callable[[str], object]]:
    calls = {}
    if "matched" in sets:
        import voyageai

        def embed(texts, input_type):
            return lambda base: voyageai.Client(
                api_key=key, base_url=f"{base}/v1", max_retries=0
            ).embed(
                texts,
                model="voyage-4-lite",
                input_type=input_type,
                truncation=False,
                output_dtype="float",
                output_dimension=DIMENSIONS,
            )

        # The Voyage SDK always requests base64 on the wire and decodes it locally,
        # so it can only produce the base64 scenarios.
        for name, (texts, encoding, _, input_type) in SCENARIOS.items():
            if encoding == "base64":
                calls[Path("matched", name, "voyageai-voyage_embeddings.yaml")] = paced(
                    embed(texts, input_type)
                )
    if "recorded" in sets:
        for name, body in VOYAGE_RECORDED.items():
            calls[recorded_path(name, "voyageai-voyage_embeddings.yaml")] = paced(
                post("/v1/embeddings", PLACEHOLDER_KEY if name == "invalid_api_key" else key, body)
            )
    return calls


PROVIDERS = {
    "openai": ("https://api.openai.com", "OPENAI_API_KEY", openai_calls),
    "cohere": ("https://api.cohere.com", "COHERE_API_KEY", cohere_calls),
    "voyageai": ("https://api.voyageai.com", "VOYAGE_API_KEY", voyage_calls),
    # The engine targets come from `--infinity-url` and `--vllm-url`.
    "infinity": (None, None, engine_calls("infinity")),
    "vllm": (None, None, engine_calls("vllm")),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--providers", nargs="+", choices=list(PROVIDERS), default=list(PROVIDERS))
    parser.add_argument(
        "--sets", nargs="+", choices=["matched", "recorded"], default=["matched", "recorded"]
    )
    parser.add_argument("--infinity-url", default="http://127.0.0.1:7997")
    parser.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    engine_urls = {"infinity": args.infinity_url, "vllm": args.vllm_url}

    for offset, (provider, (target, key_name, calls)) in enumerate(PROVIDERS.items()):
        if provider not in args.providers:
            continue
        key = api_key(key_name)
        record_provider(
            target=target or engine_urls[provider],
            port=args.port + offset,
            output_dir=args.output_dir,
            calls=calls(args.sets, key),
            secret=key,
        )


if __name__ == "__main__":
    main()
