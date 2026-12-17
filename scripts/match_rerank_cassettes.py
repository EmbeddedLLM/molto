#!/usr/bin/env python3
"""Align a vLLM, VoyageAI, Jina AI, or Infinity rerank cassette with its Cohere counterpart.

The Cohere cassette is canonical. Independently trained rerankers never rank the documents
identically or return the same scores, so this script copies Cohere's ranking into the
provider's results: their order by document index, and each result's score.
Every other field stays as recorded, including the requested model, token usage,
response IDs, and per-result extensions such as vLLM's echoed `document`.

The pair must already describe the same request: the same query, the same documents
in the same order, and the same top-N limit. A mismatch is rejected,
because copying a ranking between different requests would hide a translation error.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any

from molto.utils.io import dump_yaml, read_yaml


def _check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def match_rerank_cassette(cassette: dict[str, Any], cohere: dict[str, Any]) -> dict[str, Any]:
    """Return `cassette` with its result order and scores aligned to `cohere`."""
    reference_request = cohere["request"]["body"]
    reference = cohere["response"]["body"]["results"]
    _check(cohere["response"]["status_code"] == 200, "The Cohere cassette must succeed.")
    _check(cassette["response"]["status_code"] == 200, "The aligned cassette must succeed.")

    matched = deepcopy(cassette)
    request = matched["request"]["body"]
    body = matched["response"]["body"]
    # Infinity sends `texts` and answers with a bare list of `score` items.
    # Voyage sends `top_k` and answers with `data`. The others follow Cohere's field names.
    _check(request["query"] == reference_request["query"], "The query differs.")
    _check(
        request.get("documents", request.get("texts")) == reference_request["documents"],
        "The documents differ.",
    )
    _check(
        request.get("top_n", request.get("top_k")) == reference_request.get("top_n"),
        "The top-N limit differs.",
    )
    if isinstance(body, list):
        results, score = body, "score"
    else:
        results, score = body["data" if "data" in body else "results"], "relevance_score"
    by_index = {item["index"]: item for item in results}
    _check(
        len(by_index) == len(results) == len(reference)
        and by_index.keys() == {item["index"] for item in reference},
        "The ranked document indices differ.",
    )
    results[:] = [
        {**by_index[item["index"]], score: item["relevance_score"]} for item in reference
    ]
    return matched


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("cassette", type=Path, help="vLLM, Voyage, Jina, or Infinity cassette.")
    parser.add_argument("cohere_cassette", type=Path, help="Canonical Cohere cassette.")
    parser.add_argument("--output", type=Path, help="Write to a different YAML file.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    matched = match_rerank_cassette(
        read_yaml(str(args.cassette)), read_yaml(str(args.cohere_cassette))
    )
    dump_yaml(matched, str(args.output or args.cassette), sort_keys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
