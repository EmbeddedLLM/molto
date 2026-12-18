from pathlib import Path

import pytest

from molto.utils.io import dump_yaml, read_yaml
from scripts.match_rerank_cassettes import main, match_rerank_cassette

MATCHED = Path(__file__).parent / "cassettes" / "rerank" / "matched"
COHERE = "cohere-rerank.yaml"
VLLM = "vllm-rerank.yaml"
VOYAGE = "voyageai-voyage_rerank.yaml"
INFINITY = "infinity-infinity_rerank.yaml"
PAIRS = [
    (path, path.parent / COHERE)
    for path in sorted(MATCHED.glob("*/*.yaml"))
    if path.name != COHERE
]


@pytest.mark.parametrize("path,cohere_path", PAIRS, ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_committed_matched_rerank_cassettes_are_aligned(path, cohere_path):
    """Ensures every committed provider fixture already matches its Cohere reference."""
    cassette = read_yaml(str(path))
    assert match_rerank_cassette(cassette, read_yaml(str(cohere_path))) == cassette


def test_match_rerank_cassette_cli_restores_aligned_values(tmp_path):
    """Ensures the CLI restores Cohere's order and scores and keeps vLLM's echoed documents."""
    scenario = MATCHED / "default"
    raw = read_yaml(str(scenario / VLLM))
    results = raw["response"]["body"]["results"]
    results.reverse()
    results[0]["relevance_score"] = 0.5
    source = tmp_path / "raw.yaml"
    output = tmp_path / "matched.yaml"
    dump_yaml(raw, str(source), sort_keys=True)
    assert main([str(source), str(scenario / COHERE), "--output", str(output)]) == 0
    assert read_yaml(str(output)) == read_yaml(str(scenario / VLLM))


@pytest.mark.parametrize(
    "scenario,filename,field,value",
    [
        ("default", VLLM, "query", "A different query?"),
        ("default", VLLM, "documents", ["A different document."] * 4),
        ("default", INFINITY, "texts", ["A different document."] * 4),
        ("default", VLLM, "top_n", 2),
        ("top_n", VOYAGE, "top_k", 3),
    ],
)
def test_match_rerank_cassette_rejects_non_equivalent_requests(scenario, filename, field, value):
    """Asserts that a pair with a different query, documents, or top-N limit is never aligned."""
    cassette = read_yaml(str(MATCHED / scenario / filename))
    cassette["request"]["body"][field] = value
    with pytest.raises(ValueError, match="differ"):
        match_rerank_cassette(cassette, read_yaml(str(MATCHED / scenario / COHERE)))


def test_match_rerank_cassette_rejects_different_indices():
    """Asserts that a ranking is not copied onto results for a different set of documents."""
    cassette = read_yaml(str(MATCHED / "default" / INFINITY))
    cassette["response"]["body"].pop()
    with pytest.raises(ValueError, match="indices differ"):
        match_rerank_cassette(cassette, read_yaml(str(MATCHED / "default" / COHERE)))
