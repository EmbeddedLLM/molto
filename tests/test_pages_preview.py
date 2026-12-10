"""Tests for scripts/pages_preview.py."""

from __future__ import annotations

import pathlib
from typing import Any

from scripts.pages_preview import MARKER, build_site, collect_sources, comment_previews


def test_collect_sources_filters_out_fork_pull_requests() -> None:
    """Ensures only same-repository open pull requests are selected for Pages previews."""
    main_sha = "a" * 40
    same_repo_sha = "b" * 40
    fork_sha = "c" * 40

    def fake_api(endpoint: str, method: str = "GET", body: dict[str, Any] | None = None) -> Any:
        assert method == "GET"
        if endpoint == "/repos/EmbeddedLLM/molto/git/ref/heads/main":
            return {"object": {"sha": main_sha}}
        if endpoint.startswith("/repos/EmbeddedLLM/molto/pulls?state=open"):
            return [
                {
                    "number": 10,
                    "head": {"sha": same_repo_sha, "repo": {"full_name": "EmbeddedLLM/molto"}},
                },
                {
                    "number": 11,
                    "head": {"sha": fork_sha, "repo": {"full_name": "someone/molto"}},
                },
            ]
        raise AssertionError(f"Unexpected API call: {endpoint}")

    sources = collect_sources(fake_api, "EmbeddedLLM/molto")
    assert sources == {
        "main": main_sha,
        "previews": [{"number": 10, "sha": same_repo_sha}],
    }


def test_build_site_handles_missing_mkdocs_and_rebuilds_cleanly(tmp_path: pathlib.Path) -> None:
    """Asserts that stale previews are removed and commits without mkdocs.yml are skipped."""
    output = tmp_path / "_site"
    stale_dir = output / "pr-preview" / "99"
    stale_dir.mkdir(parents=True)
    (stale_dir / "index.html").write_text("stale", encoding="utf-8")

    main_sha = "1" * 40
    pr_with_docs = "2" * 40
    pr_without_docs = "3" * 40

    def fake_builder(repo: pathlib.Path, sha: str, dest: pathlib.Path) -> bool:
        if sha == pr_with_docs:
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "index.html").write_text(f"built:{sha}", encoding="utf-8")
            return True
        return False

    deployed = build_site(
        tmp_path,
        output,
        {
            "main": main_sha,
            "previews": [
                {"number": 12, "sha": pr_with_docs},
                {"number": 13, "sha": pr_without_docs},
            ],
        },
        builder=fake_builder,
    )

    assert deployed == [{"number": 12, "sha": pr_with_docs}]
    assert not stale_dir.exists()
    assert (output / "index.html").is_file()
    assert (output / "pr-preview" / "12" / "index.html").read_text(encoding="utf-8") == (
        f"built:{pr_with_docs}"
    )
    assert not (output / "pr-preview" / "13").exists()


def test_comment_previews_creates_updates_and_reconciles_closed_prs() -> None:
    """Ensures preview comments are created, updated in place, and marked removed on close."""
    calls: list[tuple[str, str, dict[str, Any] | None]] = []
    sha_open_new = "a" * 40
    sha_open_existing = "b" * 40

    def fake_api(endpoint: str, method: str = "GET", body: dict[str, Any] | None = None) -> Any:
        calls.append((method, endpoint, body))
        if method == "GET" and endpoint.startswith("/repos/EmbeddedLLM/molto/issues/1/comments"):
            return []
        if method == "GET" and endpoint.startswith("/repos/EmbeddedLLM/molto/issues/2/comments"):
            return [
                {
                    "id": 200,
                    "user": {"login": "github-actions[bot]"},
                    "body": f"{MARKER}\nold body",
                }
            ]
        if method == "GET" and endpoint.startswith("/repos/EmbeddedLLM/molto/issues/comments"):
            return [
                {
                    "id": 300,
                    "user": {"login": "github-actions[bot]"},
                    "body": f"{MARKER}\n[View the deployed documentation preview](old)",
                    "issue_url": "https://api.github.com/repos/EmbeddedLLM/molto/issues/3",
                }
            ]
        if method == "GET" and endpoint == "/repos/EmbeddedLLM/molto/pulls/3":
            return {"state": "closed", "head": {"repo": {"full_name": "EmbeddedLLM/molto"}}}
        return {}

    comment_previews(
        fake_api,
        "EmbeddedLLM/molto",
        "https://embeddedllm.github.io/molto/",
        [
            {"number": 1, "sha": sha_open_new},
            {"number": 2, "sha": sha_open_existing},
        ],
    )

    writes = [(m, ep, b) for m, ep, b in calls if m in {"POST", "PATCH"}]
    assert len(writes) == 3

    assert writes[0][0] == "POST"
    assert writes[0][1] == "/repos/EmbeddedLLM/molto/issues/1/comments"
    assert "https://embeddedllm.github.io/molto/pr-preview/1/" in writes[0][2]["body"]

    assert writes[1][0] == "PATCH"
    assert writes[1][1] == "/repos/EmbeddedLLM/molto/issues/comments/200"
    assert "https://embeddedllm.github.io/molto/pr-preview/2/" in writes[1][2]["body"]

    assert writes[2][0] == "PATCH"
    assert writes[2][1] == "/repos/EmbeddedLLM/molto/issues/comments/300"
    assert "removed after this pull request closed" in writes[2][2]["body"]
