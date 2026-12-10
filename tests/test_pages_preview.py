"""Tests for scripts/pages_preview.py."""

from __future__ import annotations

import pathlib
import subprocess
from typing import Any

import pytest

from scripts.pages_preview import MARKER, build_site, collect_sources, comment_previews


def test_collect_sources_filters_out_forks_and_deleted_forks() -> None:
    """Ensures only same-repository open PRs are selected and deleted forks do not crash."""
    main_sha = "a" * 40
    same_repo_sha = "b" * 40
    fork_sha = "c" * 40
    deleted_fork_sha = "d" * 40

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
                {
                    "number": 12,
                    "head": {"sha": deleted_fork_sha, "repo": None},
                },
            ]
        raise AssertionError(f"Unexpected API call: {endpoint}")

    sources = collect_sources(fake_api, "EmbeddedLLM/molto")
    assert sources == {
        "main": main_sha,
        "previews": [{"number": 10, "sha": same_repo_sha}],
    }


def test_build_site_isolates_failed_previews_and_skips_missing_mkdocs(
    tmp_path: pathlib.Path,
) -> None:
    """Asserts that one broken PR preview does not block main or healthy PR previews."""
    output = tmp_path / "_site"
    stale_dir = output / "pr-preview" / "99"
    stale_dir.mkdir(parents=True)
    (stale_dir / "index.html").write_text("stale", encoding="utf-8")

    main_sha = "1" * 40
    pr_broken = "2" * 40
    pr_healthy = "3" * 40
    pr_without_docs = "4" * 40

    def fake_builder(repo: pathlib.Path, sha: str, dest: pathlib.Path) -> bool:
        if sha == pr_broken:
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "partial.html").write_text("partial", encoding="utf-8")
            raise subprocess.CalledProcessError(1, ["mkdocs", "build", "--strict"])
        if sha == pr_healthy:
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "index.html").write_text(f"built:{sha}", encoding="utf-8")
            return True
        return False

    result = build_site(
        tmp_path,
        output,
        {
            "main": main_sha,
            "previews": [
                {"number": 11, "sha": pr_broken},
                {"number": 12, "sha": pr_healthy},
                {"number": 13, "sha": pr_without_docs},
            ],
        },
        builder=fake_builder,
    )

    assert result == {
        "deployed": [{"number": 12, "sha": pr_healthy}],
        "failed": [{"number": 11, "sha": pr_broken}],
        "skipped": [{"number": 13, "sha": pr_without_docs}],
    }
    assert not stale_dir.exists()
    assert not (output / "pr-preview" / "11").exists()
    assert (output / "index.html").is_file()
    assert (output / "pr-preview" / "12" / "index.html").read_text(encoding="utf-8") == (
        f"built:{pr_healthy}"
    )
    assert not (output / "pr-preview" / "13").exists()


def test_build_site_keeps_main_failure_fatal(tmp_path: pathlib.Path) -> None:
    """Asserts that a strict MkDocs build failure on main aborts the deployment."""
    main_sha = "1" * 40

    def failing_main(repo: pathlib.Path, sha: str, dest: pathlib.Path) -> bool:
        raise subprocess.CalledProcessError(1, ["mkdocs", "build", "--strict"])

    with pytest.raises(subprocess.CalledProcessError):
        build_site(tmp_path, tmp_path / "_site", {"main": main_sha, "previews": []}, failing_main)


def test_comment_previews_reconciles_deployed_failed_skipped_and_closed() -> None:
    """Ensures preview comments are created and updated for deployed, failed, skipped, and closed PRs."""
    calls: list[tuple[str, str, dict[str, Any] | None]] = []
    sha_deployed = "a" * 40
    sha_failed = "b" * 40
    sha_skipped = "c" * 40

    def fake_api(endpoint: str, method: str = "GET", body: dict[str, Any] | None = None) -> Any:
        calls.append((method, endpoint, body))
        if method == "GET" and endpoint.startswith("/repos/EmbeddedLLM/molto/issues/1/comments"):
            return []
        if method == "GET" and endpoint.startswith("/repos/EmbeddedLLM/molto/issues/2/comments"):
            return [
                {
                    "id": 200,
                    "user": {"login": "github-actions[bot]"},
                    "body": f"{MARKER}\nold preview",
                }
            ]
        if method == "GET" and endpoint.startswith("/repos/EmbeddedLLM/molto/issues/3/comments"):
            return [
                {
                    "id": 300,
                    "user": {"login": "github-actions[bot]"},
                    "body": f"{MARKER}\nold preview",
                }
            ]
        if method == "GET" and endpoint.startswith("/repos/EmbeddedLLM/molto/issues/4/comments"):
            return [
                {
                    "id": 400,
                    "user": {"login": "github-actions[bot]"},
                    "body": f"{MARKER}\nold preview",
                }
            ]
        if method == "GET" and endpoint.startswith("/repos/EmbeddedLLM/molto/pulls?state=closed"):
            return [
                {
                    "number": 4,
                    "head": {"repo": {"full_name": "EmbeddedLLM/molto"}},
                },
                {
                    "number": 5,
                    "head": {"repo": None},
                },
            ]
        return {}

    comment_previews(
        fake_api,
        "EmbeddedLLM/molto",
        "https://embeddedllm.github.io/molto/",
        deployed=[{"number": 1, "sha": sha_deployed}],
        failed=[{"number": 2, "sha": sha_failed}],
        skipped=[{"number": 3, "sha": sha_skipped}],
    )

    writes = [(m, ep, b) for m, ep, b in calls if m in {"POST", "PATCH"}]
    assert len(writes) == 4

    assert writes[0][0] == "POST"
    assert writes[0][1] == "/repos/EmbeddedLLM/molto/issues/1/comments"
    assert "https://embeddedllm.github.io/molto/pr-preview/1/" in writes[0][2]["body"]

    assert writes[1][0] == "PATCH"
    assert writes[1][1] == "/repos/EmbeddedLLM/molto/issues/comments/200"
    assert "failed to build" in writes[1][2]["body"]

    assert writes[2][0] == "PATCH"
    assert writes[2][1] == "/repos/EmbeddedLLM/molto/issues/comments/300"
    assert "no longer deployed" in writes[2][2]["body"]

    assert writes[3][0] == "PATCH"
    assert writes[3][1] == "/repos/EmbeddedLLM/molto/issues/comments/400"
    assert "removed after this pull request closed" in writes[3][2]["body"]
