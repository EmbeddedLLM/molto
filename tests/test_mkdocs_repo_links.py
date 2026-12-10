"""Tests for scripts/mkdocs_repo_links.py."""

from __future__ import annotations

import pathlib
from types import SimpleNamespace

import pytest

from scripts.mkdocs_repo_links import on_page_markdown


def test_on_page_markdown_rewrites_links_escaping_docs_dir(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ensures links escaping docs_dir use MKDOCS_REPO_REF while docs links stay relative."""
    monkeypatch.setenv("MKDOCS_REPO_REF", "abc1234")
    docs_dir = tmp_path / "docs"
    proto_dir = docs_dir / "conversational" / "protocols"
    proto_dir.mkdir(parents=True)
    (docs_dir / "errors.md").write_text("# Errors\n", encoding="utf-8")

    src_file = tmp_path / "python" / "molto" / "core.py"
    src_file.parent.mkdir(parents=True)
    src_file.write_text("# core\n", encoding="utf-8")

    arch_file = tmp_path / "python" / "ARCHITECTURE.md"
    arch_file.write_text("# Arch\n", encoding="utf-8")

    page = SimpleNamespace(
        file=SimpleNamespace(src_path="conversational/protocols/openai-responses.md")
    )
    config = {
        "docs_dir": str(docs_dir),
        "repo_url": "https://github.com/EmbeddedLLM/molto",
    }

    markdown = (
        "Internal: [errors](../../errors.md#http-errors)\n"
        "Outside: [arch](../../../python/ARCHITECTURE.md#current-scope)\n"
        "Code label: [`Molto.messages()`](../../../python/molto/core.py)\n"
        "Inline code: `[skip](../../../python/ARCHITECTURE.md)`\n"
        "Missing: [broken](../../../python/missing.md)\n"
        "```markdown\n"
        "[fenced](../../../python/ARCHITECTURE.md)\n"
        "```\n"
    )

    result = on_page_markdown(markdown, page, config, files=None)

    assert result == (
        "Internal: [errors](../../errors.md#http-errors)\n"
        "Outside: [arch](https://github.com/EmbeddedLLM/molto/blob/abc1234/python/ARCHITECTURE.md#current-scope)\n"
        "Code label: [`Molto.messages()`](https://github.com/EmbeddedLLM/molto/blob/abc1234/python/molto/core.py)\n"
        "Inline code: `[skip](../../../python/ARCHITECTURE.md)`\n"
        "Missing: [broken](../../../python/missing.md)\n"
        "```markdown\n"
        "[fenced](../../../python/ARCHITECTURE.md)\n"
        "```\n"
    )
