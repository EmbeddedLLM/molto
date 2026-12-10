"""Tests for scripts/check_markdown_links.py."""

from __future__ import annotations

import pathlib

from scripts.check_markdown_links import check_files, collect_anchors, slugify_heading


def test_slugify_heading_matches_github_anchors() -> None:
    """Ensures heading slugification strips inline formatting and punctuation like GitHub."""
    assert slugify_heading("Prompt caching") == "prompt-caching"
    assert slugify_heading("Limits, errors, and lifecycle") == "limits-errors-and-lifecycle"
    assert slugify_heading("`Molto.embeddings()` contract") == "moltoembeddings-contract"
    assert slugify_heading("See [Errors](errors.md)") == "see-errors"


def test_collect_anchors_deduplicates_repeated_headings(tmp_path: pathlib.Path) -> None:
    """Asserts that repeated headings receive GitHub-style numeric suffixes and ignore fences."""
    doc = tmp_path / "doc.md"
    doc.write_text(
        "# Title\n\n## Overview\n\n```markdown\n## Ignored heading\n```\n\n## Overview\n",
        encoding="utf-8",
    )

    assert collect_anchors(doc) == {"title", "overview", "overview-1"}


def test_check_files_accepts_valid_links_and_ignores_code(tmp_path: pathlib.Path) -> None:
    """Ensures valid relative, repo-root, anchor, external, and code-span links pass."""
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    target = docs_dir / "target.md"
    target.write_text("# Target\n\n## Details\n", encoding="utf-8")

    source = docs_dir / "source.md"
    source.write_text(
        "# Source\n\n"
        "See [target](target.md#details), [root](/docs/target.md#details), "
        "[self](#source), and [web](https://example.com).\n"
        "Inline `[broken](missing.md)` is ignored.\n\n"
        "```markdown\n"
        "[fenced](also-missing.md)\n"
        "```\n",
        encoding="utf-8",
    )

    assert check_files([source, target], tmp_path) == []


def test_check_files_reports_broken_paths_and_anchors(tmp_path: pathlib.Path) -> None:
    """Asserts that missing relative files and nonexistent heading anchors are reported."""
    target = tmp_path / "target.md"
    target.write_text("# Target\n", encoding="utf-8")

    source = tmp_path / "source.md"
    source.write_text(
        "# Source\n\n"
        "Bad file: [missing](does-not-exist.md)\n"
        "Bad anchor: [wrong](target.md#no-such-heading)\n"
        "Bad local anchor: [local](#missing-local)\n",
        encoding="utf-8",
    )

    errors = check_files([source], tmp_path)
    assert errors == [
        "source.md:3: broken path 'does-not-exist.md'",
        "source.md:4: broken anchor 'target.md#no-such-heading'",
        "source.md:5: broken anchor '#missing-local'",
    ]
