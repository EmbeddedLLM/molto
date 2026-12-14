"""MkDocs hook that rewrites relative links escaping `docs/` to GitHub blob URLs."""

from __future__ import annotations

import os
import pathlib
import re

EXTERNAL_SCHEMES = ("http://", "https://", "mailto:", "data:")
FENCE_RE = re.compile(r"^\s*(```|~~~)")
# Match standalone inline code spans first so links inside code are skipped,
# while allowing inline code inside a link label such as [`foo`](../bar.py).
TOKEN_RE = re.compile(r"`[^`]*`|(\[(?:`[^`]*`|[^\]])*\]\()([^)]+)(\))")


def _rewrite_line(
    line: str,
    source_path: pathlib.Path,
    docs_dir: pathlib.Path,
    repo_root: pathlib.Path,
    repo_url: str,
    repo_ref: str,
) -> str:
    def replace(match: re.Match[str]) -> str:
        prefix, raw_target, suffix = match.groups()
        if prefix is None:
            return match.group(0)

        target = raw_target.strip()
        if not target or target.startswith("#") or target.startswith(EXTERNAL_SCHEMES):
            return match.group(0)

        path_part, sep, anchor_part = target.partition("#")
        resolved = (source_path.parent / path_part).resolve()

        # Leave links inside `docs/` alone so MkDocs validates and resolves them strictly.
        if resolved.is_relative_to(docs_dir):
            return match.group(0)
        if not resolved.is_relative_to(repo_root) or not resolved.exists():
            return match.group(0)

        rel_repo = resolved.relative_to(repo_root).as_posix()
        github_url = f"{repo_url.rstrip('/')}/blob/{repo_ref}/{rel_repo}{sep}{anchor_part}"
        return f"{prefix}{github_url}{suffix}"

    return TOKEN_RE.sub(replace, line)


def on_page_markdown(markdown: str, page, config, files) -> str:
    """Rewrite relative links pointing outside `docs_dir` into GitHub URLs."""
    repo_url = config.get("repo_url")
    if not repo_url:
        return markdown

    docs_dir = pathlib.Path(config["docs_dir"]).resolve()
    repo_root = docs_dir.parent
    source_path = (docs_dir / page.file.src_path).resolve()
    repo_ref = os.environ.get("MKDOCS_REPO_REF", "main").strip() or "main"

    in_fence = False
    output: list[str] = []
    for line in markdown.splitlines(keepends=True):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            output.append(line)
            continue
        if in_fence:
            output.append(line)
            continue
        output.append(_rewrite_line(line, source_path, docs_dir, repo_root, repo_url, repo_ref))
    return "".join(output)
