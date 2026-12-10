"""Verify relative file links and heading anchors in Markdown files."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

FENCE_RE = re.compile(r"^\s*(```|~~~)")
HEADING_RE = re.compile(r"^#{1,6}\s+(.*?)\s*#*\s*$")
INLINE_CODE_RE = re.compile(r"`[^`]*`")
INLINE_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
REF_LINK_RE = re.compile(r"^\s*\[[^\]]+\]:\s*(\S+)")
EXTERNAL_SCHEMES = ("http://", "https://", "mailto:", "data:")


def slugify_heading(heading: str) -> str:
    """Convert a Markdown heading into a GitHub-style anchor slug."""
    # Strip Markdown link syntax `[text](url)` down to `text`.
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", heading.strip())
    text = text.replace("`", "").lower()
    text = re.sub(r"[^\w\s-]", "", text)
    return text.replace(" ", "-")


def collect_anchors(path: pathlib.Path) -> set[str]:
    """Collect all GitHub-style heading anchors from a Markdown file."""
    anchors: set[str] = set()
    counts: dict[str, int] = {}
    in_fence = False

    for line in path.read_text(encoding="utf-8").splitlines():
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = HEADING_RE.match(line)
        if not match:
            continue
        base = slugify_heading(match.group(1))
        count = counts.get(base, 0)
        counts[base] = count + 1
        anchors.add(base if count == 0 else f"{base}-{count}")

    return anchors


def extract_target(raw: str) -> str:
    """Strip angle brackets and optional link titles from a Markdown link target."""
    target = raw.strip()
    if target.startswith("<") and ">" in target:
        return target[1 : target.index(">")].strip()
    return target.split()[0] if target else ""


def iter_link_targets(path: pathlib.Path) -> list[tuple[int, str]]:
    """Return `(line_number, target)` pairs for all links in a Markdown file."""
    targets: list[tuple[int, str]] = []
    in_fence = False

    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if FENCE_RE.match(line):
            in_fence = not in_fence
            continue
        if in_fence:
            continue

        ref_match = REF_LINK_RE.match(line)
        if ref_match:
            targets.append((lineno, extract_target(ref_match.group(1))))
            continue

        cleaned = INLINE_CODE_RE.sub("", line)
        for match in INLINE_LINK_RE.finditer(cleaned):
            target = extract_target(match.group(1))
            if target:
                targets.append((lineno, target))

    return targets


def check_files(files: list[pathlib.Path], repo_root: pathlib.Path) -> list[str]:
    """Validate all relative file paths and `#anchor` targets in `files`."""
    anchors_cache: dict[pathlib.Path, set[str]] = {}
    errors: list[str] = []

    for md_file in files:
        resolved_source = md_file.resolve()
        try:
            display_source = resolved_source.relative_to(repo_root)
        except ValueError:
            display_source = md_file

        for lineno, target in iter_link_targets(resolved_source):
            if target.startswith(EXTERNAL_SCHEMES):
                continue

            if target.startswith("#"):
                target_file = resolved_source
                anchor: str | None = target[1:]
            else:
                path_part, _, anchor_part = target.partition("#")
                if path_part.startswith("/"):
                    target_file = (repo_root / path_part.lstrip("/")).resolve()
                else:
                    target_file = (resolved_source.parent / path_part).resolve()
                anchor = anchor_part or None

            if not target_file.exists():
                errors.append(f"{display_source}:{lineno}: broken path '{target}'")
                continue

            if anchor and target_file.suffix.lower() == ".md":
                if target_file not in anchors_cache:
                    anchors_cache[target_file] = collect_anchors(target_file)
                if anchor not in anchors_cache[target_file]:
                    errors.append(f"{display_source}:{lineno}: broken anchor '{target}'")

    return errors


def tracked_markdown_files(repo_root: pathlib.Path) -> list[pathlib.Path]:
    """Return tracked Markdown files using `git ls-files`."""
    result = subprocess.run(
        ["git", "ls-files", "*.md"],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return [repo_root / line for line in result.stdout.splitlines() if line]


def main(argv: list[str]) -> int:
    repo_root = pathlib.Path.cwd().resolve()
    files = [pathlib.Path(arg) for arg in argv] if argv else tracked_markdown_files(repo_root)
    errors = check_files(files, repo_root)
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        return 1
    print(f"Verified relative Markdown links in {len(files)} files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
