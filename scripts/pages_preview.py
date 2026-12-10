"""Build and deploy GitHub Pages docs for `main` plus per-PR previews."""

from __future__ import annotations

import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from typing import Any, Callable

MARKER = "<!-- pages-pr-preview -->"
SHA_RE = re.compile(r"^[a-f0-9]{40}$")
ApiFn = Callable[[str, str, dict[str, Any] | None], Any]
BuildFn = Callable[[pathlib.Path, str, pathlib.Path], bool]


def _git(repo: pathlib.Path, args: list[str]) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout


def _is_same_repo_pull(pull: dict[str, Any], repository: str) -> bool:
    head_repo = (pull.get("head") or {}).get("repo") or {}
    return head_repo.get("full_name") == repository


def github_api(
    endpoint: str,
    method: str = "GET",
    body: dict[str, Any] | None = None,
) -> Any:
    """Call the GitHub REST API using `GITHUB_TOKEN`."""
    token = os.environ["GITHUB_TOKEN"]
    data = json.dumps(body).encode("utf-8") if body is not None else None
    request = urllib.request.Request(
        f"https://api.github.com{endpoint}",
        data=data,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(request) as response:
            raw = response.read().decode("utf-8")
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"GitHub API {method} {endpoint}: {exc.code} {detail}") from exc


def list_paginated(api: ApiFn, endpoint: str) -> list[dict[str, Any]]:
    """Fetch all pages from a GitHub REST list endpoint."""
    items: list[dict[str, Any]] = []
    sep = "&" if "?" in endpoint else "?"
    page = 1
    while True:
        batch = api(f"{endpoint}{sep}per_page=100&page={page}", "GET", None)
        items.extend(batch)
        if len(batch) < 100:
            return items
        page += 1


def collect_sources(api: ApiFn, repository: str) -> dict[str, Any]:
    """Return `main` HEAD SHA and open same-repository pull requests."""
    main_ref = api(f"/repos/{repository}/git/ref/heads/main", "GET", None)
    pulls = list_paginated(api, f"/repos/{repository}/pulls?state=open")
    previews = [
        {"number": pull["number"], "sha": pull["head"]["sha"]}
        for pull in pulls
        if _is_same_repo_pull(pull, repository)
    ]
    return {"main": main_ref["object"]["sha"], "previews": previews}


def build_mkdocs_commit(repo: pathlib.Path, sha: str, destination: pathlib.Path) -> bool:
    """Build MkDocs docs from a commit into `destination`; return False if no `mkdocs.yml`."""
    if not SHA_RE.match(sha):
        raise ValueError(f"Invalid source commit: {sha}")

    with tempfile.TemporaryDirectory(prefix="molto-pages-") as tmp_dir:
        worktree = pathlib.Path(tmp_dir) / "src"
        _git(repo, ["worktree", "add", "--detach", str(worktree), sha])
        try:
            if not (worktree / "mkdocs.yml").is_file():
                return False

            env = {
                **os.environ,
                "DEPLOY_DOCS": "true",
                "NO_MKDOCS_2_WARNING": "1",
                "MKDOCS_REPO_REF": sha,
            }
            mkdocs_cmd = shutil.which("mkdocs")
            cmd = (
                [mkdocs_cmd, "build", "--strict", "-d", str(destination)]
                if mkdocs_cmd
                else [
                    "uv",
                    "run",
                    "--extra",
                    "docs",
                    "mkdocs",
                    "build",
                    "--strict",
                    "-d",
                    str(destination),
                ]
            )
            subprocess.run(cmd, cwd=worktree, env=env, check=True)
            return True
        finally:
            subprocess.run(
                ["git", "worktree", "remove", "--force", str(worktree)],
                cwd=repo,
                check=False,
                capture_output=True,
            )


def build_site(
    repo: pathlib.Path,
    output: pathlib.Path,
    sources: dict[str, Any],
    builder: BuildFn = build_mkdocs_commit,
) -> dict[str, list[dict[str, Any]]]:
    """Build `main` and each open PR preview without letting one broken PR block deploys."""
    # Rebuild from current refs so closed PR previews disappear without a gh-pages branch.
    shutil.rmtree(output, ignore_errors=True)
    output.mkdir(parents=True, exist_ok=True)

    # A broken `main` build stays fatal; do not publish a broken primary site.
    main_built = builder(repo, sources["main"], output)
    if not main_built:
        (output / "index.html").write_text(
            "<!doctype html><title>Molto Documentation</title>"
            "<p>Main documentation site is not published yet.</p>\n",
            encoding="utf-8",
        )

    deployed: list[dict[str, Any]] = []
    failed: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []

    for preview in sources["previews"]:
        number = preview["number"]
        sha = preview["sha"]
        if not isinstance(number, int) or isinstance(number, bool) or number <= 0:
            raise ValueError(f"Invalid pull request number: {number!r}")
        preview_dir = output / "pr-preview" / str(number)
        try:
            built = builder(repo, sha, preview_dir)
        except subprocess.CalledProcessError as exc:
            shutil.rmtree(preview_dir, ignore_errors=True)
            print(
                f"Warning: PR #{number} ({sha[:8]}) docs build failed with exit code "
                f"{exc.returncode}; skipping preview.",
                file=sys.stderr,
            )
            failed.append({"number": number, "sha": sha})
            continue
        if built:
            deployed.append({"number": number, "sha": sha})
        else:
            skipped.append({"number": number, "sha": sha})

    return {"deployed": deployed, "failed": failed, "skipped": skipped}


def update_comment(
    api: ApiFn,
    repository: str,
    number: int,
    body: str,
    *,
    create: bool,
) -> None:
    """Create or update the bot's preview comment on pull request `number`."""
    comments = list_paginated(api, f"/repos/{repository}/issues/{number}/comments")
    existing = next(
        (
            comment
            for comment in comments
            if comment.get("user", {}).get("login") == "github-actions[bot]"
            and MARKER in (comment.get("body") or "")
        ),
        None,
    )
    if existing and existing.get("body") != body:
        api(f"/repos/{repository}/issues/comments/{existing['id']}", "PATCH", {"body": body})
    elif not existing and create:
        api(f"/repos/{repository}/issues/{number}/comments", "POST", {"body": body})


def comment_previews(
    api: ApiFn,
    repository: str,
    page_url: str,
    deployed: list[dict[str, Any]],
    failed: list[dict[str, Any]] | None = None,
    skipped: list[dict[str, Any]] | None = None,
) -> None:
    """Post preview links for deployed PRs and reconcile failed, skipped, and closed PRs."""
    base_url = page_url.rstrip("/")
    failed = failed or []
    skipped = skipped or []

    for preview in deployed:
        number = preview["number"]
        sha = preview["sha"]
        url = f"{base_url}/pr-preview/{number}/"
        body = (
            f"{MARKER}\n"
            f"[View the deployed documentation preview]({url})\n\n"
            f"Source commit: [{sha}](https://github.com/{repository}/commit/{sha}).\n\n"
            "This preview updates on new commits and is removed when the pull request closes."
        )
        update_comment(api, repository, number, body, create=True)

    for preview in failed:
        number = preview["number"]
        sha = preview["sha"]
        body = (
            f"{MARKER}\n"
            "Documentation preview failed to build and was not deployed.\n\n"
            f"Source commit: [{sha}](https://github.com/{repository}/commit/{sha})."
        )
        update_comment(api, repository, number, body, create=True)

    skipped_body = (
        f"{MARKER}\n"
        "Documentation preview is no longer deployed for this pull request (no `mkdocs.yml`)."
    )
    for preview in skipped:
        update_comment(api, repository, preview["number"], skipped_body, create=False)

    # Reconcile recently closed same-repo PRs without scanning every issue comment in the repo.
    removed = f"{MARKER}\nDocumentation preview removed after this pull request closed."
    active_numbers = {p["number"] for p in [*deployed, *failed, *skipped]}
    recent_closed = api(
        f"/repos/{repository}/pulls?state=closed&sort=updated&direction=desc&per_page=30",
        "GET",
        None,
    )
    for pull in recent_closed:
        number = pull["number"]
        if number in active_numbers or not _is_same_repo_pull(pull, repository):
            continue
        update_comment(api, repository, number, removed, create=False)


def main(argv: list[str]) -> int:
    if len(argv) != 1 or argv[0] not in {"build", "comment"}:
        print("Usage: pages_preview.py <build|comment>", file=sys.stderr)
        return 2

    repository = os.environ["GITHUB_REPOSITORY"]
    if argv[0] == "build":
        repo = pathlib.Path.cwd().resolve()
        sources = collect_sources(github_api, repository)
        commits = [sources["main"], *(preview["sha"] for preview in sources["previews"])]
        if not all(SHA_RE.match(sha) for sha in commits):
            raise ValueError("Invalid source commit")
        _git(repo, ["fetch", "--no-tags", "origin", *dict.fromkeys(commits)])
        result = build_site(repo, repo / "_site", sources)
        output_path = os.environ.get("GITHUB_OUTPUT")
        if output_path:
            with open(output_path, "a", encoding="utf-8") as handle:
                handle.write(f"previews={json.dumps(result['deployed'])}\n")
                handle.write(f"failed_previews={json.dumps(result['failed'])}\n")
                handle.write(f"skipped_previews={json.dumps(result['skipped'])}\n")
        print(
            f"Built docs for main {sources['main']}: "
            f"{len(result['deployed'])} deployed, "
            f"{len(result['failed'])} failed, "
            f"{len(result['skipped'])} skipped."
        )
        return 0

    deployed = json.loads(os.environ["DEPLOYED_PREVIEWS"])
    failed = json.loads(os.environ.get("FAILED_PREVIEWS", "[]"))
    skipped = json.loads(os.environ.get("SKIPPED_PREVIEWS", "[]"))
    comment_previews(github_api, repository, os.environ["PAGE_URL"], deployed, failed, skipped)

    trigger_pr = os.environ.get("TRIGGER_PR_NUMBER", "").strip()
    if trigger_pr and any(str(item["number"]) == trigger_pr for item in failed):
        print(f"Docs build failed for triggering PR #{trigger_pr}.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
