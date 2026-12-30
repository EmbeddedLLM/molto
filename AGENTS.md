# Guide for AI agents

This `AGENTS.md` file provides comprehensive guidance for OpenAI Codex, Claude Code, and other AI agents working with this codebase.

When working on the Python Molto library, read `python/ARCHITECTURE.md` and `python/CONVENTIONS.md` before making changes.

The user's job as a senior software engineer is dependent on you implementing clean code with elegant architecture.

## Core Principles

- **No Laziness**: Find root causes. No temporary fixes. Senior developer standards.
- **Simplicity First**: Make every change as simple as possible. Only touch what's necessary. Impact minimal code. Over-complication leads to bugs.
  1. Always start with thorough understanding of the problem and motivation.
  2. Does this functionality need to exist? Challenge or skip it when it does not (YAGNI).
  3. Already in this codebase? Reuse or extend it; do not rewrite it.
  4. Does the standard library do it? Use it.
  5. Does the platform do it? Use it.
  6. Does an installed dependency do it? Use it.
  7. Can it be one line? Make it one line.
  8. Only then, implement the minimum that works.
- **Validate the Approach Before Implementing**: For non-trivial changes, distinguish the required outcome from the proposed implementation. Treat suggestions, including those in issues and plans, as hypotheses.
  1. Identify the behavior and existing state that must be preserved.
  2. Check existing code and native platform capabilities for a solution that requires less change.
  3. Resolve uncertain behavior through authoritative documentation or a focused experiment before coding.
  4. Require evidence that a simpler approach is insufficient before adding complexity or performing a destructive operation.
  5. Derive tests from required behavior and preservation requirements, rather than assumptions about the implementation.

  Keep this proportional: straightforward changes do not need a written alternatives analysis.

- **Simplify After Implementation**: Treat the first working version and the requirements behind it as drafts.
  1. Run relevant tests to uncover hidden requirements and assumptions.
  2. Relate every code path to a concrete requirement and challenge whether that requirement is necessary.
  3. Review the full diff for unnecessary abstractions, branches, defensive code, and overly strict guarantees.
  4. Prefer sufficient correctness over absolute correctness when the trade-off is appropriate, such as eventual consistency or simple retries for cheap, recoverable failures.
  5. Simplify immediately when behavior is preserved; otherwise present the proposed change, benefits, and trade-offs to the user.

- **Get Buy-In for Speculative Robustness**: Before adding complexity solely for a speculative or vanishingly unlikely race or security edge case, explain the concrete failure mode and impact, evidence for its likelihood (or that likelihood is unknown), and the implementation and maintenance cost. Present the simpler alternative and its trade-offs, then get the user's explicit agreement before expanding scope. Reuse existing approval when it already covers that trade-off, and continue independent authorized work while waiting. Do not silently expand scope for theoretical robustness. Unknown likelihood is not evidence that a risk is negligible; this rule does not justify weakening required controls or delaying an already-authorized fix for a demonstrated defect.

- **Require Observed Compatibility Failures**: Never add protection for a scenario that has not been observed. For compatibility guards, require an observed failure or provider capture; a hypothetical synthetic test alone is not evidence. Preserve required security controls and protocol invariants.

- **Check Shared Models Before Editing**: A fix at the failing call site may belong in an existing shared layer.
  1. Before adding or moving a configuration field, inspect its base classes, sibling models, presets, validators, and consumers. Trace how the value reaches runtime through construction and serialization.
  2. Choose the existing owner by responsibility and intended consumers, not merely where the failing test accepts the field. Use a shared base when the setting belongs to all its consumers; keep variant-specific settings on the relevant model.
  3. Establish the intended production contract before changing a public API. Tests should verify that contract, not define new requirements implicitly. Explain any change to the contract.
  4. Verify affected defaults, preset inheritance, override detection, and serialization across consumers, not only the originally failing path.

- **Protect Secrets in Command Output**: Never print resolved configuration, environment variables, credentials, or command output that may expose secrets.

## Workflow Orchestration

### 1. Planning

- For non-trivial work, create a concise implementation plan before editing.
- Proceed without waiting for approval when the requested outcome is clear and the changes are low-risk.
- Ask for clarification only when ambiguity would materially change behavior, public interfaces, data, security, or architecture.
- Re-plan when evidence invalidates the current approach.
- Keep planning proportional to the task; do not create process overhead for straightforward changes.

### 2. Subagent Strategy

- Use subagents liberally to keep main context window clean
- Offload research, exploration, and parallel analysis to subagents
- For complex problems, throw more compute at it via subagents
- One task per subagent for focused execution
- Ask reviewers to challenge the necessity of the proposed mechanism and identify simpler existing alternatives, as well as checking correctness.

### 3. Task Tracking

- Keep one record per task in `tasks/YYYY-MM-DD-<task-name>.md`. Choose a short, descriptive, lowercase name with hyphens that distinguishes your task from other agents' work.
- Keep plans, TODOs, and progress in your own task record. Never create or update a shared TODO file.
- For substantial, multi-stage work, start the record before implementation when persistent tracking is useful. Skip the checklist for small or routine changes.
- Before the final handoff for every task, create or update its record using the [PR description format](#pr-descriptions). Use the completion date in the filename, renaming the record if needed.
- Record only durable, project-specific lessons in `tasks/lessons.md`.
- Do not record one-off user preferences, speculative conclusions, or conversational details.
- A user correction is evidence to reconsider the approach, not an automatic reason to create a permanent rule.

### 4. Verification Before Done

- Run the strongest applicable verification available in the current environment.
- Never claim that a check passed unless it was actually run and passed.
- When a check cannot be run, report the exact command not run and the reason.
- Distinguish failures introduced by the current change from pre-existing or environment-dependent failures.
- Verify the behavior affected by the change, not merely that the code compiles.
- All tests must have docstrings that state their intention, goal, purpose, or the regression they guard against. Use phrasing such as "Ensures ..." or "Asserts that ..." to describe the behavior being protected.
- Add or update regression tests when fixing a reproducible defect. For any public provider behavior with an OpenAI SDK-equivalent contract, include cassette-backed parity coverage that compares Molto against parsed OpenAI SDK responses or events; IR and provider-setting unit tests may supplement this coverage, but must not replace it.
- Read `tests/cassettes/README.md` before recording, editing, or reviewing cassette fixtures.
- When a cassette fails validation against the pinned SDK because recorded fields are missing or incompatible, identify the cassette, SDK version, and validation error, and ask the developer for a fresh recording from an approved source. Do not add defaults, coercions, or weaker validation to runtime code or test helpers solely to accommodate the recording, or fabricate fields in the fixture unless asked by the developer. Continue unaffected work and report dependent verification as awaiting the recording. See [SDK schema mismatches](tests/cassettes/README.md#sdk-schema-mismatches).
- Never run tests in cassette-recording mode. Test runs must replay them only.
- If any of the committed cassettes are demonstrably wrong, you may update them, but you must explicitly mention the changes to the user in your final review or reply.
- Never update uncommitted cassettes, always commit them first, and use their diff to guide your changes.
- Compare behavior before and after the change when practical.
- Run the applicable checks defined in the Linting Workflow.
- Always check whether any project documentation needs updating, even when documentation was not mentioned in the task. Update all affected docs before reporting completion.
- Keep verification proportional to the scope and risk of the change. For behavior changes, run focused relevant tests; run `pytest` for broad changes or when the full offline replay suite is required.

#### Python Tests

- Run tests (especially async tests that invoke the OpenAI or Anthropic SDK) with escalated permissions on the first attempt. Their first-request platform detection uses `asyncio.to_thread()`, while the sandbox blocks the Unix socketpair wakeup that asyncio uses to deliver the worker result. Inside the sandbox these tests can therefore stall before reaching `MockTransport`; this is an environment limitation, not a cassette or SDK parsing failure.
- Resolve the interpreter before blaming a dependency for a version-specific failure. A bare `--python 3.14` request selects the newest build the installed uv knows about, and an older uv resolved that to a pre-release (`cpython-3.14.0a5`, under `~/.local/share/uv/python/`). Print `python -VV` in the failing environment and retry with an up-to-date uv before concluding anything about the code.

#### Stalled Command Cleanup

- Do not launch verification commands with shell backgrounding such as `&`. Keep each command attached to a tracked terminal or execution session.
- Use bounded waits and provide a progress update at least every 60 seconds while a long-running command is active.
- If a command stops making progress, interrupt or terminate its exact tracked session. Do not use a broad process kill that could stop unrelated user work.
- Confirm that the command exited, then check for orphaned test processes with narrowly scoped process queries. For Python tests, check both `pgrep -ax pytest` and `pgrep -af '^/absolute/workspace/path/.venv/bin/python'`, substituting the current workspace path. An empty result from both confirms that no repository pytest or virtual-environment Python process remains.
- If either query finds a process started by the interrupted command, terminate that exact PID or tracked session and repeat both checks. Never leave a verification process running after handing control back to the user.
- Report the exact interrupted command, where it stalled or timed out, how it was stopped, and the cleanup result. An interrupted, timed-out, or incomplete command is not a passing check.

Before reporting completion, review the final diff and ask:

- Does every change relate to a requirement?
- Did the change introduce unnecessary complexity or scope?
- Would a staff engineer approve the implementation and verification evidence?

### 5. Demand Elegance (Balanced)

- For non-trivial changes: pause and ask "is there a more elegant way?"
- If a fix feels hacky: "Knowing everything I know now, implement the elegant solution"
- Skip this for simple, obvious fixes – don't over-engineer
- Challenge your own work before presenting it

### 6. Autonomous Bug Fixing

- When given a bug report: just fix it. Don't ask for hand-holding
- Point at logs, errors, failing tests – then resolve them
- Zero context switching required from the user
- Go fix failing CI tests without being told how

### 7. Task Management

1. **Plan First**: When tracking work, write the plan as a checklist in your [task record](#3-task-tracking).
2. **Verify Plan**: Check in before starting implementation
3. **Track Progress**: Mark items complete as you go
4. **Explain Changes**: High-level summary at each step
5. **Document Results**: Finalize your task record with the summary and verification results.
6. **Capture Lessons**: Update `tasks/lessons.md` after corrections

### 8. Linting Workflow

- Run formatting, linting, and static analysis after implementation and before reporting completion.
- The `.github/workflows/lint.yml` workflow is the source of truth. Before running checks, inspect it and use the commands, installation method, configuration, and tool versions selected by that workflow. Do not substitute globally installed tools or copy version numbers into this document.
- Start with changed files for fast feedback, then run the applicable repository-wide checks used by CI.
- When editing or creating Markdown files, run every applicable formatting or linting checks.

Always run `npx prettier` commands with escalated permissions on the first attempt. Do not try them in the sandbox first because `npx` requires registry and cache access to resolve Prettier.

Do not format unrelated files merely to make a repository-wide check pass.

#### Failure Handling

- When a project-wide check fails, rerun the narrowest relevant command to determine whether the failure was caused by the current change.
- Fix failures introduced by the current change.
- Do not modify unrelated code to resolve pre-existing failures.
- Report pre-existing, infrastructure-dependent, or environment-dependent failures with the exact command and relevant error.
- Never describe a skipped, incomplete, or failing check as passing.
- In the final handoff, list the verification, test, formatting, linting, and static-analysis commands run, together with their outcomes.

### 9. Repository Safety

- Inspect `git status` and the relevant diff before editing.
- Preserve existing uncommitted changes and never overwrite work you did not create.
- Do not use destructive Git commands such as `reset --hard`, `clean`, or broad checkout/restore operations unless explicitly requested.
- Do not commit, push, create branches, or open pull requests unless requested.
- Avoid modifying generated files unless the project workflow requires regeneration.
- Keep unrelated formatting, refactors, dependency updates, and lockfile changes out of the diff.

## Closing Issues

- Before closing an issue as completed, review its requirements, the merged changes, and the current source on the default branch to confirm it is fully resolved.
- Leave a brief closing comment stating where the fix is available, summarizing the resulting behavior, and linking the merged PRs and commit URLs. State what was verified and any remaining limitations.
- Close as completed only when the issue is resolved. For duplicates, superseded work, or declined requests, explain the reason and link the replacement issue when applicable.

# PR Descriptions

- Use the structure below for GitHub PR descriptions and dated task completion records.
- Start PR descriptions with `## Summary`; do not repeat the PR title in the description. Dated task completion records should prepend a `# <task title>` heading.
- Before choosing a PR title, review the latest commits on the remote main branch (`git fetch origin main`, then `git log origin/main -10 --format=%s`) and follow the style of comparable changes, preferring area prefixes found in that history.
- Use declarative statements to describe completed changes, their purpose, and resulting behavior. For example "Replaced ..." or "The workflow now uses ...".
- Lead with the concrete problem and resulting behavior. Write for a reviewer who has not read the conversation, and keep details proportional to the change.
- Keep the title and description aligned with the final diff. Omit conversational history and abandoned approaches unless they explain a necessary trade-off.
- When updating a PR, review and rewrite the Summary section as needed to reflect the latest state of the entire PR. Do not merely append a bullet for each new commit pushed; consolidate or remove outdated bullets so the summary describes the current changes coherently.
- List verification commands and their actual outcomes. Include failed or skipped checks and their reasons; never claim an unrun check passed. Distinguish completed implementation from unverified deployment or runtime behavior.

```markdown
# <PR title>

## Summary

- <Completed change and its purpose>

## Verification

- `<command>`: <outcome, or reason it was not run>
```

## Coding Conventions

### General Conventions

- When writing prompts, avoid using non-ASCII symbols.
- Follow the existing code style in each file.
- Use meaningful variable and function names.
- **Dependency versions**: Pin exact versions (e.g. `==2.0.0`) in the `test` extra of `pyproject.toml`. Core `dependencies` may use ranges, because they describe what a consumer may install rather than what this repository is tested against. Never use caret (`^`) or tilde (`~`) ranges for a pinned dependency, and never widen a range without re-deriving it from the test suite. See [Dependency Versions](#dependency-versions).

### Dependency Versions

`pyproject.toml` carries two different contracts, and they should not be conflated:

- `dependencies` bounds what a consumer may install. Ranges are appropriate here, but every bound must be justified by a test result. Record a verified window (`anthropic>=0.119.0,<0.124`, `openai>=3.67.0,<3.75`), not an unverified floor: `openai>=3.67.0` alone would advertise releases that fail.
- `test` pins what this repository is developed and verified against. `.github/workflows/ci.yml` installs `.[test]`, so every CI run exercises exactly those versions and contributor environments can match it.
- Routine SDK bumps go through `test` only: change the `==` lines and run the suite. Widen the ranges only when a version you want sits outside them, and re-derive the bound at the same time.

Because CI is pinned, the rest of each range is not continuously verified: a new SDK release inside a window can break consumers without turning CI red. Validate a bound explicitly, by installing that single version into a throwaway `uv` environment and running the whole suite there, rather than trusting the range.

When deriving or changing a provider SDK window, record in the pull request the floor and ceiling the offline replay suite passes on, the failing test or `ImportError` behind each bound, and why the bound exists: a hard imported SDK symbol, test-level schema drift, or structural breakage that no test update can fix. Treat that evidence as a dated snapshot. SDK releases appear continuously, so re-derive any bound with the suite before changing it. `pyproject.toml` remains authoritative.

### Writing and Communication

- Write clear, natural technical prose across all written output, including replies to the user, documentation, code comments, commit messages, PR titles and descriptions, and review comments.
- Borrow the clarity goals of Simplified Technical English—familiar words, consistent terminology, active voice, and explicit conditions and consequences—without forcing every clause into a separate short sentence.
- Connect closely related causes, contrasts, and parallel options with natural transitions (`because`, `while`, `whereas`, `so`) and vary sentence length so paragraphs read smoothly rather than staccato. Keep sentences focused, not fragmented.
- Use code identifiers when they are more precise than a general description. Include the information needed to understand the reasoning, and cut filler without sacrificing technical accuracy.
- Make every technical statement self-contained and concrete. Name the exact file, symbol, condition, or error instead of using vague referents like "this behavior", "certain cases", or "appropriately".
- Before replying, check each claim as if the reader were about to quote it and ask `Explain "..."`. If a sentence would need qualification or rewording to be accurate on its own, tighten it before sending.

### Code Comments

- Prefer clear code, meaningful names, and straightforward structure over comments that merely describe what the code does.
- Add comments when the reason behind an implementation would not be obvious to another developer.
- In particular, comment logic that:
  - may be surprising or counter-intuitive;
  - encodes a business rule or architectural decision;
  - intentionally deviates from established conventions or the most obvious implementation;
  - reflects an accepted trade-off, limitation, workaround, or compatibility constraint;
  - depends on subtle assumptions, ordering requirements, external behavior, or non-obvious invariants;
  - is sufficiently complex that its intent or correctness would otherwise be difficult to verify.

- In general, state the problem or purpose first. Then briefly explain what must be done or how the solution resolves the issue. State the consequence of the problem or of violating the requirement. Use only as many sentences as needed to explain these points clearly.
- When wrapping comments, prefer line breaks at punctuation, such as sentence endings or commas. Keep related phrases together rather than filling each line to the maximum width. Respect the project's line-length limit.
- Do not add comments that simply restate the code, narrate each operation, or compensate for unnecessarily complicated implementation.
- Keep comments accurate when modifying the associated code. Remove comments that are obsolete, misleading, or no longer useful.

For example, "credential version" makes the reader infer which value matters and why. Name `refresh_counter` and explain the race and its consequence.

Unclear:

```python
# Keep the credential version that was authenticated under the account lock.
# Reloading it after commit could turn an old password into a new valid session.
```

Clearer:

```python
# Guards against a login racing with a concurrent password reset.
# The session must retain the `refresh_counter` value read when its password was verified.
# Otherwise it may allow a session authenticated with the old password to survive the reset.
```

## Code Review and Refactoring Guidelines

- Prioritize correctness, security, data integrity, and behavioral regressions.
- Identify duplicated logic, unnecessary branches, and avoidable complexity.
- Keep variant-specific behavior in explicit, responsibility-focused paths.
- Place genuinely shared validation, state updates, processing, and finalization in one location.
- Preserve observable behavior, ordering, errors, and public interfaces unless a change is explicitly requested.
- Prefer straightforward control flow over premature helper abstractions.
- Ensure abstractions reduce cognitive load rather than merely moving code.
- Touch only code relevant to the review or refactor.
- Add or update regression tests for every affected path and edge case.
- Review the final diff and confirm the result is materially simpler.
- Always provide concrete findings and recommended solutions.
- Check compliance with this `AGENTS.md` and project conventions.

### Publishing PR review findings

- When publishing a GitHub PR review, prefer inline review comments attached to the affected diff lines for actionable, code-specific findings.
- Anchor each finding to the smallest relevant line range on the reviewed commit. Explain the problem, its concrete impact or reproduction, and the recommended fix. Include severity when the repository's review format uses it.
- Keep separate findings in separate inline threads. Before posting, check existing comments to avoid duplicating the same finding.
- Use the review body for a concise overall assessment, verification results, and findings that cannot reasonably be attached to a diff line. Reference inline threads instead of repeating their full contents.
- If GitHub cannot anchor a finding to the relevant code, use a review-level comment with an explicit file/line or commit permalink. Do not attach it to unrelated changed lines merely to make it inline.
- Follow an explicit user request for a different review format.

These rules govern how a review is published; a request to review code alone does not authorize posting publicly.
