#!/usr/bin/env python3
"""
Record native-only OpenAI Responses cassettes through `scripts/recorder_proxy.py`.

Run outside pytest from the repository root, as a module so that it can reuse
the embedding recorder's proxy helpers. The `test` extra provides the proxy's FastAPI:

```bash
uv run --extra test python -m scripts.record_openai_responses_native_cassettes
```

`OPENAI_API_KEY` comes from Molto's `ENV_CONFIG`, which reads the environment and `.env`.
Every request is sent with the official OpenAI SDK and `max_retries=0`, and the proxy
does not retry either, so each cassette is one real upstream exchange.
`--scenarios` records a subset, for example to repeat one failed scenario.

Each scenario is recorded in both response modes into
`native/{scenario}/openai-responses-{mode}-{turn:02}.yaml`:

- `service_tier_ultrafast` sends `service_tier: "ultrafast"` (premium-priced).
- `reasoning_mode_pro` sends `reasoning.mode: "pro"`, which uses more tokens than standard mode.
- `persistent_reasoning` sends a 24-hour persistent reasoning deadline with the hosted
  `clock` tool, then sends the first turn's output back as history in a second turn.
  Persistent reasoning may run for a long time; the proxy gives up after five minutes.
  The second turn is sent only when the first turn completed with `clock_call`,
  `clock_call_output`, and `reasoning_deadline` items, because those items are the history
  under test. Otherwise the run stops, and the first turn's cassette stays on disk for review.

Every request sets `max_output_tokens`, which also bounds reasoning tokens.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

from openai import OpenAI
from openai.types.responses import Response

from scripts.record_embedding_cassettes import api_key, record_provider

OUTPUT_DIR = Path("tests/cassettes/conversational/native")
TARGET = "https://api.openai.com"
# Longer than the proxy's own five-minute upstream limit, so the proxy reports a timeout first.
TIMEOUT = 600
MODES = ("non_stream", "stream")

# Model and request choices follow these OpenAI guides:
# - Ultrafast: https://developers.openai.com/api/docs/guides/ultrafast-mode
# - Reasoning: https://developers.openai.com/api/docs/guides/reasoning
# - Persistent reasoning: https://developers.openai.com/api/docs/guides/persistent-reasoning

# The Ultrafast guide says Ultrafast for GPT-6 Astra and GPT-6.1 Sol
# "is available to all API users".
# GPT-6.1 Sol is chosen because the reasoning guide documents its default effort (`medium`).
ULTRAFAST_MODEL = "gpt-6.1-sol"
# The Pro mode example in the reasoning guide's "Reasoning mode" section
# uses this model with `effort: "medium"`.
PRO_MODEL = "gpt-6.2-sol"
# The persistent reasoning guide names only this model.
PERSISTENT_MODEL = "gpt-6.3-astra"

PERSISTENT_SETTINGS: dict[str, Any] = {
    "model": PERSISTENT_MODEL,
    # Persistent reasoning requires `reasoning.effort` to be omitted or null.
    "reasoning": {"experimental": {"persistent": {"deadline": "24h"}}},
    # The persistent reasoning guide asks continuations to repeat the original `reasoning` and `tools`.
    "tools": [{"type": "clock"}],
    # Its stateless continuation, which appends the output to the input,
    # requires `store: false` and encrypted reasoning from the first request.
    "store": False,
    "include": ["reasoning.encrypted_content"],
    "max_output_tokens": 4096,
}
PERSISTENT_PROMPT = "Check the clock and tell me the current UTC time in one short sentence."
PERSISTENT_FOLLOW_UP = "Check the clock again and tell me how many seconds have passed."
# The second turn exists to send these items back as input history.
PERSISTENT_ITEMS = {"clock_call", "clock_call_output", "reasoning_deadline"}

SINGLE_TURN: dict[str, dict[str, Any]] = {
    "service_tier_ultrafast": {
        "model": ULTRAFAST_MODEL,
        "service_tier": "ultrafast",
        "input": "Reply with exactly one word: ready.",
        "max_output_tokens": 1024,
    },
    "reasoning_mode_pro": {
        "model": PRO_MODEL,
        "reasoning": {"mode": "pro", "effort": "medium"},
        "input": "What is 17 + 25? Reply with only the number.",
        "max_output_tokens": 4096,
    },
}
SCENARIOS = [*SINGLE_TURN, "persistent_reasoning"]


def persistent_follow_up(first: dict[str, Any], response: Response | None) -> dict[str, Any]:
    """Append the first turn's actual SDK output, then the caller's next question.

    `response` is None when the first turn raised. `record_provider` reports that error
    and still calls the second turn, which must then stop instead of sending.
    """
    status = response.status if response else None
    output_types = {item.type for item in response.output} if response else set()
    if status != "completed" or not PERSISTENT_ITEMS <= output_types:
        # SystemExit is not caught by `record_provider`, so the run stops cleanly.
        raise SystemExit(
            f"The first persistent turn ended with status {status!r} and items "
            f"{sorted(output_types)}, so the second turn was not sent. "
            "Review and discard its cassette, then record the scenario again."
        )
    return {
        **first,
        "input": [
            *first["input"],
            *(item.model_dump(mode="json", exclude_none=True) for item in response.output),
            {"role": "user", "content": PERSISTENT_FOLLOW_UP},
        ],
    }


def send(key: str, base: str, body: dict[str, Any], mode: str) -> Response:
    """Send one request and return the final response that the SDK parsed."""
    # The proxy records each attempt, so an SDK retry would add a second cassette
    # and hide the original failure.
    client = OpenAI(api_key=key, base_url=f"{base}/v1", max_retries=0, timeout=TIMEOUT)
    if mode == "non_stream":
        return client.responses.create(**body, stream=False)
    final = None
    with client.responses.create(**body, stream=True) as events:
        for event in events:
            if event.type in {"response.completed", "response.incomplete", "response.failed"}:
                final = event.response
    if final is None:
        raise RuntimeError("The stream ended without a terminal response event.")
    return final


def cassette_path(scenario: str, mode: str, turn: int) -> Path:
    return Path(scenario, f"openai-responses-{mode}-{turn:02}.yaml")


def persistent_calls(key: str, mode: str) -> dict[Path, Callable[[str], object]]:
    """Two turns, where the second sends the first turn's output back as history."""
    first = {**PERSISTENT_SETTINGS, "input": [{"role": "user", "content": PERSISTENT_PROMPT}]}
    responses: list[Response] = []

    def first_turn(base: str) -> None:
        responses.append(send(key, base, first, mode))

    def second_turn(base: str) -> Response:
        response = responses[0] if responses else None
        return send(key, base, persistent_follow_up(first, response), mode)

    return {
        cassette_path("persistent_reasoning", mode, 0): first_turn,
        cassette_path("persistent_reasoning", mode, 1): second_turn,
    }


def calls(key: str, scenarios: list[str]) -> dict[Path, Callable[[str], object]]:
    """Plan each request in sending order, with both response modes per scenario."""
    planned: dict[Path, Callable[[str], object]] = {}
    for scenario in scenarios:
        for mode in MODES:
            if scenario in SINGLE_TURN:
                body = SINGLE_TURN[scenario]
                planned[cassette_path(scenario, mode, 0)] = lambda base, body=body, mode=mode: (
                    send(key, base, body, mode)
                )
            else:
                planned |= persistent_calls(key, mode)
    return planned


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    args = parser.parse_args()

    key = api_key("OPENAI_API_KEY")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    record_provider(
        target=TARGET,
        port=args.port,
        output_dir=args.output_dir,
        calls=calls(key, args.scenarios),
        secret=key,
    )


if __name__ == "__main__":
    main()
