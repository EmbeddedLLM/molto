import json
import math
from collections.abc import Iterable
from typing import Any

from anthropic import BaseModel as AnthropicModel
from openai import BaseModel as OpenAIModel
from pydantic import BaseModel
from pydantic_core import from_json, to_jsonable_python

from molto.types.base import ExcludeNoneModel
from molto.utils.types import JSONInput, JSONOutput


def request_to_dict(body: ExcludeNoneModel | dict[str, Any]) -> dict[str, Any]:
    """Prepare native input using Molto and SDK model serialization."""

    def convert(value: Any) -> Any:
        if isinstance(value, (OpenAIModel, AnthropicModel)):
            return value.to_dict(mode="json")
        if isinstance(value, ExcludeNoneModel):
            return value.model_dump()
        if isinstance(value, BaseModel):
            # Pydantic models are iterable; do not turn unsupported models into
            # lists of field/value pairs below.
            raise TypeError("Serialize caller-defined Pydantic models to dictionaries first.")
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        # SDK array parameters accept iterables. Materialize them once so metadata
        # checks can inspect history without exhausting it before transport.
        if isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray)):
            return [convert(item) for item in value]
        return value

    # Raw dictionaries may carry SDK omission markers that are not JSON values.
    return convert(body)


def json_loads(data: str | bytes) -> JSONOutput:
    """Parses JSON text.

    Args:
        data (str | bytes): JSON text. Bytes must be UTF-8.

    Returns:
        data (JSONOutput): The parsed value. An integer of up to 4300 digits keeps every digit.

    Raises:
        ValueError: If the text is not valid JSON, nests deeper than `from_json` allows,
            or contains a number outside the float range or an integer of more than 4300 digits.
    """
    if isinstance(data, str):
        # `from_json` raises `TypeError` for a `str` that contains a lone surrogate.
        # Encoding first raises `UnicodeEncodeError` instead, which is a `ValueError`,
        # so callers see one exception type for every text that cannot be parsed.
        data = data.encode()
    value = from_json(data, allow_inf_nan=False, cache_strings=False)
    # `allow_inf_nan=False` rejects only the `NaN` and `Infinity` tokens,
    # so a number that overflows a float, such as `1e400`, still parses to `inf`.
    # `json_dumps` and Molto's request models both serialize `inf` as `null`.
    # Without this check, a translated request would replace such a tool argument with `null`.
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, float) and not math.isfinite(item):
            raise ValueError("JSON number is outside the float range.")
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return value


def json_dumps(data: JSONInput, **kwargs) -> str:
    """Serializes data to compact JSON text.

    Args:
        data (JSONInput): The data. Non-finite floats are written as `null`.
        **kwargs: Other keyword arguments to pass into `json.dumps`, such as `indent`.
            `separators` and `ensure_ascii` are already set, and `default` is never called,
            because `to_jsonable_python` converts the data or raises first.

    Returns:
        text (str): The JSON text, with non-ASCII characters left unescaped.
    """
    # `json.dumps` alone would write non-finite floats as `NaN` and `Infinity`, which are not JSON.
    return json.dumps(
        to_jsonable_python(data, inf_nan_mode="null"),
        separators=(",", ":"),
        ensure_ascii=False,
        **kwargs,
    )


def read_json(path: str) -> JSONOutput:
    """Reads a JSON file.

    Args:
        path (str): Path to the file.

    Returns:
        data (JSONOutput): The data.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json_loads(f.read())


def read_yaml(path: str) -> JSONOutput:
    """Reads a YAML file.

    Args:
        path (str): Path to the file.

    Returns:
        data (JSONOutput): The data.
    """
    import yaml  # Test-only dependency, so not imported at module scope.

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_yaml(
    data: JSONInput,
    path: str,
    allow_unicode: bool = True,
    encoding: str = "utf-8",
    **kwargs,
) -> str:
    """Writes a YAML file.

    Args:
        data (JSONInput): The data.
        path (str): Path to the file.
        allow_unicode (bool, optional): See `yaml.dump`.
        encoding (str, optional): See `yaml.dump`.
        **kwargs: Other keyword arguments to pass into `yaml.dump`.

    Returns:
        path (str): Path to the file.
    """
    import yaml

    # PyYAML ignores `encoding` for text streams, so the file itself must use it.
    with open(path, "w", encoding=encoding) as f:
        yaml.dump(data, f, allow_unicode=allow_unicode, encoding=encoding, **kwargs)
    return path


def load_sse(sse: str) -> dict[str, Any]:
    data = "\n".join(
        line.removeprefix("data:").lstrip()
        for line in sse.splitlines()
        if line.startswith("data:")
    )
    return json_loads(data)


def dumps_sse(data: BaseModel | dict[str, Any], event_type: str = "") -> str:
    if isinstance(data, BaseModel):
        data_json = data.model_dump_json(exclude_unset=True)
    else:
        data_json = json_dumps(data)
    if event_type:
        return f"event: {event_type}\ndata: {data_json}\n\n"
    else:
        return f"data: {data_json}\n\n"
