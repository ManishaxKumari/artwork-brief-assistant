"""The single place this project talks to the Anthropic API.

Everything goes through `forced_tool_call`:

  * one forced tool call -> schema-validated JSON, never free text to parse
  * retries with exponential backoff on overload / rate limit / timeout
  * on-disk cache keyed by a hash of the whole request, so re-running a stage
    during development costs nothing (guide E4: "cache results per file hash")
  * one seam for tests: the whole suite monkeypatches this function, which is
    why `pytest` passes with no API key and no network

CLAUDE.md: no other module may import `anthropic` directly.
"""

from __future__ import annotations

import hashlib
import json
import random
import time
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from src.config import SETTINGS, require_api_key

T = TypeVar("T", bound=BaseModel)

MAX_ATTEMPTS = 4
BASE_DELAY_SECONDS = 1.5


class LLMError(RuntimeError):
    """Any failure to get valid structured output from the model."""


# --------------------------------------------------------------------------
# JSON schema preparation
# --------------------------------------------------------------------------


def flatten_schema(model: type[BaseModel]) -> dict[str, Any]:
    """Pydantic's JSON schema with every ``$ref`` inlined.

    Pydantic emits nested models as ``$ref`` pointers into ``$defs``. Inlining
    them keeps the tool's ``input_schema`` self-contained, which is the shape
    the API documents and the shape that behaves most predictably.
    """
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node: Any, depth: int = 0) -> Any:
        # Guard against a self-referencing model producing infinite recursion.
        if depth > 12:
            return {"type": "object"}
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].rsplit("/", 1)[-1]
                target = defs.get(name, {"type": "object"})
                merged = resolve(target, depth + 1)
                # Keep sibling keys such as "description" from the ref site.
                extra = {k: v for k, v in node.items() if k != "$ref"}
                return {**merged, **extra} if isinstance(merged, dict) else merged
            return {k: resolve(v, depth + 1) for k, v in node.items()}
        if isinstance(node, list):
            return [resolve(v, depth + 1) for v in node]
        return node

    resolved = resolve(schema)
    # The API requires a top-level object schema.
    resolved.setdefault("type", "object")
    return resolved


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------


def _cache_key(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:32]


def _cache_path(key: str) -> Path:
    return SETTINGS.cache_dir / f"{key}.json"


def _cache_read(key: str) -> dict[str, Any] | None:
    if not SETTINGS.enable_cache:
        return None
    path = _cache_path(key)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def _cache_write(key: str, value: dict[str, Any]) -> None:
    if not SETTINGS.enable_cache:
        return
    try:
        SETTINGS.cache_dir.mkdir(parents=True, exist_ok=True)
        _cache_path(key).write_text(json.dumps(value), encoding="utf-8")
    except OSError:
        pass  # A cache failure must never break a run.


# --------------------------------------------------------------------------
# The one call
# --------------------------------------------------------------------------


def forced_tool_call(
    *,
    system: str,
    content: list[dict[str, Any]] | str,
    schema_model: type[T],
    tool_name: str,
    tool_description: str = "Report the structured result",
    max_tokens: int = 8000,
) -> T:
    """Ask Claude for one tool call whose input matches ``schema_model``.

    ``content`` is the user message: a plain string, or a content-block list
    when images are involved (the artwork inventory stage sends page PNGs).
    Returns a validated instance of ``schema_model``.
    """
    if isinstance(content, str):
        content = [{"type": "text", "text": content}]

    input_schema = flatten_schema(schema_model)

    request = {
        "model": SETTINGS.model_id,
        "max_tokens": max_tokens,
        "temperature": SETTINGS.temperature,
        "system": system,
        "tools": [
            {
                "name": tool_name,
                "description": tool_description,
                "input_schema": input_schema,
            }
        ],
        "tool_choice": {"type": "tool", "name": tool_name},
        "messages": [{"role": "user", "content": content}],
    }

    key = _cache_key(request)
    cached = _cache_read(key)
    if cached is not None:
        try:
            return schema_model.model_validate(cached)
        except ValidationError:
            pass  # Stale cache from an older schema - fall through and re-ask.

    data = _call_with_retries(request, tool_name)

    try:
        result = schema_model.model_validate(data)
    except ValidationError as exc:
        raise LLMError(
            f"{tool_name} returned JSON that does not match {schema_model.__name__}: {exc}"
        ) from exc

    _cache_write(key, data)
    return result


def _call_with_retries(request: dict[str, Any], tool_name: str) -> dict[str, Any]:
    """Send the request, retrying transient failures with backoff."""
    # Imported here so that `import src.llm` works (and tests run) even when
    # the anthropic package is not installed.
    import anthropic

    client = anthropic.Anthropic(api_key=require_api_key())

    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = client.messages.create(**request)
            return _extract_tool_input(response, tool_name)
        except (
            anthropic.APIConnectionError,
            anthropic.APITimeoutError,
            anthropic.RateLimitError,
            anthropic.InternalServerError,
        ) as exc:
            last_error = exc
            if attempt == MAX_ATTEMPTS:
                break
            # Exponential backoff with jitter, so parallel pages do not
            # retry in lockstep.
            delay = BASE_DELAY_SECONDS * (2 ** (attempt - 1))
            time.sleep(delay + random.uniform(0, 0.5))
        except anthropic.BadRequestError as exc:
            # Not transient (bad schema, image too large) - fail immediately.
            raise LLMError(f"{tool_name}: request rejected by the API: {exc}") from exc

    raise LLMError(
        f"{tool_name}: the API did not respond after {MAX_ATTEMPTS} attempts "
        f"({type(last_error).__name__}: {last_error})"
    )


def _extract_tool_input(response: Any, tool_name: str) -> dict[str, Any]:
    """Pull the tool_use block's input out of the response."""
    for block in response.content:
        if getattr(block, "type", None) == "tool_use" and block.name == tool_name:
            return dict(block.input)
    raise LLMError(
        f"{tool_name}: the model replied without calling the forced tool "
        f"(stop_reason={getattr(response, 'stop_reason', 'unknown')})"
    )
