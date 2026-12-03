"""The single place this project talks to a model API.

Two providers, one entry point:

  * **anthropic** - a forced tool call guarantees schema-valid JSON
  * **gemini**    - `response_format` constrains decoding to the same JSON
                    Schema, for the Google AI Studio free tier

Set `LLM_PROVIDER` in `.env`. The eight stages and all their prompts are
identical either way: the provider difference lives entirely in this file.

Everything goes through `forced_tool_call`:

  * one forced tool call -> schema-validated JSON, never free text to parse
  * retries with exponential backoff on overload / rate limit / timeout
  * on-disk cache keyed by a hash of the whole request, so re-running a stage
    during development costs nothing (guide E4: "cache results per file hash")
  * one seam for tests: the whole suite monkeypatches this function, which is
    why `pytest` passes with no API key and no network

CLAUDE.md: no other module may import a provider SDK directly.
"""

from __future__ import annotations

import hashlib
import json
import re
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

    # The provider and model are part of the key: switching provider must not
    # serve a reply recorded from the other one.
    key = _cache_key({"provider": SETTINGS.provider, **request})
    cached = _cache_read(key)
    if cached is not None:
        try:
            return schema_model.model_validate(cached)
        except ValidationError:
            pass  # Stale cache from an older schema - fall through and re-ask.

    if SETTINGS.provider == "gemini":
        data = _call_gemini_with_retries(request, tool_name)
    else:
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

# --------------------------------------------------------------------------
# Gemini backend (Google AI Studio free tier)
# --------------------------------------------------------------------------
#
# Why this exists: the Anthropic API has no free tier, and the Gemini free tier
# does, with vision - which this project needs in order to read the artwork.
#
# Gemini has no "forced tool call", so structured output is done with
# `response_format`, which constrains decoding to a JSON Schema. The effect is
# the same as forcing a tool: the reply is schema-valid JSON, never prose to
# parse. The request we build for Anthropic is translated here, so the eight
# stages and their prompts are completely unchanged.


def _anthropic_blocks_to_gemini_input(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate Anthropic content blocks into Gemini `input` items.

    Anthropic nests image data under "source"; Gemini puts `data` and
    `mime_type` on the item itself. Text blocks are the same shape in both.
    Order is preserved, so a prompt that says "this page" still refers to the
    image that precedes it.
    """
    items: list[dict[str, Any]] = []
    for block in content:
        kind = block.get("type")
        if kind == "text":
            items.append({"type": "text", "text": block.get("text", "")})
        elif kind == "image":
            source = block.get("source", {})
            items.append(
                {
                    "type": "image",
                    "data": source.get("data", ""),
                    "mime_type": source.get("media_type", "image/png"),
                }
            )
        else:
            raise LLMError(f"Cannot send a {kind!r} content block to Gemini")
    return items


def _gemini_status_code(exc: Exception) -> int | None:
    """Pull an HTTP status code off a Gemini SDK error, if it carries one."""
    for attribute in ("code", "status_code", "status"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int):
            return value
    return None


def _gemini_is_rate_limit(exc: Exception) -> bool:
    if _gemini_status_code(exc) == 429:
        return True
    text = str(exc).lower()
    return "429" in text or "resource_exhausted" in text or "rate limit" in text


def _gemini_is_daily_quota(exc: Exception) -> bool:
    """Is this a DAILY quota, rather than a per-minute one?

    The distinction decides whether retrying is sensible or harmful. A
    per-minute limit clears in under a minute, so waiting is right. A daily one
    does not clear until the quota resets - and because a failed request still
    counts, retrying four times burns four more of an allowance that may only
    be twenty a day.
    """
    text = str(exc).lower()
    if "per day" in text or "requests per day" in text or "rpd" in text:
        return True
    # "Please retry in 22h37m52s" - anything measured in hours is a daily cap.
    return bool(re.search(r"retry in\s*\d+\s*h", text))


def _gemini_is_retryable(exc: Exception) -> bool:
    """Retry rate limits and server errors; fail fast on a bad request.

    Rate limits matter here: the free tier has a low requests-per-minute
    allowance and the artwork stage makes two calls per page, so a multi-page
    pack will legitimately hit 429 and must wait rather than give up.
    """
    if _gemini_is_daily_quota(exc):
        return False  # Retrying only spends more of an exhausted daily quota.
    if _gemini_is_rate_limit(exc):
        return True
    code = _gemini_status_code(exc)
    if code is not None:
        return 500 <= code < 600
    text = str(exc).lower()
    return any(
        marker in text
        for marker in ("unavailable", "internal error", "deadline", "timed out", "timeout")
    )


def _gemini_retry_delay(attempt: int, rate_limited: bool) -> float:
    """Backoff with jitter. A rate limit waits long enough for the quota window."""
    if rate_limited:
        # Free-tier quotas are per minute, so short retries are pointless.
        return min(60.0, 15.0 * attempt) + random.uniform(0, 1.5)
    return BASE_DELAY_SECONDS * (2 ** (attempt - 1)) + random.uniform(0, 0.5)


def _call_gemini_with_retries(request: dict[str, Any], tool_name: str) -> dict[str, Any]:
    """Send the request to Gemini and return the parsed JSON object."""
    try:
        from google import genai  # imported here so Claude-only installs still work
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise LLMError(
            "LLM_PROVIDER=gemini needs the Google GenAI SDK. "
            "Install it with:  pip install google-genai"
        ) from exc

    client = genai.Client(api_key=require_api_key("gemini"))

    # The tool's input_schema becomes the response schema: same contract, and
    # the stage still gets a validated Pydantic object back.
    schema = request["tools"][0]["input_schema"]
    payload: dict[str, Any] = {
        "model": request["model"],
        "system_instruction": request["system"],
        "input": _anthropic_blocks_to_gemini_input(
            request["messages"][0]["content"]
        ),
        "response_format": {
            "type": "text",
            "mime_type": "application/json",
            "schema": schema,
        },
        "generation_config": {"max_output_tokens": request["max_tokens"]},
    }
    # Deliberately no temperature: Gemini 3.6+ and Gemini 4 ignore it and warn.
    # Determinism therefore rests on the fixed row sort and the enforcement
    # passes, not on sampling settings - see README.

    last_error: Exception | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            interaction = client.interactions.create(**payload)
            return _parse_gemini_json(interaction, tool_name)
        except LLMError:
            raise  # our own error - not an API failure, do not retry
        except Exception as exc:  # SDK error classes vary between versions
            if not _gemini_is_retryable(exc):
                raise LLMError(
                    f"{tool_name}: Gemini rejected the request: {exc}"
                    f"{_gemini_error_hint(exc, payload['model'])}"
                ) from exc
            last_error = exc
            if attempt == MAX_ATTEMPTS:
                break
            time.sleep(_gemini_retry_delay(attempt, _gemini_is_rate_limit(exc)))

    hint = ""
    if last_error is not None:
        hint = _gemini_error_hint(last_error, payload["model"])
        if not hint and _gemini_is_rate_limit(last_error):
            hint = (
                " This looks like the free tier's per-minute rate limit. Wait a "
                "minute and retry, or use a smaller artwork (fewer pages means "
                "fewer calls)."
            )
    raise LLMError(
        f"{tool_name}: Gemini did not respond after {MAX_ATTEMPTS} attempts "
        f"({type(last_error).__name__}: {last_error}).{hint}"
    )


def _gemini_error_hint(exc: Exception, model: str) -> str:
    """Turn a bare API error into something the user can act on."""
    text = str(exc).lower()

    if _gemini_is_daily_quota(exc):
        lite = "gemini-3.5-flash-lite"
        # The model that actually failed, not whatever the settings now say -
        # they can differ, and naming the wrong one makes the advice nonsense.
        current = model or SETTINGS.model_id
        if "lite" in current.lower():
            return (
                f"\n\nThe free tier's DAILY quota for {current} is used up; it resets "
                f"at midnight Pacific. Nothing will make it retry sooner. Meanwhile "
                f"`python -m tools.make_sample_output` reproduces the full brief with "
                f"no API calls at all."
            )
        return (
            f"\n\nThis is the free tier's DAILY quota for {current}, not a per-minute "
            f"one - it resets at midnight Pacific, so retrying now cannot help.\n"
            f"The allowance is per model, so switching gets you a fresh one "
            f"immediately: put MODEL_ID={lite} in .env and restart. It allows about "
            f"500 requests a day against {current}'s 20, and one analysis costs "
            f"roughly five.\n"
            f"With no API calls at all, `python -m tools.make_sample_output` still "
            f"produces the full brief."
        )

    if "not found" in text or "not_found" in text or "404" in text:
        return (
            f"\n\nThe model '{model}' was rejected. Model ids change often and old "
            f"ones are retired. Remove the MODEL_ID line from your .env to use the "
            f"default ({SETTINGS.model_id if SETTINGS.model_id else 'provider default'}), "
            f"or copy a current id from https://aistudio.google.com. "
            f"Run `python -m src.config` to check."
        )
    if "api key" in text or "api_key" in text or "unauthenticated" in text or "401" in text:
        return (
            "\n\nThe key was rejected. Check GEMINI_API_KEY in .env against "
            "https://aistudio.google.com/api-keys, then restart."
        )
    if "permission" in text or "403" in text:
        return (
            "\n\nAccess denied for this model. It may not be on the free tier - try "
            "clearing MODEL_ID in .env to use the default free model."
        )
    return ""


def _parse_gemini_json(interaction: Any, tool_name: str) -> dict[str, Any]:
    """Read the JSON object out of an Interaction."""
    text = getattr(interaction, "output_text", None)
    if not text or not text.strip():
        raise LLMError(
            f"{tool_name}: Gemini returned an empty response. If this repeats, the "
            f"schema may be too complex for constrained decoding - see the README."
        )
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LLMError(
            f"{tool_name}: Gemini returned text that is not valid JSON: {text[:200]!r}"
        ) from exc
    if not isinstance(data, dict):
        raise LLMError(
            f"{tool_name}: expected a JSON object from Gemini, got {type(data).__name__}"
        )
    return data
