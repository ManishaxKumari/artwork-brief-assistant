# CLAUDE.md - rules for this repository

Project: an AI assistant that reads a product-team email and a packaging artwork file, finds
everything on the pack that must change (including changes the email does not mention), detects
conflicts, asks the user follow-up questions, and produces a revision brief for a design agency.

Stack: Python 3.11, Anthropic SDK with vision and forced tool calls for structured JSON, PyMuPDF,
Pydantic, Streamlit, pytest.

## Rules

- Every brief row must have a source (email quote, user answer, or 'implied by row X'). No source,
  no row.
- Every 'current value' must be verified against text actually read from the artwork. Never invent
  artwork content.
- Never invent new values (nutrition numbers, claims, barcode digits). If unknown, create a
  question or write 'to be supplied'.
- Read the API key from the environment only; never print or commit secrets.
- Use Pydantic models for all stage inputs and outputs; no untyped dicts passed between stages.
- Keep code simple and commented so I can explain every line in a review.

## Working style

Show a short plan before big changes and wait for my approval; run tests yourself and show output;
make small focused changes; tell me exactly how to verify each phase manually.

## Project-specific conventions

- Every LLM call goes through `src/llm.py::forced_tool_call`. Nothing else may call a provider
  SDK directly. This keeps retries, caching and test monkeypatching in one place, and it is what
  makes the whole test suite runnable without an API key.
- Two providers are supported, selected by `LLM_PROVIDER`: `anthropic` (forced tool call) and
  `gemini` (`response_format` JSON Schema, for the free tier). Adding a provider means adding a
  backend inside `src/llm.py` only - never a branch inside a stage. Stage prompts must stay
  provider-neutral.
- Stage modules live in `src/stages/` and are pure functions over Pydantic models:
  `stage(inputs) -> outputs`. No global state, no I/O other than through `src/llm.py`.
- The six brief columns are fixed and must never be renamed or reordered:
  `Element | Current value on artwork | New value | Location on artwork | Reason for change | Source (email line or user answer)`
- Packaging dependency knowledge lives in `src/knowledge/dependencies.md` as data, not in prompts.
  Edit that file to teach the assistant new dependencies.
- Deterministic output: rows are always sorted by panel then position before export, so three
  runs produce the same table. TEMPERATURE=0 helps on Anthropic; Gemini 3.6+ ignores temperature,
  so never rely on it alone for stability.
- An implied row is only created when the element exists in the artwork inventory. No element in
  the inventory, no implied row.
