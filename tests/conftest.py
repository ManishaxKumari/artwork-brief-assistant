"""Shared fixtures.

The important one is `fake_llm`. Every stage reaches the API through
`src.llm.forced_tool_call`, so replacing that single function makes the entire
pipeline runnable offline, deterministically, with no API key and no cost.
That is what lets the golden test assert on real pipeline behaviour -
enforcement passes, grounding, sorting, wording - rather than on a mock.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Callable

import pytest

from src.ingest import load_artwork, load_email

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES = REPO_ROOT / "samples"

# Modules that did `from src.llm import forced_tool_call` and therefore hold
# their own reference to it.
_STAGE_MODULES = [
    "src.llm",
    "src.stages.email_changes",
    "src.stages.artwork_inventory",
    "src.stages.impact",
    "src.stages.conflicts",
    "src.stages.qa",
]


class FakeLLM:
    """Canned responses keyed by tool name, plus a record of every call."""

    def __init__(self) -> None:
        self.responses: dict[str, Any] = {}
        self.calls: list[dict[str, Any]] = []

    def set(self, tool_name: str, payload: Any) -> None:
        """Register a response. A list is consumed one call at a time."""
        self.responses[tool_name] = payload

    def __call__(self, **kwargs: Any):
        tool_name = kwargs["tool_name"]
        schema_model = kwargs["schema_model"]
        self.calls.append(kwargs)

        if tool_name not in self.responses:
            raise AssertionError(
                f"FakeLLM has no response registered for tool {tool_name!r}. "
                f"Registered: {sorted(self.responses)}"
            )

        payload = self.responses[tool_name]
        if isinstance(payload, list):
            # A queue: each call pops the next response (used for per-page calls).
            payload = payload.pop(0) if payload else {}
        if callable(payload):
            payload = payload(kwargs)
        return schema_model.model_validate(payload)

    def calls_for(self, tool_name: str) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["tool_name"] == tool_name]


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> FakeLLM:
    fake = FakeLLM()
    for module in _STAGE_MODULES:
        monkeypatch.setattr(f"{module}.forced_tool_call", fake, raising=True)
    return fake


@pytest.fixture(autouse=True)
def no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prove the suite never needs a key: remove it even if the dev has one."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.fixture(scope="session")
def example_artwork_path() -> Path:
    """The generated stand-in pack, built on demand if it is missing."""
    path = SAMPLES / "example_artwork.pdf"
    if not path.exists():
        from tools.make_example_artwork import build

        build(path)
    return path


@pytest.fixture(scope="session")
def artwork(example_artwork_path: Path):
    return load_artwork(example_artwork_path)


@pytest.fixture(scope="session")
def email_text() -> str:
    return load_email(SAMPLES / "email.txt")


@pytest.fixture
def flat_jpg(tmp_path: Path, artwork) -> Path:
    """The same pack flattened to a JPG: no live text, so nothing is grounded."""
    import base64
    import io

    from PIL import Image

    data = base64.b64decode(artwork.pages[0].png_base64)
    image = Image.open(io.BytesIO(data)).convert("RGB")
    path = tmp_path / "artwork_flat.jpg"
    image.save(path, format="JPEG", quality=85)
    return path


# --------------------------------------------------------------------------
# Golden fixture data for the Berry Crunch case
#
# The payloads live in samples/recorded_responses.json so that the test suite
# and tools/make_sample_output.py use exactly the same recorded replies - one
# source of truth, and the sample output in the repo always matches the tests.
# --------------------------------------------------------------------------

RECORDED_PATH = SAMPLES / "recorded_responses.json"


def load_recorded() -> dict[str, Any]:
    import json

    return json.loads(RECORDED_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def recorded() -> dict[str, Any]:
    return load_recorded()


@pytest.fixture
def berry_changes(recorded) -> dict:
    """What stage 1 should return for the Berry Crunch email."""
    return copy.deepcopy(recorded["report_changes"])


@pytest.fixture
def berry_inventory_pass1(recorded) -> dict:
    """Stage 2 pass 1 - everything printed on the pack."""
    return copy.deepcopy(recorded["report_inventory"][0])


@pytest.fixture
def berry_inventory_pass2(recorded) -> dict:
    """Stage 2 pass 2 - the focused search finds the ingredient entries."""
    return copy.deepcopy(recorded["report_missed_elements"][0])


@pytest.fixture
def berry_impact(recorded) -> dict:
    """Stage 3 - what a correct impact analysis produces for this pack."""
    return copy.deepcopy(recorded["report_impact"])


@pytest.fixture
def berry_questions(recorded) -> dict:
    """Stage 4 - the model's share of the questions."""
    return copy.deepcopy(recorded["report_questions"])


@pytest.fixture
def wire_berry(
    fake_llm,
    berry_changes,
    berry_inventory_pass1,
    berry_inventory_pass2,
    berry_impact,
    berry_questions,
) -> Callable[[], None]:
    """Register the full Berry Crunch response set on the fake LLM."""

    def wire() -> None:
        fake_llm.set("report_changes", berry_changes)
        fake_llm.set("report_inventory", [berry_inventory_pass1])
        fake_llm.set("report_missed_elements", [berry_inventory_pass2])
        fake_llm.set("report_impact", berry_impact)
        fake_llm.set("report_questions", berry_questions)

    return wire


@pytest.fixture(autouse=True)
def quieten_streamlit_logs(caplog):
    """Streamlit's AppTest harness logs a 'missing ScriptRunContext' warning on
    every run. It is expected in a test harness and says nothing about the app,
    so it is kept out of the suite's output."""
    import logging

    for name in (
        "streamlit.runtime.scriptrunner_utils.script_run_context",
        "streamlit.runtime.state.session_state_proxy",
        "streamlit.runtime.caching.cache_data_api",
    ):
        logging.getLogger(name).setLevel(logging.ERROR)
