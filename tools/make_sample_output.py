"""Produce the sample output brief without calling the API.

Runs the real pipeline against `samples/example_artwork.pdf` and
`samples/email.txt`, with the model's replies supplied from
`samples/recorded_responses.json` - the same recorded replies the test suite
uses. So the sample output in the repo always matches what the tests assert.

Run:  python -m tools.make_sample_output
Out:  samples/sample_output/{revision_brief.csv,.json,.docx,.pdf,.txt}

The guide's submission checklist asks for a sample output file in the repo;
this is how it is generated, and it is also the way to demo the flow when you
have no API credit.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from src import llm
from src.brief import build_brief, export_csv, export_docx, export_json, export_pdf, format_brief
from src.ingest import load_email
from src.stages import artwork_inventory, conflicts, email_changes, impact
from src.stages.impact import coverage_report

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLES = REPO_ROOT / "samples"
OUT_DIR = SAMPLES / "sample_output"

# The sample output is committed and CI checks it regenerates byte-identically.
# A real brief carries today's date, but this one must not: otherwise the
# committed files "drift" every midnight and the check fails for no reason.
SAMPLE_DATE = "2026-12-02"

_STAGE_MODULES = (llm, email_changes, artwork_inventory, impact, conflicts)


class RecordedLLM:
    """Replays recorded tool-call replies instead of calling the API."""

    def __init__(self, recorded: dict[str, Any]) -> None:
        self.recorded = recorded

    def __call__(self, **kwargs: Any):
        tool_name = kwargs["tool_name"]
        payload = self.recorded.get(tool_name)
        if payload is None:
            raise SystemExit(
                f"No recorded reply for tool {tool_name!r} in "
                f"samples/recorded_responses.json"
            )
        if isinstance(payload, list):
            payload = copy.deepcopy(payload[0])
        return kwargs["schema_model"].model_validate(copy.deepcopy(payload))


def main() -> int:
    recorded = json.loads(
        (SAMPLES / "recorded_responses.json").read_text(encoding="utf-8")
    )
    replay = RecordedLLM(recorded)

    # Swap the one API seam in every stage module.
    for module in _STAGE_MODULES:
        module.forced_tool_call = replay  # type: ignore[attr-defined]

    # Imported after patching so `analyse` picks up the patched modules.
    from src.pipeline import analyse

    artwork_path = SAMPLES / "example_artwork.pdf"
    if not artwork_path.exists():
        from tools.make_example_artwork import build

        build(artwork_path)

    state = analyse(
        str(artwork_path),
        load_email(SAMPLES / "email.txt"),
        progress=lambda stage, message: print(f"[{stage}] {message}", flush=True),
    )

    # Simulate the review step: a brand manager accepting every row, so the
    # sample shows a finalised brief rather than a draft.
    for row in state.rows:
        state.accept_row(row.id, actor="sample-generator")

    brief = build_brief(state, brief_date=SAMPLE_DATE)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    export_csv(brief, OUT_DIR / "revision_brief.csv")
    export_json(brief, OUT_DIR / "revision_brief.json")
    export_docx(brief, OUT_DIR / "revision_brief.docx")
    export_pdf(brief, OUT_DIR / "revision_brief.pdf")
    (OUT_DIR / "revision_brief.txt").write_text(format_brief(brief), encoding="utf-8")

    from src.models import ImpactResult

    report = coverage_report(
        ImpactResult(rows=state.rows, unchanged=state.unchanged), state.inventory
    )
    (OUT_DIR / "checks.json").write_text(
        json.dumps(
            {
                "email_changes_extracted": len(state.changes.changes),
                "quotes_verbatim": sum(
                    1 for c in state.changes.changes if c.quote_verified
                ),
                "questions_raised": len(state.questions),
                **report,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n{format_brief(brief)}\n")
    print(f"Wrote sample output to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
