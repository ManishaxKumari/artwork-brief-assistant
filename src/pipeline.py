"""Orchestration: run stages 0 to 4 and hand back a SessionState.

The UI and the CLI both call `analyse`. Stages 5 (Q&A) and 7 (review) are
interactive and live in `src/stages/qa.py` and `app.py`.

CLI:
    python -m src.pipeline samples/artwork.pdf samples/email.txt
"""

from __future__ import annotations

import sys
from typing import Callable

from src.ingest import load_artwork, load_email
from src.models import Artwork
from src.stages.artwork_inventory import build_inventory, format_inventory
from src.stages.conflicts import find_issues, format_questions
from src.stages.email_changes import extract_changes, format_changes, unverified_quotes
from src.stages.impact import analyse as analyse_impact
from src.stages.impact import coverage_report
from src.stages.pack_checks import run_pack_checks
from src.state import SessionState

ProgressFn = Callable[[str, str], None]

STAGE_LABELS = {
    "ingest": "Reading the artwork file",
    "changes": "Extracting the changes from the email",
    "inventory": "Reading what is printed on the pack",
    "impact": "Working out what else is affected",
    "questions": "Checking for conflicts and gaps",
    "done": "Analysis complete",
}


def _noop(_stage: str, _message: str) -> None:
    pass


def analyse(
    artwork_path: str,
    email_text: str,
    *,
    progress: ProgressFn = _noop,
    task_statement_change_count: int = 3,
    artwork: Artwork | None = None,
) -> SessionState:
    """Run the non-interactive part of the pipeline."""
    state = SessionState(email_text=email_text, artwork_path=artwork_path)

    progress("ingest", STAGE_LABELS["ingest"])
    state.artwork = artwork if artwork is not None else load_artwork(artwork_path)
    state.log("system", "ingest", detail=f"{len(state.artwork.pages)} page(s), kind={state.artwork.file_kind}")

    # Arithmetic and consistency checks on the printed text. No model call.
    state.pack_checks = run_pack_checks(state.artwork)
    state.log("system", "pack-checks", detail=f"{len(state.pack_checks.findings)} finding(s)")

    progress("changes", STAGE_LABELS["changes"])
    state.changes = extract_changes(email_text)
    bad = unverified_quotes(state.changes)
    if bad:
        state.log(
            "system",
            "quote-check-failed",
            detail=f"{len(bad)} quote(s) not found verbatim: {[c.id for c in bad]}",
        )

    progress("inventory", STAGE_LABELS["inventory"])
    state.inventory = build_inventory(state.artwork, state.changes)

    progress("impact", STAGE_LABELS["impact"])
    impact = analyse_impact(state.changes, state.inventory)
    state.rows = impact.rows
    state.unchanged = impact.unchanged

    progress("questions", STAGE_LABELS["questions"])
    issues = find_issues(
        state.changes,
        state.inventory,
        state.rows,
        candidate_questions=impact.candidate_questions,
        task_statement_change_count=task_statement_change_count,
    )
    state.questions = issues.questions

    # Record the pack size and product so the brief header is filled in.
    state.pack_size = next(
        (
            c.new_value
            for c in state.changes.changes
            if c.new_value and "weight" in c.target.lower()
        ),
        "",
    )

    progress("done", STAGE_LABELS["done"])
    state.log("system", "analysis-complete", detail=f"{len(state.rows)} rows, {len(state.questions)} questions")
    return state


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def _main(argv: list[str]) -> int:
    if len(argv) < 3:
        print("usage: python -m src.pipeline <artwork file> <email.txt>")
        return 2

    def show(stage: str, message: str) -> None:
        print(f"[{stage}] {message}", flush=True)

    state = analyse(argv[1], load_email(argv[2]), progress=show)

    print("\n" + "=" * 90)
    print(format_changes(state.changes))
    print("=" * 90)
    print(format_inventory(state.inventory, state.artwork))
    print("=" * 90)
    print(format_questions(state.questions))
    print("=" * 90)

    from src.models import ImpactResult

    report = coverage_report(
        ImpactResult(rows=state.rows, unchanged=state.unchanged), state.inventory
    )
    print("Coverage check (P4.2):")
    for key, value in report.items():
        print(f"  {key:<22}: {value}")

    from src.brief import build_brief, format_brief

    print("\n" + "=" * 90)
    print(format_brief(build_brief(state, include_unreviewed=True)))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main(sys.argv))
