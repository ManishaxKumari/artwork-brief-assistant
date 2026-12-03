"""Check the agency's revised artwork against a finished brief - formatting and CLI.

The checking itself is the pure stage `src.stages.verify_revision`. This
module does the parts a stage may not: reading files, and turning the report
into text and a table for the terminal, the UI and a CSV download.

Run:
    python -m src.revision <brief.json> <original artwork> <revised artwork> [--csv out.csv]

Several revised artworks, oldest first, are checked as rounds: the full report
is printed for the latest, plus what was fixed, is still open and is new since
each previous round.

No API key needed: the check makes no model call. The exit code is 1 when
anything needs attention (missed, partly done, or changed without being
asked), so a script can stop on it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from src.brief import load_json
from src.checks import format_pack_checks
from src.ingest import load_artwork
from src.models import RevisionCheckReport, RoundComparison
from src.stages.verify_revision import check_revision, compare_rounds

# Plain words for each verdict, in the order the summary line lists them.
VERDICT_LABELS: dict[str, str] = {
    "missed": "Missed",
    "partly_done": "Partly done",
    "changed": "Changed without being asked",
    "not_found": "Not found - check by eye",
    "check_by_eye": "Check by eye",
    "done": "Done",
    "unchanged": "Unchanged",
    "waiting": "Waiting on a value",
}

# The columns of the report table (UI and CSV). Separate from the brief's six.
REPORT_COLUMNS = ["Check", "Row", "Element", "Brief asked for", "Verdict", "Evidence"]


def summary_line(report: RevisionCheckReport) -> str:
    """'2 missed, 1 changed without being asked, 6 done, ...' - worst first.

    Plain commas, not a middle dot: the Windows terminal cannot print one.
    """
    counts = report.counts()
    parts = [
        f"{counts[verdict]} {label.lower()}"
        for verdict, label in VERDICT_LABELS.items()
        if counts.get(verdict)
    ]
    if report.unrequested:
        parts.insert(0, f"{len(report.unrequested)} change(s) nobody asked for")
    return ", ".join(parts) if parts else "nothing to check"


def to_dataframe(report: RevisionCheckReport) -> pd.DataFrame:
    """One line per brief row, then one per 'Do not change' item."""
    records = [
        {
            "Check": "Brief row",
            "Row": c.row_id,
            "Element": c.element,
            "Brief asked for": c.new_value,
            "Verdict": VERDICT_LABELS[c.verdict],
            "Evidence": c.evidence,
        }
        for c in report.rows
    ]
    records += [
        {
            "Check": "Do not change",
            "Row": "",
            "Element": p.element,
            "Brief asked for": "Leave exactly as is",
            "Verdict": VERDICT_LABELS[p.verdict],
            "Evidence": p.evidence,
        }
        for p in report.protected
    ]
    return pd.DataFrame(records, columns=REPORT_COLUMNS)


def format_report(report: RevisionCheckReport) -> str:
    """The report as plain text: problems first, then everything else."""
    lines = [
        "REVISION CHECK",
        f"Revised artwork: {report.revised_path}",
        f"Summary: {summary_line(report)}",
    ]
    if not report.revised_has_live_text:
        lines.append(
            "WARNING: the revised artwork has no live text layer, so every item must be checked by eye."
        )

    problems = report.problems()
    lines.append("")
    lines.append(f"NEEDS ATTENTION ({len(problems)})")
    if not problems:
        lines.append("  Nothing - every checkable item matches the brief.")
    for check in problems:
        row = getattr(check, "row_id", "") or "Do not change:"
        lines.append(f"  [{VERDICT_LABELS[check.verdict]}] {row} {check.element}")
        lines.append(f"      {check.evidence}")

    # Text the agency changed although no brief row asked for it.
    lines.append("")
    lines.append(f"CHANGES NOBODY ASKED FOR ({len(report.unrequested)})")
    if not report.unrequested:
        lines.append("  None - every text change is explained by the brief.")
    for change in report.unrequested:
        lines.append(f"  [{change.kind.capitalize()}] page {change.page}: {change.context}")

    # Areas outside the text whose pixels changed (pictures, barcode bars).
    lines.append("")
    if not report.pictures_compared:
        lines.append("PICTURE CHANGES: not compared (the two files cannot be matched pixel for pixel)")
    else:
        lines.append(f"PICTURE CHANGES ({len(report.picture_changes)})")
        if not report.picture_changes:
            lines.append("  None - no picture changed outside the text.")
        for change in report.picture_changes:
            box = ", ".join(f"{v:.0f}" for v in change.bbox)
            lines.append(f"  page {change.page}, area [{box}] pt")

    # The revision must also add up on its own (barcode digit, weights, ...).
    lines.append("")
    lines.append(format_pack_checks(report.pack_checks))

    others = [c for c in [*report.rows, *report.protected] if c not in problems]
    lines.append("")
    lines.append(f"EVERYTHING ELSE ({len(others)})")
    for check in others:
        row = getattr(check, "row_id", "") or "Do not change:"
        lines.append(f"  [{VERDICT_LABELS[check.verdict]}] {row} {check.element}")
    return "\n".join(lines)


def format_round_comparison(comparison: RoundComparison, round_number: int) -> str:
    """What round N fixed, left open and broke, compared with round N-1."""
    lines = [f"ROUND {round_number} COMPARED WITH ROUND {round_number - 1}"]
    for title, labels in (
        ("Fixed", comparison.fixed),
        ("Still open", comparison.still_open),
        ("New this round", comparison.new_problems),
    ):
        lines.append(f"  {title} ({len(labels)})")
        lines += [f"    - {label}" for label in labels]
    return "\n".join(lines)


def _main(argv: list[str]) -> int:
    args = argv[1:]
    csv_path: Path | None = None
    if "--csv" in args:
        at = args.index("--csv")
        if at + 1 >= len(args):
            print("--csv needs a file name")
            return 2
        csv_path = Path(args[at + 1])
        args = args[:at] + args[at + 2 :]
    if len(args) < 3:
        print(
            "usage: python -m src.revision <brief.json> <original artwork> "
            "<revised artwork> [more revised artworks, oldest first] [--csv out.csv]"
        )
        return 2

    brief = load_json(args[0])
    original = load_artwork(args[1])
    reports = [check_revision(brief, original, load_artwork(path)) for path in args[2:]]
    report = reports[-1]
    print(format_report(report))
    for number in range(1, len(reports)):
        print("")
        print(format_round_comparison(compare_rounds(reports[number - 1], reports[number]), number + 1))
    if csv_path:
        to_dataframe(report).to_csv(csv_path, index=False)
        print(f"\nSaved the report table to {csv_path}")
    return 1 if report.problems() or report.unrequested else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main(sys.argv))
