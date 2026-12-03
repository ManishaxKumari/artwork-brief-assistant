"""Pack checks - formatting and command line.

The checks themselves are the pure stage `src.stages.pack_checks`. This module
reads the file and prints the result, and its `format_pack_checks` is reused
by the revision report.

Run:
    python -m src.checks <artwork.pdf>

No API key needed. Exit code 1 when anything does not add up, 0 otherwise.
"""

from __future__ import annotations

import sys

from src.ingest import load_artwork
from src.models import PackCheckReport
from src.stages.pack_checks import CHECK_LABELS, run_pack_checks


def format_pack_checks(report: PackCheckReport) -> str:
    """The pack checks as plain text: what ran, then each finding."""
    lines = [f"PACK CHECKS ({len(report.findings)} finding(s))"]
    for note in report.notes:
        lines.append(f"  NOTE: {note}")
    if report.checks_run:
        ran = ", ".join(CHECK_LABELS.get(name, name) for name in report.checks_run)
        lines.append(f"  Checked: {ran}")
    if report.checks_run and not report.findings:
        lines.append("  Everything checked adds up.")
    for finding in report.findings:
        lines.append(f"  [{CHECK_LABELS.get(finding.check, finding.check)}] {finding.title} (page {finding.page})")
        lines.append(f"      {finding.detail}")
    return "\n".join(lines)


def _main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m src.checks <artwork.pdf|artwork.png>")
        return 2
    report = run_pack_checks(load_artwork(argv[1]))
    print(format_pack_checks(report))
    return 1 if report.findings else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(_main(sys.argv))
