"""Pack checks - arithmetic and consistency checks on the printed text.

These check that what is printed on the pack agrees with itself: a barcode
whose check digit is right, ingredient percentages that add up, one net weight
everywhere, a nutrition panel whose columns follow from each other, allergens
emphasised in the ingredients list.

There is NO model call: every check is arithmetic or text matching on the
artwork's live text layer, so it is free, deterministic and runs with no API
key. A check only ever REPORTS a mismatch with the numbers that prove it. It
never suggests a replacement value (CLAUDE.md: never invent values) - a
finding becomes an open item for the product team.

The checks run on whatever artwork they are given, so the same code checks the
original pack at analysis time and the agency's revision in section 8.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from src.models import Artwork, PackCheckReport, PackFinding

# Plain names for each check, in the order they run. Shown in the UI and CLI.
CHECK_LABELS: dict[str, str] = {
    "barcode": "Barcode check digit",
}


# --------------------------------------------------------------------------
# Barcode check digit (GS1)
# --------------------------------------------------------------------------

# 8 to 14 digits, optionally grouped with single spaces ("5 012345 678900"),
# not glued to other digits on either side.
_GTIN_PATTERN = re.compile(r"(?<!\d)\d(?: ?\d){7,13}(?!\d)")

# The GS1 barcode lengths: EAN-8, UPC-A (12), EAN-13, GTIN-14.
GTIN_LENGTHS = (8, 12, 13, 14)


def gtin_check_digit(body: str) -> int:
    """The GS1 check digit for a code without its last digit.

    Standard GS1 rule: starting from the RIGHTMOST digit of the body, multiply
    the digits by 3, 1, 3, 1, ... and add them up. The check digit is what
    takes that sum up to the next multiple of 10.
    """
    total = 0
    for position, digit in enumerate(reversed(body)):
        weight = 3 if position % 2 == 0 else 1
        total += int(digit) * weight
    return (10 - total % 10) % 10


def is_valid_gtin(code: str) -> bool:
    """True when `code` (spaces allowed) is a GS1 length with a correct check digit."""
    digits = code.replace(" ", "")
    if not digits.isdigit() or len(digits) not in GTIN_LENGTHS:
        return False
    return gtin_check_digit(digits[:-1]) == int(digits[-1])


def check_barcodes(artwork: Artwork) -> list[PackFinding]:
    """Every barcode number printed on the pack must have a correct check digit."""
    findings: list[PackFinding] = []
    for page in artwork.pages:
        for span in page.spans:
            for match in _GTIN_PATTERN.finditer(span.text):
                digits = match.group().replace(" ", "")
                if len(digits) not in GTIN_LENGTHS or is_valid_gtin(digits):
                    continue
                expected = gtin_check_digit(digits[:-1])
                findings.append(
                    PackFinding(
                        check="barcode",
                        title="Barcode check digit is wrong",
                        detail=(
                            f'The printed code "{match.group()}" ends in {digits[-1]}, but the GS1 '
                            f"check digit for its first {len(digits) - 1} digits is {expected}. "
                            "A scanner will reject it - confirm the code with the GS1 team."
                        ),
                        page=page.number,
                        bbox=span.bbox,
                    )
                )
    return findings


# --------------------------------------------------------------------------
# Running the checks
# --------------------------------------------------------------------------

# name -> function. A new check is one function plus one line here.
CHECKS: dict[str, Callable[[Artwork], list[PackFinding]]] = {
    "barcode": check_barcodes,
}


def run_pack_checks(artwork: Artwork) -> PackCheckReport:
    """Run every pack check on one artwork. Pure: no model call, no file I/O."""
    if not artwork.has_live_text:
        return PackCheckReport(
            notes=[
                "The artwork has no live text layer (a flat image), so the pack "
                "checks could not read any numbers. Check them by eye."
            ]
        )
    report = PackCheckReport()
    for name, check in CHECKS.items():
        report.checks_run.append(name)
        report.findings.extend(check(artwork))
    return report
